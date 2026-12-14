import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from text_preprocessor import preprocess_text, stem_token, tokenize_normalized

PROCESSED_DIR = Path("data/processed")
BATCH_SIZE = 10_000  # Πόσες ομιλίες επεξεργάζεται κάθε worker ανά εργασία

TOKEN_SCHEMA = pa.schema([
    ("speech_id", pa.int32()),
    ("token_count", pa.int32()),
    ("tokens", pa.string()),
])


def process_batch(speeches: list[str]) -> tuple[list[str], list[int], Counter]:
    """
    Επεξεργάζεται ένα batch ομιλιών:
    - Επιστρέφει τη λίστα stemmed strings ("tok1 tok2 ...")
    - Επιστρέφει το token_count κάθε ομιλίας
    - Επιστρέφει Counter των raw (μη-stemmed) tokens για μέτρηση λεξιλογίου & stem_to_word
    """
    stemmed_docs = []
    token_counts = []
    word_counts = Counter()

    for text in speeches:
        raw_tokens = tokenize_normalized(text, remove_parliamentary=True)
        word_counts.update(raw_tokens)
        stems = [s for tok in raw_tokens if len(s := stem_token(tok)) >= 2]
        stemmed_docs.append(" ".join(stems))
        token_counts.append(len(stems))

    return stemmed_docs, token_counts, word_counts


def build_stem_to_word_map(word_counts: Counter) -> dict[str, str]:
    """Για κάθε stem, βρίσκει την πιο συχνή πραγματική λέξη που το παρήγαγε."""
    best_word: dict[str, tuple[str, int]] = {}
    for word, freq in word_counts.items():
        stem = stem_token(word)
        if stem not in best_word or freq > best_word[stem][1]:
            best_word[stem] = (word, freq)
    return {stem: word for stem, (word, _) in best_word.items()}


def run_preprocessing(use_sample: bool) -> None:
    t0 = time.perf_counter()

    if use_sample:
        in_path = PROCESSED_DIR / "speeches_sample.parquet"
        out_path = PROCESSED_DIR / "speeches_tokens_sample.parquet"
        map_path = PROCESSED_DIR / "stem_to_word_sample.json"
        mode_label = "SAMPLE (50k)"
    else:
        in_path = PROCESSED_DIR / "speeches.parquet"
        out_path = PROCESSED_DIR / "speeches_tokens.parquet"
        map_path = PROCESSED_DIR / "stem_to_word.json"
        mode_label = "FULL (1.28M)"

    if out_path.exists():
        out_path.unlink()

    # Χρησιμοποιούμε μέχρι 8 workers (ή όσους πυρήνες έχει το σύστημα - 1)
    n_workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    print(f"Εκκίνηση NLP Preprocessing [{mode_label}] με {n_workers} CPU workers...")

    pf = pq.ParquetFile(in_path)
    writer = pq.ParquetWriter(out_path, TOKEN_SCHEMA, compression="snappy")

    total_docs = 0
    empty_after_nlp = 0
    total_tokens = 0
    global_word_counts = Counter()

    try:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            for rg_idx in tqdm(range(pf.num_row_groups), desc=f"Row groups ({mode_label})"):
                # Διαβάζουμε ΜΟΝΟ 2 στήλες από το Parquet!
                df_rg = pf.read_row_group(rg_idx, columns=["speech_id", "speech"]).to_pandas()
                ids = df_rg["speech_id"].to_numpy(dtype=np.int32)
                texts = df_rg["speech"].fillna("").tolist()

                # Σπάμε το row group σε batches και τα δίνουμε παράλληλα στους workers
                batches = [texts[i:i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]
                all_stemmed = []
                all_counts = []

                for stemmed_docs, token_counts, wc in executor.map(process_batch, batches):
                    all_stemmed.extend(stemmed_docs)
                    all_counts.extend(token_counts)
                    global_word_counts.update(wc)

                counts_arr = np.array(all_counts, dtype=np.int32)
                total_docs += len(ids)
                empty_after_nlp += int((counts_arr == 0).sum())
                total_tokens += int(counts_arr.sum())

                out_df = pd.DataFrame({
                    "speech_id": ids,
                    "token_count": counts_arr,
                    "tokens": all_stemmed,
                })
                table = pa.Table.from_pandas(out_df, schema=TOKEN_SCHEMA, preserve_index=False)
                writer.write_table(table)
    finally:
        writer.close()

    print("Κατασκευή λεξικού stem -> αναγνώσιμη λέξη...")
    stem_to_word = build_stem_to_word_map(global_word_counts)
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(stem_to_word, f, ensure_ascii=False)

    # Υπολογισμός συχνότητας ανά stem για να δούμε τα Top 25 πιο συχνά stems
    stem_counts = Counter()
    for word, freq in global_word_counts.items():
        s = stem_token(word)
        if len(s) >= 2:
            stem_counts[s] += freq


    vocab_before = len(global_word_counts)
    vocab_after = len(stem_counts)
    reduction_pct = (1 - vocab_after / max(1, vocab_before)) * 100
    elapsed = time.perf_counter() - t0

    print("\n" + "=" * 60)
    print(f"ΟΛΟΚΛΗΡΩΘΗΚΕ [{mode_label}] σε {elapsed:.1f} δευτερόλεπτα!")
    print(f"  Σύνολο ομιλιών              : {total_docs:,}")
    print(f"  Ομιλίες με 0 tokens μετά NLP: {empty_after_nlp:,} ({empty_after_nlp / total_docs * 100:.2f}%)")
    print(f"  Σύνολο tokens (μετά NLP)    : {total_tokens:,}")
    print(f"  Μέσος όρος tokens / ομιλία  : {total_tokens / total_docs:.1f}")
    print(f"  Λεξιλόγιο ΠΡΙΝ το stemming  : {vocab_before:,} μοναδικές λέξεις")
    print(f"  Λεξιλόγιο ΜΕΤΑ το stemming  : {vocab_after:,} μοναδικά stems (-{reduction_pct:.1f}%)")
    print(f"  Μέγεθος εξόδου Parquet      : {out_path.stat().st_size / (1024 * 1024):.1f} MB")

    print("\n--- TOP 25 ΣΥΧΝΟΤΕΡΑ STEMS (έλεγχος για κρυμμένα stopwords!) ---")
    for stem, cnt in stem_counts.most_common(25):
        readable = stem_to_word.get(stem, stem)
        print(f"  {stem:18s} ({readable:20s}): {cnt:10,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Τρέξε σε όλο το 1.28M dataset")
    args = parser.parse_args()
    run_preprocessing(use_sample=not args.full)

