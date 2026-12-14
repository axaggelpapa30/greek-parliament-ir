import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

PROCESSED_DIR = Path("data/processed")
MIN_DF = 2  # Απορρίπτουμε όρους που εμφανίζονται σε 1 μόνο ομιλία (τυπογραφικά λάθη / hapax legomena)

def build_index(use_sample: bool) -> None:
    t0 = time.perf_counter()

    if use_sample:
        tokens_path = PROCESSED_DIR / "speeches_tokens_sample.parquet"
        raw_parquet_path = PROCESSED_DIR / "speeches_sample.parquet"
        index_dir = PROCESSED_DIR / "index_sample"
        mode_label = "SAMPLE (50k)"
    else:
        tokens_path = PROCESSED_DIR / "speeches_tokens.parquet"
        raw_parquet_path = PROCESSED_DIR / "speeches.parquet"
        index_dir = PROCESSED_DIR / "index_full"
        mode_label = "FULL (1.28M)"

    index_dir.mkdir(parents=True, exist_ok=True)
    print(f"Φόρτωση προεπεξεργασμένων tokens [{mode_label}]...")

    df_tok = pd.read_parquet(tokens_path, columns=["speech_id", "token_count", "tokens"])
    doc_ids = df_tok["speech_id"].to_numpy(dtype=np.int32)
    doc_lengths = df_tok["token_count"].to_numpy(dtype=np.int32)
    corpus = df_tok["tokens"].fillna("").tolist()
    del df_tok  # Απελευθέρωση μνήμης αμέσως

    print(f"Κατασκευή Document-Term Matrix (CSR) με min_df={MIN_DF}...")
    # Τα κείμενα είναι ήδη καθαρά & stemmed -> χωρίζουμε αυστηρά στα κενά (token_pattern=r'\S+')
    vectorizer = CountVectorizer(
        token_pattern=r"\S+",
        lowercase=False,
        min_df=MIN_DF,
        dtype=np.int32,
    )
    dtm_csr = vectorizer.fit_transform(corpus)
    del corpus  # Απελευθέρωση RAM

    print("Μετατροπή σε Αντεστραμμένο Ευρετήριο (CSC format)...")
    # Στο CSC, κάθε στήλη είναι η πλήρης Postings List ενός όρου!
    inv_csc = dtm_csr.tocsc()

    # Υπολογισμός Document Frequency (df_t) = μήκος της postings list κάθε όρου
    df_t = np.diff(inv_csc.indptr).astype(np.int32)

    n_docs = dtm_csr.shape[0]
    n_non_empty = int((doc_lengths > 0).sum())
    avgdl = float(doc_lengths.sum() / max(1, n_non_empty))

    # Εξομαλυμένο Okapi BM25 IDF (πάντα >= 0)
    idf = np.log((n_non_empty - df_t + 0.5) / (df_t + 0.5) + 1.0).astype(np.float32)

    print("Αποθήκευση ευρετηρίων στον δίσκο...")
    # CSR (συμπιεσμένο) για τις Φάσεις 3-6 (Keywords, MP Similarity, LSI, Clustering)
    sparse.save_npz(index_dir / "dtm_counts_csr.npz", dtm_csr, compressed=True)

    # CSC (ασυμπίεστο) για ΑΣΤΡΑΠΙΑΙΑ φόρτωση του Αντεστραμμένου Ευρετηρίου στο Web API (<0.5s!)
    sparse.save_npz(index_dir / "inverted_index_csc.npz", inv_csc, compressed=False)

    np.save(index_dir / "doc_ids.npy", doc_ids)
    np.save(index_dir / "doc_lengths.npy", doc_lengths)
    np.save(index_dir / "idf.npy", idf)

    # Λεξιλόγιο: term -> column_index (int)
    vocab = {term: int(idx) for term, idx in vectorizer.vocabulary_.items()}
    with open(index_dir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    # Ελαφριά μεταδεδομένα (ΧΩΡΙΣ τη βαριά στήλη 'speech') για φιλτράρισμα σε <1 ms
    meta_cols = ["speech_id", "sitting_date", "year", "member_name", "political_party", "word_count"]
    meta_df = pd.read_parquet(raw_parquet_path, columns=meta_cols)
    assert np.array_equal(meta_df["speech_id"].to_numpy(dtype=np.int32), doc_ids), (
        "Σφάλμα ευθυγράμμισης speech_id μεταξύ tokens και metadata!"
    )
    meta_df.to_parquet(index_dir / "metadata_fast.parquet", index=False, compression="snappy")

    stats = {
        "mode": mode_label,
        "n_docs": int(n_docs),
        "n_non_empty": int(n_non_empty),
        "vocab_size": int(len(vocab)),
        "nnz_postings": int(inv_csc.nnz),
        "avgdl": round(avgdl, 2),
        "min_df": MIN_DF,
    }
    with open(index_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    elapsed = time.perf_counter() - t0
    csc_mb = (index_dir / "inverted_index_csc.npz").stat().st_size / (1024 * 1024)
    csr_mb = (index_dir / "dtm_counts_csr.npz").stat().st_size / (1024 * 1024)

    print("\n" + "=" * 60)
    print(f"ΕΥΡΕΤΗΡΙΟ ΕΤΟΙΜΟ [{mode_label}] σε {elapsed:.1f} δευτερόλεπτα!")
    print(f"  Σύνολο εγγράφων (N)          : {n_docs:,} (μη-κενά: {n_non_empty:,})")
    print(f"  Μέγεθος λεξιλογίου (min_df=2): {len(vocab):,} όροι")
    print(f"  Σύνολο postings (nnz)        : {inv_csc.nnz:,}")
    print(f"  Μέσο μήκος ομιλίας (avgdl)   : {avgdl:.1f} tokens")
    print(f"  Μέγεθος CSC Inverted Index   : {csc_mb:.1f} MB")
    print(f"  Μέγεθος CSR Counts Matrix    : {csr_mb:.1f} MB")
    print(f"  Αποθηκεύτηκε στον φάκελο     : {index_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Κατασκευή ευρετηρίου για το 1.28M dataset")
    args = parser.parse_args()
    build_index(use_sample=not args.full)


