import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from text_preprocessor import normalize_text, stem_token

INDEX_DIR = Path("data/processed/index_full")
OUT_DIR = Path("data/processed/lsi")
STEM_MAP_PATH = Path("data/processed/stem_to_word.json")

PURE_GREEK_RE = re.compile(r"^[α-ως]{3,}$")
MIN_SUBSTANTIVE_WORDS = 80   # Εκπαίδευση SVD σε ουσιαστικές ομιλίες (>= 80 λέξεις)
MIN_DF_LSI = 100             # Τουλάχιστον σε 100 ουσιαστικές ομιλίες
MAX_DF_RATIO = 0.25          # Σε το πολύ 25% των ουσιαστικών ομιλιών

PROCEDURAL_WORDS = [
    "πλειοψηφια", "δεκτο", "δεκτη", "αρθρο", "ερωταται", "συνεπως", "σωμα",
    "τροποποιηθηκε", "τμημα", "παρων", "ολοκληρωστε", "ολοκληρωση", "δευτερολογια",
    "διακοπτετε", "διακοπη", "τελειωσει", "συνεχιζει", "επιτρεπει", "συγγνωμη",
    "ηθελα", "μιλαμε", "ζητει", "απαντησει", "κανονισμο", "προσωπικο", "συνισταται",
    "εκπροσωπος", "κοινοβουλευτικος", "ομιλητες", "σκεψη", "τροπολογια", "αριθμο",
    "γενικο", "ειδικο", "επικαιρη", "ερωτημα", "αναφορα", "κατεθεσε", "καταθετω",
    "προεκφωνηση", "περαιωμενη", "ψηφισουμε", "πρακτικο", "παραγραφος", "σελιδα",
    "νομοσχεδιο", "νομου", "διαταξεις", "επιτροπη", "θεματος", "ψηφοφορια",
    "υποψιν", "πρωτολογια", "τριτολογια", "ονομαστικη", "επισημανω", "τονισω",
    "κυβερνηση", "αντιπολιτευση", "υπουργειο", "χωρα", "χρονια", "πολιτικη",
    "ελλαδα", "ελληνικο", "πολιτες", "προβλημα", "αποφαση", "αρχη", "θεση",
]
PROCEDURAL_STEMS = {stem_token(normalize_text(w)) for w in PROCEDURAL_WORDS}


def prepare_and_fit_lsi(n_components: int):
    print("Φόρτωση Document-Term Matrix (CSR) & μεταδεδομένων...")
    dtm_csr = sparse.load_npz(INDEX_DIR / "dtm_counts_csr.npz")
    meta = pd.read_parquet(INDEX_DIR / "metadata_fast.parquet")

    with open(INDEX_DIR / "vocab.json", encoding="utf-8") as f:
        vocab: dict[str, int] = json.load(f)
    with open(STEM_MAP_PATH, encoding="utf-8") as f:
        stem_to_word: dict[str, str] = json.load(f)

    n_docs, n_terms = dtm_csr.shape
    idx_to_stem = [""] * n_terms
    idx_to_word = [""] * n_terms
    for stem, idx in vocab.items():
        idx_to_stem[idx] = stem
        idx_to_word[idx] = stem_to_word.get(stem, stem)

    # Εξαγωγή επωνύμων βουλευτών για αποφυγή προσφωνήσεων στα θέματα
    surname_stems = set()
    for full_name in meta["member_name"].dropna().unique():
        parts = str(full_name).split()
        if parts:
            for sub in parts[0].split("-"):
                clean = normalize_text(sub)
                if len(clean) >= 3:
                    surname_stems.add(stem_token(clean))

    # 1. Επιλογή ουσιαστικών ομιλιών για την εκμάθηση της θεματικής βάσης V_r
    substantive_mask = (
        (meta["word_count"].to_numpy() >= MIN_SUBSTANTIVE_WORDS)
        & (meta["member_name"].str.len().to_numpy() > 0)
    )
    sub_rows = np.flatnonzero(substantive_mask)
    n_sub = len(sub_rows)
    print(f"Ουσιαστικές ομιλίες για εκπαίδευση βάσης LSI (>={MIN_SUBSTANTIVE_WORDS} λέξεις): {n_sub:,} / {n_docs:,}")

    dtm_sub_raw = dtm_csr[sub_rows]
    df_sub = np.bincount(dtm_sub_raw.indices, minlength=n_terms)
    max_df_abs = int(MAX_DF_RATIO * n_sub)

    keep_cols = np.array(
        [
            i for i in range(n_terms)
            if MIN_DF_LSI <= df_sub[i] <= max_df_abs
            and PURE_GREEK_RE.match(idx_to_stem[i])
            and idx_to_stem[i] not in PROCEDURAL_STEMS
            and not (idx_to_stem[i] in surname_stems and df_sub[i] < 0.02 * n_sub)
        ],
        dtype=np.int32,
    )
    lsi_stems = [idx_to_stem[i] for i in keep_cols]
    lsi_words = [idx_to_word[i] for i in keep_cols]
    print(f"Καθαρό θεματικό λεξιλόγιο LSI: {len(keep_cols):,} όροι")

    # 2. Εκπαίδευση (fit) TF-IDF & TruncatedSVD πάνω στις ουσιαστικές ομιλίες
    print("Εκπαίδευση Sublinear TF-IDF & Truncated SVD στις ουσιαστικές ομιλίες...")
    t_svd = time.perf_counter()
    tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
    X_sub_tfidf = tfidf.fit_transform(dtm_sub_raw[:, keep_cols].astype(np.float32)).astype(np.float32)
    del dtm_sub_raw

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=7,
        random_state=42,
    )
    svd.fit(X_sub_tfidf)
    del X_sub_tfidf
    print(f"Εκπαίδευση SVD ολοκληρώθηκε σε {time.perf_counter() - t_svd:.1f}s!")

    # 3. Προβολή (transform) ΟΛΩΝ των 1.280.918 ομιλιών στον 50-διάστατο θεματικό χώρο!
    print(f"Προβολή ΟΛΩΝ των {n_docs:,} ομιλιών στον {n_components}-διάστατο χώρο LSI...")
    t_tr = time.perf_counter()
    X_all_tfidf = tfidf.transform(dtm_csr[:, keep_cols].astype(np.float32)).astype(np.float32)
    del dtm_csr
    doc_vectors = svd.transform(X_all_tfidf).astype(np.float32)
    del X_all_tfidf
    print(f"Προβολή ολοκληρώθηκε σε {time.perf_counter() - t_tr:.1f}s!")

    return svd, doc_vectors, tfidf.idf_.astype(np.float32), lsi_stems, lsi_words, meta



def summarize_topics(
    svd: TruncatedSVD,
    doc_vectors: np.ndarray,
    lsi_stems: list[str],
    lsi_words: list[str],
    meta: pd.DataFrame,
    top_terms: int = 10,
) -> list[dict]:
    """
    Εξάγει για κάθε λανθάνουσα διάσταση (0..r-1):
    - Singular value & ποσοστό εξηγούμενης διακύμανσης
    - Κορυφαίους θετικούς (+) και αρνητικούς (-) όρους
    - Top-3 πιο αντιπροσωπευτικές ομιλίες (ώστε να ελέγχουμε ποιοτικά κάθε θέμα)
    """
    topics = []
    # Κρατάμε μόνο ουσιαστικές ομιλίες (>=50 λέξεις) για τα αντιπροσωπευτικά παραδείγματα
    long_mask = (meta["word_count"].to_numpy() >= 50) & (meta["member_name"].str.len().to_numpy() > 0)

    for k in range(svd.n_components):
        comp = svd.components_[k]

        # Θετικός πόλος (+)
        pos_idx = np.argsort(comp)[::-1][:top_terms]
        pos_terms = [
            {"word": lsi_words[i], "stem": lsi_stems[i], "weight": round(float(comp[i]), 4)}
            for i in pos_idx if comp[i] > 0
        ]

        # Αρνητικός πόλος (-) — οι άξονες SVD (k >= 1) συχνά αντιπαραθέτουν 2 θεματικές!
        neg_idx = np.argsort(comp)[:6]
        neg_terms = [
            {"word": lsi_words[i], "stem": lsi_stems[i], "weight": round(float(comp[i]), 4)}
            for i in neg_idx if comp[i] < -0.02
        ]

        # Top-3 αντιπροσωπευτικές ομιλίες κατά απόλυτη προβολή στον θετικό πόλο
        col_scores = np.where(long_mask, doc_vectors[:, k], -np.inf)
        top_doc_rows = np.argpartition(col_scores, -3)[-3:]
        top_doc_rows = top_doc_rows[np.argsort(col_scores[top_doc_rows])[::-1]]

        sample_speeches = []
        for r in top_doc_rows:
            row_m = meta.iloc[int(r)]
            sample_speeches.append({
                "speech_id": int(row_m["speech_id"]),
                "sitting_date": str(row_m["sitting_date"]),
                "member_name": str(row_m["member_name"]),
                "political_party": str(row_m["political_party"]),
                "score": round(float(doc_vectors[int(r), k]), 4),
            })

        topics.append({
            "topic_id": k,
            "singular_value": round(float(svd.singular_values_[k]), 4),
            "explained_variance_pct": round(float(svd.explained_variance_ratio_[k] * 100.0), 4),
            "positive_terms": pos_terms,
            "negative_terms": neg_terms,
            "sample_speeches": sample_speeches,
        })

    return topics


def run_lsi(n_components: int = 50) -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    svd, doc_vectors, idf_lsi, lsi_stems, lsi_words, meta = prepare_and_fit_lsi(n_components)


    print("Εξαγωγή ερμηνείας θεματικών περιοχών & αποθήκευση στον δίσκο...")
    topics = summarize_topics(svd, doc_vectors, lsi_stems, lsi_words, meta, top_terms=10)

    # 1. Τα r-διάστατα διανύσματα ΟΛΩΝ των 1.280.918 ομιλιών (χρήση σε Clustering & Semantic Search)
    np.save(OUT_DIR / "doc_lsi_vectors.npy", doc_vectors)

    # 2. Συστατικά μοντέλου για Query Folding-In στο Web App
    np.save(OUT_DIR / "svd_components.npy", svd.components_.astype(np.float32))
    np.save(OUT_DIR / "svd_singular_values.npy", svd.singular_values_.astype(np.float32))
    np.save(OUT_DIR / "lsi_idf.npy", idf_lsi)

    lsi_vocab = {stem: i for i, stem in enumerate(lsi_stems)}
    with open(OUT_DIR / "lsi_vocab.json", "w", encoding="utf-8") as f:
        json.dump(lsi_vocab, f, ensure_ascii=False)

    with open(OUT_DIR / "lsi_topics.json", "w", encoding="utf-8") as f:
        json.dump(topics, f, ensure_ascii=False, indent=2)

    elapsed = time.perf_counter() - t0
    total_var = float(svd.explained_variance_ratio_.sum() * 100.0)
    vec_mb = (OUT_DIR / "doc_lsi_vectors.npy").stat().st_size / (1024 * 1024)

    print("\n" + "=" * 75)
    print(f"ΦΑΣΗ 5 (LSI) ΟΛΟΚΛΗΡΩΘΗΚΕ σε {elapsed:.1f} δευτερόλεπτα!")
    print(f"  Διαστάσεις διανυσμάτων ομιλιών : {doc_vectors.shape[0]:,} x {doc_vectors.shape[1]}")
    print(f"  Συνολική εξηγούμενη διακύμανση : {total_var:.2f}% (σε {len(lsi_stems):,} όρους)")
    print(f"  Μέγεθος doc_lsi_vectors.npy    : {vec_mb:.1f} MB")

    print("\n--- ΟΙ 15 ΠΡΩΤΕΣ ΛΑΝΘΑΝΟΥΣΕΣ ΘΕΜΑΤΙΚΕΣ ΔΙΑΣΤΑΣΕΙΣ (LSI) ---")
    for t in topics[:15]:
        pos_str = ", ".join(x["word"] for x in t["positive_terms"][:7])
        neg_str = ", ".join(x["word"] for x in t["negative_terms"][:4])
        print(
            f"  Topic {t['topic_id']:2d} (σ={t['singular_value']:6.2f}, var={t['explained_variance_pct']:.2f}%)"
        )
        print(f"    [+] {pos_str}")
        if neg_str:
            print(f"    [-] {neg_str}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_components", type=int, default=50, help="Πλήθος διαστάσεων LSI (r)")
    args = parser.parse_args()
    run_lsi(n_components=args.n_components)


