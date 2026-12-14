import json
from pathlib import Path
import re
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from text_preprocessor import preprocess_text

INDEX_DIR = Path("data/processed/index_full")
OUT_DIR = Path("data/processed/party_classifier")
STEM_MAP_PATH = Path("data/processed/stem_to_word.json")

PURE_GREEK_RE = re.compile(r"^[α-ως]{3,}$")
MIN_WORDS = 50      # Χρειάζεται ουσιαστική ομιλία για να αναγνωριστεί πολιτικό ύφος
MIN_DF_CLF = 50     # Ελάχιστη εμφάνιση όρου σε 50 ομιλίες

# Τα 6 βασικά κοινοβουλευτικά κόμματα με σύντομες ετικέτες για γραφήματα/πίνακες
TARGET_PARTIES = {
    "νεα δημοκρατια": "ΝΔ",
    "πανελληνιο σοσιαλιστικο κινημα": "ΠΑΣΟΚ",
    "συνασπισμος ριζοσπαστικης αριστερας": "ΣΥΡΙΖΑ",
    "κομμουνιστικο κομμα ελλαδας": "ΚΚΕ",
    "λαικος ορθοδοξος συναγερμος": "ΛΑΟΣ",
    "λαικος συνδεσμος - χρυση αυγη": "Χρυσή Αυγή",
}


def load_classification_data():
    print("Φόρτωση Document-Term Matrix & φιλτράρισμα ουσιαστικών ομιλιών των 6 κομμάτων...")
    dtm_csr = sparse.load_npz(INDEX_DIR / "dtm_counts_csr.npz")
    meta = pd.read_parquet(INDEX_DIR / "metadata_fast.parquet")

    with open(INDEX_DIR / "vocab.json", encoding="utf-8") as f:
        vocab: dict[str, int] = json.load(f)
    with open(STEM_MAP_PATH, encoding="utf-8") as f:
        stem_to_word: dict[str, str] = json.load(f)

    # Κρατάμε μόνο ουσιαστικές ομιλίες (>= 50 λέξεις) από τα 6 επιλεγμένα κόμματα
    mask = (
        meta["political_party"].isin(TARGET_PARTIES.keys())
        & (meta["word_count"] >= MIN_WORDS)
        & (meta["member_name"].str.len() > 0)
    )
    rows = np.flatnonzero(mask.to_numpy())
    y = meta.iloc[rows]["political_party"].map(TARGET_PARTIES).to_numpy()
    X_counts = dtm_csr[rows]
    del dtm_csr

    # Φιλτράρισμα στηλών: μόνο καθαρές ελληνικές λέξεις (χωρίς έτη -> αποφυγή temporal leakage)
    n_terms = X_counts.shape[1]
    idx_to_stem = [""] * n_terms
    for stem, idx in vocab.items():
        idx_to_stem[idx] = stem

    df_t = np.bincount(X_counts.indices, minlength=n_terms)
    keep_cols = np.array(
        [i for i in range(n_terms) if df_t[i] >= MIN_DF_CLF and PURE_GREEK_RE.match(idx_to_stem[i])],
        dtype=np.int32,
    )
    clf_stems = [idx_to_stem[i] for i in keep_cols]
    clf_words = [stem_to_word.get(s, s) for s in clf_stems]
    clf_vocab = {s: i for i, s in enumerate(clf_stems)}

    X_counts = X_counts[:, keep_cols].astype(np.float32)
    print(f"Σύνολο ομιλιών: {len(y):,} | Χαρακτηριστικά (όροι): {len(clf_stems):,}")
    return X_counts, y, clf_vocab, clf_words


def train_and_evaluate():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    X_counts, y, clf_vocab, clf_words = load_classification_data()

    # Στρωματοποιημένος διαχωρισμός 80% Train / 20% Test (πριν το fit του IDF -> μηδέν data leakage!)
    X_tr_cnt, X_te_cnt, y_train, y_test = train_test_split(
        X_counts, y, test_size=0.20, stratify=y, random_state=42
    )
    del X_counts

    # Fit του TF-IDF ΜΟΝΟ στο Train set και transform στο Test set
    tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
    X_train = tfidf.fit_transform(X_tr_cnt)
    X_test = tfidf.transform(X_te_cnt)
    del X_tr_cnt, X_te_cnt

    print("Εκπαίδευση Multinomial Logistic Regression (class_weight='balanced')...")
    t_fit = time.perf_counter()
    clf = LogisticRegression(
        C=1.5,
        max_iter=300,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42,
    )
    clf.fit(X_train, y_train)
    print(f"Εκπαίδευση ολοκληρώθηκε σε {time.perf_counter() - t_fit:.1f} δευτερόλεπτα!")

    # Πρόβλεψη στο αθέατο 20% Test Set
    y_pred = clf.predict(X_test)
    classes = clf.classes_.tolist()

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    report_dict = classification_report(y_test, y_pred, labels=classes, output_dict=True)
    report_text = classification_report(y_test, y_pred, labels=classes, digits=4)

    # Top-12 πιο χαρακτηριστικές λέξεις (υψηλότερα βάρη w_{c,t}) για κάθε κόμμα
    signature_words: dict[str, list[dict]] = {}
    for c_idx, party_name in enumerate(classes):
        weights = clf.coef_[c_idx]
        top_idx = np.argsort(weights)[::-1][:12]
        signature_words[party_name] = [
            {"word": clf_words[int(i)], "weight": round(float(weights[int(i)]), 3)}
            for i in top_idx
        ]

    # Αποθήκευση του εκπαιδευμένου μοντέλου (έτοιμο για live πρόβλεψη στο Web App!)
    bundle = {
        "clf": clf,
        "tfidf": tfidf,
        "vocab": clf_vocab,
        "classes": classes,
    }
    joblib.dump(bundle, OUT_DIR / "party_classifier.joblib", compress=3)

    metrics = {
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(len(clf_vocab)),
        "classes": classes,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": cm.tolist(),
        "per_class_report": {
            c: {
                "precision": round(float(report_dict[c]["precision"]), 4),
                "recall": round(float(report_dict[c]["recall"]), 4),
                "f1_score": round(float(report_dict[c]["f1-score"]), 4),
                "support": int(report_dict[c]["support"]),
            }
            for c in classes
        },
        "signature_words": signature_words,
    }
    with open(OUT_DIR / "classifier_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 72)
    print(f"ΖΗΤΟΥΜΕΝΟ 6 (PARTY CLASSIFIER) ΟΛΟΚΛΗΡΩΘΗΚΕ σε {elapsed:.1f} δευτερόλεπτα!")
    print(f"  Accuracy    : {acc * 100:.2f}%")
    print(f"  Macro-F1    : {macro_f1 * 100:.2f}% | Weighted-F1: {weighted_f1 * 100:.2f}%")
    print("\n--- ΑΝΑΛΥΤΙΚΗ ΑΝΑΦΟΡΑ ΚΑΤΗΓΟΡΙΟΠΟΙΗΣΗΣ (20% Test Set) ---")
    print(report_text)

    print("--- ΛΕΞΕΙΣ-ΥΠΟΓΡΑΦΗ ΑΝΑ ΚΟΜΜΑ (Top-8 βάρη Logistic Regression) ---")
    for party_name in classes:
        ws = ", ".join(x["word"] for x in signature_words[party_name][:8])
        print(f"  {party_name:12s}: {ws}")

    return bundle


def predict_party_from_text(text: str, bundle: dict) -> list[dict]:
    """Προβλέπει την κατανομή πιθανοτήτων κόμματος για οποιοδήποτε νέο ελληνικό κείμενο."""
    stems = preprocess_text(text, remove_parliamentary=True)
    vocab = bundle["vocab"]

    col_counts: dict[int, int] = {}
    for s in stems:
        if s in vocab:
            col = vocab[s]
            col_counts[col] = col_counts.get(col, 0) + 1

    if not col_counts:
        return []

    cols = list(col_counts.keys())
    vals = list(col_counts.values())
    row_vec = sparse.csr_matrix(
        (np.array(vals, dtype=np.float32), (np.zeros(len(cols), dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(1, len(vocab)),
    )
    X_vec = bundle["tfidf"].transform(row_vec)
    probs = bundle["clf"].predict_proba(X_vec)[0]

    order = np.argsort(probs)[::-1]
    return [
        {"party": bundle["classes"][int(i)], "probability": round(float(probs[int(i)] * 100.0), 2)}
        for i in order
    ]


if __name__ == "__main__":
    trained_bundle = train_and_evaluate()

    demo_sentences = [
        "Η εργατική τάξη και τα λαϊκά στρώματα αντιστέκονται στα μονοπώλια και την αντιλαϊκή πολιτική της Ευρωπαϊκής Ένωσης.",
        "Πρέπει να μειώσουμε τους φόρους στις επιχειρήσεις, να προσελκύσουμε ιδιωτικές επενδύσεις και να επιταχύνουμε τις μεταρρυθμίσεις.",
        "Η κοινωνική συνοχή, το κοινωνικό κράτος και η στήριξη των ευάλωτων πολιτών απέναντι στην ανθρωπιστική κρίση είναι προτεραιότητά μας.",
    ]
    print("\n--- LIVE ΔΟΚΙΜΗ: ΜΑΝΤΕΨΕ ΤΟ ΚΟΜΜΑ ---")
    for sent in demo_sentences:
        preds = predict_party_from_text(sent, trained_bundle)
        top3 = " | ".join(f"{p['party']}: {p['probability']:.1f}%" for p in preds[:3])
        print(f"  Κείμενο: \"{sent[:85]}...\"")
        print(f"  Πρόβλεψη -> {top3}\n")

