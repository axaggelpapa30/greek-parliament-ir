import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse

INDEX_DIR = Path("data/processed/index_full")
OUT_DIR = Path("data/processed/keywords")
STEM_MAP_PATH = Path("data/processed/stem_to_word.json")

# Ψευδο-κόμματα / άγνωστοι ομιλητές που εντοπίσαμε στη Φάση 0 (EDA)
EXCLUDED_PARTIES = {"", "βουλη", "ανεξαρτητοι (εκτος κομματος)", "εξωκοινοβουλευτικος"}


def load_resources():
    print("Φόρτωση Document-Term Matrix (CSR) & μεταδεδομένων...")
    dtm_csr = sparse.load_npz(INDEX_DIR / "dtm_counts_csr.npz")
    idf = np.load(INDEX_DIR / "idf.npy")
    meta = pd.read_parquet(INDEX_DIR / "metadata_fast.parquet")

    with open(INDEX_DIR / "vocab.json", encoding="utf-8") as f:
        vocab: dict[str, int] = json.load(f)

    with open(STEM_MAP_PATH, encoding="utf-8") as f:
        stem_to_word: dict[str, str] = json.load(f)

    # Πίνακας idx -> stem και idx -> αναγνώσιμη λέξη για O(1) μετατροπή
    n_terms = len(vocab)
    idx_to_stem = [""] * n_terms
    idx_to_word = [""] * n_terms
    for stem, idx in vocab.items():
        idx_to_stem[idx] = stem
        idx_to_word[idx] = stem_to_word.get(stem, stem)

    # Παγκόσμια συχνότητα κάθε όρου f_t και συνολικά tokens σώματος κειμένων L_total
    global_tf = np.asarray(dtm_csr.sum(axis=0)).ravel().astype(np.float64)
    total_tokens = float(global_tf.sum())
    bg_prob = global_tf / max(1.0, total_tokens)  # P(t) στο υπόβαθρο της Βουλής

    return dtm_csr, idf, meta, idx_to_stem, idx_to_word, bg_prob


def extract_speech_keywords(
    dtm_csr: sparse.csr_matrix,
    idf: np.ndarray,
    idx_to_word: list[str],
    idx_to_stem: list[str],
    row_idx: int,
    top_n: int = 10,
) -> list[dict]:
    """Εξάγει τα top_n keywords για μία συγκεκριμένη ομιλία σε < 0.2 ms."""
    start, end = dtm_csr.indptr[row_idx], dtm_csr.indptr[row_idx + 1]
    if start == end:
        return []

    cols = dtm_csr.indices[start:end]
    tfs = dtm_csr.data[start:end].astype(np.float64)

    # Sublinear TF-IDF: (1 + ln(tf)) * IDF(t)
    scores = (1.0 + np.log(tfs)) * idf[cols]

    k = min(top_n, len(scores))
    top_local = np.argsort(scores)[::-1][:k]

    return [
        {
            "word": idx_to_word[cols[i]],
            "stem": idx_to_stem[cols[i]],
            "score": round(float(scores[i]), 4),
            "tf": int(tfs[i]),
        }
        for i in top_local
    ]


def compute_group_keywords(
    dtm_csr: sparse.csr_matrix,
    row_indices: np.ndarray,
    group_labels: np.ndarray,
    bg_prob: np.ndarray,
    idx_to_word: list[str],
    idx_to_stem: list[str],
    top_n: int = 15,
    min_group_tokens: int = 500,
    min_term_tf: int = 5,
) -> dict[str, list[dict]]:
    """
    1. Ομαδοποιεί τις ομιλίες με ένα αραιό γινόμενο πινάκων: C = G @ dtm_csr.
    2. Υπολογίζει KL-Divergence Keyness: p(t|g) * ln(p(t|g) / p(t)).
    3. Επιστρέφει τα top_n διακριτικά keywords για κάθε ομάδα.
    """
    unique_groups, group_codes = np.unique(group_labels, return_inverse=True)
    n_groups = len(unique_groups)
    n_docs = dtm_csr.shape[0]

    # Κατασκευή αραιού πίνακα ένδειξης G (n_groups x n_docs)
    ones = np.ones(len(row_indices), dtype=np.float32)
    G = sparse.csr_matrix((ones, (group_codes, row_indices)), shape=(n_groups, n_docs))

    # Ένα μόνο γινόμενο πινάκων αθροίζει εκατομμύρια ομιλίες σε < 1 δευτερόλεπτο!
    group_counts = (G @ dtm_csr).tocsr()

    results: dict[str, list[dict]] = {}
    for g_idx, g_label in enumerate(unique_groups):
        start, end = group_counts.indptr[g_idx], group_counts.indptr[g_idx + 1]
        if start == end:
            continue

        cols = group_counts.indices[start:end]
        tfs = group_counts.data[start:end].astype(np.float64)
        group_total = float(tfs.sum())

        # Παράλειψη ομάδων με πολύ λίγο κείμενο (στατιστικός θόρυβος)
        if group_total < min_group_tokens:
            continue

        # Φιλτράρισμα σπάνιων όρων μέσα στην ομάδα
        valid = tfs >= min_term_tf
        if not np.any(valid):
            continue

        cols = cols[valid]
        tfs = tfs[valid]

        p_tg = tfs / group_total
        p_t = bg_prob[cols]
        ratio = p_tg / np.maximum(p_t, 1e-12)

        # Κρατάμε μόνο όρους που υπερ-εκπροσωπούνται στην ομάδα (ratio > 1 => ln > 0)
        pos = ratio > 1.0
        if not np.any(pos):
            continue

        cols = cols[pos]
        tfs = tfs[pos]
        p_tg = p_tg[pos]
        ratio = ratio[pos]

        # KL-Divergence Keyness (πολλαπλασιασμένο με 1000 για ευανάγνωστη κλίμακα)
        scores = p_tg * np.log(ratio) * 1000.0

        k = min(top_n, len(scores))
        top_local = np.argsort(scores)[::-1][:k]

        results[str(g_label)] = [
            {
                "word": idx_to_word[cols[i]],
                "stem": idx_to_stem[cols[i]],
                "score": round(float(scores[i]), 4),
                "tf": int(tfs[i]),
                "lift": round(float(ratio[i]), 2),  # Πόσες φορές πιο συχνό από τον μέσο όρο Βουλής!
            }
            for i in top_local
        ]

    return results


def run_keywords_pipeline() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dtm_csr, idf, meta, idx_to_stem, idx_to_word, bg_prob = load_resources()
    all_rows = np.arange(len(meta), dtype=np.int32)

    # 1. ΧΡΟΝΙΚΗ ΕΞΕΛΙΞΗ ΟΛΗΣ ΤΗΣ ΒΟΥΛΗΣ (1989 - 2020)
    print("\n[1/5] Υπολογισμός λέξεων-κλειδιών ανά Έτος (1989-2020)...")
    yearly_kw = compute_group_keywords(
        dtm_csr, all_rows, meta["year"].astype(str).to_numpy(),
        bg_prob, idx_to_word, idx_to_stem,
        top_n=15, min_group_tokens=5_000, min_term_tf=15,
    )
    with open(OUT_DIR / "yearly_keywords.json", "w", encoding="utf-8") as f:
        json.dump(yearly_kw, f, ensure_ascii=False, indent=2)

    # 2. ΑΝΑ ΚΟΜΜΑ (Συνολικά + Χρονική Εξέλιξη ανά Έτος)
    print("[2/5] Υπολογισμός λέξεων-κλειδιών ανά Κόμμα (συνολικά)...")
    party_mask = ~meta["political_party"].isin(EXCLUDED_PARTIES)
    p_rows = np.flatnonzero(party_mask.to_numpy())
    p_labels = meta.loc[party_mask, "political_party"].to_numpy()

    party_overall = compute_group_keywords(
        dtm_csr, p_rows, p_labels,
        bg_prob, idx_to_word, idx_to_stem,
        top_n=15, min_group_tokens=5_000, min_term_tf=15,
    )

    print("[3/5] Υπολογισμός χρονικής εξέλιξης ανά Κόμμα x Έτος...")
    py_labels = (
        meta.loc[party_mask, "political_party"] + "||" + meta.loc[party_mask, "year"].astype(str)
    ).to_numpy()
    party_year_flat = compute_group_keywords(
        dtm_csr, p_rows, py_labels,
        bg_prob, idx_to_word, idx_to_stem,
        top_n=10, min_group_tokens=2_000, min_term_tf=8,
    )

    # Αναδιοργάνωση σε καθαρή ιεραρχία: party -> {"overall": [...], "by_year": {"2015": [...]}}
    party_data: dict[str, dict] = {
        party: {"overall": kws, "by_year": {}} for party, kws in party_overall.items()
    }
    for key, kws in party_year_flat.items():
        party, yr = key.split("||")
        if party in party_data:
            party_data[party]["by_year"][yr] = kws

    with open(OUT_DIR / "party_keywords.json", "w", encoding="utf-8") as f:
        json.dump(party_data, f, ensure_ascii=False)

    # 3. ΑΝΑ ΒΟΥΛΕΥΤΗ (Συνολικά + Χρονική Εξέλιξη ανά Έτος)
    print("[4/5] Υπολογισμός λέξεων-κλειδιών ανά Βουλευτή (συνολικά)...")
    member_mask = meta["member_name"].str.len() > 0
    m_rows = np.flatnonzero(member_mask.to_numpy())
    m_labels = meta.loc[member_mask, "member_name"].to_numpy()

    member_overall = compute_group_keywords(
        dtm_csr, m_rows, m_labels,
        bg_prob, idx_to_word, idx_to_stem,
        top_n=15, min_group_tokens=1_000, min_term_tf=5,
    )

    print("[5/5] Υπολογισμός χρονικής εξέλιξης ανά Βουλευτή x Έτος...")
    my_labels = (
        meta.loc[member_mask, "member_name"] + "||" + meta.loc[member_mask, "year"].astype(str)
    ).to_numpy()
    member_year_flat = compute_group_keywords(
        dtm_csr, m_rows, my_labels,
        bg_prob, idx_to_word, idx_to_stem,
        top_n=8, min_group_tokens=400, min_term_tf=3,
    )

    member_data: dict[str, dict] = {
        member: {"overall": kws, "by_year": {}} for member, kws in member_overall.items()
    }
    for key, kws in member_year_flat.items():
        member, yr = key.split("||")
        if member in member_data:
            member_data[member]["by_year"][yr] = kws

    with open(OUT_DIR / "member_keywords.json", "w", encoding="utf-8") as f:
        json.dump(member_data, f, ensure_ascii=False)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 65)
    print(f"ΦΑΣΗ 3 ΟΛΟΚΛΗΡΩΘΗΚΕ σε {elapsed:.1f} δευτερόλεπτα!")
    print(f"  Έτη με keywords      : {len(yearly_kw)}")
    print(f"  Κόμματα με keywords  : {len(party_data)}")
    print(f"  Βουλευτές με keywords: {len(member_data):,}")

    print("\n--- ΧΡΟΝΙΚΗ ΕΞΕΛΙΞΗ: ΕΠΙΛΕΓΜΕΝΑ ΕΤΗ (Top 6 Keywords) ---")
    for yr in ["1990", "1996", "2004", "2010", "2015", "2019", "2020"]:
        if yr in yearly_kw:
            words = ", ".join(f"{x['word']} ({x['lift']}x)" for x in yearly_kw[yr][:6])
            print(f"  {yr}: {words}")

    print("\n--- TOP 5 ΚΟΜΜΑΤΑ (Top 6 Διακριτικά Keywords) ---")
    sample_parties = [
        "νεα δημοκρατια",
        "πανελληνιο σοσιαλιστικο κινημα",
        "συνασπισμος ριζοσπαστικης αριστερας",
        "κομμουνιστικο κομμα ελλαδας",
        "λαικος συνδεσμος - χρυση αυγη",
    ]
    for p in sample_parties:
        if p in party_data:
            words = ", ".join(x["word"] for x in party_data[p]["overall"][:6])
            print(f"  {p[:38]:38s}: {words}")

    print("\n--- ΔΕΙΓΜΑ KEYWORDS ΑΝΑ ΜΕΜΟΝΩΜΕΝΗ ΟΜΙΛΙΑ (Sublinear TF-IDF) ---")
    # Βρίσκουμε 2 χορταστικές ομιλίες (>300 λέξεις) για δοκιμή
    long_rows = np.flatnonzero(meta["word_count"].to_numpy() > 300)[:2]
    for r in long_rows:
        kws = extract_speech_keywords(dtm_csr, idf, idx_to_word, idx_to_stem, int(r), top_n=6)
        words = ", ".join(f"{x['word']} ({x['score']})" for x in kws)
        print(
            f"  speech_id={meta.iloc[r]['speech_id']} | {meta.iloc[r]['sitting_date']} | "
            f"{meta.iloc[r]['member_name']}"
        )
        print(f"    Keywords: {words}")


if __name__ == "__main__":
    run_keywords_pipeline()

