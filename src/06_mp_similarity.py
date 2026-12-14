import argparse
import json
from pathlib import Path
import time
import re 
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from text_preprocessor import normalize_text, stem_token

PROCEDURAL_WORDS = [
    "πλειοψηφια", "δεκτο", "δεκτη", "αρθρο", "ερωταται", "συνεπως", "σωμα",
    "τροποποιηθηκε", "τμημα", "παρων", "ολοκληρωστε", "ολοκληρωση", "δευτερολογια",
    "διακοπτετε", "διακοπη", "τελειωσει", "συνεχιζει", "επιτρεπει", "συγγνωμη",
    "ηθελα", "μιλαμε", "ζητει", "απαντησει", "κανονισμο", "προσωπικο", "συνισταται",
    "εκπροσωπος", "κοινοβουλευτικος", "ομιλητες", "σκεψη", "τροπολογια", "αριθμο",
    "γενικο", "ειδικο", "επικαιρη", "ερωτημα", "αναφορα", "κατεθεσε", "καταθετω",
    "προεκφωνηση", "περαιωμενη", "ψηφισουμε", "πρακτικο", "παραγραφος", "σελιδα",
    "νομοσχεδιο", "νομου", "διαταξεις", "επιτροπη", "θεματος", "ψηφοφορια",
]
PROCEDURAL_STEMS = {stem_token(normalize_text(w)) for w in PROCEDURAL_WORDS}


INDEX_DIR = Path("data/processed/index_full")
OUT_DIR = Path("data/processed/mp_similarity")
STEM_MAP_PATH = Path("data/processed/stem_to_word.json")
PURE_GREEK_RE = re.compile(r"^[α-ως]{3,}$")

MIN_MP_TOKENS = 500  # Ελάχιστα tokens ώστε να αποφύγουμε τεχνητά 1.0 από τυπικές ορκωμοσίες


def load_vocab_maps() -> tuple[list[str], list[str]]:
    with open(INDEX_DIR / "vocab.json", encoding="utf-8") as f:
        vocab: dict[str, int] = json.load(f)
    with open(STEM_MAP_PATH, encoding="utf-8") as f:
        stem_to_word: dict[str, str] = json.load(f)

    n_terms = len(vocab)
    idx_to_stem = [""] * n_terms
    idx_to_word = [""] * n_terms
    for stem, idx in vocab.items():
        idx_to_stem[idx] = stem
        idx_to_word[idx] = stem_to_word.get(stem, stem)
    return idx_to_stem, idx_to_word


def build_mp_profiles_and_vectors(min_tokens: int = MIN_MP_TOKENS):
    """
    Εξάγει:
    - V: L2-κανονικοποιημένο αραιό πίνακα (M x T) διανυσμάτων χαρακτηριστικών βουλευτών
    - mp_meta: λίστα μεταδεδομένων (όνομα, κύριο κόμμα, πλήθος ομιλιών, έτη δράσης)
    """
    print("Φόρτωση Document-Term Matrix & μεταδεδομένων...")
    dtm_csr = sparse.load_npz(INDEX_DIR / "dtm_counts_csr.npz")
    meta = pd.read_parquet(INDEX_DIR / "metadata_fast.parquet")

    # Κρατάμε μόνο ομιλίες με επώνυμο βουλευτή (εξαιρούμε τις 47.861 κενές παρεμβάσεις)
    valid_doc_mask = (meta["member_name"].str.len() > 0) & (meta["word_count"] >= 30)
    doc_rows = np.flatnonzero(valid_doc_mask.to_numpy())
    df_valid = meta.iloc[doc_rows]

    mp_names_per_doc = df_valid["member_name"].to_numpy()
    unique_mps, mp_codes = np.unique(mp_names_per_doc, return_inverse=True)
    n_all_mps = len(unique_mps)

    # Αραιή συγκέντρωση: C = G @ dtm_csr (γραμμή i = συνολικές συχνότητες όρων του βουλευτή i)
    print(f"Συγκέντρωση ομιλιών για {n_all_mps:,} μοναδικούς βουλευτές...")
    ones = np.ones(len(doc_rows), dtype=np.float32)
    G = sparse.csr_matrix((ones, (mp_codes, doc_rows)), shape=(n_all_mps, dtm_csr.shape[0]))
    mp_counts = (G @ dtm_csr).tocsr()

    # Φιλτράρισμα βουλευτών με επαρκές σώμα λόγου (>= min_tokens)
    total_tokens_per_mp = np.asarray(mp_counts.sum(axis=1)).ravel()
    keep_mask = total_tokens_per_mp >= min_tokens
    kept_indices = np.flatnonzero(keep_mask)
    dropped_count = int(n_all_mps - len(kept_indices))

    mp_counts = mp_counts[kept_indices].tocsr()
    kept_names = unique_mps[kept_indices]
    kept_tokens = total_tokens_per_mp[kept_indices]
    n_mps = len(kept_names)
    print(f"Διατηρήθηκαν {n_mps:,} βουλευτές (εξαιρέθηκαν {dropped_count} με < {min_tokens} tokens).")

    # 1. Sublinear TF: 1 + ln(tf)
    tf_sub = mp_counts.astype(np.float32, copy=True)
    tf_sub.data = 1.0 + np.log(tf_sub.data)

    # 2. MP-level IDF: ln((M + 1) / (df_mp + 1)) -> μηδενίζει λέξεις κοινές σε ΟΛΟΥΣ τους βουλευτές
    df_mp = np.asarray((mp_counts > 0).sum(axis=0)).ravel().astype(np.float64)
    idf_mp = np.log((n_mps + 1.0) / (df_mp + 1.0)).astype(np.float32)

    idx_to_stem, _ = load_vocab_maps()
    greek_mask = np.array([bool(PURE_GREEK_RE.match(s)) for s in idx_to_stem], dtype=bool)
    # Αυτόματη εξαγωγή επωνύμων βουλευτών (1η λέξη του member_name)
    surname_stems = set()
    for full_name in meta["member_name"].dropna().unique():
        parts = str(full_name).split()
        if parts:
            for sub in parts[0].split("-"):
                clean = normalize_text(sub)
                if len(clean) >= 3:
                    surname_stems.add(stem_token(clean))

    idx_to_stem, _ = load_vocab_maps()
    is_clean_term = np.array(
        [
            bool(PURE_GREEK_RE.match(s))
            and (s not in PROCEDURAL_STEMS)
            and not (s in surname_stems and df_mp[i] < 500)
            for i, s in enumerate(idx_to_stem)
        ],
        dtype=bool,
    )
    valid_terms = is_clean_term & (df_mp >= 30) & (df_mp <= 0.85 * n_mps)
    idf_mp[~valid_terms] = 0.0

    idf_mp[~valid_terms] = 0.0

    tfidf = (tf_sub @ sparse.diags(idf_mp)).tocsr()
    tfidf.eliminate_zeros()

    # 3. L2 Κανονικοποίηση κάθε γραμμής -> ||v_m||_2 = 1
    V = normalize(tfidf, norm="l2", axis=1).tocsr()

    # 4. Συλλογή μεταδεδομένων (κύριο κόμμα, πλήθος ομιλιών, ενεργά έτη) για κάθε βουλευτή
    kept_set = set(kept_names.tolist())
    df_kept = df_valid[df_valid["member_name"].isin(kept_set)]

    # Κύριο κόμμα = το κόμμα με το οποίο έχει τις περισσότερες ομιλίες
    party_counts = df_kept.groupby(["member_name", "political_party"]).size()
    primary_party = party_counts.groupby(level=0).idxmax().apply(lambda x: x[1]).to_dict()

    agg_stats = df_kept.groupby("member_name").agg(
        speech_count=("speech_id", "count"),
        year_min=("year", "min"),
        year_max=("year", "max"),
    )

    mp_meta = []
    for idx, name in enumerate(kept_names):
        row = agg_stats.loc[name]
        mp_meta.append({
            "mp_idx": idx,
            "member_name": str(name),
            "primary_party": str(primary_party.get(name, "")),
            "speech_count": int(row["speech_count"]),
            "total_tokens": int(kept_tokens[idx]),
            "year_min": int(row["year_min"]),
            "year_max": int(row["year_max"]),
        })

    return V, mp_meta


def compute_similarity_matrix(V: sparse.csr_matrix) -> np.ndarray:
    """S = V @ V^T (ακριβής Cosine Similarity για όλα τα ζεύγη βουλευτών)."""
    print("Υπολογισμός πίνακα Cosine Similarity (S = V @ V^T)...")
    S = (V @ V.T).toarray().astype(np.float32)
    np.clip(S, 0.0, 1.0, out=S)
    return S


def explain_pair(
    V: sparse.csr_matrix,
    idx_to_word: list[str],
    i: int,
    j: int,
    top_terms: int = 6,
) -> list[str]:
    """
    Επιστρέφει τους top_terms κοινούς όρους με τη μεγαλύτερη συνεισφορά
    στην Cosine Similarity (μέσω Hadamard product v_i * v_j).
    """
    prod = V[i].multiply(V[j]).tocoo()
    if prod.nnz == 0:
        return []
    k = min(top_terms, prod.nnz)
    top_pos = np.argsort(prod.data)[::-1][:k]
    return [idx_to_word[int(prod.col[p])] for p in top_pos]


def get_top_k_pairs(
    sim_matrix: np.ndarray,
    mp_meta: list[dict],
    V: sparse.csr_matrix,
    idx_to_word: list[str],
    k: int = 15,
    mode: str = "all",  # "all", "same_party", "cross_party"
) -> list[dict]:
    """
    Επιστρέφει τα top-k ζεύγη βουλευτών με την υψηλότερη ομοιότητα (παράμετρος k).
    Χρησιμοποιεί το αυστηρό άνω τρίγωνο (i < j) και O(P) argpartition.
    """
    n_mps = sim_matrix.shape[0]
    iu, ju = np.triu_indices(n_mps, k=1)
    sims = sim_matrix[iu, ju]

    if mode in ("same_party", "cross_party"):
        parties = np.array([m["primary_party"] for m in mp_meta], dtype=object)
        same = parties[iu] == parties[ju]
        mask = same if mode == "same_party" else ~same
        iu, ju, sims = iu[mask], ju[mask], sims[mask]

    total_pairs = len(sims)
    k_eff = min(k, total_pairs)
    if k_eff == 0:
        return []

    if total_pairs > k_eff:
        top_idx = np.argpartition(sims, -k_eff)[-k_eff:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
    else:
        top_idx = np.argsort(sims)[::-1]

    results = []
    for rank, pos in enumerate(top_idx, start=1):
        i, j = int(iu[pos]), int(ju[pos])
        results.append({
            "rank": rank,
            "similarity": round(float(sims[pos]), 4),
            "mp_a": mp_meta[i]["member_name"],
            "party_a": mp_meta[i]["primary_party"],
            "years_a": f"{mp_meta[i]['year_min']}-{mp_meta[i]['year_max']}",
            "mp_b": mp_meta[j]["member_name"],
            "party_b": mp_meta[j]["primary_party"],
            "years_b": f"{mp_meta[j]['year_min']}-{mp_meta[j]['year_max']}",
            "shared_terms": explain_pair(V, idx_to_word, i, j, top_terms=6),
        })
    return results


def run_mp_similarity(top_k: int) -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    _, idx_to_word = load_vocab_maps()
    V, mp_meta = build_mp_profiles_and_vectors(min_tokens=MIN_MP_TOKENS)
    S = compute_similarity_matrix(V)

    # Αποθήκευση συμπαγών αρχείων για το FastAPI backend (ο χρήστης θα διαλέγει οποιοδήποτε k!)
    sparse.save_npz(OUT_DIR / "mp_vectors_l2.npz", V, compressed=True)
    np.save(OUT_DIR / "mp_similarity_matrix.npy", S)
    with open(OUT_DIR / "mp_metadata.json", "w", encoding="utf-8") as f:
        json.dump(mp_meta, f, ensure_ascii=False, indent=2)

    iu, ju = np.triu_indices(S.shape[0], k=1)
    all_sims = S[iu, ju]

    # Υπολογισμός μέσης ομοιότητας εντός vs εκτός ίδιου κόμματος (χρυσό στατιστικό για την έκθεση!)
    parties = np.array([m["primary_party"] for m in mp_meta], dtype=object)
    same_mask = parties[iu] == parties[ju]
    mean_same = float(all_sims[same_mask].mean())
    mean_cross = float(all_sims[~same_mask].mean())

    top_all = get_top_k_pairs(S, mp_meta, V, idx_to_word, k=top_k, mode="all")
    top_cross = get_top_k_pairs(S, mp_meta, V, idx_to_word, k=10, mode="cross_party")

    elapsed = time.perf_counter() - t0
    sim_mb = (OUT_DIR / "mp_similarity_matrix.npy").stat().st_size / (1024 * 1024)

    print("\n" + "=" * 75)
    print(f"ΦΑΣΗ 4 ΟΛΟΚΛΗΡΩΘΗΚΕ σε {elapsed:.1f} δευτερόλεπτα!")
    print(f"  Βουλευτές (M)                  : {len(mp_meta):,}")
    print(f"  Σύνολο μοναδικών ζευγών M(M-1)/2: {len(all_sims):,}")
    print(f"  Μέση Cosine Similarity (σύνολο): {float(all_sims.mean()):.4f} (max={float(all_sims.max()):.4f})")
    print(f"  Μέση ομοιότητα ΙΔΙΟΥ κόμματος  : {mean_same:.4f}")
    print(f"  Μέση ομοιότητα ΑΛΛΟΥ κόμματος  : {mean_cross:.4f} (λόγος: {mean_same / max(1e-6, mean_cross):.2f}x)")
    print(f"  Μέγεθος πίνακα ομοιοτήτων      : {sim_mb:.1f} MB")

    print(f"\n--- TOP-{top_k} ΠΙΟ ΟΜΟΙΑ ΖΕΥΓΗ ΒΟΥΛΕΥΤΩΝ (ΣΥΝΟΛΙΚΑ) ---")
    for r in top_all:
        print(
            f"  #{r['rank']:2d} [cos={r['similarity']:.4f}] "
            f"{r['mp_a']} ({r['party_a'][:22]}, {r['years_a']})  <->  "
            f"{r['mp_b']} ({r['party_b'][:22]}, {r['years_b']})"
        )
        print(f"       Κοινοί όροι: {', '.join(r['shared_terms'])}")

    print("\n--- TOP-10 ΠΙΟ ΟΜΟΙΑ ΔΙΑΚΟΜΜΑΤΙΚΑ ΖΕΥΓΗ (ΔΙΑΦΟΡΕΤΙΚΟ ΚΟΜΜΑ!) ---")
    for r in top_cross:
        print(
            f"  #{r['rank']:2d} [cos={r['similarity']:.4f}] "
            f"{r['mp_a']} ({r['party_a'][:22]}, {r['years_a']})  <->  "
            f"{r['mp_b']} ({r['party_b'][:22]}, {r['years_b']})"
        )
        print(f"       Κοινοί όροι: {', '.join(r['shared_terms'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=15, help="Αριθμός top-k ζευγών προς εμφάνιση")
    args = parser.parse_args()
    run_mp_similarity(top_k=args.k)



