import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

INDEX_DIR = Path("data/processed/index_full")
LSI_DIR = Path("data/processed/lsi")
OUT_DIR = Path("data/processed/clustering")
STEM_MAP_PATH = Path("data/processed/stem_to_word.json")

MIN_SUBSTANTIVE_WORDS = 80
CANDIDATE_KS = [8, 12, 16, 20, 25]


def exact_mean_pairwise_cosine(X_unit: np.ndarray) -> float:
    """
    Υπολογίζει την ΑΚΡΙΒΗ μέση Cosine Similarity όλων των m(m-1)/2 ζευγών
    σε χρόνο O(m * r) μέσω της ταυτότητας: (||sum(x_i)||^2 - m) / (m * (m - 1)).
    """
    m = X_unit.shape[0]
    if m < 2:
        return 0.0
    s = X_unit.sum(axis=0, dtype=np.float64)
    return float((np.dot(s, s) - m) / (m * (m - 1)))


def evaluate_candidate_ks(X_sub_unit: np.ndarray) -> list[dict]:
    """
    Αξιολογεί διαφορετικές τιμές K σε τυχαίο δείγμα 12.000 ουσιαστικών ομιλιών:
    - Inertia (Elbow Method)
    - Cosine Silhouette Score (συνοχή vs διαχωρισμός)
    - Μέση Ενδο-ομαδική Cosine Similarity
    """
    print(f"\n[1/4] Αξιολόγηση υποψήφιων τιμών K={CANDIDATE_KS} (Elbow & Cosine Silhouette)...")
    rng = np.random.default_rng(seed=42)
    sample_size = min(12_000, X_sub_unit.shape[0])
    idx = rng.choice(X_sub_unit.shape[0], size=sample_size, replace=False)
    X_eval = X_sub_unit[idx]

    global_sim = exact_mean_pairwise_cosine(X_eval)
    print(f"  Βασική (τυχαία) μέση Cosine Similarity μεταξύ δύο ομιλιών: {global_sim:.4f}")

    eval_rows = []
    for k in CANDIDATE_KS:
        km = MiniBatchKMeans(
            n_clusters=k,
            batch_size=4096,
            n_init=10,
            max_iter=200,
            random_state=42,
        )
        labels = km.fit_predict(X_eval)
        sil = float(silhouette_score(X_eval, labels, metric="cosine", sample_size=6000, random_state=42))

        # Σταθμισμένη μέση ενδο-ομαδική ομοιότητα
        intra_sims = []
        weights = []
        for c in range(k):
            Xc = X_eval[labels == c]
            if len(Xc) >= 2:
                intra_sims.append(exact_mean_pairwise_cosine(Xc))
                weights.append(len(Xc))
        mean_intra = float(np.average(intra_sims, weights=weights))

        row = {
            "k": k,
            "inertia": round(float(km.inertia_), 2),
            "silhouette_cosine": round(sil, 4),
            "mean_intra_cosine": round(mean_intra, 4),
            "gain_vs_baseline": round(mean_intra / max(1e-6, global_sim), 2),
        }
        eval_rows.append(row)
        print(
            f"  K={k:2d} | Inertia={row['inertia']:8.1f} | "
            f"Silhouette(cos)={row['silhouette_cosine']:.4f} | "
            f"Intra-Cos={row['mean_intra_cosine']:.4f} ({row['gain_vs_baseline']}x πάνω από baseline)"
        )

    return eval_rows


def fit_and_assign_all(
    doc_vectors: np.ndarray,
    meta: pd.DataFrame,
    n_clusters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    1. Εκπαιδεύει Spherical MiniBatch K-Means στις ουσιαστικές ομιλίες (>=80 λέξεις).
    2. Αναθέτει ΟΛΕΣ τις μη-μηδενικές ομιλίες (1.28M) στο πλησιέστερο κεντροειδές.
    3. Οι καθαρά διαδικαστικές/μηδενικές ομιλίες παίρνουν cluster_id = -1.
    """
    n_docs = doc_vectors.shape[0]
    norms = np.linalg.norm(doc_vectors, axis=1)
    nonzero_mask = norms > 1e-6

    sub_mask = (
        nonzero_mask
        & (meta["word_count"].to_numpy() >= MIN_SUBSTANTIVE_WORDS)
        & (meta["member_name"].str.len().to_numpy() > 0)
    )
    sub_rows = np.flatnonzero(sub_mask)

    # L2 κανονικοποίηση των ουσιαστικών διανυσμάτων LSI -> μοναδιαία υπερσφαίρα
    X_sub_unit = normalize(doc_vectors[sub_rows], norm="l2", axis=1).astype(np.float32)

    print(f"\n[2/4] Εκπαίδευση Spherical MiniBatch K-Means (K={n_clusters}) σε {len(sub_rows):,} ουσιαστικές ομιλίες...")
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=4096,
        n_init=15,
        max_iter=300,
        random_state=42,
    )
    km.fit(X_sub_unit)

    # Κανονικοποιούμε και τα κεντροειδή για ακριβή Cosine Similarity ανάθεση (argmax X @ C^T)
    centroids_unit = normalize(km.cluster_centers_, norm="l2", axis=1).astype(np.float32)

    print(f"[3/4] Ανάθεση ΟΛΩΝ των {n_docs:,} ομιλιών σε ομάδες (σε batches για χαμηλή RAM)...")
    all_labels = np.full(n_docs, -1, dtype=np.int16)
    all_centroid_sims = np.zeros(n_docs, dtype=np.float32)

    batch_size = 100_000
    for start in range(0, n_docs, batch_size):
        end = min(start + batch_size, n_docs)
        mask_b = nonzero_mask[start:end]
        if not np.any(mask_b):
            continue
        local_idx = np.flatnonzero(mask_b)
        X_b = doc_vectors[start + local_idx] / norms[start + local_idx, None]
        # Cosine similarity κάθε ομιλίας με όλα τα K κεντροειδή
        sims = X_b @ centroids_unit.T
        best_c = np.argmax(sims, axis=1).astype(np.int16)
        best_s = sims[np.arange(len(local_idx)), best_c].astype(np.float32)
        all_labels[start + local_idx] = best_c
        all_centroid_sims[start + local_idx] = best_s

    return all_labels, all_centroid_sims, centroids_unit, X_sub_unit, sub_rows


def describe_clusters(
    all_labels: np.ndarray,
    all_centroid_sims: np.ndarray,
    doc_vectors: np.ndarray,
    sub_rows: np.ndarray,
    meta: pd.DataFrame,
    n_clusters: int,
) -> list[dict]:
    """
    Για κάθε cluster c:
    - Εξάγει τους top-10 διακριτικούς όρους (KL-Divergence Keyness στο καθαρό LSI λεξιλόγιο)
    - Υπολογίζει την ΑΚΡΙΒΗ ενδο-ομαδική Cosine Similarity
    - Βρίσκει τα κυρίαρχα κόμματα, έτη και top-3 αντιπροσωπευτικές ομιλίες
    """
    print("[4/4] Εξαγωγή ετικετών (KL-Keyness), συνοχής & προφίλ για κάθε ομάδα...")
    dtm_csr = sparse.load_npz(INDEX_DIR / "dtm_counts_csr.npz")

    with open(INDEX_DIR / "vocab.json", encoding="utf-8") as f:
        full_vocab: dict[str, int] = json.load(f)
    with open(LSI_DIR / "lsi_vocab.json", encoding="utf-8") as f:
        lsi_vocab: dict[str, int] = json.load(f)
    with open(STEM_MAP_PATH, encoding="utf-8") as f:
        stem_to_word: dict[str, str] = json.load(f)

    # Κρατάμε μόνο τις καθαρές θεματικές στήλες του LSI για πεντακάθαρες ετικέτες clusters
    lsi_stems = list(lsi_vocab.keys())
    col_indices = np.array([full_vocab[s] for s in lsi_stems], dtype=np.int32)
    lsi_words = [stem_to_word.get(s, s) for s in lsi_stems]

    # Υπολογίζουμε το προφίλ λέξεων κάθε cluster πάνω στις ουσιαστικές ομιλίες του
    sub_labels = all_labels[sub_rows]
    dtm_sub = dtm_csr[sub_rows][:, col_indices].tocsr()
    del dtm_csr

    ones = np.ones(len(sub_rows), dtype=np.float32)
    G = sparse.csr_matrix((ones, (sub_labels, np.arange(len(sub_rows)))), shape=(n_clusters, len(sub_rows)))
    cluster_term_counts = (G @ dtm_sub).tocsr()

    global_tf = np.asarray(dtm_sub.sum(axis=0)).ravel().astype(np.float64)
    bg_prob = global_tf / max(1.0, float(global_tf.sum()))

    # Βασική (global) μέση Cosine Similarity στις ουσιαστικές ομιλίες
    X_sub_unit = normalize(doc_vectors[sub_rows], norm="l2", axis=1).astype(np.float32)
    global_baseline_sim = exact_mean_pairwise_cosine(X_sub_unit)

    cluster_summaries = []
    for c in range(n_clusters):
        # 1. Top-10 διακριτικά keywords (KL-Keyness)
        start, end = cluster_term_counts.indptr[c], cluster_term_counts.indptr[c + 1]
        cols = cluster_term_counts.indices[start:end]
        tfs = cluster_term_counts.data[start:end].astype(np.float64)
        c_total = max(1.0, float(tfs.sum()))

        p_tc = tfs / c_total
        ratio = p_tc / np.maximum(bg_prob[cols], 1e-12)
        pos = (ratio > 1.0) & (tfs >= 20)
        cols_p, tfs_p, p_tc_p, ratio_p = cols[pos], tfs[pos], p_tc[pos], ratio[pos]

        scores = p_tc_p * np.log(ratio_p) * 1000.0
        top_pos = np.argsort(scores)[::-1][:10]
        top_keywords = [
            {"word": lsi_words[int(cols_p[i])], "score": round(float(scores[i]), 3), "lift": round(float(ratio_p[i]), 2)}
            for i in top_pos
        ]
        auto_label = " / ".join(x["word"] for x in top_keywords[:3])

        # 2. Ακριβής ενδο-ομαδική ομοιότητα στις ουσιαστικές ομιλίες του cluster
        c_sub_mask = sub_labels == c
        intra_cos = exact_mean_pairwise_cosine(X_sub_unit[c_sub_mask])

        # 3. Σύνολο ομιλιών (από το 1.28M) & κατανομή κομμάτων/ετών
        c_all_rows = np.flatnonzero(all_labels == c)
        c_sub_global_rows = sub_rows[c_sub_mask]
        mean_sim_to_centroid = float(all_centroid_sims[c_sub_global_rows].mean()) if len(c_sub_global_rows) else 0.0

        # Top-3 πιο αντιπροσωπευτικές (πιο κοντινές στο κεντροειδές) ουσιαστικές ομιλίες
        c_sims = all_centroid_sims[c_sub_global_rows]
        top_rep = np.argsort(c_sims)[::-1][:3]
        rep_speeches = []
        for r_local in top_rep:
            r_glob = int(c_sub_global_rows[r_local])
            m = meta.iloc[r_glob]
            rep_speeches.append({
                "speech_id": int(m["speech_id"]),
                "sitting_date": str(m["sitting_date"]),
                "member_name": str(m["member_name"]),
                "political_party": str(m["political_party"]),
                "centroid_sim": round(float(c_sims[r_local]), 4),
            })

        # Top-3 κόμματα & κορυφαία έτη στο cluster
        df_c_sub = meta.iloc[c_sub_global_rows]
        top_parties = df_c_sub["political_party"].value_counts().head(4).to_dict()
        year_counts = df_c_sub["year"].value_counts().sort_index()
        peak_year = int(year_counts.idxmax()) if not year_counts.empty else 0

        cluster_summaries.append({
            "cluster_id": c,
            "auto_label": auto_label,
            "size_all_speeches": int(len(c_all_rows)),
            "size_substantive": int(len(c_sub_global_rows)),
            "intra_cosine_similarity": round(intra_cos, 4),
            "baseline_cosine_similarity": round(global_baseline_sim, 4),
            "cohesion_gain": round(intra_cos / max(1e-6, global_baseline_sim), 2),
            "mean_centroid_similarity": round(mean_sim_to_centroid, 4),
            "peak_year": peak_year,
            "top_keywords": top_keywords,
            "top_parties": {str(k): int(v) for k, v in top_parties.items()},
            "representative_speeches": rep_speeches,
        })

    # Ταξινόμηση αναφοράς κατά cluster_id
    return cluster_summaries


def export_2d_map(
    doc_vectors: np.ndarray,
    all_labels: np.ndarray,
    sub_rows: np.ndarray,
    meta: pd.DataFrame,
    sample_points: int = 8_000,
) -> None:
    """Εξάγει 8.000 ουσιαστικές ομιλίες σε 2D (PCA πάνω σε L2-LSI) για scatter plot στο Web App."""
    rng = np.random.default_rng(seed=42)
    n_take = min(sample_points, len(sub_rows))
    chosen_global = rng.choice(sub_rows, size=n_take, replace=False)

    X_2d_in = normalize(doc_vectors[chosen_global], norm="l2", axis=1)
    coords = PCA(n_components=2, random_state=42).fit_transform(X_2d_in)

    df_map = pd.DataFrame({
        "speech_id": meta.iloc[chosen_global]["speech_id"].to_numpy(dtype=np.int32),
        "x": coords[:, 0].astype(np.float32),
        "y": coords[:, 1].astype(np.float32),
        "cluster_id": all_labels[chosen_global].astype(np.int16),
        "year": meta.iloc[chosen_global]["year"].to_numpy(dtype=np.int16),
        "member_name": meta.iloc[chosen_global]["member_name"].to_numpy(),
        "political_party": meta.iloc[chosen_global]["political_party"].to_numpy(),
    })
    df_map.to_parquet(OUT_DIR / "clusters_2d_sample.parquet", index=False, compression="snappy")


def run_clustering(n_clusters: int = 16, skip_eval: bool = False) -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Φόρτωση 50-διάστατων διανυσμάτων LSI & μεταδεδομένων...")
    doc_vectors = np.load(LSI_DIR / "doc_lsi_vectors.npy")
    meta = pd.read_parquet(INDEX_DIR / "metadata_fast.parquet")

    # Προαιρετική αξιολόγηση υποψήφιων K (Elbow + Silhouette)
    eval_rows = []
    if not skip_eval:
        norms = np.linalg.norm(doc_vectors, axis=1)
        sub_mask = (
            (norms > 1e-6)
            & (meta["word_count"].to_numpy() >= MIN_SUBSTANTIVE_WORDS)
            & (meta["member_name"].str.len().to_numpy() > 0)
        )
        X_sub_unit = normalize(doc_vectors[sub_mask], norm="l2", axis=1).astype(np.float32)
        eval_rows = evaluate_candidate_ks(X_sub_unit)
        with open(OUT_DIR / "clustering_eval.json", "w", encoding="utf-8") as f:
            json.dump(eval_rows, f, ensure_ascii=False, indent=2)

    all_labels, all_centroid_sims, centroids_unit, _, sub_rows = fit_and_assign_all(
        doc_vectors, meta, n_clusters=n_clusters
    )
    summaries = describe_clusters(all_labels, all_centroid_sims, doc_vectors, sub_rows, meta, n_clusters)
    export_2d_map(doc_vectors, all_labels, sub_rows, meta)

    # Αποθήκευση ανάθεσης για ΟΛΕΣ τις 1.280.918 ομιλίες
    np.save(OUT_DIR / "doc_cluster_labels.npy", all_labels)
    np.save(OUT_DIR / "doc_centroid_sims.npy", all_centroid_sims)
    np.save(OUT_DIR / "cluster_centroids.npy", centroids_unit)
    with open(OUT_DIR / "clusters_summary.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    elapsed = time.perf_counter() - t0
    n_proc = int((all_labels == -1).sum())
    mean_intra = float(np.average(
        [s["intra_cosine_similarity"] for s in summaries],
        weights=[s["size_substantive"] for s in summaries],
    ))
    baseline = summaries[0]["baseline_cosine_similarity"]

    print("\n" + "=" * 78)
    print(f"ΦΑΣΗ 6 (CLUSTERING, K={n_clusters}) ΟΛΟΚΛΗΡΩΘΗΚΕ σε {elapsed:.1f} δευτερόλεπτα!")
    print(f"  Ομιλίες σε θεματικά clusters (0..{n_clusters-1}): {len(all_labels) - n_proc:,}")
    print(f"  Διαδικαστικές/μηδενικές (Cluster -1) : {n_proc:,}")
    print(f"  Μέση Ενδο-ομαδική Cosine Similarity  : {mean_intra:.4f} (vs. baseline {baseline:.4f} -> {mean_intra / max(1e-6, baseline):.2f}x!)")

    print("\n--- ΘΕΜΑΤΙΚΕΣ ΟΜΑΔΕΣ ΟΜΙΛΙΩΝ (CLUSTERS) ---")
    for s in summaries:
        kws = ", ".join(x["word"] for x in s["top_keywords"][:6])
        print(
            f"  Cluster {s['cluster_id']:2d} | {s['size_all_speeches']:7,} ομιλίες "
            f"(ουσ.: {s['size_substantive']:6,}) | Intra-Cos={s['intra_cosine_similarity']:.3f} "
            f"({s['cohesion_gain']:.1f}x) | Peak={s['peak_year']}"
        )
        print(f"     Όροι: {kws}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=16, help="Αριθμός θεματικών ομάδων (K)")
    parser.add_argument("--skip-eval", action="store_true", help="Παράλειψη αξιολόγησης υποψήφιων K")
    args = parser.parse_args()
    run_clustering(n_clusters=args.k, skip_eval=args.skip_eval)


