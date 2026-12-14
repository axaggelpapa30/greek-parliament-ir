import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Αποθήκευση απευθείας σε PNG χωρίς να ανοίγουν παράθυρα
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from text_preprocessor import preprocess_text

PROCESSED_DIR = Path("data/processed")
INDEX_DIR = PROCESSED_DIR / "index_full"
FIG_DIR = Path("figures")

# Ενιαίο, καθαρό στυλ γραφημάτων με πλήρη υποστήριξη ελληνικών χαρακτήρων
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})


def plot_eda_overview(meta: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Αριστερά: Ομιλίες ανά έτος (1989-2020)
    per_year = meta.groupby("year").size().sort_index()
    ax1.bar(per_year.index, per_year.values / 1000.0, color="#2b5c8f", alpha=0.88)
    ax1.set_title("Πλήθος Ομιλιών στη Βουλή ανά Έτος (1989–2020)")
    ax1.set_xlabel("Έτος")
    ax1.set_ylabel("Ομιλίες (σε χιλιάδες)")

    # Δεξιά: Κατανομή μήκους ομιλιών σε κατηγορίες λέξεων
    wc = meta["word_count"].to_numpy()
    bins_labels = ["0–4\nλέξεις", "5–14\nλέξεις", "15–29\nλέξεις", "30–79\nλέξεις", "80–299\nλέξεις", "300+\nλέξεις"]
    counts = [
        int((wc < 5).sum()),
        int(((wc >= 5) & (wc < 15)).sum()),
        int(((wc >= 15) & (wc < 30)).sum()),
        int(((wc >= 30) & (wc < 80)).sum()),
        int(((wc >= 80) & (wc < 300)).sum()),
        int((wc >= 300).sum()),
    ]
    pcts = [c / len(wc) * 100.0 for c in counts]
    colors = ["#c44e52", "#dd8452", "#ccb974", "#64b5cd", "#4c72b0", "#2b5c8f"]

    bars = ax2.bar(bins_labels, pcts, color=colors)
    ax2.set_title("Κατανομή Μήκους Ομιλιών (% του Συνόλου)")
    ax2.set_ylabel("Ποσοστό Ομιλιών (%)")
    ax2.set_ylim(0, max(pcts) * 1.18)
    for bar, p in zip(bars, pcts):
        ax2.text(bar.get_x() + bar.get_width() / 2, p + 0.6, f"{p:.1f}%", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_eda_overview.png")
    plt.close(fig)


def plot_historical_terms(meta: pd.DataFrame) -> None:
    """Υπολογίζει και σχεδιάζει τη συχνότητα 5 εμβληματικών όρων ανά 100.000 tokens (1989-2020)."""
    dtm_csr = sparse.load_npz(INDEX_DIR / "dtm_counts_csr.npz")
    with open(INDEX_DIR / "vocab.json", encoding="utf-8") as f:
        vocab: dict[str, int] = json.load(f)

    years = meta["year"].to_numpy()
    unique_years = np.sort(np.unique(years))
    year_to_idx = {int(y): i for i, y in enumerate(unique_years)}
    row_year_idx = np.array([year_to_idx[int(y)] for y in years], dtype=np.int32)

    # Συνολικά tokens ανά έτος για δίκαιη κανονικοποίηση (εμφανίσεις ανά 100.000 tokens)
    doc_tokens = np.asarray(dtm_csr.sum(axis=1)).ravel()
    tokens_per_year = np.bincount(row_year_idx, weights=doc_tokens, minlength=len(unique_years))

    tracked_terms = [
        ("Δραχμές", "δραχμές", "#8c564b"),
        ("Ολυμπιακοί", "ολυμπιακοί", "#1f77b4"),
        ("Μνημόνιο", "μνημόνιο", "#d62728"),
        ("Πρέσπες", "πρεσπών", "#9467bd"),
        ("Πανδημία", "πανδημία", "#2ca02c"),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    for label, raw_word, color in tracked_terms:
        stems = preprocess_text(raw_word, remove_parliamentary=True)
        if not stems or stems[0] not in vocab:
            continue
        col_vec = dtm_csr[:, vocab[stems[0]]].toarray().ravel()
        counts_y = np.bincount(row_year_idx, weights=col_vec, minlength=len(unique_years))
        rate_per_100k = counts_y / np.maximum(tokens_per_year, 1.0) * 100_000.0
        ax.plot(unique_years, rate_per_100k, marker="o", markersize=4, linewidth=2.0, label=label, color=color)

    ax.set_title("Χρονική Εξέλιξη Εμβληματικών Πολιτικών Όρων στη Βουλή (1989–2020)")
    ax.set_xlabel("Έτος")
    ax.set_ylabel("Εμφανίσεις ανά 100.000 tokens")
    ax.legend(frameon=True, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_historical_terms.png")
    plt.close(fig)


def plot_lsi_scree() -> None:
    with open(PROCESSED_DIR / "lsi" / "lsi_topics.json", encoding="utf-8") as f:
        topics = json.load(f)

    dims = [t["topic_id"] + 1 for t in topics]
    sigmas = [t["singular_value"] for t in topics]
    cum_var = np.cumsum([t["explained_variance_pct"] for t in topics])

    fig, ax1 = plt.subplots(figsize=(10.5, 4.6))
    color1 = "#1f77b4"
    ax1.plot(dims, sigmas, marker="o", markersize=4, color=color1, linewidth=2, label="Ιδιάζουσα Τιμή (σ)")
    ax1.set_xlabel("Λανθάνουσα Διάσταση LSI (1 έως 50)")
    ax1.set_ylabel("Ιδιάζουσα Τιμή (σ)", color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = "#d62728"
    ax2.plot(dims, cum_var, linestyle="--", linewidth=2, color=color2, label="Αθροιστική Διακύμανση (%)")
    ax2.set_ylabel("Αθροιστική Εξηγούμενη Διακύμανση (%)", color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.grid(False)

    ax1.set_title("Scree Plot Φάσματος Ιδιαζουσών Τιμών LSI (Truncated SVD, r=50)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_lsi_scree.png")
    plt.close(fig)


def plot_clustering_eval() -> None:
    with open(PROCESSED_DIR / "clustering" / "clustering_eval.json", encoding="utf-8") as f:
        rows = json.load(f)

    ks = [r["k"] for r in rows]
    inertias = [r["inertia"] for r in rows]
    sils = [r["silhouette_cosine"] for r in rows]
    intras = [r["mean_intra_cosine"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # Αριστερά: Elbow Curve (Inertia)
    ax1.plot(ks, inertias, marker="o", linewidth=2.2, color="#2b5c8f")
    ax1.axvline(16, color="#d62728", linestyle="--", alpha=0.8, label="Επιλεγμένο K=16")
    ax1.set_title("Μέθοδος Elbow: Inertia συναρτήσει του K")
    ax1.set_xlabel("Αριθμός Ομάδων (K)")
    ax1.set_ylabel("Inertia (Άθροισμα Τετραγώνων Αποστάσεων)")
    ax1.set_xticks(ks)
    ax1.legend()

    # Δεξιά: Cosine Silhouette & Intra-Cluster Cosine
    ax2.plot(ks, sils, marker="s", linewidth=2.2, color="#2ca02c", label="Cosine Silhouette")
    ax2.plot(ks, intras, marker="^", linewidth=2.2, color="#ff7f0e", label="Ενδο-ομαδική Cosine Sim")
    ax2.axvline(16, color="#d62728", linestyle="--", alpha=0.8)
    ax2.set_title("Συνοχή & Διαχωρισμός Ομάδων συναρτήσει του K")
    ax2.set_xlabel("Αριθμός Ομάδων (K)")
    ax2.set_ylabel("Τιμή Μετρικής")
    ax2.set_xticks(ks)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_clustering_eval.png")
    plt.close(fig)


def plot_clusters_cohesion() -> None:
    with open(PROCESSED_DIR / "clustering" / "clusters_summary.json", encoding="utf-8") as f:
        clusters = json.load(f)

    # Ταξινόμηση κατά ενδο-ομαδική ομοιότητα για καθαρή ανάγνωση
    clusters_sorted = sorted(clusters, key=lambda c: c["intra_cosine_similarity"])
    labels = [f"C{c['cluster_id']}: {c['auto_label'][:30]}" for c in clusters_sorted]
    vals = [c["intra_cosine_similarity"] for c in clusters_sorted]
    gains = [c["cohesion_gain"] for c in clusters_sorted]
    baseline = clusters_sorted[0]["baseline_cosine_similarity"]

    fig, ax = plt.subplots(figsize=(11, 6.2))
    bars = ax.barh(labels, vals, color="#3b75af", alpha=0.9)
    ax.axvline(baseline, color="#d62728", linestyle="--", linewidth=2, label=f"Baseline Σώματος ({baseline:.3f})")

    for bar, v, g in zip(bars, vals, gains):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f} ({g:.1f}x)", va="center", fontsize=8.5)

    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_title("Ενδο-ομαδική Cosine Similarity των 16 Θεματικών Ομάδων έναντι Baseline")
    ax.set_xlabel("Ακριβής Μέση Ενδο-ομαδική Cosine Similarity")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_clusters_cohesion.png")
    plt.close(fig)


def plot_classifier_eval() -> None:
    with open(PROCESSED_DIR / "party_classifier" / "classifier_metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)

    classes = metrics["classes"]
    cm = np.array(metrics["confusion_matrix"], dtype=np.float64)
    # Κανονικοποίηση ανά γραμμή (ποσοστό Recall % ανά πραγματικό κόμμα)
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})

    # Αριστερά: Κανονικοποιημένος Confusion Matrix (%)
    im = ax1.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax1.set_xticks(range(len(classes)))
    ax1.set_yticks(range(len(classes)))
    ax1.set_xticklabels(classes, rotation=25, ha="right")
    ax1.set_yticklabels(classes)
    ax1.set_xlabel("Πρόβλεψη Μοντέλου")
    ax1.set_ylabel("Πραγματικό Κόμμα")
    ax1.set_title("Κανονικοποιημένος Confusion Matrix (% ανά Κόμμα)")
    ax1.grid(False)

    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm_pct[i, j]
            txt_color = "white" if val > 50 else "black"
            ax1.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontsize=9)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="%")

    # Δεξιά: Precision, Recall & F1 ανά Κόμμα
    rep = metrics["per_class_report"]
    x = np.arange(len(classes))
    w = 0.25
    ax2.bar(x - w, [rep[c]["precision"] * 100 for c in classes], width=w, label="Precision", color="#4c72b0")
    ax2.bar(x, [rep[c]["recall"] * 100 for c in classes], width=w, label="Recall", color="#55a868")
    ax2.bar(x + w, [rep[c]["f1_score"] * 100 for c in classes], width=w, label="F1-Score", color="#c44e52")
    ax2.axhline(16.67, color="gray", linestyle=":", linewidth=1.5, label="Τυχαίο Baseline (16.7%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(classes, rotation=25, ha="right")
    ax2.set_ylabel("Ποσοστό (%)")
    ax2.set_ylim(0, 100)
    ax2.set_title(f"Αξιολόγηση Ταξινομητή (Acc: {metrics['accuracy']*100:.1f}%, Macro-F1: {metrics['macro_f1']*100:.1f}%)")
    ax2.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_classifier_eval.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(INDEX_DIR / "metadata_fast.parquet")

    print("1/6 Δημιουργία fig1_eda_overview.png...")
    plot_eda_overview(meta)

    print("2/6 Δημιουργία fig2_historical_terms.png...")
    plot_historical_terms(meta)

    print("3/6 Δημιουργία fig3_lsi_scree.png...")
    plot_lsi_scree()

    print("4/6 Δημιουργία fig4_clustering_eval.png...")
    plot_clustering_eval()

    print("5/6 Δημιουργία fig5_clusters_cohesion.png...")
    plot_clusters_cohesion()

    print("6/6 Δημιουργία fig6_classifier_eval.png...")
    plot_classifier_eval()

    print(f"\nΈτοιμα και τα 6 γραφήματα στον φάκελο: {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()


