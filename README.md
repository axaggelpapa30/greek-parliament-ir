# 🏛️ Greek Parliament Information Retrieval System (1989–2020)

An end-to-end **Information Retrieval (IR)** and **Text Mining** system built on the complete parliamentary proceedings of the Hellenic Parliament from **July 1989 to July 2020** (**1,280,918 speeches**, 5,355 sittings, 2.30 GB UTF-8 CSV).

Designed with a production-style separation between an **Offline Data/ML Pipeline** and an **Online Client–Server Web Application**, the system runs over **100% of the dataset** on a standard workstation with sub-12 ms search latency.

---

## 🏗️ System Architecture

The project is organized into two distinct layers:

1. **Offline Processing, Indexing & Analytics Pipeline (`src/`):**
   * **Storage Engine:** Single-pass chunked ingestion converting the 2.30 GB CSV into columnar **Apache Parquet** (916.2 MB, -61.1%) and a **SQLite Document Store** with B-Tree indexes (`speech_id`, `year`, `member_name`, `political_party`) for <1 ms text hydration.
   * **Greek NLP Pipeline:** Unified offline/online text normalization (lowercasing, accent-folding, two-tier general + parliamentary stopwords, and C-accelerated **Snowball/Ntais Greek Stemming** with LRU memoization across 8 CPU workers).
   * **IR & Machine Learning Core:** Sparse **CSC Inverted Index** & **CSR Document-Term Matrix**, custom **Okapi BM25** ranking, **KL-Divergence Keyness**, **Cosine Similarity** with Hadamard explainability, **50D LSI (Truncated Randomized SVD)**, **Spherical MiniBatch K-Means**, and a **6-Party Multinomial Logistic Regression Classifier**.
2. **Online Serving Layer (`backend/` & `frontend/`):**
   * **Backend (`FastAPI` + `Uvicorn`):** Loads indexes and models once into RAM (~1 s) and exposes **11 documented REST endpoints** (interactive Swagger UI at `/docs`).
   * **Frontend (`Streamlit` + `Plotly`):** A 6-tab interactive web dashboard communicating with the backend over HTTP for live search, temporal keyword exploration, MP similarity analysis, LSI topic inspection, 2D cluster visualization, and live party prediction.

---

## 📊 Key Results & Benchmarks (100% of Dataset)

*Benchmarked locally on AMD Ryzen 7, 32 GB RAM.*

| Module / Task | Method / Algorithm | Key Metrics & Performance |
| :--- | :--- | :--- |
| **Storage & EDA** | Chunked Streaming, Parquet, SQLite B-Tree | **2,356.8 MB → 916.2 MB** Parquet (-61.1%), `< 1 ms` speech lookup |
| **Greek NLP** | Accent-folding, Stopwords, Snowball Greek Stemmer | **469,275 → 220,395** unique stems (**-53.0%**) in `67.2 s` |
| **Task 1: Search Engine** | CSC Inverted Index + Okapi BM25 ($k_1=1.5, b=0.75$) | `106,955` terms (`min_df=2`), `48.5M` postings (`99.965%` sparse), **`6.06–11.61 ms`** query latency |
| **Task 2: Keywords & Time** | Sublinear TF-IDF (speech) + KL-Divergence Keyness | 31 years, 21 parties, 1,427 MPs in `13.1 s` (e.g., 2019: `πρεσπων` 19.27x; 2020: `κορωνοιου` 35.98x) |
| **Task 3: MP Similarity** | L2 Sublinear TF-IDF + Cosine ($S = V V^T$) + Hadamard | **1,070,916 pairs** (1,464 MPs) in `11.7 s` with shared-term explainability |
| **Task 4: Topic Modeling** | Truncated Randomized SVD / LSI ($r=50$) | Fit on `294,912` substantive speeches → projected all `1.28M` (`19.5 s`) |
| **Task 5: Clustering** | Spherical MiniBatch K-Means ($K=16$ on L2-LSI) | Intra-cluster cosine **`0.4840`** vs `0.3133` baseline (**`1.54×` gain**) in `5.2 s` |
| **Task 6: Party Classifier** | Multinomial Logistic Regression (6 major parties) | **Accuracy `64.16%`**, **Macro-F1 `62.02%`** (vs `16.67%` random baseline, `61,045` test speeches) |

---

## 📁 Project Structure

```text
greek-parliament-ir/
├── data/
│   ├── raw/                       # Place downloaded CSV here (gitignored)
│   └── processed/                 # Generated Parquet, SQLite, indexes & models (gitignored)
├── src/
│   ├── 01_eda.py                  # Streaming exploratory data analysis (chunks of 100k)
│   ├── 02_build_storage.py        # CSV -> Parquet, SQLite (B-Tree) & 50k stratified sample
│   ├── text_preprocessor.py       # Shared Greek NLP pipeline (offline & online parity)
│   ├── 03_preprocess_corpus.py    # Parallel preprocessing across CPU workers + stem_to_word map
│   ├── 04_build_index.py          # CSC Inverted Index & CSR Document-Term Matrix builder
│   ├── search_engine.py           # Okapi BM25 search engine + KWIC snippet generator
│   ├── 05_keywords_analysis.py    # Per-speech TF-IDF & KL-Divergence temporal keywords
│   ├── 06_mp_similarity.py        # Pairwise MP Cosine Similarity (top-k) & Hadamard explanations
│   ├── 07_lsi_topics.py           # 50D Truncated Randomized SVD (LSI) topic modeling
│   ├── 08_clustering.py           # Spherical MiniBatch K-Means, Elbow/Silhouette & 2D PCA map
│   ├── 09_party_classifier.py     # Supervised 6-party text classifier & evaluation metrics
│   └── 10_export_charts.py        # High-resolution (300 DPI) matplotlib figures for reporting
├── backend/
│   └── main.py                    # FastAPI REST API (11 endpoints, in-memory serving)
├── frontend/
│   └── app.py                     # Streamlit + Plotly 6-tab interactive dashboard
├── figures/                       # Generated 300 DPI PNG charts
├── requirements.txt               # Pinned Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started & Execution Instructions

### 1. Prerequisites & Installation
Clone the repository, create a Python virtual environment, and install dependencies:

```bash
git clone https://github.com/axaggelpapa30/greek-parliament-ir.git
cd greek-parliament-ir

python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

> **Windows PowerShell Note:** If script execution is blocked when activating `.venv`, run once:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

### 2. Download the Dataset
1. Download the **Greek Parliament Proceedings (1989–2020)** dataset from the [iMEdD-Lab GitHub repository](https://github.com/iMEdD-Lab/Greek_Parliament_Proceedings) (hosted externally via Zenodo).
2. Extract the archive and place `Greek_Parliament_Proceedings_1989_2020.csv` inside `data/raw/`.

### 3. Run the Offline Pipeline
Execute the scripts sequentially from the project root to build storage, indexes, models, and charts *(skip this step if `data/processed/` is already provided)*:

```bash
# Phase 0: Exploratory Data Analysis & Storage (Parquet + SQLite + 50k sample)
python src/01_eda.py
python src/02_build_storage.py

# Phase 1: Parallel Greek NLP Preprocessing (1.28M speeches)
python src/03_preprocess_corpus.py --full

# Phase 2: Inverted Index (CSC/CSR) & BM25 Benchmark
python src/04_build_index.py --full
python src/search_engine.py

# Phase 3: Keywords & Temporal Evolution (KL-Divergence)
python src/05_keywords_analysis.py

# Phase 4: Pairwise MP Similarity (Top-k)
python src/06_mp_similarity.py --k 15

# Phase 5: Latent Semantic Indexing (50D Truncated SVD)
python src/07_lsi_topics.py --n_components 50

# Phase 6: Spherical MiniBatch K-Means Clustering (K=16 + Elbow/Silhouette eval)
python src/08_clustering.py --k 16

# Phase 7: 6-Party Text Classifier & High-Res Report Figures
python src/09_party_classifier.py
python src/10_export_charts.py
```

### 4. Launch the Web Application
Open **two terminals** from the project root (with `.venv` activated in both):

**Terminal 1 — Start the FastAPI Backend Server:**
```bash
uvicorn backend.main:app --port 8000
```
* Interactive API documentation (Swagger UI) will be available at: `http://127.0.0.1:8000/docs`

**Terminal 2 — Start the Streamlit Frontend Dashboard:**
```bash
streamlit run frontend/app.py
```
* The web application will open automatically at: `http://localhost:8501`

---