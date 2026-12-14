from contextlib import asynccontextmanager
import json
from pathlib import Path
import sqlite3
import sys

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Εντοπίζουμε τον κεντρικό φάκελο του project και προσθέτουμε το src/ για imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from search_engine import ParliamentSearchEngine  # noqa: E402
from text_preprocessor import preprocess_text  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INDEX_DIR = PROCESSED_DIR / "index_full"
DB_PATH = PROCESSED_DIR / "speeches.db"

# Κεντρική μνήμη του API (γεμίζει μία φορά στην εκκίνηση του server)
state: dict = {}


def _extract_speech_keywords(row_idx: int, top_n: int = 10) -> list[dict]:
    """Υπολογίζει on-the-fly τα top-n keywords μίας ομιλίας με Sublinear TF-IDF (<0.2 ms)."""
    dtm = state["dtm_csr"]
    start, end = dtm.indptr[row_idx], dtm.indptr[row_idx + 1]
    if start == end:
        return []

    cols = dtm.indices[start:end]
    tfs = dtm.data[start:end].astype(np.float64)
    scores = (1.0 + np.log(tfs)) * state["idf"][cols]

    k = min(top_n, len(scores))
    top_local = np.argsort(scores)[::-1][:k]
    idx_to_word = state["idx_to_word"]

    return [
        {
            "word": idx_to_word[int(cols[i])],
            "score": round(float(scores[i]), 3),
            "tf": int(tfs[i]),
        }
        for i in top_local
    ]


def _explain_mp_pair(i: int, j: int, top_terms: int = 6) -> list[str]:
    """Επιστρέφει τους κοινούς όρους με τη μεγαλύτερη συνεισφορά (Hadamard product)."""
    V = state["mp_vectors"]
    prod = V[i].multiply(V[j]).tocoo()
    if prod.nnz == 0:
        return []
    k = min(top_terms, prod.nnz)
    top_pos = np.argsort(prod.data)[::-1][:k]
    idx_to_word = state["idx_to_word"]
    return [idx_to_word[int(prod.col[p])] for p in top_pos]


def _predict_party(text: str) -> list[dict]:
    """Προβλέπει πιθανότητες κόμματος για νέο κείμενο με το εκπαιδευμένο Logistic Regression."""
    bundle = state["classifier_bundle"]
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Φόρτωση όλων των ευρετηρίων & μοντέλων στη μνήμη...")

    # 1. Μηχανή Αναζήτησης BM25 (Ζητούμενο 1)
    engine = ParliamentSearchEngine(index_dir=INDEX_DIR, db_path=DB_PATH)
    state["engine"] = engine

    # 2. CSR & Λεξιλόγιο (για on-the-fly keywords ανά ομιλία & επεξήγηση βουλευτών)
    state["dtm_csr"] = sparse.load_npz(INDEX_DIR / "dtm_counts_csr.npz")
    state["idf"] = np.load(INDEX_DIR / "idf.npy")

    with open(PROCESSED_DIR / "stem_to_word.json", encoding="utf-8") as f:
        stem_to_word: dict[str, str] = json.load(f)
    idx_to_word = [""] * len(engine.vocab)
    for stem, idx in engine.vocab.items():
        idx_to_word[idx] = stem_to_word.get(stem, stem)
    state["idx_to_word"] = idx_to_word

    # Λίστες φίλτρων για τα dropdowns του Frontend
    parties = sorted({p for p in engine.parties if p})
    members = sorted({m for m in engine.members if m})
    state["filter_options"] = {
        "parties": parties,
        "members": members,
        "year_min": int(engine.years[engine.years > 0].min()),
        "year_max": int(engine.years.max()),
    }

    # 3. Προϋπολογισμένα Keywords (Ζητούμενο 2)
    kw_dir = PROCESSED_DIR / "keywords"
    with open(kw_dir / "yearly_keywords.json", encoding="utf-8") as f:
        state["yearly_keywords"] = json.load(f)
    with open(kw_dir / "party_keywords.json", encoding="utf-8") as f:
        state["party_keywords"] = json.load(f)
    with open(kw_dir / "member_keywords.json", encoding="utf-8") as f:
        state["member_keywords"] = json.load(f)

    # 4. Ομοιότητες Βουλευτών (Ζητούμενο 3)
    mp_dir = PROCESSED_DIR / "mp_similarity"
    state["mp_vectors"] = sparse.load_npz(mp_dir / "mp_vectors_l2.npz")
    state["mp_sim_matrix"] = np.load(mp_dir / "mp_similarity_matrix.npy")
    with open(mp_dir / "mp_metadata.json", encoding="utf-8") as f:
        mp_meta = json.load(f)
    state["mp_meta"] = mp_meta
    state["mp_name_to_idx"] = {m["member_name"]: m["mp_idx"] for m in mp_meta}

    # 5. Θεματικές Περιοχές LSI (Ζητούμενο 4)
    with open(PROCESSED_DIR / "lsi" / "lsi_topics.json", encoding="utf-8") as f:
        state["lsi_topics"] = json.load(f)

    # 6. Ομαδοποίηση / Clustering (Ζητούμενο 5)
    cl_dir = PROCESSED_DIR / "clustering"
    with open(cl_dir / "clusters_summary.json", encoding="utf-8") as f:
        clusters_summary = json.load(f)
    with open(cl_dir / "clustering_eval.json", encoding="utf-8") as f:
        state["clustering_eval"] = json.load(f)
    state["clusters_summary"] = clusters_summary
    state["cluster_label_map"] = {c["cluster_id"]: c["auto_label"] for c in clusters_summary}
    state["cluster_label_map"][-1] = "Διαδικαστικές / Σύντομες Παρεμβάσεις"
    state["cluster_labels"] = np.load(cl_dir / "doc_cluster_labels.npy")
    state["clusters_2d_df"] = pd.read_parquet(cl_dir / "clusters_2d_sample.parquet")

    # 7. Ταξινομητής Κομμάτων (Ζητούμενο 6)
    clf_dir = PROCESSED_DIR / "party_classifier"
    state["classifier_bundle"] = joblib.load(clf_dir / "party_classifier.joblib")
    with open(clf_dir / "classifier_metrics.json", encoding="utf-8") as f:
        state["classifier_metrics"] = json.load(f)

    print("Backend API έτοιμο! Όλα τα συστήματα φορτώθηκαν στη RAM.")
    yield
    state.clear()


app = FastAPI(
    title="Greek Parliament IR System (1989-2020)",
    description="REST API Ανάκτησης Πληροφορίας για 1.280.918 ομιλίες της Ελληνικής Βουλής.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/overview")
def get_overview():
    """Συνολικά στατιστικά σώματος κειμένων και διαθέσιμα φίλτρα για το UI."""
    return {
        "stats": state["engine"].stats,
        "filters": state["filter_options"],
        "keyword_parties": sorted(state["party_keywords"].keys()),
        "keyword_members": sorted(state["member_keywords"].keys()),
        "similarity_members": sorted(state["mp_name_to_idx"].keys()),
    }


@app.get("/api/search")
def search_speeches(
    q: str = Query(..., min_length=1, description="Ερώτημα αναζήτησης στα Ελληνικά"),
    top_k: int = Query(15, ge=1, le=100),
    year_from: int | None = Query(None, ge=1989, le=2020),
    year_to: int | None = Query(None, ge=1989, le=2020),
    party: str | None = Query(None),
    member: str | None = Query(None),
    min_words: int = Query(0, ge=0),
):
    """Ζητούμενο 1: Μηχανή αναζήτησης Okapi BM25 με φίλτρα & ετικέτα cluster."""
    res = state["engine"].search(
        query=q,
        top_k=top_k,
        year_from=year_from,
        year_to=year_to,
        party=party or None,
        member=member or None,
        min_words=min_words,
    )
    cluster_labels = state["cluster_labels"]
    label_map = state["cluster_label_map"]
    for item in res["results"]:
        cid = int(cluster_labels[item["speech_id"]])
        item["cluster_id"] = cid
        item["cluster_label"] = label_map.get(cid, "")
    return res


@app.get("/api/speech/{speech_id}")
def get_speech_detail(speech_id: int, top_keywords: int = Query(10, ge=1, le=25)):
    """Επιστρέφει πλήρες κείμενο ομιλίας (SQLite), τα keywords της (Ζητ. 2) & το cluster της."""
    if speech_id < 0 or speech_id >= state["engine"].n_docs:
        raise HTTPException(status_code=404, detail="Η ομιλία δεν βρέθηκε.")

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT speech_id, sitting_date, year, member_name, political_party,
                   government, member_region, roles, word_count, speech
            FROM speeches WHERE speech_id = ?
            """,
            (speech_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="Η ομιλία δεν βρέθηκε στη βάση.")

    data = dict(row)
    cid = int(state["cluster_labels"][speech_id])
    data["cluster_id"] = cid
    data["cluster_label"] = state["cluster_label_map"].get(cid, "")
    data["keywords"] = _extract_speech_keywords(speech_id, top_n=top_keywords)
    return data


@app.get("/api/keywords/years")
def get_yearly_keywords():
    """Ζητούμενο 2: Λέξεις-κλειδιά της Βουλής ανά έτος (1989-2020)."""
    return state["yearly_keywords"]


@app.get("/api/keywords/party")
def get_party_keywords(party: str = Query(..., description="Όνομα κόμματος")):
    """Ζητούμενο 2: Συνολικά keywords κόμματος + χρονική εξέλιξη ανά έτος."""
    data = state["party_keywords"].get(party)
    if data is None:
        raise HTTPException(status_code=404, detail="Δεν βρέθηκαν keywords για αυτό το κόμμα.")
    return {"party": party, **data}


@app.get("/api/keywords/member")
def get_member_keywords(member: str = Query(..., description="Όνομα βουλευτή")):
    """Ζητούμενο 2: Συνολικά keywords βουλευτή + χρονική εξέλιξη ανά έτος."""
    data = state["member_keywords"].get(member)
    if data is None:
        raise HTTPException(status_code=404, detail="Δεν βρέθηκαν keywords για αυτόν τον βουλευτή.")
    return {"member": member, **data}


@app.get("/api/mp-similarity/top-k")
def get_mp_top_k(
    k: int = Query(15, ge=1, le=200),
    mode: str = Query("all", pattern="^(all|same_party|cross_party)$"),
):
    """Ζητούμενο 3: Top-k πιο όμοια ζεύγη βουλευτών (με παράμετρο k & φίλτρο κόμματος)."""
    S = state["mp_sim_matrix"]
    mp_meta = state["mp_meta"]
    iu, ju = np.triu_indices(S.shape[0], k=1)
    sims = S[iu, ju]

    if mode in ("same_party", "cross_party"):
        parties = np.array([m["primary_party"] for m in mp_meta], dtype=object)
        same = parties[iu] == parties[ju]
        mask = same if mode == "same_party" else ~same
        iu, ju, sims = iu[mask], ju[mask], sims[mask]

    k_eff = min(k, len(sims))
    top_idx = np.argpartition(sims, -k_eff)[-k_eff:]
    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]

    pairs = []
    for rank, pos in enumerate(top_idx, start=1):
        i, j = int(iu[pos]), int(ju[pos])
        pairs.append({
            "rank": rank,
            "similarity": round(float(sims[pos]), 4),
            "mp_a": mp_meta[i]["member_name"],
            "party_a": mp_meta[i]["primary_party"],
            "years_a": f"{mp_meta[i]['year_min']}-{mp_meta[i]['year_max']}",
            "mp_b": mp_meta[j]["member_name"],
            "party_b": mp_meta[j]["primary_party"],
            "years_b": f"{mp_meta[j]['year_min']}-{mp_meta[j]['year_max']}",
            "shared_terms": _explain_mp_pair(i, j, top_terms=6),
        })
    return {"k": k_eff, "mode": mode, "pairs": pairs}


@app.get("/api/mp-similarity/member")
def get_similar_mps_for_member(
    member: str = Query(..., description="Όνομα βουλευτή"),
    k: int = Query(10, ge=1, le=50),
):
    """Επιστρέφει τους top-k πιο όμοιους βουλευτές για έναν συγκεκριμένο βουλευτή."""
    idx = state["mp_name_to_idx"].get(member)
    if idx is None:
        raise HTTPException(status_code=404, detail="Ο βουλευτής δεν βρέθηκε.")

    S_row = state["mp_sim_matrix"][idx].copy()
    S_row[idx] = -1.0  # Αποκλεισμός του εαυτού του
    top_indices = np.argsort(S_row)[::-1][:k]
    mp_meta = state["mp_meta"]

    neighbors = []
    for rank, j in enumerate(top_indices, start=1):
        j_int = int(j)
        neighbors.append({
            "rank": rank,
            "similarity": round(float(S_row[j_int]), 4),
            "member_name": mp_meta[j_int]["member_name"],
            "primary_party": mp_meta[j_int]["primary_party"],
            "years": f"{mp_meta[j_int]['year_min']}-{mp_meta[j_int]['year_max']}",
            "shared_terms": _explain_mp_pair(idx, j_int, top_terms=6),
        })
    return {"member": mp_meta[idx], "neighbors": neighbors}


@app.get("/api/lsi/topics")
def get_lsi_topics():
    """Ζητούμενο 4: Οι 50 λανθάνουσες θεματικές διαστάσεις LSI (Truncated SVD)."""
    return {"n_topics": len(state["lsi_topics"]), "topics": state["lsi_topics"]}


@app.get("/api/clustering/summary")
def get_clustering_summary():
    """Ζητούμενο 5: Σύνοψη ομάδων (clusters) & αξιολόγηση υποψήφιων K (Elbow/Silhouette)."""
    return {
        "evaluation": state["clustering_eval"],
        "clusters": state["clusters_summary"],
    }


@app.get("/api/clustering/map")
def get_clustering_map(limit: int = Query(4000, ge=500, le=8000)):
    """Επιστρέφει 2D συντεταγμένες δείγματος ομιλιών για διαδραστικό scatter plot."""
    df = state["clusters_2d_df"].head(limit).copy()
    label_map = state["cluster_label_map"]
    df["cluster_label"] = df["cluster_id"].map(lambda c: f"C{c}: {label_map.get(int(c), '')}")
    return df.to_dict(orient="records")


@app.get("/api/classifier/metrics")
def get_classifier_metrics():
    """Ζητούμενο 6: Μετρικές αξιολόγησης, Confusion Matrix & λέξεις-υπογραφή ανά κόμμα."""
    return state["classifier_metrics"]


class PredictRequest(BaseModel):
    text: str


@app.post("/api/classifier/predict")
def predict_party_endpoint(req: PredictRequest):
    """Ζητούμενο 6: Live πρόβλεψη κόμματος («Μάντεψε το Κόμμα») από ελεύθερο κείμενο."""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Παρακαλώ εισάγετε κείμενο.")
    preds = _predict_party(req.text)
    if not preds:
        raise HTTPException(
            status_code=422,
            detail="Δεν αναγνωρίστηκαν γνωστές ελληνικές λέξεις στο κείμενο. Δοκιμάστε μεγαλύτερη πρόταση.",
        )
    return {"predictions": preds}


