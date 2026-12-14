import json
from pathlib import Path
import re
import sqlite3
import time

import numpy as np
import pandas as pd
from scipy import sparse

from text_preprocessor import normalize_text, preprocess_text, stem_token

WORD_SPAN_RE = re.compile(r"[Α-ΩΆ-Ώα-ωά-ώA-Za-z0-9]+")


def make_snippet(text: str, query_stems: set[str], window: int = 140) -> str:
    """
    Δημιουργεί ένα σύντομο απόσπασμα (Keyword-in-Context) γύρω από την πρώτη
    εμφάνιση λέξης του query και επισημαίνει με **...** όλες τις λέξεις που ταιριάζουν.
    """
    if not text:
        return ""

    first_match_pos = None
    for match in WORD_SPAN_RE.finditer(text):
        word_stem = stem_token(normalize_text(match.group(0)))
        if word_stem in query_stems:
            first_match_pos = match.start()
            break

    if first_match_pos is None:
        snippet = text[: window * 2]
        return snippet + ("..." if len(text) > window * 2 else "")

    start = max(0, first_match_pos - window)
    end = min(len(text), first_match_pos + window)
    snippet = text[start:end]

    # Επισήμανση (highlight) των λέξεων που αντιστοιχούν στα stems του query
    def _highlight(m: re.Match) -> str:
        if stem_token(normalize_text(m.group(0))) in query_stems:
            return f"**{m.group(0)}**"
        return m.group(0)

    highlighted = WORD_SPAN_RE.sub(_highlight, snippet)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{highlighted}{suffix}"


class ParliamentSearchEngine:
    def __init__(
        self,
        index_dir: str | Path = "data/processed/index_full",
        db_path: str | Path = "data/processed/speeches.db",
    ) -> None:
        self.index_dir = Path(index_dir)
        self.db_path = Path(db_path)

        t0 = time.perf_counter()
        inv_csc = sparse.load_npz(self.index_dir / "inverted_index_csc.npz")
        # Αποθηκεύουμε απευθείας τα 3 υποκείμενα NumPy arrays του Αντεστραμμένου Ευρετηρίου
        self.indptr = inv_csc.indptr
        self.indices = inv_csc.indices
        self.data = inv_csc.data

        self.doc_ids = np.load(self.index_dir / "doc_ids.npy")
        self.doc_lengths = np.load(self.index_dir / "doc_lengths.npy").astype(np.float32)
        self.idf = np.load(self.index_dir / "idf.npy")

        with open(self.index_dir / "vocab.json", encoding="utf-8") as f:
            self.vocab: dict[str, int] = json.load(f)

        with open(self.index_dir / "stats.json", encoding="utf-8") as f:
            self.stats = json.load(f)

        self.n_docs = int(self.stats["n_docs"])
        self.avgdl = float(self.stats["avgdl"])

        # Ελαφριά μεταδεδομένα στη RAM για φίλτρα (έτος, κόμμα, βουλευτής) σε <1 ms
        meta = pd.read_parquet(self.index_dir / "metadata_fast.parquet")
        self.years = meta["year"].to_numpy(dtype=np.int16)
        self.parties = meta["political_party"].to_numpy(dtype=object)
        self.members = meta["member_name"].to_numpy(dtype=object)
        self.word_counts = meta["word_count"].to_numpy(dtype=np.int32)

        load_ms = (time.perf_counter() - t0) * 1000
        print(f"SearchEngine έτοιμη ({self.n_docs:,} ομιλίες, {len(self.vocab):,} όροι) σε {load_ms:.0f} ms.")

    def _fetch_speeches(self, speech_ids: list[int]) -> dict[int, dict]:
        """Ανακτά τα πλήρη κείμενα ΜΟΝΟ των top-k αποτελεσμάτων από τη SQLite (B-Tree lookup)."""
        if not speech_ids:
            return {}
        placeholders = ",".join("?" for _ in speech_ids)
        sql = f"""
            SELECT speech_id, sitting_date, year, member_name, political_party,
                   government, member_region, word_count, speech
            FROM speeches
            WHERE speech_id IN ({placeholders})
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, speech_ids).fetchall()
        return {row["speech_id"]: dict(row) for row in rows}

    def search(
        self,
        query: str,
        top_k: int = 10,
        year_from: int | None = None,
        year_to: int | None = None,
        party: str | None = None,
        member: str | None = None,
        min_words: int = 0,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> dict:
        t0 = time.perf_counter()

        # 1. Ίδιο NLP pipeline με το offline indexing (Pipeline Parity!)
        query_stems = preprocess_text(query, remove_parliamentary=True)
        valid_terms = [t for t in dict.fromkeys(query_stems) if t in self.vocab]

        if not valid_terms:
            return {
                "query": query,
                "query_stems": query_stems,
                "total_hits": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "results": [],
            }

        # 2. Term-At-A-Time (TAAT) Okapi BM25 βαθμολόγηση πάνω στις postings lists
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in valid_terms:
            col = self.vocab[term]
            start, end = self.indptr[col], self.indptr[col + 1]
            rows = self.indices[start:end]
            tfs = self.data[start:end].astype(np.float32)

            dl = self.doc_lengths[rows]
            denom = tfs + k1 * (1.0 - b + b * (dl / self.avgdl))
            scores[rows] += self.idf[col] * (tfs * (k1 + 1.0)) / denom

        # 3. Εφαρμογή φίλτρων μεταδεδομένων (Faceted Search)
        mask = scores > 0
        if year_from is not None:
            mask &= self.years >= year_from
        if year_to is not None:
            mask &= self.years <= year_to
        if party:
            mask &= self.parties == party
        if member:
            mask &= self.members == member
        if min_words > 0:
            mask &= self.word_counts >= min_words

        matching_rows = np.flatnonzero(mask)
        total_hits = int(len(matching_rows))

        if total_hits == 0:
            return {
                "query": query,
                "query_stems": valid_terms,
                "total_hits": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "results": [],
            }

        # 4. O(N) Top-K επιλογή με argpartition (πολύ ταχύτερο από πλήρη ταξινόμηση!)
        matched_scores = scores[matching_rows]
        if total_hits > top_k:
            top_local = np.argpartition(matched_scores, -top_k)[-top_k:]
            top_local = top_local[np.argsort(matched_scores[top_local])[::-1]]
        else:
            top_local = np.argsort(matched_scores)[::-1]

        top_rows = matching_rows[top_local]
        top_scores = matched_scores[top_local]
        top_speech_ids = self.doc_ids[top_rows].tolist()

        # 5. Ανάκτηση κειμένων από SQLite + δημιουργία KWIC snippets
        fetched = self._fetch_speeches(top_speech_ids)
        query_stem_set = set(valid_terms)
        results = []

        for rank, (sid, score) in enumerate(zip(top_speech_ids, top_scores), start=1):
            rec = fetched.get(sid, {})
            full_text = rec.get("speech", "")
            results.append({
                "rank": rank,
                "speech_id": sid,
                "score": round(float(score), 4),
                "sitting_date": rec.get("sitting_date", ""),
                "year": rec.get("year", 0),
                "member_name": rec.get("member_name", ""),
                "political_party": rec.get("political_party", ""),
                "word_count": rec.get("word_count", 0),
                "snippet": make_snippet(full_text, query_stem_set),
            })

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "query": query,
            "query_stems": valid_terms,
            "total_hits": total_hits,
            "latency_ms": latency_ms,
            "results": results,
        }
        
if __name__ == "__main__":
    engine = ParliamentSearchEngine(index_dir="data/processed/index_full")

    test_queries = [
        ("μνημόνιο δντ τρόικα", {}),
        ("ολυμπιακοί αγώνες 2004", {}),
        ("πυρκαγιές δάση αναδάσωση", {"year_from": 2007, "year_to": 2019}),
        ("πανδημία κορονοϊός εμβόλιο", {}),
    ]

    print("\n--- BENCHMARK ΑΝΑΖΗΤΗΣΗΣ (1.28M ΟΜΙΛΙΕΣ) ---")
    for q, filters in test_queries:
        res = engine.search(q, top_k=3, **filters)
        print(f"\nQuery: '{q}' | Φίλτρα: {filters} | Stems: {res['query_stems']}")
        print(f"Βρέθηκαν: {res['total_hits']:,} ομιλίες | Χρόνος: {res['latency_ms']} ms")
        for r in res["results"]:
            print(
                f"  #{r['rank']} [BM25={r['score']}] {r['sitting_date']} | "
                f"{r['member_name']} ({r['political_party']})"
            )
            print(f"      {r['snippet']}")


