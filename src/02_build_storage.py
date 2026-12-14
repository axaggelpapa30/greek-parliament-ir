from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

RAW_CSV = Path("data/raw/Greek_Parliament_Proceedings_1989_2020.csv")
PROCESSED_DIR = Path("data/processed")
PARQUET_PATH = PROCESSED_DIR / "speeches.parquet"
SAMPLE_PARQUET_PATH = PROCESSED_DIR / "speeches_sample.parquet"
SQLITE_PATH = PROCESSED_DIR / "speeches.db"

CHUNK_SIZE = 100_000
SAMPLE_TOTAL = 50_000

# Ρητό σχήμα (Explicit Schema) ώστε κάθε chunk να γράφεται με τους ΙΔΙΟΥΣ τύπους στο Parquet
ARROW_SCHEMA = pa.schema([
    ("speech_id", pa.int32()),
    ("sitting_date", pa.string()),
    ("year", pa.int16()),
    ("member_name", pa.string()),
    ("political_party", pa.string()),
    ("government", pa.string()),
    ("member_region", pa.string()),
    ("roles", pa.string()),
    ("member_gender", pa.string()),
    ("word_count", pa.int32()),
    ("speech", pa.string()),
])


def clean_chunk(df: pd.DataFrame, start_id: int) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    out = pd.DataFrame()

    # 1. Μόνιμο μοναδικό speech_id (0, 1, 2, ..., 1.280.917)
    out["speech_id"] = np.arange(start_id, start_id + len(df), dtype=np.int32)

    # 2. Κανονικοποίηση ημερομηνίας σε ISO format (YYYY-MM-DD) και εξαγωγή έτους
    dates = pd.to_datetime(df["sitting_date"], dayfirst=True, errors="coerce")
    out["sitting_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")
    out["year"] = dates.dt.year.fillna(0).astype(np.int16)

    # 3. Καθαρισμός μεταδεδομένων (αφαίρεση περιττών κενών, κενό string αντί NaN)
    text_cols = [
        "member_name", "political_party", "government",
        "member_region", "roles", "member_gender"
    ]
    for col in text_cols:
        out[col] = df[col].fillna("").astype(str).str.strip()

    # Διόρθωση της ασυνέπειας τόνου που εντοπίσαμε στο EDA
    out["political_party"] = out["political_party"].str.replace("ό", "ο", regex=False)

    # 4. Κείμενο ομιλίας & πλήθος λέξεων
    speeches = df["speech"].fillna("").astype(str).str.strip()
    out["word_count"] = speeches.str.split().str.len().astype(np.int32)
    out["speech"] = speeches

    return out


def build_parquet_and_sqlite() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Αν υπάρχουν παλιά αρχεία από προηγούμενη δοκιμή, σβήσε τα για καθαρή αρχή
    for path in (PARQUET_PATH, SQLITE_PATH):
        if path.exists():
            path.unlink()

    conn = sqlite3.connect(SQLITE_PATH)
    # Επιτάχυνση μαζικής εισαγωγής (bulk load) στη SQLite
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA journal_mode = MEMORY;")

    conn.execute("""
        CREATE TABLE speeches (
            speech_id INTEGER PRIMARY KEY,
            sitting_date TEXT,
            year INTEGER,
            member_name TEXT,
            political_party TEXT,
            government TEXT,
            member_region TEXT,
            roles TEXT,
            member_gender TEXT,
            word_count INTEGER,
            speech TEXT
        );
    """)

    writer = pq.ParquetWriter(PARQUET_PATH, ARROW_SCHEMA, compression="snappy")
    reader = pd.read_csv(RAW_CSV, chunksize=CHUNK_SIZE, low_memory=False)

    next_id = 0
    try:
        for chunk in tqdm(reader, desc="Μετατροπή CSV -> Parquet & SQLite"):
            cleaned = clean_chunk(chunk, next_id)
            next_id += len(cleaned)

            # Εγγραφή στο Parquet
            table = pa.Table.from_pandas(cleaned, schema=ARROW_SCHEMA, preserve_index=False)
            writer.write_table(table)

            # Εγγραφή στη SQLite
            cleaned.to_sql("speeches", conn, if_exists="append", index=False)
    finally:
        writer.close()

    print("Δημιουργία B-Tree ευρετηρίων στη SQLite (για γρήγορα φίλτρα στο Web App)...")
    conn.execute("CREATE INDEX idx_year ON speeches(year);")
    conn.execute("CREATE INDEX idx_member ON speeches(member_name);")
    conn.execute("CREATE INDEX idx_party ON speeches(political_party);")
    conn.commit()
    conn.close()
    print(f"Ολοκληρώθηκε! Συνολικές εγγραφές: {next_id:,}")


def create_stratified_sample() -> None:
    print(f"\nΔημιουργία στρωματοποιημένου δείγματος ({SAMPLE_TOTAL:,} ομιλίες ανά έτος)...")

    # Διάβασε ΜΟΝΟ 2 ελαφριές στήλες από το Parquet (παίρνει <0.1 δευτερόλεπτα!)
    meta = pd.read_parquet(PARQUET_PATH, columns=["speech_id", "year"])
    rng = np.random.default_rng(seed=42)  # Σταθερό seed για 100% αναπαραγωγιμότητα

    total_rows = len(meta)
    selected_ids = []

    for year, group in meta.groupby("year"):
        # Αναλογικό πλήθος δειγμάτων για το συγκεκριμένο έτος
        n_year = max(1, int(round(len(group) / total_rows * SAMPLE_TOTAL)))
        n_year = min(n_year, len(group))
        chosen = rng.choice(group["speech_id"].to_numpy(), size=n_year, replace=False)
        selected_ids.append(chosen)

    sample_id_set = set(np.concatenate(selected_ids).tolist())

    # Streaming ανάγνωση του Parquet ανά Row Group και φιλτράρισμα του δείγματος
    pf = pq.ParquetFile(PARQUET_PATH)
    sample_parts = []
    for rg_idx in tqdm(range(pf.num_row_groups), desc="Εξαγωγή δείγματος"):
        df_rg = pf.read_row_group(rg_idx).to_pandas()
        sample_parts.append(df_rg[df_rg["speech_id"].isin(sample_id_set)])

    sample_df = pd.concat(sample_parts, ignore_index=True)
    sample_df.to_parquet(SAMPLE_PARQUET_PATH, index=False, compression="snappy")
    print(f"Αποθηκεύτηκε το δείγμα: {len(sample_df):,} ομιλίες -> {SAMPLE_PARQUET_PATH}")


if __name__ == "__main__":
    build_parquet_and_sqlite()
    create_stratified_sample()

    print("\n--- ΣΥΓΚΡΙΣΗ ΜΕΓΕΘΩΝ ΑΡΧΕΙΩΝ (MB) ---")
    for label, path in [
        ("Raw CSV", RAW_CSV),
        ("Processed Parquet", PARQUET_PATH),
        ("SQLite DB", SQLITE_PATH),
        ("Stratified Sample", SAMPLE_PARQUET_PATH),
        
    ]:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  {label:20s}: {size_mb:8.1f} MB")
        
    # Αυτόματος έλεγχος ακεραιότητας (Data Quality Sanity Check)
    check = pd.read_parquet(PARQUET_PATH, columns=["speech_id", "year", "word_count"])
    print("\n--- ΕΛΕΓΧΟΣ ΑΚΕΡΑΙΟΤΗΤΑΣ ---")
    print(f"  Σύνολο γραμμών στο Parquet : {len(check):,}")
    print(f"  Μη-κενές ομιλίες (>0 λέξεις): {(check['word_count'] > 0).sum():,}")
    print(f"  Εύρος ετών                 : {check['year'].min()} - {check['year'].max()}")
    print(f"  Μηδενικά/άγνωστα έτη       : {(check['year'] == 0).sum():,}")

