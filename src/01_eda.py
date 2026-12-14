from collections import Counter
from pathlib import Path
import pandas as pd
from tqdm import tqdm

CSV_PATH = Path("data/raw/Greek_Parliament_Proceedings_1989_2020.csv")
CHUNK_SIZE = 100_000

total_rows = 0
missing_counts = None  # Θα γίνει pandas Series στο 1ο chunk

# Μετρητές μήκους ομιλιών (σε λέξεις)
total_words = 0
min_words = float("inf")
max_words = 0
len_0 = len_lt5 = len_lt15 = len_lt30 = 0

# Οντότητες & Χρονικό εύρος
unique_members = set()
party_counter = Counter()
min_date = None
max_date = None

# Δείγματα για ποιοτικό έλεγχο
short_samples = []
normal_samples = []

reader = pd.read_csv(CSV_PATH, chunksize=CHUNK_SIZE, low_memory=False)

for i, chunk in enumerate(tqdm(reader, desc="Επεξεργασία chunks")):
    if i == 0:
        print("\nΣτήλες & Τύποι Δεδομένων:")
        print(chunk.dtypes)
        missing_counts = chunk.isna().sum()
    else:
        missing_counts += chunk.isna().sum()
    total_rows += len(chunk)

    # Vectorized υπολογισμός λέξεων ανά ομιλία
    speeches = chunk["speech"].fillna("").astype(str)
    word_counts = speeches.str.split().str.len()

    total_words += int(word_counts.sum())
    min_words = min(min_words, int(word_counts.min()))
    max_words = max(max_words, int(word_counts.max()))

    len_0 += int((word_counts == 0).sum())
    len_lt5 += int((word_counts < 5).sum())
    len_lt15 += int((word_counts < 15).sum())
    len_lt30 += int((word_counts < 30).sum())

    # Μοναδικοί βουλευτές & συχνότητα κομμάτων
    unique_members.update(chunk["member_name"].dropna().unique())
    party_counter.update(chunk["political_party"].fillna("MISSING"))

    # Εύρος ημερομηνιών (μετατροπή σε datetime για σωστή σύγκριση, όχι αλφαβητική!)
    dates = pd.to_datetime(chunk["sitting_date"], dayfirst=True, errors="coerce").dropna()
    if not dates.empty:
        c_min, c_max = dates.min(), dates.max()
        min_date = c_min if min_date is None else min(min_date, c_min)
        max_date = c_max if max_date is None else max(max_date, c_max)

    # Μάζεψε 3 μικρές και 2 κανονικές ομιλίες από το 1ο chunk
    if i == 0:
        short_mask = (word_counts > 0) & (word_counts < 10)
        normal_mask = (word_counts >= 80) & (word_counts <= 200)
        short_samples = speeches[short_mask].head(3).tolist()
        normal_samples = speeches[normal_mask].head(2).tolist()

print("\n" + "=" * 60)
print(f"ΣΥΝΟΛΙΚΕΣ ΟΜΙΛΙΕΣ: {total_rows:,}")
print(f"ΧΡΟΝΙΚΟ ΕΥΡΟΣ: {min_date.date()} έως {max_date.date()}")
print(f"ΜΟΝΑΔΙΚΟΙ ΒΟΥΛΕΥΤΕΣ: {len(unique_members):,}")
print(f"ΜΟΝΑΔΙΚΑ ΚΟΜΜΑΤΑ: {len(party_counter):,}")

print("\nMissing Values")
for col, cnt in missing_counts.items():
    print(f"  {col:25s}: {cnt:10,} ({cnt / total_rows * 100:.2f}%)")

print("\n--- ΚΑΤΑΝΟΜΗ ΜΗΚΟΥΣ ΟΜΙΛΙΩΝ (σε λέξεις) ---")
print(f"  Μέσος όρος: {total_words / total_rows:.1f} | Min: {min_words} | Max: {max_words:,}")
print(f"  == 0 λέξεις : {len_0:10,} ({len_0 / total_rows * 100:.2f}%)")
print(f"  <  5 λέξεις : {len_lt5:10,} ({len_lt5 / total_rows * 100:.2f}%)")
print(f"  < 15 λέξεις : {len_lt15:10,} ({len_lt15 / total_rows * 100:.2f}%)")
print(f"  < 30 λέξεις : {len_lt30:10,} ({len_lt30 / total_rows * 100:.2f}%)")

print("\n--- TOP 20 ΚΟΜΜΑΤΑ (κατά πλήθος ομιλιών) ---")
for party, cnt in party_counter.most_common(20):
    print(f"  {party:45s}: {cnt:10,}")

print("\n--- ΔΕΙΓΜΑ ΜΙΚΡΩΝ ΟΜΙΛΙΩΝ (<10 λέξεις) ---")
for idx, s in enumerate(short_samples, 1):
    print(f"  [{idx}] {s}")

print("\n--- ΔΕΙΓΜΑ ΚΑΝΟΝΙΚΩΝ ΟΜΙΛΙΩΝ (πρώτοι 300 χαρακτήρες) ---")
for idx, s in enumerate(normal_samples, 1):
    print(f"  [{idx}] {s[:300]}...")
