"""
prepare_real_data.py
--------------------
Converts op_cleaned.csv (OpenPowerlifting) into the format expected
by the Streamlit app and notebooks.

Run once in your terminal:
    python prepare_real_data.py

Output: real_data.csv  (drop-in replacement for powerlifting_fake_data.csv)

Steps:
  1. Load op_cleaned.csv
  2. Filter to SBD events (full powerlifting only — squat + bench + deadlift)
  3. Filter to USA meets only (so geocoding and distances make sense)
  4. Rename columns to match app expectations
  5. Generate meet_id and lifter_id
  6. Geocode unique city/state combos to get latitude + longitude
  7. Save as real_data.csv
"""

import pandas as pd
import time
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter

# ── Step 1: Load ──────────────────────────────────────────────────────────────
print("Loading op_cleaned.csv...")
df = pd.read_csv("op_cleaned.csv", low_memory=False)
print(f"  Rows loaded: {len(df):,}")

# ── Step 2: Filter to full powerlifting (SBD) and USA only ───────────────────
df = df[df["Event"] == "SBD"].copy()
df = df[df["MeetCountry"] == "USA"].copy()
print(f"  After SBD + USA filter: {len(df):,} rows")

# ── Step 3: Drop rows missing critical columns ────────────────────────────────
df = df.dropna(subset=["Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg", "TotalKg", "WeightClassKg"])
print(f"  After dropping nulls: {len(df):,} rows")

# ── Step 4: Rename columns to match app expectations ─────────────────────────
df = df.rename(columns={
    "Name":             "name",
    "Sex":              "sex",
    "Equipment":        "equipment",
    "WeightClassKg":    "weight_class",
    "Best3SquatKg":     "squat",
    "Best3BenchKg":     "bench",
    "Best3DeadliftKg":  "deadlift",
    "TotalKg":          "total",
    "Place":            "place",
    "Dots":             "dots",
    "BodyweightKg":     "bodyweight",
    "MeetName":         "meet_name",
    "Date":             "date",
    "MeetTown":         "city",
    "MeetState":        "state",
})

# Normalize weight class format — add 'kg' suffix if missing
df["weight_class"] = df["weight_class"].astype(str).str.strip()
df["weight_class"] = df["weight_class"].apply(
    lambda x: x if x.endswith("kg") or x.endswith("kg+") else x + "kg"
)
df["weight_class"] = df["weight_class"].str.replace("+kg", "kg+", regex=False)

# ── Step 5: Generate meet_id and lifter_id ────────────────────────────────────
meet_map   = {n: i+1 for i, n in enumerate(df["meet_name"].unique())}
lifter_map = {n: i+1 for i, n in enumerate(df["name"].unique())}
df["meet_id"]   = df["meet_name"].map(meet_map)
df["lifter_id"] = df["name"].map(lifter_map)

print(f"  Unique meets   : {df['meet_id'].nunique()}")
print(f"  Unique lifters : {df['lifter_id'].nunique()}")

# ── Step 6: Geocode unique city/state combos ──────────────────────────────────
# RateLimiter ensures we stay under Nominatim's 1 request/second limit.
# Only geocodes unique city/state pairs — not every row — to minimize calls.
print("\nGeocoding unique meet locations (this will take several minutes)...")
print("  Progress will print every 50 locations.")

geolocator = Nominatim(user_agent="se370_powerlifting")
geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1)

unique_locations = df[["city", "state"]].drop_duplicates().dropna()
coords = {}

for i, (_, row) in enumerate(unique_locations.iterrows()):
    key = (row["city"], row["state"])
    query = f"{row['city']}, {row['state']}, USA"
    try:
        loc = geocode(query)
        coords[key] = (loc.latitude, loc.longitude) if loc else (None, None)
    except Exception as e:
        print(f"  Failed: {query} — {e}")
        coords[key] = (None, None)
    if (i + 1) % 50 == 0:
        print(f"  {i+1} / {len(unique_locations)} locations geocoded...")

print(f"  Done — geocoded {len(coords)} unique locations")

# Map coordinates back to full dataframe
df["latitude"]  = df.apply(lambda r: coords.get((r["city"], r["state"]), (None, None))[0], axis=1)
df["longitude"] = df.apply(lambda r: coords.get((r["city"], r["state"]), (None, None))[1], axis=1)

# Drop rows where geocoding failed
before = len(df)
df = df.dropna(subset=["latitude", "longitude"])
print(f"  Dropped {before - len(df)} rows with failed geocoding")

# ── Step 7: Keep only columns the app uses ────────────────────────────────────
keep_cols = [
    "meet_id", "meet_name", "date", "city", "state", "latitude", "longitude",
    "lifter_id", "name", "sex", "equipment", "weight_class", "bodyweight",
    "squat", "bench", "deadlift", "total", "dots", "place"
]
df = df[keep_cols]

# ── Step 8: Save ──────────────────────────────────────────────────────────────
df.to_csv("real_data.csv", index=False)
print(f"\nDone! Saved to real_data.csv")
print(f"  Final rows     : {len(df):,}")
print(f"  Unique meets   : {df['meet_id'].nunique()}")
print(f"  Unique lifters : {df['lifter_id'].nunique()}")
print(f"  Date range     : {df['date'].min()} → {df['date'].max()}")
print(f"\nNext step: update CSV_PATH to 'real_data.csv' then streamlit run streamlit_app.py")
