"""
Netflix Titles — Data Cleaning Pipeline
=========================================
Loads the raw Netflix catalog CSV (8,809 rows), fixes the known
rating/duration column swap, parses dates and multi-value fields
(cast, country, genres), engineers analysis-ready features, and
exports a clean dataset for EDA and modeling.
"""

import os
import re
import pandas as pd
import numpy as np

RAW = r"D:\João Vitor\Documents\DataSets\netflix\netflix_titles.csv"
OUT = r"D:\João Vitor\Documents\Programas\netflix-analysis\data"
os.makedirs(OUT, exist_ok=True)

# ── load ──────────────────────────────────────────────────────────────────────

print("=" * 60)
print("LOADING RAW DATA")
print("=" * 60)

# Raw file is not valid UTF-8 (Windows/Excel export) — latin-1 decodes every
# byte losslessly.
df = pd.read_csv(RAW, encoding="latin-1")
print(f"  Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

# ── drop trailing empty columns ───────────────────────────────────────────────
# The export has 14 stray trailing commas on every line -> all-NaN "Unnamed" cols

unnamed = [c for c in df.columns if c.startswith("Unnamed")]
df.drop(columns=unnamed, inplace=True)
print(f"  Dropped {len(unnamed)} empty trailing columns")

# ── fix rating/duration swap ──────────────────────────────────────────────────
# A handful of rows (e.g. Louis C.K. specials) have the duration ("74 min")
# stuck in the "rating" column and a blank "duration".

swapped = df["rating"].astype(str).str.contains("min", na=False)
print(f"  Fixing {swapped.sum()} rows with rating/duration swapped")
df.loc[swapped, "duration"] = df.loc[swapped, "rating"]
df.loc[swapped, "rating"] = np.nan

# ── handle missing values ─────────────────────────────────────────────────────

df["director"] = df["director"].fillna("Unknown")
df["cast"] = df["cast"].fillna("Unknown")
df["country"] = df["country"].fillna("Unknown")
df["rating"] = df["rating"].fillna(df["rating"].mode()[0])
df["duration"] = df["duration"].fillna(df["duration"].mode()[0])

df["date_added"] = df["date_added"].str.strip()
df["date_added"] = pd.to_datetime(df["date_added"], format="%B %d, %Y", errors="coerce")

before = len(df)
df = df.dropna(subset=["date_added"]).copy()
print(f"  Dropped {before - len(df)} rows with unparseable date_added")

# ── feature engineering ───────────────────────────────────────────────────────

df["year_added"] = df["date_added"].dt.year
df["month_added"] = df["date_added"].dt.month_name()

def parse_duration(row):
    m = re.search(r"(\d+)", str(row["duration"]))
    num = int(m.group(1)) if m else np.nan
    if row["type"] == "Movie":
        return num, np.nan
    return np.nan, num

parsed = df.apply(parse_duration, axis=1, result_type="expand")
df["duration_minutes"] = parsed[0]
df["duration_seasons"] = parsed[1]

df["primary_country"] = df["country"].str.split(",").str[0].str.strip()
df["genre_list"] = df["listed_in"].str.split(",").apply(lambda lst: [g.strip() for g in lst])
df["genre_count"] = df["genre_list"].apply(len)
df["country_count"] = df["country"].apply(lambda s: len(str(s).split(",")))

df["decade"] = (df["release_year"] // 10) * 10
df["years_to_add"] = df["year_added"] - df["release_year"]

# ── null report ───────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("NULL REPORT (after cleaning)")
print("=" * 60)
nulls = df.isnull().sum().sort_values(ascending=False)
nulls = nulls[nulls > 0]
if len(nulls):
    pct = (nulls / len(df) * 100).round(1)
    print(pd.DataFrame({"nulls": nulls, "pct%": pct}).to_string())
else:
    print("  No missing values remain.")

# ── export ────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("EXPORTING CLEAN DATA")
print("=" * 60)

export_df = df.drop(columns=["genre_list"]).copy()
out_path = os.path.join(OUT, "netflix_clean.csv")
export_df.to_csv(out_path, index=False)

print(f"  netflix_clean.csv : {len(df):,} rows x {export_df.shape[1]} columns")
print(f"  Date range added  : {df['date_added'].min().date()} -> {df['date_added'].max().date()}")
print(f"  Release years     : {df['release_year'].min()} -> {df['release_year'].max()}")
print(f"  Movies / TV Shows : {(df['type'] == 'Movie').sum():,} / {(df['type'] == 'TV Show').sum():,}")
print(f"  Unique countries  : {df['primary_country'].nunique()}")
print(f"  Unique genres     : {df['genre_list'].explode().nunique()}")
print("\n[DONE] Data cleaning complete.")
