# src/data/prepare_data.py

import os
import pandas as pd

RAW_DIR = "data/raw"
OUT_FILE = "data/processed/matches_combined.csv"

FILES = [
    ("E0_2324.csv", "EPL", "23/24"),
    ("E0_2425.csv", "EPL", "24/25"),
    ("E0_2526.csv", "EPL", "25/26"),
    ("SP1_2324.csv", "LaLiga", "23/24"),
    ("SP1_2425.csv", "LaLiga", "24/25"),
    ("SP1_2526.csv", "LaLiga", "25/26"),
]

# Keep a small but powerful set of odds columns (common in football-data)
ODDS_COLS = [
    "B365H", "B365D", "B365A",   # Bet365
    "AvgH", "AvgD", "AvgA",      # Average odds
    "PSH", "PSD", "PSA",         # Pinnacle/PS (often present)
]

NEEDED_COLS = [
    "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
    *ODDS_COLS
]


def load_one(filename: str, league: str, season: str) -> pd.DataFrame:
    path = os.path.join(RAW_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing raw file: {path}")

    df = pd.read_csv(path)

    # Ensure all required columns exist (some seasons/files may miss PS* or Avg*)
    for c in NEEDED_COLS:
        if c not in df.columns:
            df[c] = pd.NA

    df = df[NEEDED_COLS].copy()
    df["League"] = league
    df["Season"] = season

    # Parse dates robustly (football-data can vary formats)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce", format="mixed")
    df = df.dropna(subset=["Date"])

    # Keep only valid outcomes
    df = df[df["FTR"].isin(["H", "D", "A"])]

    # Coerce goals to numeric
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce")
    df = df.dropna(subset=["FTHG", "FTAG"])

    # Coerce odds to numeric
    for c in ODDS_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def main():
    os.makedirs("data/processed", exist_ok=True)

    parts = []
    for fn, league, season in FILES:
        parts.append(load_one(fn, league, season))

    combined = pd.concat(parts, ignore_index=True)

    # Sort for consistent downstream feature generation
    combined = combined.sort_values(["League", "Season", "Date"]).reset_index(drop=True)

    combined.to_csv(OUT_FILE, index=False)

    print(f"✅ Saved combined dataset to: {OUT_FILE}")
    print(f"Rows: {len(combined)}")
    print("Leagues:", sorted(combined["League"].unique().tolist()))
    print("Seasons:", sorted(combined["Season"].unique().tolist()))
    print("Columns:", combined.columns.tolist())


if __name__ == "__main__":
    main()