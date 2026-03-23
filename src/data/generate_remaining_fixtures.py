# src/data/generate_remaining_fixtures.py

import os
import datetime as dt
import pandas as pd

MATCHES_PATH = "data/processed/matches_combined.csv"
OUT_PATH = "data/processed/upcoming_fixtures.csv"

SEASON_LABEL = "25/26"
LEAGUES = ["EPL", "LaLiga"]


def main():
    if not os.path.exists(MATCHES_PATH):
        raise FileNotFoundError(f"Missing: {MATCHES_PATH}. Run prepare_data.py first.")

    os.makedirs("data/processed", exist_ok=True)

    df = pd.read_csv(MATCHES_PATH)

    # Parse dates
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True, format="mixed")
    df = df.dropna(subset=["Date"]).copy()
    df["DateOnly"] = df["Date"].dt.date

    # Filter to season + leagues
    df = df[df["Season"].astype(str).eq(SEASON_LABEL)]
    df = df[df["League"].isin(LEAGUES)]

    # Determine "unplayed" fixtures:
    # - missing FTR OR missing goals OR date in the future
    today = dt.date.today()

    # Make sure columns exist
    for c in ["FTR", "FTHG", "FTAG"]:
        if c not in df.columns:
            df[c] = pd.NA

    ftr_missing = df["FTR"].isna() | (~df["FTR"].isin(["H", "D", "A"]))
    goals_missing = df["FTHG"].isna() | df["FTAG"].isna()

    future_date = df["DateOnly"] > today

    remaining = df[ftr_missing | goals_missing | future_date].copy()

    # Output format expected by predict_remaining.py
    out = remaining[["DateOnly", "League", "Season", "HomeTeam", "AwayTeam"]].copy()
    out = out.rename(columns={"DateOnly": "Date"})

    # Ensure clean formatting
    out["Date"] = out["Date"].astype(str)
    out = out.drop_duplicates().sort_values(["League", "Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)

    out.to_csv(OUT_PATH, index=False)

    print(f"✅ Saved remaining fixtures (Season {SEASON_LABEL}) to: {OUT_PATH}")
    print("Today:", today)
    print("Rows saved:", len(out))
    print(out.head(15).to_string(index=False))


if __name__ == "__main__":
    main()