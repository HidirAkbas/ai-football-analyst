import pandas as pd
import numpy as np
import math
import sqlite3
from pathlib import Path
from datetime import datetime

# -----------------------------
# PATHS
# -----------------------------
DATA_PATH = "data/processed/matches_combined.csv"
FIXTURES_PATH = "data/processed/upcoming_fixtures.csv"
OUTPUT_PATH = "predictions_remaining.csv"
DB_PATH = "data/football_analyst.db"

# -----------------------------
# TEAM NAME NORMALISATION
# Add mappings only when you see mismatches in your CSVs
# -----------------------------
TEAM_NAME_MAP = {
    "EPL": {
        "AFC Bournemouth": "Bournemouth",
        "Brighton & Hove Albion": "Brighton",
        "Newcastle United": "Newcastle",
        "West Ham United": "West Ham",
        "Wolverhampton Wanderers": "Wolves",
        "Tottenham Hotspur": "Tottenham",
        "Spurs": "Tottenham",
    },
    "LaLiga": {
        "Atlético de Madrid": "Atletico Madrid",
        "Real Madrid CF": "Real Madrid",
        "FC Barcelona": "Barcelona",
    }
}


def fix_team_name(league: str, name: str) -> str:
    if not isinstance(name, str):
        return name
    name = name.strip().replace(" FC", "")
    return TEAM_NAME_MAP.get(league, {}).get(name, name)


# -----------------------------
# DATABASE HELPERS
# -----------------------------
def get_connection():
    db_file = Path(DB_PATH)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_file)


def ensure_predictions_table():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id INTEGER,
            model_name TEXT NOT NULL,
            home_win_prob REAL,
            draw_prob REAL,
            away_win_prob REAL,
            predicted_result TEXT,
            prediction_date TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def clear_existing_poisson_predictions():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM predictions
        WHERE model_name = ?
    """, ("poisson_model",))

    conn.commit()
    conn.close()


def save_prediction_to_db(p_home, p_draw, p_away, pred):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions (
            match_id,
            model_name,
            home_win_prob,
            draw_prob,
            away_win_prob,
            predicted_result,
            prediction_date
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        None,
        "poisson_model",
        float(p_home),
        float(p_draw),
        float(p_away),
        pred,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


# -----------------------------
# POISSON HELPERS
# -----------------------------
def poisson_pmf(lam: float, k: int) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def poisson_matrix(lam_home: float, lam_away: float, max_goals: int = 10) -> np.ndarray:
    m = np.zeros((max_goals, max_goals))
    for i in range(max_goals):
        p_i = poisson_pmf(lam_home, i)
        for j in range(max_goals):
            m[i, j] = p_i * poisson_pmf(lam_away, j)
    return m


# -----------------------------
# EXPECTED GOALS (table-style strengths)
# If team history missing -> neutral strengths (NOT zero!)
# -----------------------------
def expected_goals_from_table(
    matches: pd.DataFrame,
    league: str,
    season: str,
    cutoff_date: pd.Timestamp,
    home: str,
    away: str
) -> tuple[float, float, float]:

    league_hist = matches[
        (matches["League"] == league) &
        (matches["Season"] == season) &
        (matches["Date"] < cutoff_date)
    ]

    # If no history at all, use generic defaults
    if league_hist.empty:
        ehg, eag = 1.35, 1.05
        return ehg, eag, ehg + eag

    league_home_avg = float(league_hist["FTHG"].mean())
    league_away_avg = float(league_hist["FTAG"].mean())

    # safety floors
    league_home_avg = max(league_home_avg, 0.6)
    league_away_avg = max(league_away_avg, 0.5)

    def team_for_against(team: str):
        tm = league_hist[
            (league_hist["HomeTeam"] == team) | (league_hist["AwayTeam"] == team)
        ]
        if tm.empty:
            return None

        gf, ga = [], []
        for _, r in tm.iterrows():
            if r["HomeTeam"] == team:
                gf.append(r["FTHG"])
                ga.append(r["FTAG"])
            else:
                gf.append(r["FTAG"])
                ga.append(r["FTHG"])

        return float(np.mean(gf)), float(np.mean(ga))

    home_stats = team_for_against(home)
    away_stats = team_for_against(away)

    # Neutral fallback when missing team history
    if home_stats is None:
        home_att, home_def = 1.0, 1.0
    else:
        home_gf_pg, home_ga_pg = home_stats
        home_att = home_gf_pg / max(league_home_avg, 0.01)
        home_def = home_ga_pg / max(league_away_avg, 0.01)

    if away_stats is None:
        away_att, away_def = 1.0, 1.0
    else:
        away_gf_pg, away_ga_pg = away_stats
        away_att = away_gf_pg / max(league_away_avg, 0.01)
        away_def = away_ga_pg / max(league_home_avg, 0.01)

    ehg = league_home_avg * home_att * away_def
    eag = league_away_avg * away_att * home_def

    # realistic clipping
    ehg = float(max(0.4, min(ehg, 4.5)))
    eag = float(max(0.3, min(eag, 4.5)))

    return ehg, eag, ehg + eag


# -----------------------------
# MAIN
# -----------------------------
def main():
    print("Loading data...")

    if not Path(DATA_PATH).exists():
        raise FileNotFoundError(f"Missing historical data file: {DATA_PATH}")

    if not Path(FIXTURES_PATH).exists():
        raise FileNotFoundError(f"Missing fixtures file: {FIXTURES_PATH}")

    ensure_predictions_table()

    matches = pd.read_csv(DATA_PATH)
    fixtures = pd.read_csv(FIXTURES_PATH)

    matches["Date"] = pd.to_datetime(matches["Date"], errors="coerce")
    fixtures["Date"] = pd.to_datetime(fixtures["Date"], errors="coerce")

    matches["FTHG"] = pd.to_numeric(matches["FTHG"], errors="coerce")
    matches["FTAG"] = pd.to_numeric(matches["FTAG"], errors="coerce")

    matches = matches.dropna(
        subset=["Date", "League", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    ).copy()
    fixtures = fixtures.dropna(
        subset=["Date", "League", "Season", "HomeTeam", "AwayTeam"]
    ).copy()

    # normalise names in both datasets
    matches["HomeTeam"] = matches.apply(
        lambda r: fix_team_name(r["League"], r["HomeTeam"]), axis=1
    )
    matches["AwayTeam"] = matches.apply(
        lambda r: fix_team_name(r["League"], r["AwayTeam"]), axis=1
    )
    fixtures["HomeTeam"] = fixtures.apply(
        lambda r: fix_team_name(r["League"], r["HomeTeam"]), axis=1
    )
    fixtures["AwayTeam"] = fixtures.apply(
        lambda r: fix_team_name(r["League"], r["AwayTeam"]), axis=1
    )

    fixtures = fixtures.sort_values(["Date", "League", "Season", "HomeTeam", "AwayTeam"]).reset_index(drop=True)

    # optional: remove previous poisson predictions before inserting fresh ones
    clear_existing_poisson_predictions()

    results = []

    for _, row in fixtures.iterrows():
        league = row["League"]
        season = row["Season"]
        date = row["Date"]
        home = row["HomeTeam"]
        away = row["AwayTeam"]

        ehg, eag, etg = expected_goals_from_table(matches, league, season, date, home, away)
        mat = poisson_matrix(ehg, eag, max_goals=10)

        # p_home = sum(i>j), p_draw = sum(i==j), p_away = sum(i<j)
        p_home = float(np.sum(np.tril(mat, -1)))
        p_draw = float(np.sum(np.diag(mat)))
        p_away = float(np.sum(np.triu(mat, 1)))

        # normalise in case tiny probability mass is lost beyond max_goals cutoff
        total_prob = p_home + p_draw + p_away
        if total_prob > 0:
            p_home /= total_prob
            p_draw /= total_prob
            p_away /= total_prob

        # FINAL DECISION: purely model-driven argmax
        pred = ["H", "D", "A"][int(np.argmax([p_home, p_draw, p_away]))]

        results.append({
            "Date": date,
            "League": league,
            "Season": season,
            "HomeTeam": home,
            "AwayTeam": away,
            "prediction": pred,
            "p_home": p_home,
            "p_draw": p_draw,
            "p_away": p_away,
            "expected_home_goals": ehg,
            "expected_away_goals": eag,
            "expected_total_goals": etg
        })

        save_prediction_to_db(
            p_home=p_home,
            p_draw=p_draw,
            p_away=p_away,
            pred=pred
        )

    out = pd.DataFrame(results)
    out.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved CSV: {OUTPUT_PATH}")
    print("Saved predictions to database table: predictions")

    if not out.empty:
        print("\nPrediction distribution:")
        print(out["prediction"].value_counts(dropna=False))
    else:
        print("\nNo fixtures were predicted.")

    # sanity check: how many still clipped at the floor
    if not out.empty:
        low_h = (out["expected_home_goals"] <= 0.41).sum()
        low_a = (out["expected_away_goals"] <= 0.31).sum()
        if low_h or low_a:
            print(
                f"\nWARNING: {low_h} home / {low_a} away fixtures are at the xG floor. "
                "Add team name mappings if needed."
            )

        print("\nSample predictions:")
        print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()