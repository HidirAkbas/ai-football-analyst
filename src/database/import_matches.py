import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("data/football_analyst.db")
CSV_PATH = Path("data/processed/features_for_model.csv")


def find_column(df, possible_names, required=True):
    for name in possible_names:
        if name in df.columns:
            return name
    if required:
        raise KeyError(
            f"None of these columns were found: {possible_names}\n"
            f"Available columns are:\n{list(df.columns)}"
        )
    return None


def import_matches(rebuild=False):
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    print("Loaded CSV successfully.")
    print("Available columns:")
    print(list(df.columns))

    date_col = find_column(df, ["Date", "date"])
    season_col = find_column(df, ["Season", "season"])
    league_col = find_column(df, ["League", "league"])
    home_team_col = find_column(df, ["HomeTeam", "home_team"])
    away_team_col = find_column(df, ["AwayTeam", "away_team"])

    home_goals_col = find_column(
        df,
        ["FTHG", "HomeGoals", "home_goals", "home_score", "full_time_home_goals"],
        required=False,
    )
    away_goals_col = find_column(
        df,
        ["FTAG", "AwayGoals", "away_goals", "away_score", "full_time_away_goals"],
        required=False,
    )
    result_col = find_column(
        df,
        ["FTR", "Result", "result", "full_time_result"],
        required=False,
    )

    selected = pd.DataFrame({
        "date": df[date_col],
        "season": df[season_col],
        "league": df[league_col],
        "home_team": df[home_team_col],
        "away_team": df[away_team_col],
        "home_goals": df[home_goals_col] if home_goals_col else None,
        "away_goals": df[away_goals_col] if away_goals_col else None,
        "result": df[result_col] if result_col else None,
    })

    selected = selected.dropna(
        subset=["date", "season", "league", "home_team", "away_team"]
    )

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    if rebuild:
        cursor.execute("DELETE FROM matches")
        conn.commit()

    insert_sql = """
        INSERT INTO matches (
            date, season, league, home_team, away_team,
            home_goals, away_goals, result
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """

    inserted = 0

    for _, row in selected.iterrows():
        cursor.execute(insert_sql, (
            str(row["date"]),
            str(row["season"]),
            str(row["league"]),
            str(row["home_team"]),
            str(row["away_team"]),
            None if pd.isna(row["home_goals"]) else int(row["home_goals"]),
            None if pd.isna(row["away_goals"]) else int(row["away_goals"]),
            None if pd.isna(row["result"]) else str(row["result"]),
        ))
        inserted += 1

    conn.commit()

    cursor.execute("SELECT COUNT(*) FROM matches")
    total = cursor.fetchone()[0]

    conn.close()

    print(f"Inserted {inserted} matches.")
    print(f"Total matches in database: {total}")


if __name__ == "__main__":
    import_matches(rebuild=False)