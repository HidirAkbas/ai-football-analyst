from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path("data/football_analyst.db")


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")

        counts = {
            "teams": conn.execute("SELECT COUNT(*) FROM teams").fetchone()[0],
            "matches": conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0],
            "predictions": conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0],
            "model_runs": conn.execute("SELECT COUNT(*) FROM model_runs").fetchone()[0],
        }

        print("=== DATABASE SUMMARY ===")
        for table_name, count in counts.items():
            print(f"{table_name}: {count}")

        print("\n=== LATEST MODEL RUNS ===")
        for row in conn.execute(
            "SELECT id, model_name, accuracy, macro_f1, weighted_f1, trained_on, run_date FROM model_runs ORDER BY id DESC LIMIT 5"
        ):
            print(dict(row))

        print("\n=== LATEST PREDICTIONS ===")
        for row in conn.execute(
            """
            SELECT id, date, league, season, home_team, away_team, model_name,
                   home_win_prob, draw_prob, away_win_prob, predicted_result, prediction_date
            FROM predictions
            ORDER BY id DESC
            LIMIT 5
            """
        ):
            print(dict(row))

        print("\n=== LEAGUE BREAKDOWN ===")
        for row in conn.execute(
            "SELECT league, COUNT(*) AS match_count FROM matches GROUP BY league ORDER BY match_count DESC"
        ):
            print(dict(row))


if __name__ == "__main__":
    main()
