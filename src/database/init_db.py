from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path("data/football_analyst.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


PRAGMAS = [
    "PRAGMA foreign_keys = ON;",
    "PRAGMA journal_mode = WAL;",
    "PRAGMA synchronous = NORMAL;",
]


TEAMS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS teams (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    team_name TEXT NOT NULL,
    league TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(team_name, league)
);
"""


MATCHES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    season TEXT NOT NULL,
    league TEXT NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    home_goals INTEGER,
    away_goals INTEGER,
    result TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (home_team <> away_team),
    CHECK (home_goals IS NULL OR home_goals >= 0),
    CHECK (away_goals IS NULL OR away_goals >= 0),
    CHECK (result IS NULL OR result IN ('H', 'D', 'A')),
    UNIQUE(date, season, league, home_team, away_team)
);
"""


PREDICTIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id INTEGER,
    date TEXT,
    league TEXT,
    season TEXT,
    home_team TEXT,
    away_team TEXT,
    model_name TEXT NOT NULL,
    home_win_prob REAL NOT NULL,
    draw_prob REAL NOT NULL,
    away_win_prob REAL NOT NULL,
    predicted_result TEXT NOT NULL,
    expected_home_goals REAL,
    expected_away_goals REAL,
    expected_total_goals REAL,
    prediction_date TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    notes TEXT,
    FOREIGN KEY (match_id) REFERENCES matches(id) ON DELETE SET NULL,
    CHECK (predicted_result IN ('H', 'D', 'A')),
    CHECK (home_win_prob >= 0 AND home_win_prob <= 1),
    CHECK (draw_prob >= 0 AND draw_prob <= 1),
    CHECK (away_win_prob >= 0 AND away_win_prob <= 1),
    CHECK (
        ABS((COALESCE(home_win_prob, 0) + COALESCE(draw_prob, 0) + COALESCE(away_win_prob, 0)) - 1.0) <= 0.02
    ),
    CHECK (expected_home_goals IS NULL OR expected_home_goals >= 0),
    CHECK (expected_away_goals IS NULL OR expected_away_goals >= 0),
    CHECK (expected_total_goals IS NULL OR expected_total_goals >= 0),
    CHECK (
        expected_total_goals IS NULL
        OR (expected_home_goals IS NULL AND expected_away_goals IS NULL)
        OR ABS(expected_total_goals - (COALESCE(expected_home_goals, 0) + COALESCE(expected_away_goals, 0))) <= 0.05
    ),
    UNIQUE(date, league, season, home_team, away_team, model_name, prediction_date)
);
"""


MODEL_RUNS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS model_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    accuracy REAL,
    macro_f1 REAL,
    weighted_f1 REAL,
    trained_on TEXT,
    run_date TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    notes TEXT,
    CHECK (accuracy IS NULL OR (accuracy >= 0 AND accuracy <= 1)),
    CHECK (macro_f1 IS NULL OR (macro_f1 >= 0 AND macro_f1 <= 1)),
    CHECK (weighted_f1 IS NULL OR (weighted_f1 >= 0 AND weighted_f1 <= 1))
);
"""


INDEX_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_matches_league_season_date ON matches(league, season, date);",
    "CREATE INDEX IF NOT EXISTS idx_matches_teams ON matches(home_team, away_team);",
    "CREATE INDEX IF NOT EXISTS idx_predictions_lookup ON predictions(league, season, home_team, away_team, model_name);",
    "CREATE INDEX IF NOT EXISTS idx_predictions_match_id ON predictions(match_id);",
    "CREATE INDEX IF NOT EXISTS idx_model_runs_model_date ON model_runs(model_name, run_date DESC);",
]


def create_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    for pragma in PRAGMAS:
        conn.execute(pragma)
    return conn


def create_tables(db_path: Path = DB_PATH) -> None:
    with create_connection(db_path) as conn:
        conn.execute(TEAMS_TABLE_SQL)
        conn.execute(MATCHES_TABLE_SQL)
        conn.execute(PREDICTIONS_TABLE_SQL)
        conn.execute(MODEL_RUNS_TABLE_SQL)
        for sql in INDEX_SQL:
            conn.execute(sql)
        conn.commit()
    print(f"Database created successfully at {db_path}")


if __name__ == "__main__":
    create_tables()