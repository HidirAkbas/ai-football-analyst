from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

DB_PATH = Path("data/football_analyst.db")
ALLOWED_RESULTS = {"H", "D", "A"}
PROBABILITY_TOLERANCE = 0.02


class DatabaseValidationError(ValueError):
    """Raised when invalid data is passed to database helpers."""


def _now_string() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _clean_text(value: Any, field_name: str, required: bool = True) -> Optional[str]:
    if value is None:
        if required:
            raise DatabaseValidationError(f"{field_name} is required")
        return None
    text = str(value).strip()
    if required and not text:
        raise DatabaseValidationError(f"{field_name} cannot be empty")
    return text or None


def _normalise_league(league: str) -> str:
    cleaned = _clean_text(league, "league")
    upper = cleaned.upper().replace(" ", "").replace("-", "").replace("_", "")
    if upper == "EPL":
        return "EPL"
    if upper == "LALIGA":
        return "LaLiga"
    raise DatabaseValidationError("league must be one of: EPL, LaLiga")


def _validate_probability(value: Any, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise DatabaseValidationError(f"{field_name} must be numeric") from exc
    if not 0.0 <= number <= 1.0:
        raise DatabaseValidationError(f"{field_name} must be between 0 and 1")
    return round(number, 6)


def _validate_metric(value: Any, field_name: str) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise DatabaseValidationError(f"{field_name} must be numeric") from exc
    if not 0.0 <= number <= 1.0:
        raise DatabaseValidationError(f"{field_name} must be between 0 and 1")
    return round(number, 6)


def _validate_non_negative(value: Any, field_name: str) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise DatabaseValidationError(f"{field_name} must be numeric") from exc
    if number < 0:
        raise DatabaseValidationError(f"{field_name} must be non-negative")
    return round(number, 6)


def _validate_result(value: str) -> str:
    cleaned = _clean_text(value, "predicted_result")
    upper = cleaned.upper()
    if upper not in ALLOWED_RESULTS:
        raise DatabaseValidationError("predicted_result must be one of: H, D, A")
    return upper


def _validate_probabilities(
    home_win_prob: Any,
    draw_prob: Any,
    away_win_prob: Any,
) -> tuple[float, float, float]:
    p_home = _validate_probability(home_win_prob, "home_win_prob")
    p_draw = _validate_probability(draw_prob, "draw_prob")
    p_away = _validate_probability(away_win_prob, "away_win_prob")
    total = p_home + p_draw + p_away

    if abs(total - 1.0) > PROBABILITY_TOLERANCE:
        raise DatabaseValidationError(
            f"Probabilities must sum to 1.0 (±{PROBABILITY_TOLERANCE}). Current total: {total:.6f}"
        )

    return p_home, p_draw, p_away


def _validate_expected_goals(
    expected_home_goals: Any,
    expected_away_goals: Any,
    expected_total_goals: Any,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    ehg = _validate_non_negative(expected_home_goals, "expected_home_goals")
    eag = _validate_non_negative(expected_away_goals, "expected_away_goals")
    etg = _validate_non_negative(expected_total_goals, "expected_total_goals")

    if etg is None and ehg is not None and eag is not None:
        etg = round(ehg + eag, 6)
    elif etg is not None and ehg is not None and eag is not None:
        if abs(etg - (ehg + eag)) > 0.05:
            raise DatabaseValidationError(
                "expected_total_goals must approximately equal "
                "expected_home_goals + expected_away_goals"
            )

    return ehg, eag, etg


def _match_exists(conn: sqlite3.Connection, match_id: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM matches WHERE id = ? LIMIT 1",
        (match_id,),
    ).fetchone()
    return row is not None


def find_match_id(
    date: str,
    league: str,
    season: str,
    home_team: str,
    away_team: str,
    db_path: Path = DB_PATH,
) -> Optional[int]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id
            FROM matches
            WHERE date = ? AND league = ? AND season = ? AND home_team = ? AND away_team = ?
            LIMIT 1
            """,
            (date, _normalise_league(league), season, home_team, away_team),
        ).fetchone()
        return None if row is None else int(row["id"])


def insert_model_run(
    model_name: str,
    accuracy: Any = None,
    macro_f1: Any = None,
    weighted_f1: Any = None,
    trained_on: Optional[str] = None,
    notes: Optional[str] = None,
    run_date: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> int:
    model_name = _clean_text(model_name, "model_name")
    trained_on = _clean_text(trained_on, "trained_on", required=False)
    notes = _clean_text(notes, "notes", required=False)
    accuracy = _validate_metric(accuracy, "accuracy")
    macro_f1 = _validate_metric(macro_f1, "macro_f1")
    weighted_f1 = _validate_metric(weighted_f1, "weighted_f1")
    run_date = _clean_text(run_date, "run_date", required=False) or _now_string()

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO model_runs (
                model_name,
                accuracy,
                macro_f1,
                weighted_f1,
                trained_on,
                run_date,
                notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (model_name, accuracy, macro_f1, weighted_f1, trained_on, run_date, notes),
        )
        conn.commit()
        return int(cursor.lastrowid)


def insert_prediction(
    date: str,
    league: str,
    season: str,
    home_team: str,
    away_team: str,
    model_name: str,
    home_win_prob: Any,
    draw_prob: Any,
    away_win_prob: Any,
    predicted_result: str,
    expected_home_goals: Any = None,
    expected_away_goals: Any = None,
    expected_total_goals: Any = None,
    match_id: Optional[int] = None,
    prediction_date: Optional[str] = None,
    upsert: bool = True,
    db_path: Path = DB_PATH,
) -> int:
    date = _clean_text(date, "date")
    league = _normalise_league(league)
    season = _clean_text(season, "season")
    home_team = _clean_text(home_team, "home_team")
    away_team = _clean_text(away_team, "away_team")
    model_name = _clean_text(model_name, "model_name")
    prediction_date = _clean_text(prediction_date, "prediction_date", required=False) or _now_string()

    if home_team == away_team:
        raise DatabaseValidationError("home_team and away_team must be different")

    p_home, p_draw, p_away = _validate_probabilities(home_win_prob, draw_prob, away_win_prob)
    predicted_result = _validate_result(predicted_result)
    ehg, eag, etg = _validate_expected_goals(
        expected_home_goals,
        expected_away_goals,
        expected_total_goals,
    )

    with get_connection(db_path) as conn:
        if match_id is not None:
            match_id = int(match_id)
            if not _match_exists(conn, match_id):
                raise DatabaseValidationError(f"match_id {match_id} does not exist in matches table")
        else:
            row = conn.execute(
                """
                SELECT id
                FROM matches
                WHERE date = ? AND league = ? AND season = ? AND home_team = ? AND away_team = ?
                LIMIT 1
                """,
                (date, league, season, home_team, away_team),
            ).fetchone()
            match_id = None if row is None else int(row["id"])

        existing = conn.execute(
            """
            SELECT id
            FROM predictions
            WHERE date = ? AND league = ? AND season = ?
              AND home_team = ? AND away_team = ?
              AND model_name = ? AND prediction_date = ?
            LIMIT 1
            """,
            (date, league, season, home_team, away_team, model_name, prediction_date),
        ).fetchone()

        if existing is not None:
            if not upsert:
                raise DatabaseValidationError(
                    "Prediction already exists for this fixture/model/prediction_date"
                )

            prediction_id = int(existing["id"])
            conn.execute(
                """
                UPDATE predictions
                SET match_id = ?,
                    home_win_prob = ?,
                    draw_prob = ?,
                    away_win_prob = ?,
                    predicted_result = ?,
                    expected_home_goals = ?,
                    expected_away_goals = ?,
                    expected_total_goals = ?
                WHERE id = ?
                """,
                (
                    match_id,
                    p_home,
                    p_draw,
                    p_away,
                    predicted_result,
                    ehg,
                    eag,
                    etg,
                    prediction_id,
                ),
            )
            conn.commit()
            return prediction_id

        cursor = conn.execute(
            """
            INSERT INTO predictions (
                match_id,
                date,
                league,
                season,
                home_team,
                away_team,
                model_name,
                home_win_prob,
                draw_prob,
                away_win_prob,
                predicted_result,
                expected_home_goals,
                expected_away_goals,
                expected_total_goals,
                prediction_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                match_id,
                date,
                league,
                season,
                home_team,
                away_team,
                model_name,
                p_home,
                p_draw,
                p_away,
                predicted_result,
                ehg,
                eag,
                etg,
                prediction_date,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def fetch_prediction_by_id(
    prediction_id: int,
    db_path: Path = DB_PATH,
) -> Optional[dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ?",
            (prediction_id,),
        ).fetchone()
        return None if row is None else dict(row)


def fetch_predictions_for_fixture(
    date: str,
    league: str,
    season: str,
    home_team: str,
    away_team: str,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM predictions
            WHERE date = ? AND league = ? AND season = ? AND home_team = ? AND away_team = ?
            ORDER BY prediction_date DESC, id DESC
            """,
            (date, _normalise_league(league), season, home_team, away_team),
        ).fetchall()
        return [dict(row) for row in rows]


def fetch_latest_model_runs(
    model_name: Optional[str] = None,
    limit: int = 10,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    limit = int(limit)
    if limit <= 0:
        raise DatabaseValidationError("limit must be a positive integer")

    with get_connection(db_path) as conn:
        if model_name:
            rows = conn.execute(
                """
                SELECT *
                FROM model_runs
                WHERE model_name = ?
                ORDER BY run_date DESC, id DESC
                LIMIT ?
                """,
                (_clean_text(model_name, "model_name"), limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT *
                FROM model_runs
                ORDER BY run_date DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]


def fetch_match_predictions_joined(
    limit: int = 20,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    limit = int(limit)
    if limit <= 0:
        raise DatabaseValidationError("limit must be a positive integer")

    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                p.id AS prediction_id,
                p.model_name,
                p.predicted_result,
                p.home_win_prob,
                p.draw_prob,
                p.away_win_prob,
                p.expected_home_goals,
                p.expected_away_goals,
                p.expected_total_goals,
                p.prediction_date,
                m.id AS match_id,
                m.date,
                m.league,
                m.season,
                m.home_team,
                m.away_team,
                m.home_goals,
                m.away_goals,
                m.result
            FROM predictions p
            LEFT JOIN matches m ON p.match_id = m.id
            ORDER BY p.prediction_date DESC, p.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]