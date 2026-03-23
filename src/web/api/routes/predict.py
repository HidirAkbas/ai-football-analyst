from __future__ import annotations

import os
import unicodedata
from datetime import datetime
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from src.web.api.service.predictor import Predictor
from src.web.api.service.feature_store import FeatureStore
from src.web.api.service.nlg import (
    generate_explanation,
    build_key_factors,
    prediction_label,
    confidence_label,
)
from src.database.db_utils import insert_prediction, DatabaseValidationError

router = APIRouter(prefix="/api/v1/predict", tags=["predict"])

DEFAULT_BUNDLE_PATH = os.getenv("MODEL_BUNDLE_PATH", "models/best_model.pkl")
DEFAULT_FEATURES_CSV = os.getenv("FEATURES_CSV_PATH", "data/processed/features_for_model.csv")
DEFAULT_FIXTURES_CSV = os.getenv(
    "FULL_SEASON_FIXTURES_CSV",
    "data/processed/full_season_fixtures_2025_football_data.csv",
)
DEFAULT_REMAINING_PREDICTIONS_CSV = os.getenv(
    "REMAINING_PREDICTIONS_CSV",
    "data/processed/predictions_remaining_confirmed.csv",
)

ALLOWED_LEAGUES = set(os.getenv("ALLOWED_LEAGUES", "EPL,LaLiga").split(","))
ALLOWED_SEASONS = set(os.getenv("ALLOWED_SEASONS", "23/24,24/25,25/26").split(","))
DEFAULT_ACTIVE_SEASON = os.getenv("ACTIVE_SEASON", "25/26")

PROB_SUM_TOL = float(os.getenv("PROB_SUM_TOL", "0.02"))
AUTO_NORMALIZE_PROBS = os.getenv("AUTO_NORMALIZE_PROBS", "true").lower() in {
    "1",
    "true",
    "yes",
}

CSV_SOURCE_NAME = "predictions_remaining_confirmed.csv"

TEAM_ALIASES = {
    # EPL
    "man utd": "manchester united",
    "man united": "manchester united",
    "manchester united fc": "manchester united",
    "man city": "manchester city",
    "manchester city fc": "manchester city",
    "wolves": "wolverhampton wanderers",
    "spurs": "tottenham",
    "tottenham hotspur": "tottenham",
    "newcastle": "newcastle united",
    "newcastle united fc": "newcastle united",
    "west ham": "west ham united",
    "west ham united fc": "west ham united",
    "brighton": "brighton and hove albion",
    "brighton and hove albion": "brighton and hove albion",
    "brighton & hove albion": "brighton and hove albion",
    "nottingham forest fc": "nottingham forest",
    "fulham fc": "fulham",
    "arsenal fc": "arsenal",
    "chelsea fc": "chelsea",
    "liverpool fc": "liverpool",
    "everton fc": "everton",
    "burnley fc": "burnley",
    "leeds united": "leeds",
    "sunderland afc": "sunderland",
    "afc bournemouth": "bournemouth",
    "bournemouth fc": "bournemouth",

    # La Liga
    "real madrid cf": "real madrid",
    "fc barcelona": "barcelona",
    "barcelona fc": "barcelona",
    "atletico madrid": "atletico madrid",
    "atletico de madrid": "atletico madrid",
    "club atletico de madrid": "atletico madrid",
    "real sociedad": "real sociedad",
    "real sociedad de futbol": "real sociedad",
    "real sociedad de futbol s.a.d.": "real sociedad",
    "ca osasuna": "osasuna",
    "club atletico osasuna": "osasuna",
    "osasuna": "osasuna",
    "athletic club": "athletic bilbao",
    "athletic club bilbao": "athletic bilbao",
    "rcd mallorca": "mallorca",
    "real betis balompie": "real betis",
    "real sociedad de futbol sad": "real sociedad",
    "villarreal cf": "villarreal",
    "sevilla fc": "sevilla",
    "valencia cf": "valencia",
    "getafe cf": "getafe",
    "rc celta": "celta vigo",
    "celta de vigo": "celta vigo",
    "deportivo alaves": "alaves",
    "cd leganes": "leganes",
    "rayo vallecano de madrid": "rayo vallecano",
    "rcd espanyol de barcelona": "espanyol",
    "girona fc": "girona",
    "ud las palmas": "las palmas",
}


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor(bundle_path=DEFAULT_BUNDLE_PATH)


@lru_cache(maxsize=1)
def get_feature_store() -> FeatureStore:
    return FeatureStore(features_csv=DEFAULT_FEATURES_CSV)


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        if isinstance(value, str) and value.strip() == "":
            return default
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _safe_int(value: Any, default: int | None = None) -> int | None:
    if value is None:
        return default
    try:
        if isinstance(value, str) and value.strip() == "":
            return default
        if pd.isna(value):
            return default
        return int(float(value))
    except Exception:
        return default


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _parse_date(value: Any) -> datetime | None:
    if value is None:
        return None
    text = _clean_str(value)
    if not text:
        return None
    try:
        dt = pd.to_datetime(text, errors="coerce", utc=False)
        if pd.isna(dt):
            return None
        if hasattr(dt, "to_pydatetime"):
            return dt.to_pydatetime()
        return dt
    except Exception:
        return None


def _season_matches(value: Any, requested_season: str) -> bool:
    text = _clean_str(value)
    if text == requested_season:
        return True
    if requested_season == "25/26" and text in {"2025", "2025/2026", "2025-26"}:
        return True
    return False


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def _find_first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _rename_prediction_csv_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    rename_map = {}
    for col in df.columns:
        key = _clean_str(col).lower()

        if key in {"league", "division"}:
            rename_map[col] = "League"
        elif key in {"season"}:
            rename_map[col] = "Season"
        elif key in {"date", "match_date", "fixture_date"}:
            rename_map[col] = "Date"
        elif key in {"hometeam", "home_team", "home"}:
            rename_map[col] = "HomeTeam"
        elif key in {"awayteam", "away_team", "away"}:
            rename_map[col] = "AwayTeam"
        elif key in {"prediction", "pred", "predictedresult", "predicted_result"}:
            rename_map[col] = "prediction"
        elif key in {"p_home", "home_prob", "homewinprob", "home_win_prob"}:
            rename_map[col] = "p_home"
        elif key in {"p_draw", "draw_prob", "drawprob"}:
            rename_map[col] = "p_draw"
        elif key in {"p_away", "away_prob", "awaywinprob", "away_win_prob"}:
            rename_map[col] = "p_away"
        elif key in {"ai_analysis", "explanation", "analysis"}:
            rename_map[col] = "ai_analysis"
        elif key in {"expected_home_goals"}:
            rename_map[col] = "expected_home_goals"
        elif key in {"expected_away_goals"}:
            rename_map[col] = "expected_away_goals"
        elif key in {"expected_total_goals"}:
            rename_map[col] = "expected_total_goals"
        elif key in {"elo_diff"}:
            rename_map[col] = "elo_diff"
        elif key in {"home_last5_points"}:
            rename_map[col] = "home_last5_points"
        elif key in {"away_last5_points"}:
            rename_map[col] = "away_last5_points"
        elif key in {"venue_ppg_diff"}:
            rename_map[col] = "venue_ppg_diff"

    return df.rename(columns=rename_map)


def _canonical_team_name(value: Any) -> str:
    name = _clean_str(value).lower()
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    name = name.replace("&", "and")

    for token in [
        " football club",
        " futbol club",
        " futbol",
        " fc",
        " cf",
        " afc",
        " c.f.",
        " f.c.",
        " s.a.d.",
        " sad",
    ]:
        name = name.replace(token, "")

    name = " ".join(name.split())
    return TEAM_ALIASES.get(name, name)


def _prediction_code_to_label(pred: str, home_team: str, away_team: str) -> str:
    pred = _clean_str(pred).upper()
    if pred == "H":
        return f"{home_team} Win"
    if pred == "A":
        return f"{away_team} Win"
    return "Draw"


DEFAULT_MONTE_CARLO_SIMULATIONS = int(os.getenv("MONTE_CARLO_SIMULATIONS", "10000"))


def _build_top_scorelines(
    expected_home_goals: float,
    expected_away_goals: float,
    simulations: int,
) -> list[dict[str, Any]]:
    home_lambda = max(float(expected_home_goals or 0.0), 0.05)
    away_lambda = max(float(expected_away_goals or 0.0), 0.05)

    home_scores = np.random.poisson(home_lambda, size=simulations)
    away_scores = np.random.poisson(away_lambda, size=simulations)

    capped_home = np.clip(home_scores, 0, 7)
    capped_away = np.clip(away_scores, 0, 7)

    score_df = pd.DataFrame({
        "score": [f"{h}-{a}" for h, a in zip(capped_home, capped_away)],
    })

    counts = (
        score_df["score"]
        .value_counts()
        .head(5)
        .to_dict()
    )

    return [
        {
            "score": score,
            "count": int(count),
            "pct": round((int(count) / simulations) * 100, 1),
        }
        for score, count in counts.items()
    ]


def monte_carlo_simulation(
    home_prob: float,
    draw_prob: float,
    away_prob: float,
    expected_home_goals: float | None = None,
    expected_away_goals: float | None = None,
    simulations: int = DEFAULT_MONTE_CARLO_SIMULATIONS,
) -> dict[str, Any]:
    probs = np.array([
        max(float(home_prob or 0.0), 0.0),
        max(float(draw_prob or 0.0), 0.0),
        max(float(away_prob or 0.0), 0.0),
    ], dtype=float)

    total = probs.sum()
    if total <= 0:
        probs = np.array([1 / 3, 1 / 3, 1 / 3], dtype=float)
    else:
        probs = probs / total

    outcomes = np.random.choice(
        ["home", "draw", "away"],
        size=simulations,
        p=probs,
    )

    home_wins = int(np.sum(outcomes == "home"))
    draws = int(np.sum(outcomes == "draw"))
    away_wins = int(np.sum(outcomes == "away"))

    top_scorelines = []
    if expected_home_goals is not None and expected_away_goals is not None:
        top_scorelines = _build_top_scorelines(
            expected_home_goals=float(expected_home_goals),
            expected_away_goals=float(expected_away_goals),
            simulations=simulations,
        )

    return {
        "simulations": int(simulations),
        "home_win_sim": home_wins,
        "draw_sim": draws,
        "away_win_sim": away_wins,
        "home_win_pct": round((home_wins / simulations) * 100, 1),
        "draw_pct": round((draws / simulations) * 100, 1),
        "away_win_pct": round((away_wins / simulations) * 100, 1),
        "top_scorelines": top_scorelines,
    }


def _save_prediction_to_db(
    *,
    date: str | None,
    league: str,
    season: str,
    home_team: str,
    away_team: str,
    model_name: str,
    probs: dict[str, float],
    pred: str,
    expected_home_goals: float | None = None,
    expected_away_goals: float | None = None,
    expected_total_goals: float | None = None,
) -> int | None:
    safe_date = _clean_str(date) or datetime.now().strftime("%Y-%m-%d")

    try:
        prediction_id = insert_prediction(
            date=safe_date,
            league=league,
            season=season,
            home_team=home_team,
            away_team=away_team,
            model_name=model_name,
            home_win_prob=float(probs.get("H", 0.0)),
            draw_prob=float(probs.get("D", 0.0)),
            away_win_prob=float(probs.get("A", 0.0)),
            predicted_result=pred,
            expected_home_goals=expected_home_goals,
            expected_away_goals=expected_away_goals,
            expected_total_goals=expected_total_goals,
            upsert=True,
        )
        return prediction_id
    except DatabaseValidationError as exc:
        print(f"[DB] Prediction validation error: {exc}")
        return None
    except Exception as exc:
        print(f"[DB] Failed to save prediction: {exc}")
        return None


def load_remaining_predictions_df() -> pd.DataFrame:
    if not os.path.exists(DEFAULT_REMAINING_PREDICTIONS_CSV):
        return pd.DataFrame()

    try:
        df = pd.read_csv(DEFAULT_REMAINING_PREDICTIONS_CSV)
    except Exception:
        return pd.DataFrame()

    df = _rename_prediction_csv_columns(df)

    if "League" in df.columns:
        df["League"] = df["League"].replace(
            {
                "Premier League": "EPL",
                "La Liga": "LaLiga",
                "PL": "EPL",
                "PD": "LaLiga",
            }
        )

    for col in ["HomeTeam", "AwayTeam", "League", "Season", "prediction", "ai_analysis"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    numeric_cols = [
        "p_home",
        "p_draw",
        "p_away",
        "expected_home_goals",
        "expected_away_goals",
        "expected_total_goals",
        "elo_diff",
        "home_last5_points",
        "away_last5_points",
        "venue_ppg_diff",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "HomeTeam" not in df.columns or "AwayTeam" not in df.columns:
        return pd.DataFrame()

    df["home_key"] = df["HomeTeam"].apply(_canonical_team_name)
    df["away_key"] = df["AwayTeam"].apply(_canonical_team_name)

    if "Date" in df.columns:
        df["_parsed_date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.sort_values("_parsed_date", na_position="last")
    else:
        df["_parsed_date"] = pd.NaT

    return df.reset_index(drop=True)


def _find_prediction_row_from_csv(
    league: str,
    season: str,
    home_team: str,
    away_team: str,
) -> pd.Series | None:
    df = load_remaining_predictions_df()
    if df.empty:
        return None

    home_key = _canonical_team_name(home_team)
    away_key = _canonical_team_name(away_team)

    match_df = df[
        (df["League"].astype(str).str.strip() == league)
        & (df["Season"].apply(lambda x: _season_matches(x, season)))
        & (df["home_key"] == home_key)
        & (df["away_key"] == away_key)
    ].copy()

    if match_df.empty:
        return None

    if "_parsed_date" in match_df.columns:
        match_df = match_df.sort_values("_parsed_date", na_position="last")

    return match_df.iloc[-1]


def _row_to_csv_prediction_response(
    row: pd.Series,
    requested_home: str | None = None,
    requested_away: str | None = None,
) -> dict[str, Any]:
    csv_home = _clean_str(row.get("HomeTeam"))
    csv_away = _clean_str(row.get("AwayTeam"))

    home_team = requested_home or csv_home
    away_team = requested_away or csv_away

    pred = _clean_str(row.get("prediction")).upper()
    probs = {
        "H": _safe_float(row.get("p_home"), 0.0),
        "D": _safe_float(row.get("p_draw"), 0.0),
        "A": _safe_float(row.get("p_away"), 0.0),
    }
    top_prob = max(probs.values()) if probs else 0.0

    used_features = {
        "elo_diff": _safe_float(row.get("elo_diff"), 0.0),
        "home_last5_points": _safe_float(row.get("home_last5_points"), 0.0),
        "away_last5_points": _safe_float(row.get("away_last5_points"), 0.0),
        "venue_ppg_diff": _safe_float(row.get("venue_ppg_diff"), 0.0),
        "expected_home_goals": _safe_float(row.get("expected_home_goals"), 0.0),
        "expected_away_goals": _safe_float(row.get("expected_away_goals"), 0.0),
        "expected_total_goals": _safe_float(row.get("expected_total_goals"), 0.0),
    }

    explanation = _clean_str(row.get("ai_analysis"))
    if not explanation:
        explanation = (
            f"The stored CSV prediction favours "
            f"{_prediction_code_to_label(pred, home_team, away_team)} "
            f"based on the saved probabilities."
        )

    prediction_id = None
    monte_carlo = monte_carlo_simulation(
        home_prob=probs.get("H", 0.0),
        draw_prob=probs.get("D", 0.0),
        away_prob=probs.get("A", 0.0),
        expected_home_goals=used_features.get("expected_home_goals"),
        expected_away_goals=used_features.get("expected_away_goals"),
    )

    return {
        "match_status": "upcoming",
        "league": _clean_str(row.get("League")),
        "season": _clean_str(row.get("Season")),
        "home_team": home_team,
        "away_team": away_team,
        "match_date": _clean_str(row.get("Date")),
        "pred": pred,
        "pred_label": _prediction_code_to_label(pred, home_team, away_team),
        "confidence": confidence_label(top_prob),
        "probs": probs,
        "model": CSV_SOURCE_NAME,
        "explanation": explanation,
        "key_factors": build_key_factors(
            pred=pred,
            home_team=home_team,
            away_team=away_team,
            used_features=used_features,
        ),
        "used_features": used_features,
        "source": CSV_SOURCE_NAME,
        "csv_home_team": csv_home,
        "csv_away_team": csv_away,
        "saved_prediction_id": prediction_id,
        "monte_carlo": monte_carlo,
    }


def _load_fixture_dataframe() -> pd.DataFrame:
    if os.path.exists(DEFAULT_FIXTURES_CSV):
        df = pd.read_csv(DEFAULT_FIXTURES_CSV)
    else:
        feature_store = get_feature_store()
        df = feature_store.df.copy()

    if "League" in df.columns:
        df["League"] = df["League"].replace(
            {
                "Premier League": "EPL",
                "La Liga": "LaLiga",
                "PL": "EPL",
                "PD": "LaLiga",
            }
        )

    return df


def _detect_columns(df: pd.DataFrame, feature_store: FeatureStore) -> dict[str, str | None]:
    return {
        "league": feature_store.col_league if feature_store.col_league in df.columns else _find_first_existing_column(df, ["League", "league"]),
        "season": _find_first_existing_column(df, ["Season", "season"]),
        "home": feature_store.col_home if feature_store.col_home in df.columns else _find_first_existing_column(df, ["HomeTeam", "home_team", "Home"]),
        "away": feature_store.col_away if feature_store.col_away in df.columns else _find_first_existing_column(df, ["AwayTeam", "away_team", "Away"]),
        "date": _find_first_existing_column(df, ["date", "Date", "match_date", "fixture_date"]),
        "home_goals": _find_first_existing_column(df, ["FTHG", "home_goals", "HomeGoals", "home_score"]),
        "away_goals": _find_first_existing_column(df, ["FTAG", "away_goals", "AwayGoals", "away_score"]),
        "result": _find_first_existing_column(df, ["FTR", "result", "full_time_result"]),
        "status": _find_first_existing_column(df, ["status", "Status"]),
        "played_flag": _find_first_existing_column(df, ["played", "is_played", "Played"]),
        "home_xg": _find_first_existing_column(df, ["home_xg", "xg_home", "HomeXG", "homeXG", "hxg"]),
        "away_xg": _find_first_existing_column(df, ["away_xg", "xg_away", "AwayXG", "awayXG", "axg"]),
    }


def _row_is_played(row: pd.Series, cols: dict[str, str | None]) -> bool:
    played_flag_col = cols["played_flag"]
    if played_flag_col:
        raw = row.get(played_flag_col)
        if isinstance(raw, bool):
            return raw
        text = _clean_str(raw).lower()
        if text in {"true", "1", "yes", "played", "complete", "completed", "finished"}:
            return True

    status_col = cols["status"]
    if status_col:
        status = _clean_str(row.get(status_col)).lower()
        if status in {"finished", "complete", "completed", "ft", "full-time"}:
            return True

    result_col = cols["result"]
    if result_col:
        result = _clean_str(row.get(result_col)).upper()
        if result in {"H", "D", "A"}:
            return True

    hg_col = cols["home_goals"]
    ag_col = cols["away_goals"]
    if hg_col and ag_col:
        hg_raw = row.get(hg_col)
        ag_raw = row.get(ag_col)
        if _is_blank(hg_raw) or _is_blank(ag_raw):
            return False
        hg = _safe_int(hg_raw)
        ag = _safe_int(ag_raw)
        return hg is not None and ag is not None

    return False


def _result_label_from_score(home_team: str, away_team: str, home_goals: int | None, away_goals: int | None) -> str:
    if home_goals is None or away_goals is None:
        return "Played"
    if home_goals > away_goals:
        return f"{home_team} Won"
    if away_goals > home_goals:
        return f"{away_team} Won"
    return "Draw"


def _build_feature_row_from_payload(payload: dict[str, Any], predictor: Predictor) -> tuple[np.ndarray, dict[str, float]]:
    if not predictor.feature_cols:
        raise HTTPException(status_code=500, detail="Model bundle missing feature_cols.")

    row: list[float] = []
    used_features: dict[str, float] = {}

    for col in predictor.feature_cols:
        val = payload.get(col, 0.0)
        fval = _safe_float(val, 0.0)
        row.append(fval)
        used_features[col] = fval

    return np.array([row], dtype=float), used_features


def _filter_fixture_pool(
    df: pd.DataFrame,
    feature_store: FeatureStore,
    league: str | None = None,
    season: str | None = None,
) -> tuple[pd.DataFrame, dict[str, str | None]]:
    cols = _detect_columns(df, feature_store)

    if league:
        if league not in ALLOWED_LEAGUES:
            raise HTTPException(status_code=400, detail=f"League must be one of {sorted(ALLOWED_LEAGUES)}")
        if cols["league"]:
            df = df[df[cols["league"]].astype(str).str.strip() == league]

    target_season = season or DEFAULT_ACTIVE_SEASON
    if cols["season"]:
        df = df[df[cols["season"]].apply(lambda x: _season_matches(x, target_season))]

    return df.copy(), cols


class PredictOddsRequest(BaseModel):
    Season: str = Field(...)
    League: str = Field(...)
    p_home: float = Field(..., ge=0.0, le=1.0)
    p_draw: float = Field(..., ge=0.0, le=1.0)
    p_away: float = Field(..., ge=0.0, le=1.0)
    market_entropy: float | None = None
    market_spread: float | None = None
    elo_diff: float | None = None
    table_pts_diff: float | None = None
    last5_points_diff: float | None = None
    xg_for_diff_last5: float | None = None

    @model_validator(mode="after")
    def validate_domain(self) -> "PredictOddsRequest":
        if self.League not in ALLOWED_LEAGUES:
            raise ValueError(f"League must be one of {sorted(ALLOWED_LEAGUES)}")
        if self.Season not in ALLOWED_SEASONS:
            raise ValueError(f"Season must be one of {sorted(ALLOWED_SEASONS)}")

        s = self.p_home + self.p_draw + self.p_away
        if abs(s - 1.0) > PROB_SUM_TOL:
            if AUTO_NORMALIZE_PROBS and s > 0:
                self.p_home = self.p_home / s
                self.p_draw = self.p_draw / s
                self.p_away = self.p_away / s
            else:
                raise ValueError(f"Probabilities must sum to about 1.0 (got {s:.4f}).")
        return self


class PredictMatchRequest(BaseModel):
    league: str = Field(...)
    home_team: str = Field(...)
    away_team: str = Field(...)
    season: str = Field(DEFAULT_ACTIVE_SEASON)

    @model_validator(mode="after")
    def validate_match(self) -> "PredictMatchRequest":
        if self.league not in ALLOWED_LEAGUES:
            raise ValueError(f"League must be one of {sorted(ALLOWED_LEAGUES)}")
        if self.season not in ALLOWED_SEASONS:
            raise ValueError(f"Season must be one of {sorted(ALLOWED_SEASONS)}")
        if self.home_team.strip().lower() == self.away_team.strip().lower():
            raise ValueError("home_team and away_team must be different.")
        return self


class PredictResponse(BaseModel):
    pred: str
    pred_label: str
    confidence: str
    probs: dict[str, float]
    model: str
    used_features: dict[str, float]
    monte_carlo: dict[str, Any] | None = None


@router.post("/odds", response_model=PredictResponse)
def predict_from_odds(req: PredictOddsRequest):
    predictor = get_predictor()
    payload: dict[str, Any] = req.model_dump()
    X, used_features = _build_feature_row_from_payload(payload, predictor)

    try:
        result = predictor.predict_from_features(X)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

    top_prob = max(result.probs.values()) if result.probs else 0.0
    monte_carlo = monte_carlo_simulation(
        home_prob=result.probs.get("H", 0.0),
        draw_prob=result.probs.get("D", 0.0),
        away_prob=result.probs.get("A", 0.0),
        expected_home_goals=used_features.get("expected_home_goals"),
        expected_away_goals=used_features.get("expected_away_goals"),
    )

    return {
        "pred": result.pred,
        "pred_label": prediction_label(result.pred, "Home Team", "Away Team"),
        "confidence": confidence_label(top_prob),
        "probs": result.probs,
        "model": result.model_name,
        "used_features": used_features,
        "monte_carlo": monte_carlo,
    }


@router.get("/remaining")
def get_remaining_predictions(league: str | None = None, season: str = DEFAULT_ACTIVE_SEASON):
    df = load_remaining_predictions_df()
    if df.empty:
        raise HTTPException(status_code=404, detail="No remaining predictions found in CSV.")

    if league:
        if league not in ALLOWED_LEAGUES:
            raise HTTPException(status_code=400, detail=f"League must be one of {sorted(ALLOWED_LEAGUES)}")
        df = df[df["League"].astype(str).str.strip() == league]

    df = df[df["Season"].apply(lambda x: _season_matches(x, season))].copy()
    predictions = [_row_to_csv_prediction_response(row) for _, row in df.iterrows()]
    teams = sorted(set(df["HomeTeam"].astype(str)).union(set(df["AwayTeam"].astype(str))))

    return {
        "league": league,
        "season": season,
        "count": len(predictions),
        "teams": teams,
        "predictions": predictions,
        "source": CSV_SOURCE_NAME,
    }


@router.post("/match")
def predict_match(req: PredictMatchRequest):
    feature_store = get_feature_store()
    predictor = get_predictor()

    df = _load_fixture_dataframe()
    df, cols = _filter_fixture_pool(df=df, feature_store=feature_store, league=req.league, season=req.season)

    csv_row = _find_prediction_row_from_csv(
        league=req.league,
        season=req.season,
        home_team=req.home_team,
        away_team=req.away_team,
    )

    if csv_row is not None:
        response = _row_to_csv_prediction_response(
            csv_row,
            requested_home=req.home_team,
            requested_away=req.away_team,
        )

        used_features = response.get("used_features", {})
        prediction_id = _save_prediction_to_db(
            date=response.get("match_date"),
            league=req.league,
            season=req.season,
            home_team=req.home_team,
            away_team=req.away_team,
            model_name="hybrid_model",
            probs=response.get("probs", {}),
            pred=response.get("pred", ""),
            expected_home_goals=used_features.get("expected_home_goals"),
            expected_away_goals=used_features.get("expected_away_goals"),
            expected_total_goals=used_features.get("expected_total_goals"),
        )

        response["saved_prediction_id"] = prediction_id
        response["source"] = "website_csv_request"
        response["model"] = "hybrid_model"
        response["monte_carlo"] = monte_carlo_simulation(
            home_prob=response.get("probs", {}).get("H", 0.0),
            draw_prob=response.get("probs", {}).get("D", 0.0),
            away_prob=response.get("probs", {}).get("A", 0.0),
            expected_home_goals=used_features.get("expected_home_goals"),
            expected_away_goals=used_features.get("expected_away_goals"),
        )
        return response

    if not cols["home"] or not cols["away"]:
        raise HTTPException(status_code=500, detail="Home/away team columns could not be identified.")

    home_key = _canonical_team_name(req.home_team)
    away_key = _canonical_team_name(req.away_team)

    match_df = df[
        (df[cols["home"]].astype(str).apply(_canonical_team_name) == home_key)
        & (df[cols["away"]].astype(str).apply(_canonical_team_name) == away_key)
    ].copy()

    if match_df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No {req.season} row found for {req.home_team} vs {req.away_team} in {req.league}.",
        )

    if cols["date"]:
        match_df["_parsed_date"] = match_df[cols["date"]].apply(_parse_date)
        match_df = match_df.sort_values(by="_parsed_date", na_position="last")

    row = match_df.iloc[-1]

    if _row_is_played(row, cols):
        home_goals = _safe_int(row.get(cols["home_goals"])) if cols["home_goals"] else None
        away_goals = _safe_int(row.get(cols["away_goals"])) if cols["away_goals"] else None
        actual_result = None
        if home_goals is not None and away_goals is not None:
            actual_result = "H" if home_goals > away_goals else "A" if away_goals > home_goals else "D"

        return {
            "match_status": "played",
            "league": req.league,
            "season": req.season,
            "home_team": req.home_team,
            "away_team": req.away_team,
            "match_date": _clean_str(row.get(cols["date"])) if cols["date"] else None,
            "home_goals": home_goals,
            "away_goals": away_goals,
            "score_line": f"{home_goals}-{away_goals}" if home_goals is not None and away_goals is not None else "Score unavailable",
            "actual_result": actual_result,
            "actual_result_label": _result_label_from_score(req.home_team, req.away_team, home_goals, away_goals),
            "message": "This fixture has already been played, so the actual result is shown instead of a prediction.",
        }

    payload = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    X, used_features = _build_feature_row_from_payload(payload, predictor)

    try:
        result = predictor.predict_from_features(X)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

    key_factors = build_key_factors(
        pred=result.pred,
        home_team=req.home_team,
        away_team=req.away_team,
        used_features=used_features,
    )
    explanation = generate_explanation(
        league=req.league,
        home_team=req.home_team,
        away_team=req.away_team,
        pred=result.pred,
        probs=result.probs,
        used_features=used_features,
    )
    top_prob = max(result.probs.values()) if result.probs else 0.0

    expected_home_goals = _safe_float(payload.get("expected_home_goals"), 0.0)
    expected_away_goals = _safe_float(payload.get("expected_away_goals"), 0.0)
    expected_total_goals = expected_home_goals + expected_away_goals

    prediction_id = _save_prediction_to_db(
        date=_clean_str(row.get(cols["date"])) if cols["date"] else None,
        league=req.league,
        season=req.season,
        home_team=req.home_team,
        away_team=req.away_team,
        model_name=result.model_name,
        probs=result.probs,
        pred=result.pred,
        expected_home_goals=expected_home_goals,
        expected_away_goals=expected_away_goals,
        expected_total_goals=expected_total_goals,
    )

    monte_carlo = monte_carlo_simulation(
        home_prob=result.probs.get("H", 0.0),
        draw_prob=result.probs.get("D", 0.0),
        away_prob=result.probs.get("A", 0.0),
        expected_home_goals=expected_home_goals,
        expected_away_goals=expected_away_goals,
    )

    return {
        "match_status": "upcoming",
        "league": req.league,
        "season": req.season,
        "home_team": req.home_team,
        "away_team": req.away_team,
        "match_date": _clean_str(row.get(cols["date"])) if cols["date"] else None,
        "pred": result.pred,
        "pred_label": prediction_label(result.pred, req.home_team, req.away_team),
        "confidence": confidence_label(top_prob),
        "probs": result.probs,
        "model": result.model_name,
        "explanation": explanation,
        "key_factors": key_factors,
        "used_features": used_features,
        "saved_prediction_id": prediction_id,
        "monte_carlo": monte_carlo,
    }


@router.get("/fixtures")
def list_fixtures(league: str | None = None, season: str = DEFAULT_ACTIVE_SEASON):
    feature_store = get_feature_store()
    df = _load_fixture_dataframe()
    df, cols = _filter_fixture_pool(df=df, feature_store=feature_store, league=league, season=season)

    if not cols["home"] or not cols["away"]:
        raise HTTPException(status_code=500, detail="Could not identify home/away columns in fixtures data.")

    df_predictions = load_remaining_predictions_df()
    if not df_predictions.empty:
        if league:
            df_predictions = df_predictions[df_predictions["League"].astype(str).str.strip() == league]
        df_predictions = df_predictions[df_predictions["Season"].apply(lambda x: _season_matches(x, season))].copy()

    prediction_lookup = {}
    if not df_predictions.empty:
        for _, pred_row in df_predictions.iterrows():
            key = (
                _clean_str(pred_row.get("League")),
                _clean_str(pred_row.get("Season")),
                _canonical_team_name(pred_row.get("HomeTeam")),
                _canonical_team_name(pred_row.get("AwayTeam")),
            )
            prediction_lookup[key] = pred_row

    remaining_fixtures = []
    completed_matches = []
    teams = set()

    for _, row in df.iterrows():
        lg = _clean_str(row.get(cols["league"])) if cols["league"] else (league or "")
        ss = _clean_str(row.get(cols["season"])) if cols["season"] else season
        home = _clean_str(row.get(cols["home"]))
        away = _clean_str(row.get(cols["away"]))
        date_value = _clean_str(row.get(cols["date"])) if cols["date"] else None

        if not home or not away:
            continue

        teams.add(home)
        teams.add(away)

        if _row_is_played(row, cols):
            home_goals = _safe_int(row.get(cols["home_goals"])) if cols["home_goals"] else None
            away_goals = _safe_int(row.get(cols["away_goals"])) if cols["away_goals"] else None
            home_xg = _safe_float(row.get(cols["home_xg"]), 0.0) if cols["home_xg"] else None
            away_xg = _safe_float(row.get(cols["away_xg"]), 0.0) if cols["away_xg"] else None

            completed_matches.append(
                {
                    "league": lg,
                    "season": ss,
                    "home_team": home,
                    "away_team": away,
                    "date": date_value,
                    "played": True,
                    "home_goals": home_goals,
                    "away_goals": away_goals,
                    "home_xg": home_xg,
                    "away_xg": away_xg,
                    "score_line": f"{home_goals}-{away_goals}" if home_goals is not None and away_goals is not None else "Score unavailable",
                    "actual_result_label": _result_label_from_score(home, away, home_goals, away_goals),
                }
            )
        else:
            pred_key = (
                lg,
                ss,
                _canonical_team_name(home),
                _canonical_team_name(away),
            )
            pred_row = prediction_lookup.get(pred_key)

            item = {
                "league": lg,
                "season": ss,
                "home_team": home,
                "away_team": away,
                "date": date_value,
                "played": False,
            }

            if pred_row is not None:
                item["prediction"] = _clean_str(pred_row.get("prediction"))
                item["prediction_label"] = _prediction_code_to_label(
                    _clean_str(pred_row.get("prediction")),
                    home,
                    away,
                )
                item["p_home"] = _safe_float(pred_row.get("p_home"))
                item["p_draw"] = _safe_float(pred_row.get("p_draw"))
                item["p_away"] = _safe_float(pred_row.get("p_away"))
                item["ai_analysis"] = _clean_str(pred_row.get("ai_analysis"))
                item["model"] = CSV_SOURCE_NAME

            remaining_fixtures.append(item)

    def _sort_key(item: dict[str, Any]) -> tuple[int, datetime]:
        dt = _parse_date(item.get("date"))
        return (0 if dt else 1, dt or datetime.max)

    remaining_fixtures.sort(key=_sort_key)
    completed_matches.sort(key=_sort_key)

    return {
        "league": league,
        "season": season,
        "remaining_count": len(remaining_fixtures),
        "completed_count": len(completed_matches),
        "remaining_fixtures": remaining_fixtures,
        "completed_matches": completed_matches,
        "teams": sorted(teams),
        "source": CSV_SOURCE_NAME,
    }


@router.get("/debug/columns")
def debug_columns():
    df = _load_fixture_dataframe()
    feature_store = get_feature_store()
    cols = _detect_columns(df, feature_store)

    csv_exists = os.path.exists(DEFAULT_REMAINING_PREDICTIONS_CSV)
    csv_df = load_remaining_predictions_df()

    return {
        "columns": list(df.columns),
        "league_col": cols["league"],
        "home_col": cols["home"],
        "away_col": cols["away"],
        "date_col": cols["date"],
        "season_col": cols["season"],
        "result_col": cols["result"],
        "status_col": cols["status"],
        "fixture_source": DEFAULT_FIXTURES_CSV if os.path.exists(DEFAULT_FIXTURES_CSV) else DEFAULT_FEATURES_CSV,
        "remaining_predictions_csv": DEFAULT_REMAINING_PREDICTIONS_CSV,
        "remaining_predictions_exists": csv_exists,
        "remaining_predictions_loaded_rows": len(csv_df),
        "remaining_predictions_source_used": CSV_SOURCE_NAME,
    }