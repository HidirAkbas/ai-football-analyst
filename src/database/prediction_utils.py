from __future__ import annotations

from typing import Optional

from db_utils import insert_prediction


def save_prediction(
    home: str,
    away: str,
    league: str,
    season: str,
    p_home: float,
    p_draw: float,
    p_away: float,
    pred: str,
    date: str,
    model_name: str = "poisson_model",
    expected_home_goals: Optional[float] = None,
    expected_away_goals: Optional[float] = None,
    expected_total_goals: Optional[float] = None,
    prediction_date: Optional[str] = None,
    notes: Optional[str] = None,
) -> int:
    """Backward-friendly wrapper for saving a prediction with full fixture context."""
    return insert_prediction(
        date=date,
        league=league,
        season=season,
        home_team=home,
        away_team=away,
        model_name=model_name,
        home_win_prob=p_home,
        draw_prob=p_draw,
        away_win_prob=p_away,
        predicted_result=pred,
        expected_home_goals=expected_home_goals,
        expected_away_goals=expected_away_goals,
        expected_total_goals=expected_total_goals,
        prediction_date=prediction_date,
        notes=notes,
    )
