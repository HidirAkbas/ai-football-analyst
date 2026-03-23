from __future__ import annotations


LABEL_MAP = {
    "H": "Home Win",
    "D": "Draw",
    "A": "Away Win",
}


def prediction_label(pred: str, home_team: str, away_team: str) -> str:
    if pred == "H":
        return f"{home_team} Win"
    if pred == "A":
        return f"{away_team} Win"
    return "Draw"


def confidence_label(top_prob: float) -> str:
    if top_prob >= 0.60:
        return "High"
    if top_prob >= 0.45:
        return "Medium"
    return "Low"


def _fmt_signed(value: float, ndigits: int = 2) -> str:
    return f"{value:+.{ndigits}f}"


def build_key_factors(
    pred: str,
    home_team: str,
    away_team: str,
    used_features: dict[str, float],
) -> list[str]:
    factors: list[str] = []

    elo_diff = float(used_features.get("elo_diff", 0.0))
    venue_ppg_diff = float(used_features.get("venue_ppg_diff", 0.0))
    table_pts_diff = float(used_features.get("table_pts_diff", 0.0))
    last5_points_diff = float(used_features.get("last5_points_diff", 0.0))
    xgfpg_diff_last5 = float(used_features.get("xgfpg_diff_last5", 0.0))
    xgapg_diff_last5 = float(used_features.get("xgapg_diff_last5", 0.0))
    draw_strength_signal = float(used_features.get("draw_strength_signal", 0.0))
    market_spread = float(used_features.get("market_spread", 0.0))
    home_home_ppg = float(used_features.get("home_home_ppg", 0.0))

    # Draw logic
    if pred == "D":
        if abs(elo_diff) <= 25:
            factors.append("The Elo gap is very small, so the teams look closely matched.")
        if abs(table_pts_diff) <= 3:
            factors.append("The table points gap is small, which supports a balanced contest.")
        if abs(last5_points_diff) <= 2:
            factors.append("Recent form is close across the last five matches.")
        if draw_strength_signal >= 0.15:
            factors.append("The model's draw-strength signal is relatively strong for this fixture.")
        if market_spread <= 0.30:
            factors.append("The market probabilities are not heavily separated, which also supports a draw.")
    else:
        # Outcome leaning logic
        if elo_diff > 0:
            factors.append(f"{home_team} have the stronger Elo rating edge ({_fmt_signed(elo_diff)}).")
        elif elo_diff < 0:
            factors.append(f"{away_team} have the stronger Elo rating edge ({_fmt_signed(abs(elo_diff))} from away perspective).")

        if venue_ppg_diff > 0.30:
            factors.append(f"{home_team} have stronger venue form based on points per game ({_fmt_signed(venue_ppg_diff)}).")
        elif venue_ppg_diff < -0.30:
            factors.append(f"{away_team} have the stronger venue profile overall ({_fmt_signed(abs(venue_ppg_diff))} from away perspective).")

        if table_pts_diff > 0:
            factors.append(f"{home_team} are ahead on table points ({_fmt_signed(table_pts_diff, 0)}).")
        elif table_pts_diff < 0:
            factors.append(f"{away_team} are ahead on table points ({_fmt_signed(abs(table_pts_diff), 0)} from away perspective).")

        if last5_points_diff > 0:
            factors.append(f"{home_team} have the better recent form over the last five matches ({_fmt_signed(last5_points_diff, 0)} points).")
        elif last5_points_diff < 0:
            factors.append(f"{away_team} have the better recent form over the last five matches ({_fmt_signed(abs(last5_points_diff), 0)} points from away perspective).")

    # xG factors
    if xgfpg_diff_last5 > 0.20:
        factors.append(f"{home_team} have created more attacking xG recently ({_fmt_signed(xgfpg_diff_last5)} xG/game).")
    elif xgfpg_diff_last5 < -0.20:
        factors.append(f"{away_team} have created more attacking xG recently ({_fmt_signed(abs(xgfpg_diff_last5))} xG/game from away perspective).")

    if xgapg_diff_last5 > 0.20:
        factors.append(f"{away_team} have conceded better defensive xG numbers recently.")
    elif xgapg_diff_last5 < -0.20:
        factors.append(f"{home_team} have conceded better defensive xG numbers recently.")

    if home_home_ppg >= 2.2:
        factors.append(f"{home_team} have strong home points-per-game form ({home_home_ppg:.2f}).")

    # Remove duplicates while preserving order
    deduped: list[str] = []
    seen = set()
    for f in factors:
        if f not in seen:
            deduped.append(f)
            seen.add(f)

    return deduped[:4]


def generate_explanation(
    league: str,
    home_team: str,
    away_team: str,
    pred: str,
    probs: dict[str, float],
    used_features: dict[str, float],
) -> str:
    pred_text = prediction_label(pred, home_team, away_team)
    top_prob = max(probs.values()) if probs else 0.0
    confidence = confidence_label(top_prob)
    factors = build_key_factors(pred, home_team, away_team, used_features)

    base = (
        f"In {league}, the model predicts {pred_text} "
        f"with {confidence.lower()} confidence ({top_prob:.1%}). "
    )

    if not factors:
        return base + "The main signal comes from the overall feature balance across form, Elo, and market probabilities."

    return base + "Key reasons: " + " ".join(factors)