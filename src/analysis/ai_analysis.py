# src/analysis/ai_analysis.py
from typing import Dict, Any, List


def _clip01(x: float) -> float:
    try:
        x = float(x)
    except Exception:
        x = 0.0
    return max(0.0, min(1.0, x))


def build_event_insights(features: Dict[str, Any], probs: Dict[str, float]) -> Dict[str, Any]:
    """
    Deterministic 'AI analyst' layer.

    Inputs:
      - features: dict for one fixture row (we'll include league-table goal stats + expected goals)
      - probs: {"H":, "D":, "A":}

    Outputs:
      - summary: short paragraph including expected goals
      - events: bullet list (possible match events)
      - expected_home_goals / expected_away_goals / expected_total_goals
    """

    pH = _clip01(probs.get("H", 0.0))
    pD = _clip01(probs.get("D", 0.0))
    pA = _clip01(probs.get("A", 0.0))

    # Expected goals we compute in predict_remaining.py
    ehg = float(features.get("expected_home_goals", 0.0) or 0.0)
    eag = float(features.get("expected_away_goals", 0.0) or 0.0)
    etg = float(features.get("expected_total_goals", ehg + eag) or (ehg + eag))

    # League-table style stats (per match, up to fixture date)
    home_gf_pg = float(features.get("home_gf_pg", 0.0) or 0.0)
    home_ga_pg = float(features.get("home_ga_pg", 0.0) or 0.0)
    away_gf_pg = float(features.get("away_gf_pg", 0.0) or 0.0)
    away_ga_pg = float(features.get("away_ga_pg", 0.0) or 0.0)

    # Confidence band from probabilities
    conf = max(pH, pD, pA)
    if conf >= 0.60:
        conf_band = "high"
    elif conf >= 0.50:
        conf_band = "medium"
    else:
        conf_band = "low"

    fav = "Home" if pH >= pD and pH >= pA else ("Draw" if pD >= pA else "Away")

    events: List[str] = []

    # Goal environment
    if etg >= 3.0:
        events.append("High-scoring profile: Over 2.5 goals looks plausible.")
    elif etg <= 2.0:
        events.append("Low-scoring profile: Under 2.5 goals lean.")

    # BTTS-ish cue
    if ehg >= 1.2 and eag >= 1.0:
        events.append("Both teams have a decent scoring outlook (BTTS is plausible).")
    elif ehg < 1.0 and eag < 1.0:
        events.append("Chances may be limited for both teams (BTTS less likely).")

    # Home/away threat
    if ehg >= 1.7:
        events.append("Home side projects to create multiple clear chances.")
    if eag >= 1.5:
        events.append("Away side carries genuine attacking threat.")

    # Balance / draw risk
    if abs(ehg - eag) <= 0.30:
        events.append("Expected goals are closely balanced — a draw or late swing is realistic.")
    if pD >= 0.32:
        events.append("Draw probability is material; game may stay level for long spells.")

    # Defensive vulnerability notes
    if home_ga_pg >= 1.5:
        events.append("Home defence has conceded at a high rate — away chances may come.")
    if away_ga_pg >= 1.5:
        events.append("Away defence has conceded at a high rate — home chances may come.")

    # Attack form notes
    if home_gf_pg >= 1.6:
        events.append("Home attack has been productive in the league to date.")
    if away_gf_pg >= 1.6:
        events.append("Away attack has been productive in the league to date.")

    # IMPORTANT: removed the market entropy volatility line entirely (as requested)

    summary = (
        f"Model leans {fav} (H:{pH:.2f}, D:{pD:.2f}, A:{pA:.2f}) with {conf_band} confidence. "
        f"Projected goals: Home {ehg:.2f} vs Away {eag:.2f} (Total {etg:.2f})."
    )

    return {
        "summary": summary,
        "events": events,
        "expected_home_goals": round(ehg, 2),
        "expected_away_goals": round(eag, 2),
        "expected_total_goals": round(etg, 2),
        "confidence": conf_band,
    }