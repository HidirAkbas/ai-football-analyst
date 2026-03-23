# src/predict_remaining_hybrid.py
# Hybrid predictor:
#   - Base ML model (fixtures_model.pkl)
#   - Dixon–Coles Poisson (poisson_model.pkl)
#   - NEW: Stacking meta-model (hybrid_stacker.pkl) + learned draw threshold
#   - NEW: Dynamic weighting fallback (confidence-based) if stacker not trained
#   - NEW: Rolling xG/xGA trends + rest-days features
#   - NEW: Elite-team recent form bias (small capped boost; does NOT force favourites)
#
# Modes:
#   1) Predict remaining fixtures -> (default) writes predictions_remaining_hybrid.csv
#   2) Train stacker -> --train-stacker
#   3) Backtest accuracy on played 25/26 -> --backtest

import os
import sys
import math
import argparse
import sqlite3
import joblib
import numpy as np
import pandas as pd

from src.database.db_utils import insert_prediction

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- Make "src" importable when running directly ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# --- Optional AI explanation module (safe fallback) ---
try:
    from src.analysis.ai_analysis import build_event_insights  # type: ignore
except Exception:
    def build_event_insights(row_dict, probs):
        pred = row_dict.get("prediction", None)
        if pred is None and probs:
            pred = max(probs, key=probs.get)
        if pred is None:
            pred = "H"
        return {
            "summary": (
                f"Model leans {pred} "
                f"(H:{probs.get('H', 0.0):.2f}, D:{probs.get('D', 0.0):.2f}, A:{probs.get('A', 0.0):.2f})."
            ),
            "events": []
        }


# ---------------- Paths ----------------
MATCHES_PATH = "data/processed/matches_combined.csv"
FIXTURES_PATH = "data/processed/upcoming_fixtures.csv"

POISSON_BUNDLE_PATH = "models/poisson_model.pkl"
FIXTURES_MODEL_BUNDLE_PATH = "models/fixtures_model.pkl"

STACKER_PATH = "models/hybrid_stacker.pkl"

OUT_PATH = "data/processed/predictions_remaining_hybrid.csv"
DB_PATH = "data/football_analyst.db"

SEASON_LABEL = "25/26"
LEAGUES = ["EPL", "LaLiga"]

FORM_N = 5
VENUE_N = 8
TREND_N = 5  # rolling trend window for xG/xGA proxies


# ---------------- Elite team form bias ----------------
# NOTE: team names MUST match your dataset names (matches_combined.csv).
# If you find a mismatch, update the strings here to the dataset spelling.
ELITE_TEAMS = {
    "EPL": {
        "Arsenal",
        "Manchester City",
        "Chelsea",
        "Manchester United",
    },
    "LaLiga": {
        "Atletico Madrid",
        "Villarreal",
        "Barcelona",
        "Real Madrid",
    }
}

ELITE_BIAS_MAX = 0.06  # absolute probability cap added to H or A
ELITE_BIAS_BASE = 0.05  # scaled by recent form in [0,1]


def _norm_team_name(name: str) -> str:
    return str(name).strip()


def is_elite_team(league: str, team: str) -> bool:
    league = str(league)
    team = _norm_team_name(team)
    return team in ELITE_TEAMS.get(league, set())


def recent_form_score(hist: pd.DataFrame, team: str, n: int = FORM_N) -> float:
    """
    Recent form score in [0,1] based on points from last n matches.
    1.0 = perfect (3 points per match), 0.0 = all losses.
    """
    if hist is None or hist.empty:
        return 0.0
    team_hist = hist[(hist["HomeTeam"] == team) | (hist["AwayTeam"] == team)].tail(n)
    if team_hist.empty:
        return 0.0
    pts = 0
    played = 0
    for _, r in team_hist.iterrows():
        played += 1
        is_home = (r["HomeTeam"] == team)
        pts += ftr_points(r["FTR"], is_home)
    denom = max(played * 3, 1)
    return float(np.clip(pts / denom, 0.0, 1.0))


def apply_elite_form_bias(league: str, home: str, away: str, probs: dict, hist: pd.DataFrame) -> dict:
    """
    Soft post-processing:
    - If a team is elite AND in good recent form, add a small boost to its win probability.
    - This does NOT force favourites (boost is capped and renormalised).
    """
    out = {"H": float(probs["H"]), "D": float(probs["D"]), "A": float(probs["A"])}

    home_name = _norm_team_name(home)
    away_name = _norm_team_name(away)

    h_boost = 0.0
    a_boost = 0.0

    if is_elite_team(league, home_name):
        h_form = recent_form_score(hist, home_name, n=FORM_N)
        h_boost = min(ELITE_BIAS_MAX, ELITE_BIAS_BASE * h_form)

    if is_elite_team(league, away_name):
        a_form = recent_form_score(hist, away_name, n=FORM_N)
        a_boost = min(ELITE_BIAS_MAX, ELITE_BIAS_BASE * a_form)

    out["H"] += h_boost
    out["A"] += a_boost

    s = out["H"] + out["D"] + out["A"]
    if s > 0:
        out = {k: v / s for k, v in out.items()}

    out["H"] = float(np.clip(out["H"], 0.0, 1.0))
    out["D"] = float(np.clip(out["D"], 0.0, 1.0))
    out["A"] = float(np.clip(out["A"], 0.0, 1.0))

    s2 = out["H"] + out["D"] + out["A"]
    if s2 > 0:
        out = {k: v / s2 for k, v in out.items()}

    return out


# ---------------- Utilities ----------------
def normalise_date_col(df: pd.DataFrame, col: str = "Date") -> pd.DataFrame:
    df[col] = pd.to_datetime(df[col], dayfirst=True, errors="coerce", format="mixed")
    df = df.dropna(subset=[col]).copy()
    df[col] = df[col].dt.date
    return df


def ftr_points(ftr: str, is_home: bool) -> int:
    if ftr == "D":
        return 1
    if ftr == "H":
        return 3 if is_home else 0
    if ftr == "A":
        return 0 if is_home else 3
    return 0


def expected_score(r_a, r_b):
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))


def update_elo(r_home, r_away, outcome, k=20, home_adv=60):
    r_home_adj = r_home + home_adv
    e_home = expected_score(r_home_adj, r_away)

    if outcome == "H":
        s_home = 1.0
    elif outcome == "A":
        s_home = 0.0
    else:
        s_home = 0.5

    new_home = r_home + k * (s_home - e_home)
    new_away = r_away + k * ((1.0 - s_home) - (1.0 - e_home))
    return new_home, new_away


def team_gf_ga_in_match(row, team: str):
    if row["HomeTeam"] == team:
        return int(row["FTHG"]), int(row["FTAG"])
    else:
        return int(row["FTAG"]), int(row["FTHG"])


def venue_stats(hist: pd.DataFrame, team: str, want_home: bool, n: int):
    subset = []
    for _, r in hist.iterrows():
        is_home = (r["HomeTeam"] == team)
        if want_home == is_home:
            subset.append(r)
    if not subset:
        return {"venue_ppg": 0.0, "venue_gdpg": 0.0, "venue_played": 0}

    subset = subset[-n:]
    pts = gf = ga = 0
    for r in subset:
        is_home = (r["HomeTeam"] == team)
        pts += ftr_points(r["FTR"], is_home)
        gff, gaa = team_gf_ga_in_match(r, team)
        gf += gff
        ga += gaa

    played = len(subset)
    return {"venue_ppg": pts / played, "venue_gdpg": (gf - ga) / played, "venue_played": played}


def lastn_form(hist: pd.DataFrame, team: str, n: int):
    subset = hist[(hist["HomeTeam"] == team) | (hist["AwayTeam"] == team)].tail(n)
    if subset.empty:
        return {"lastn_pts": 0.0, "lastn_gf": 0.0, "lastn_ga": 0.0}

    pts = gf = ga = 0
    for _, r in subset.iterrows():
        is_home = (r["HomeTeam"] == team)
        pts += ftr_points(r["FTR"], is_home)
        gff, gaa = team_gf_ga_in_match(r, team)
        gf += gff
        ga += gaa

    played = len(subset)
    return {"lastn_pts": pts, "lastn_gf": gf / played, "lastn_ga": ga / played}


def rest_days_since_last_match(hist: pd.DataFrame, team: str, current_date) -> int:
    """
    Rest days = days since team last played (in the provided history).
    If no previous match, assume 7.
    """
    if hist.empty:
        return 7
    team_games = hist[(hist["HomeTeam"] == team) | (hist["AwayTeam"] == team)]
    if team_games.empty:
        return 7
    last_date = pd.to_datetime(team_games["Date"]).max()
    cur_date = pd.to_datetime(current_date)
    rest = int((cur_date - last_date).days)
    return max(rest, 0)


def _find_xg_cols(df: pd.DataFrame):
    """
    Try to locate xG columns in the dataset (names vary across pipelines).
    Returns (home_xg_col, away_xg_col) or (None, None).
    """
    cols = set(df.columns)

    candidates = [
        ("home_xg", "away_xg"),
        ("Home_xG", "Away_xG"),
        ("h_xg", "a_xg"),
        ("HxG", "AxG"),
        ("xG_home", "xG_away"),
    ]
    for h, a in candidates:
        if h in cols and a in cols:
            return h, a
    return None, None


def xg_trend(hist: pd.DataFrame, team: str, n: int):
    """
    Rolling xG/xGA trend (last n matches). If xG cols aren't available, fall back to goals for/against.
    Returns: (xg_for, xg_against)
    """
    if hist.empty:
        return 0.0, 0.0

    subset = hist[(hist["HomeTeam"] == team) | (hist["AwayTeam"] == team)].tail(n)
    if subset.empty:
        return 0.0, 0.0

    hxg_col, axg_col = _find_xg_cols(hist)

    xgf = 0.0
    xga = 0.0
    count = 0

    for _, r in subset.iterrows():
        count += 1
        is_home = (r["HomeTeam"] == team)

        if hxg_col and axg_col and (pd.notna(r[hxg_col]) and pd.notna(r[axg_col])):
            home_xg = float(r[hxg_col])
            away_xg = float(r[axg_col])
            if is_home:
                xgf += home_xg
                xga += away_xg
            else:
                xgf += away_xg
                xga += home_xg
        else:
            gf, ga = team_gf_ga_in_match(r, team)
            xgf += float(gf)
            xga += float(ga)

    return (xgf / max(count, 1)), (xga / max(count, 1))


def expected_goals_from_table(league_hist: pd.DataFrame, home: str, away: str) -> dict:
    """
    Expected goals proxy from in-season league history (multiplicative strengths).
    Uses fallback strengths if a team has no prior matches.
    """
    if league_hist.empty:
        return {
            "league_home_avg": 1.4, "league_away_avg": 1.1,
            "home_ppg": 0.0, "away_ppg": 0.0, "ppg_diff": 0.0,
            "expected_home_goals": 1.35, "expected_away_goals": 1.15,
            "expected_total_goals": 2.50, "xg_diff": 0.20,
        }

    league_home_avg = float(league_hist["FTHG"].mean())
    league_away_avg = float(league_hist["FTAG"].mean())
    league_home_avg = league_home_avg if league_home_avg > 0 else 1.4
    league_away_avg = league_away_avg if league_away_avg > 0 else 1.1

    def gf_ga_pg(team: str):
        tm = league_hist[(league_hist["HomeTeam"] == team) | (league_hist["AwayTeam"] == team)]
        if tm.empty:
            return None, None, None
        gf = ga = pts = 0
        n = 0
        for _, r in tm.iterrows():
            n += 1
            gf_i, ga_i = team_gf_ga_in_match(r, team)
            gf += gf_i
            ga += ga_i
            pts += ftr_points(r["FTR"], r["HomeTeam"] == team)
        return gf / n, ga / n, pts / n

    home_gf_pg, home_ga_pg, home_ppg = gf_ga_pg(home)
    away_gf_pg, away_ga_pg, away_ppg = gf_ga_pg(away)

    home_att = 1.0 if home_gf_pg is None else (home_gf_pg / max(league_home_avg, 0.01))
    away_att = 1.0 if away_gf_pg is None else (away_gf_pg / max(league_away_avg, 0.01))

    home_def = 1.0 if home_ga_pg is None else (home_ga_pg / max(league_away_avg, 0.01))
    away_def = 1.0 if away_ga_pg is None else (away_ga_pg / max(league_home_avg, 0.01))

    home_ppg = 0.0 if home_ppg is None else float(home_ppg)
    away_ppg = 0.0 if away_ppg is None else float(away_ppg)

    ehg = league_home_avg * home_att * away_def
    eag = league_away_avg * away_att * home_def

    ehg = float(max(0.30, min(ehg, 4.5)))
    eag = float(max(0.30, min(eag, 4.5)))

    return {
        "league_home_avg": float(league_home_avg),
        "league_away_avg": float(league_away_avg),
        "home_ppg": float(home_ppg),
        "away_ppg": float(away_ppg),
        "ppg_diff": float(home_ppg - away_ppg),
        "expected_home_goals": float(ehg),
        "expected_away_goals": float(eag),
        "expected_total_goals": float(ehg + eag),
        "xg_diff": float(ehg - eag),
    }


# ---------------- Dixon–Coles Poisson helpers ----------------
def poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 0.0
    return math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))


def dc_tau(hg: int, ag: int, lam_h: float, lam_a: float, rho: float) -> float:
    if hg == 0 and ag == 0:
        return 1 - (lam_h * lam_a * rho)
    if hg == 0 and ag == 1:
        return 1 + (lam_h * rho)
    if hg == 1 and ag == 0:
        return 1 + (lam_a * rho)
    if hg == 1 and ag == 1:
        return 1 - rho
    return 1.0


def outcome_probs(lam_h: float, lam_a: float, rho: float, max_goals: int = 10):
    ph = pd_ = pa = 0.0
    for hg in range(max_goals + 1):
        p_hg = poisson_pmf(hg, lam_h)
        for ag in range(max_goals + 1):
            p_ag = poisson_pmf(ag, lam_a)
            tau = dc_tau(hg, ag, lam_h, lam_a, rho)
            p = p_hg * p_ag * tau
            if hg > ag:
                ph += p
            elif hg == ag:
                pd_ += p
            else:
                pa += p
    s = ph + pd_ + pa
    if s > 0:
        ph, pd_, pa = ph / s, pd_ / s, pa / s
    return ph, pd_, pa


def poisson_predict_one(poisson_bundle, league: str, home: str, away: str):
    cfg = poisson_bundle.get("cfg", {}) or {}
    max_goals = int(cfg.get("max_goals", 10))

    model_by_league = poisson_bundle["model_by_league"]
    fitted = model_by_league.get(league)

    if fitted is None:
        lam_h, lam_a = 1.35, 1.15
        rho = 0.0
        ph, pd_, pa = outcome_probs(lam_h, lam_a, rho, max_goals=max_goals)
        return lam_h, lam_a, ph, pd_, pa

    team_to_idx = fitted["team_to_idx"]
    params = fitted["params"]
    n = len(team_to_idx)

    attack = params[:n]
    defence = params[n:2 * n]
    home_adv = math.exp(params[-3])
    mu = params[-2]
    rho = float(np.clip(params[-1], -0.25, 0.25))

    if home not in team_to_idx or away not in team_to_idx:
        lam_h, lam_a = 1.35, 1.15
    else:
        hi = team_to_idx[home]
        ai = team_to_idx[away]
        lam_h = home_adv * math.exp(mu + attack[hi] - defence[ai])
        lam_a = math.exp(mu + attack[ai] - defence[hi])

    ph, pd_, pa = outcome_probs(float(lam_h), float(lam_a), rho, max_goals=max_goals)
    return float(lam_h), float(lam_a), float(ph), float(pd_), float(pa)


# ---------------- ML proba helpers ----------------
def model_proba_hda(model, X_row: pd.DataFrame):
    if not hasattr(model, "predict_proba"):
        pred = model.predict(X_row)[0]
        return {
            "H": 1.0 if pred == "H" else 0.0,
            "D": 1.0 if pred == "D" else 0.0,
            "A": 1.0 if pred == "A" else 0.0,
        }

    proba = model.predict_proba(X_row)[0]
    classes = list(getattr(model, "classes_", []))
    out = {"H": 0.0, "D": 0.0, "A": 0.0}
    for i, c in enumerate(classes):
        if c in out:
            out[c] = float(proba[i])
    s = out["H"] + out["D"] + out["A"]
    if s > 0:
        out = {k: v / s for k, v in out.items()}
    return out


def dynamic_weight(p_pois: dict, p_ml: dict):
    """
    Match-dependent weight:
    - Trust the model that is more "confident" (higher max prob).
    Returns w_poisson in [0,1].
    """
    conf_pois = max(p_pois.values())
    conf_ml = max(p_ml.values())
    denom = conf_pois + conf_ml + 1e-9
    return float(conf_pois / denom)


def blend_probs(p_pois: dict, p_ml: dict, w_poisson: float):
    w = float(np.clip(w_poisson, 0.0, 1.0))
    out = {
        "H": w * p_pois["H"] + (1 - w) * p_ml["H"],
        "D": w * p_pois["D"] + (1 - w) * p_ml["D"],
        "A": w * p_pois["A"] + (1 - w) * p_ml["A"],
    }
    s = out["H"] + out["D"] + out["A"]
    if s > 0:
        out = {k: v / s for k, v in out.items()}
    return out


def pick_pred_with_draw_threshold(probs: dict, draw_thr: float):
    """
    Data-driven thresholding:
    - if P(D) >= draw_thr, allow D (only if it is genuinely competitive)
    - else fall back to H/A.
    """
    draw_thr = float(draw_thr)
    pH, pD, pA = probs["H"], probs["D"], probs["A"]
    if pD >= draw_thr and pD >= max(pH, pA) - 0.02:
        return "D"
    return "H" if pH >= pA else "A"


# ---------------- Meta-model (stacker) ----------------
def stacker_features_from_probs(p_pois: dict, p_ml: dict, context: dict):
    return [
        p_pois["H"], p_pois["D"], p_pois["A"],
        p_ml["H"], p_ml["D"], p_ml["A"],
        float(context.get("xg_diff", 0.0)),
        float(context.get("elo_diff", 0.0)),
        float(context.get("rest_days_diff", 0.0)),
        float(context.get("xg_for_diff_last5", 0.0)),
        float(context.get("xg_against_diff_last5", 0.0)),
    ]


def train_stacker(matches_played: pd.DataFrame, fixtures_bundle, poisson_bundle):
    """
    Train a multinomial Logistic Regression that learns to combine Poisson + ML probs.
    """
    model = fixtures_bundle["model"]
    feature_cols = list(fixtures_bundle.get("feature_cols", []))

    train_seasons = ["23/24", "24/25"]
    valid_season = SEASON_LABEL

    def build_rows_for_season(df_season: pd.DataFrame):
        elo = {}
        for lg in LEAGUES:
            teams = sorted(set(df_season.loc[df_season["League"] == lg, "HomeTeam"]).union(
                set(df_season.loc[df_season["League"] == lg, "AwayTeam"])
            ))
            for t in teams:
                elo[(lg, t)] = 1500.0

        X_rows = []
        y_rows = []

        df_season = df_season.sort_values(["League", "Date"]).reset_index(drop=True)

        for _, m in df_season.iterrows():
            lg = m["League"]
            d = m["Date"]
            home = m["HomeTeam"]
            away = m["AwayTeam"]
            y = m["FTR"]

            hist = df_season[(df_season["League"] == lg) & (df_season["Date"] < d)].copy()
            if len(hist) < 6:
                rh = elo.get((lg, home), 1500.0)
                ra = elo.get((lg, away), 1500.0)
                nh, na = update_elo(rh, ra, y)
                elo[(lg, home)] = nh
                elo[(lg, away)] = na
                continue

            table_feats = expected_goals_from_table(hist, home, away)
            home_form = lastn_form(hist, home, FORM_N)
            away_form = lastn_form(hist, away, FORM_N)
            home_venue = venue_stats(hist, home, want_home=True, n=VENUE_N)
            away_venue = venue_stats(hist, away, want_home=False, n=VENUE_N)

            home_rest = rest_days_since_last_match(hist, home, d)
            away_rest = rest_days_since_last_match(hist, away, d)

            hxg_for, hxg_against = xg_trend(hist, home, TREND_N)
            axg_for, axg_against = xg_trend(hist, away, TREND_N)

            home_elo = float(elo.get((lg, home), 1500.0))
            away_elo = float(elo.get((lg, away), 1500.0))
            elo_diff = home_elo - away_elo

            feat_row = {
                "League": lg,
                "elo_diff": elo_diff,
                "home_elo": home_elo,
                "away_elo": away_elo,
                "home_last5_points": float(home_form["lastn_pts"]),
                "away_last5_points": float(away_form["lastn_pts"]),
                "last5_points_diff": float(home_form["lastn_pts"] - away_form["lastn_pts"]),
                "home_gfpg_last5": float(home_form["lastn_gf"]),
                "away_gfpg_last5": float(away_form["lastn_gf"]),
                "home_gapg_last5": float(home_form["lastn_ga"]),
                "away_gapg_last5": float(away_form["lastn_ga"]),
                "home_home_ppg": float(home_venue["venue_ppg"]),
                "away_away_ppg": float(away_venue["venue_ppg"]),
                "venue_ppg_diff": float(home_venue["venue_ppg"] - away_venue["venue_ppg"]),
                "home_home_gdpg": float(home_venue["venue_gdpg"]),
                "away_away_gdpg": float(away_venue["venue_gdpg"]),
                "venue_gdpg_diff": float(home_venue["venue_gdpg"] - away_venue["venue_gdpg"]),
                **table_feats
            }

            Xr = pd.DataFrame([feat_row])
            Xr = pd.get_dummies(Xr, columns=["League"], drop_first=True)
            if feature_cols:
                Xr = Xr.reindex(columns=feature_cols, fill_value=0)

            p_ml = model_proba_hda(model, Xr)
            _, _, ph, pd_, pa = poisson_predict_one(poisson_bundle, lg, home, away)
            p_pois = {"H": ph, "D": pd_, "A": pa}

            context = {
                "xg_diff": float(table_feats.get("xg_diff", 0.0)),
                "elo_diff": float(elo_diff),
                "rest_days_diff": float(home_rest - away_rest),
                "xg_for_diff_last5": float(hxg_for - axg_for),
                "xg_against_diff_last5": float(hxg_against - axg_against),
            }

            X_rows.append(stacker_features_from_probs(p_pois, p_ml, context))
            y_rows.append(y)

            rh = elo.get((lg, home), 1500.0)
            ra = elo.get((lg, away), 1500.0)
            nh, na = update_elo(rh, ra, y)
            elo[(lg, home)] = nh
            elo[(lg, away)] = na

        return np.asarray(X_rows, dtype=float), np.asarray(y_rows)

    train_df = matches_played[matches_played["Season"].astype(str).isin(train_seasons)].copy()
    train_df = train_df[train_df["League"].isin(LEAGUES)].copy()
    X_train, y_train = build_rows_for_season(train_df)

    if len(X_train) < 300:
        raise RuntimeError(f"Not enough training rows for stacker: {len(X_train)}")

    stacker = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42,
    )
    stacker.fit(X_train, y_train)

    valid_df = matches_played[matches_played["Season"].astype(str).eq(valid_season)].copy()
    valid_df = valid_df[valid_df["League"].isin(LEAGUES)].copy()
    X_val, y_val = build_rows_for_season(valid_df)

    draw_thr = 0.28
    best_macro = -1.0
    best_acc = -1.0

    if len(X_val) >= 200:
        proba = stacker.predict_proba(X_val)
        classes = list(stacker.classes_)
        idx = {c: i for i, c in enumerate(classes)}

        def prows(i):
            return {
                "H": float(proba[i, idx.get("H", 0)]),
                "D": float(proba[i, idx.get("D", 1)]),
                "A": float(proba[i, idx.get("A", 2)]),
            }

        for t in np.linspace(0.18, 0.40, 23):
            preds = []
            for i in range(len(X_val)):
                probs = prows(i)
                pred = pick_pred_with_draw_threshold(probs, float(t))
                preds.append(pred)

            preds = np.asarray(preds)
            acc = float(np.mean(preds == y_val))
            mf1 = _macro_f1(y_val, preds)

            if (mf1 > best_macro) or (mf1 == best_macro and acc > best_acc):
                best_macro = mf1
                best_acc = acc
                draw_thr = float(t)

    bundle = {
        "stacker": stacker,
        "draw_thr": float(draw_thr),
        "feature_names": [
            "pois_pH", "pois_pD", "pois_pA", "ml_pH", "ml_pD", "ml_pA",
            "xg_diff", "elo_diff", "rest_days_diff", "xg_for_diff_last5", "xg_against_diff_last5"
        ],
        "trained_on_seasons": train_seasons,
        "validated_on_season": valid_season,
    }
    return bundle


def _macro_f1(y_true, y_pred):
    labels = ["H", "D", "A"]
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1s = []
    for lab in labels:
        tp = np.sum((y_pred == lab) & (y_true == lab))
        fp = np.sum((y_pred == lab) & (y_true != lab))
        fn = np.sum((y_pred != lab) & (y_true == lab))
        if tp == 0:
            f1s.append(0.0)
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
    return float(np.mean(f1s))


def load_stacker():
    if not os.path.exists(STACKER_PATH):
        return None
    try:
        return joblib.load(STACKER_PATH)
    except Exception:
        return None


def stacker_predict_probs(stacker_bundle, p_pois: dict, p_ml: dict, context: dict):
    stacker = stacker_bundle["stacker"]
    X = np.asarray([stacker_features_from_probs(p_pois, p_ml, context)], dtype=float)
    proba = stacker.predict_proba(X)[0]
    classes = list(stacker.classes_)
    out = {"H": 0.0, "D": 0.0, "A": 0.0}
    for i, c in enumerate(classes):
        if c in out:
            out[c] = float(proba[i])
    s = out["H"] + out["D"] + out["A"]
    if s > 0:
        out = {k: v / s for k, v in out.items()}
    return out


def build_match_context_and_ml_row(hist: pd.DataFrame, lg: str, home: str, away: str, d, elo_home: float, elo_away: float):
    table_feats = expected_goals_from_table(hist, home, away)
    home_form = lastn_form(hist, home, FORM_N)
    away_form = lastn_form(hist, away, FORM_N)
    home_venue = venue_stats(hist, home, want_home=True, n=VENUE_N)
    away_venue = venue_stats(hist, away, want_home=False, n=VENUE_N)

    home_rest = rest_days_since_last_match(hist, home, d)
    away_rest = rest_days_since_last_match(hist, away, d)

    hxg_for, hxg_against = xg_trend(hist, home, TREND_N)
    axg_for, axg_against = xg_trend(hist, away, TREND_N)

    elo_diff = float(elo_home - elo_away)

    feat_row = {
        "League": lg,
        "elo_diff": elo_diff,
        "home_elo": float(elo_home),
        "away_elo": float(elo_away),

        "home_last5_points": float(home_form["lastn_pts"]),
        "away_last5_points": float(away_form["lastn_pts"]),
        "last5_points_diff": float(home_form["lastn_pts"] - away_form["lastn_pts"]),

        "home_gfpg_last5": float(home_form["lastn_gf"]),
        "away_gfpg_last5": float(away_form["lastn_gf"]),
        "home_gapg_last5": float(home_form["lastn_ga"]),
        "away_gapg_last5": float(away_form["lastn_ga"]),

        "home_home_ppg": float(home_venue["venue_ppg"]),
        "away_away_ppg": float(away_venue["venue_ppg"]),
        "venue_ppg_diff": float(home_venue["venue_ppg"] - away_venue["venue_ppg"]),

        "home_home_gdpg": float(home_venue["venue_gdpg"]),
        "away_away_gdpg": float(away_venue["venue_gdpg"]),
        "venue_gdpg_diff": float(home_venue["venue_gdpg"] - away_venue["venue_gdpg"]),

        **table_feats
    }

    context = {
        "xg_diff": float(table_feats.get("xg_diff", 0.0)),
        "elo_diff": float(elo_diff),
        "rest_days_diff": float(home_rest - away_rest),
        "home_rest_days": float(home_rest),
        "away_rest_days": float(away_rest),
        "xg_for_home_last5": float(hxg_for),
        "xg_for_away_last5": float(axg_for),
        "xg_against_home_last5": float(hxg_against),
        "xg_against_away_last5": float(axg_against),
        "xg_for_diff_last5": float(hxg_for - axg_for),
        "xg_against_diff_last5": float(hxg_against - axg_against),
        "expected_home_goals": float(table_feats["expected_home_goals"]),
        "expected_away_goals": float(table_feats["expected_away_goals"]),
        "expected_total_goals": float(table_feats["expected_total_goals"]),
    }

    return feat_row, context


def clear_existing_hybrid_predictions():
    if not os.path.exists(DB_PATH):
        return
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM predictions WHERE model_name = ?", ("hybrid_model",))
    conn.commit()
    conn.close()


# ---------------- Remaining Predictions ----------------
def predict_remaining():
    for p in [MATCHES_PATH, FIXTURES_PATH, POISSON_BUNDLE_PATH, FIXTURES_MODEL_BUNDLE_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing: {p}")

    matches = pd.read_csv(MATCHES_PATH)
    fixtures = pd.read_csv(FIXTURES_PATH)
    matches = normalise_date_col(matches, "Date")
    fixtures = normalise_date_col(fixtures, "Date")

    matches = matches[matches["League"].isin(LEAGUES)].copy()
    fixtures = fixtures[fixtures["League"].isin(LEAGUES)].copy()

    matches_played = matches[matches["FTR"].isin(["H", "D", "A"])].copy()

    poisson_bundle = joblib.load(POISSON_BUNDLE_PATH)
    fixtures_bundle = joblib.load(FIXTURES_MODEL_BUNDLE_PATH)
    base_model = fixtures_bundle["model"]
    feature_cols = list(fixtures_bundle.get("feature_cols", []))

    stacker_bundle = load_stacker()
    if stacker_bundle:
        draw_thr = float(stacker_bundle.get("draw_thr", 0.28))
        print(f"[Hybrid] Using STACKER ({STACKER_PATH}), draw_thr={draw_thr:.2f}")
    else:
        draw_thr = 0.28
        print("[Hybrid] No stacker found. Using dynamic weighting fallback + draw_thr=0.28")

    elo = {}
    for (lg, ss), g in matches_played.groupby(["League", "Season"]):
        teams = sorted(set(g["HomeTeam"]).union(set(g["AwayTeam"])))
        for t in teams:
            elo[(lg, ss, t)] = 1500.0

        g = g.sort_values("Date")
        for _, m in g.iterrows():
            home = m["HomeTeam"]
            away = m["AwayTeam"]
            rh = elo.get((lg, ss, home), 1500.0)
            ra = elo.get((lg, ss, away), 1500.0)
            new_h, new_a = update_elo(rh, ra, m["FTR"])
            elo[(lg, ss, home)] = new_h
            elo[(lg, ss, away)] = new_a

    out_rows = []
    for _, fx in fixtures.iterrows():
        lg = fx["League"]
        ss = fx["Season"]
        d = fx["Date"]
        home = fx["HomeTeam"]
        away = fx["AwayTeam"]

        league_hist = matches_played[
            (matches_played["League"] == lg) &
            (matches_played["Season"].astype(str) == str(ss)) &
            (matches_played["Date"] < d)
        ].copy()

        home_elo = float(elo.get((lg, ss, home), 1500.0))
        away_elo = float(elo.get((lg, ss, away), 1500.0))

        feat_row, context = build_match_context_and_ml_row(
            league_hist, lg, home, away, d, home_elo, away_elo
        )

        Xr = pd.DataFrame([feat_row])
        Xr = pd.get_dummies(Xr, columns=["League"], drop_first=True)
        if feature_cols:
            Xr = Xr.reindex(columns=feature_cols, fill_value=0)
        p_ml = model_proba_hda(base_model, Xr)

        _, _, ph, pd_, pa = poisson_predict_one(poisson_bundle, lg, home, away)
        p_pois = {"H": ph, "D": pd_, "A": pa}

        if stacker_bundle:
            p_final = stacker_predict_probs(stacker_bundle, p_pois, p_ml, context)
        else:
            w_dyn = dynamic_weight(p_pois, p_ml)
            p_final = blend_probs(p_pois, p_ml, w_poisson=w_dyn)

        p_final = apply_elite_form_bias(lg, home, away, p_final, league_hist)

        pred = pick_pred_with_draw_threshold(p_final, draw_thr)

        row_out = {
            "Date": d,
            "League": lg,
            "Season": ss,
            "HomeTeam": home,
            "AwayTeam": away,

            "prediction": pred,
            "p_home": float(p_final["H"]),
            "p_draw": float(p_final["D"]),
            "p_away": float(p_final["A"]),

            "expected_home_goals": float(context["expected_home_goals"]),
            "expected_away_goals": float(context["expected_away_goals"]),
            "expected_total_goals": float(context["expected_total_goals"]),

            "home_last5_points": float(feat_row["home_last5_points"]),
            "away_last5_points": float(feat_row["away_last5_points"]),
            "venue_ppg_diff": float(feat_row["venue_ppg_diff"]),

            "home_rest_days": float(context["home_rest_days"]),
            "away_rest_days": float(context["away_rest_days"]),
            "rest_days_diff": float(context["rest_days_diff"]),
        }

        probs_for_ai = {
            "H": float(p_final["H"]),
            "D": float(p_final["D"]),
            "A": float(p_final["A"]),
        }
        insight = build_event_insights(row_out, probs_for_ai)
        text = insight.get("summary", "")
        events = insight.get("events", [])
        if events:
            text += "\n• " + "\n• ".join(map(str, events))
        row_out["ai_analysis"] = text

        out_rows.append(row_out)

    out_df = pd.DataFrame(out_rows)

    # Remove previous hybrid predictions to avoid duplicates
    clear_existing_hybrid_predictions()

    # Save predictions to database
    for _, row in out_df.iterrows():
        insert_prediction(
            date=str(row["Date"]),
            league=str(row["League"]),
            season=str(row["Season"]),
            home_team=str(row["HomeTeam"]),
            away_team=str(row["AwayTeam"]),
            model_name="hybrid_model",
            home_win_prob=float(row["p_home"]),
            draw_prob=float(row["p_draw"]),
            away_win_prob=float(row["p_away"]),
            predicted_result=str(row["prediction"]),
            expected_home_goals=float(row["expected_home_goals"]),
            expected_away_goals=float(row["expected_away_goals"]),
            expected_total_goals=float(row["expected_total_goals"]),
        )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)

    print(f"\n✅ Saved predictions to: {OUT_PATH}")
    print("✅ Saved predictions to database table: predictions")
    print("\nPrediction distribution:")
    print(out_df["prediction"].value_counts(dropna=False))
    print("\nPreview:")
    print(out_df.head(10).to_string(index=False))


# ---------------- Backtest (Walk-forward) ----------------
def backtest_2526():
    for p in [MATCHES_PATH, POISSON_BUNDLE_PATH, FIXTURES_MODEL_BUNDLE_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing: {p}")

    matches = pd.read_csv(MATCHES_PATH)
    matches = normalise_date_col(matches, "Date")

    matches = matches[matches["FTR"].isin(["H", "D", "A"])].copy()
    matches = matches[matches["Season"].astype(str) == SEASON_LABEL].copy()
    matches = matches[matches["League"].isin(LEAGUES)].copy()

    if matches.empty:
        print("No played matches found for 25/26.")
        return

    matches = matches.sort_values(["League", "Date"]).reset_index(drop=True)

    poisson_bundle = joblib.load(POISSON_BUNDLE_PATH)
    fixtures_bundle = joblib.load(FIXTURES_MODEL_BUNDLE_PATH)
    base_model = fixtures_bundle["model"]
    feature_cols = list(fixtures_bundle.get("feature_cols", []))

    stacker_bundle = load_stacker()
    if stacker_bundle:
        draw_thr = float(stacker_bundle.get("draw_thr", 0.28))
        print(f"[Backtest] Using STACKER ({STACKER_PATH}), draw_thr={draw_thr:.2f}")
    else:
        draw_thr = 0.28
        print("[Backtest] No stacker found. Using dynamic weighting fallback + draw_thr=0.28")

    elo = {}
    for lg in LEAGUES:
        teams = sorted(set(matches.loc[matches["League"] == lg, "HomeTeam"]).union(
            set(matches.loc[matches["League"] == lg, "AwayTeam"])
        ))
        for t in teams:
            elo[(lg, t)] = 1500.0

    y_true, y_pred = [], []
    evaluated = 0

    for _, m in matches.iterrows():
        lg = m["League"]
        d = m["Date"]
        home = m["HomeTeam"]
        away = m["AwayTeam"]
        actual = m["FTR"]

        hist = matches[(matches["League"] == lg) & (matches["Date"] < d)].copy()
        if len(hist) < 6:
            rh = elo.get((lg, home), 1500.0)
            ra = elo.get((lg, away), 1500.0)
            nh, na = update_elo(rh, ra, actual)
            elo[(lg, home)] = nh
            elo[(lg, away)] = na
            continue

        home_elo = float(elo.get((lg, home), 1500.0))
        away_elo = float(elo.get((lg, away), 1500.0))

        feat_row, context = build_match_context_and_ml_row(hist, lg, home, away, d, home_elo, away_elo)

        Xr = pd.DataFrame([feat_row])
        Xr = pd.get_dummies(Xr, columns=["League"], drop_first=True)
        if feature_cols:
            Xr = Xr.reindex(columns=feature_cols, fill_value=0)
        p_ml = model_proba_hda(base_model, Xr)

        _, _, ph, pd_, pa = poisson_predict_one(poisson_bundle, lg, home, away)
        p_pois = {"H": ph, "D": pd_, "A": pa}

        if stacker_bundle:
            p_final = stacker_predict_probs(stacker_bundle, p_pois, p_ml, context)
        else:
            w_dyn = dynamic_weight(p_pois, p_ml)
            p_final = blend_probs(p_pois, p_ml, w_poisson=w_dyn)

        p_final = apply_elite_form_bias(lg, home, away, p_final, hist)

        pred = pick_pred_with_draw_threshold(p_final, draw_thr)

        y_true.append(actual)
        y_pred.append(pred)
        evaluated += 1

        rh = elo.get((lg, home), 1500.0)
        ra = elo.get((lg, away), 1500.0)
        nh, na = update_elo(rh, ra, actual)
        elo[(lg, home)] = nh
        elo[(lg, away)] = na

    print(f"\nEvaluated matches: {evaluated}")
    acc = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {acc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_true, y_pred, labels=["H", "D", "A"]))
    print("Confusion Matrix (H/D/A):")
    print(confusion_matrix(y_true, y_pred, labels=["H", "D", "A"]))


# ---------------- CLI ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-stacker", action="store_true", help="Train and save models/hybrid_stacker.pkl")
    parser.add_argument("--backtest", action="store_true", help="Walk-forward backtest on 25/26 played matches")
    args = parser.parse_args()

    if args.train_stacker:
        for p in [MATCHES_PATH, POISSON_BUNDLE_PATH, FIXTURES_MODEL_BUNDLE_PATH]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing: {p}")

        matches = pd.read_csv(MATCHES_PATH)
        matches = normalise_date_col(matches, "Date")
        matches = matches[matches["FTR"].isin(["H", "D", "A"])].copy()
        matches = matches[matches["League"].isin(LEAGUES)].copy()

        poisson_bundle = joblib.load(POISSON_BUNDLE_PATH)
        fixtures_bundle = joblib.load(FIXTURES_MODEL_BUNDLE_PATH)

        bundle = train_stacker(matches, fixtures_bundle, poisson_bundle)
        os.makedirs(os.path.dirname(STACKER_PATH), exist_ok=True)
        joblib.dump(bundle, STACKER_PATH)
        print(f"\n✅ Saved stacker to: {STACKER_PATH}")
        print(f"Trained on: {bundle['trained_on_seasons']} | Validated on: {bundle['validated_on_season']}")
        print(f"Learned draw_thr: {bundle['draw_thr']:.2f}")
        return

    if args.backtest:
        backtest_2526()
        return

    predict_remaining()


if __name__ == "__main__":
    main()