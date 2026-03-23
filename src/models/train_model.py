# src/models/train_model.py
# DROP-IN REPLACEMENT (improved + hybrid-aligned features)

import os
import json
import math
import joblib
import numpy as np
import pandas as pd


from src.database.db_utils import insert_model_run
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from sklearn.calibration import CalibratedClassifierCV

try:
    from scipy.stats import randint
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False


INPUT_PATH = "data/processed/matches_combined.csv"
UNDERSTAT_PATH = "data/processed/understat_results.csv"

MODELS_DIR = "models"
FEATURES_OUT = "data/processed/features_for_model.csv"
METRICS_OUT = os.path.join(MODELS_DIR, "metrics.json")

TRAIN_SEASONS = ["23/24", "24/25"]
TEST_SEASONS = ["25/26"]

INNER_TRAIN_SEASONS = ["23/24"]
INNER_VAL_SEASONS = ["24/25"]

FORM_N = 5
H2H_MAX_N = 4
VENUE_N = 8

NEUTRAL_PROBS = {
    "EPL": (0.45, 0.27, 0.28),
    "LaLiga": (0.46, 0.26, 0.28),
}

TEAM_NAME_MAP = {
    "EPL": {
        "Man United": "Manchester United",
        "Man City": "Manchester City",
        "Spurs": "Tottenham",
        "Wolves": "Wolverhampton Wanderers",
        "West Brom": "West Bromwich Albion",
        "Nott'm Forest": "Nottingham Forest",
        "Sheff Utd": "Sheffield United",
        "Sheff Wed": "Sheffield Wednesday",
        "QPR": "Queens Park Rangers",
    },
    "LaLiga": {
        "Ath Madrid": "Atletico Madrid",
        "Ath Bilbao": "Athletic Club",
        "Alaves": "Alavés",
        "Cadiz": "Cádiz",
        "La Coruna": "Deportivo La Coruna",
    }
}

# More weight on the most recent training season
SEASON_SAMPLE_WEIGHTS = {"23/24": 0.9, "24/25": 1.1}

# --- NEW: Elite teams (must match dataset team strings after mapping) ---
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


def safe_float(x):
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return None
        return float(x)
    except Exception:
        return None


def implied_probs_from_odds(oh, od, oa):
    oh = safe_float(oh)
    od = safe_float(od)
    oa = safe_float(oa)
    if oh is None or od is None or oa is None:
        return None, None, None
    if oh <= 1.0001 or od <= 1.0001 or oa <= 1.0001:
        return None, None, None

    pH = 1.0 / oh
    pD = 1.0 / od
    pA = 1.0 / oa
    s = pH + pD + pA
    if s <= 0:
        return None, None, None
    return pH / s, pD / s, pA / s


def pick_market_probs(row):
    for prefix, src in [("B365", "B365"), ("Avg", "Avg"), ("PS", "PS")]:
        pH, pD, pA = implied_probs_from_odds(
            row.get(f"{prefix}H"), row.get(f"{prefix}D"), row.get(f"{prefix}A")
        )
        if pH is not None:
            return pH, pD, pA, src, 0

    league = row.get("League", "EPL")
    pH, pD, pA = NEUTRAL_PROBS.get(league, (0.45, 0.27, 0.28))
    return pH, pD, pA, "None", 1


def entropy3(pH, pD, pA):
    eps = 1e-12
    return -(
        pH * math.log(pH + eps) +
        pD * math.log(pD + eps) +
        pA * math.log(pA + eps)
    )


def points_for_team(ftr, team_is_home: bool):
    if ftr == "D":
        return 1
    if ftr == "H":
        return 3 if team_is_home else 0
    if ftr == "A":
        return 0 if team_is_home else 3
    return 0


def match_goals(row, team_is_home: bool):
    if team_is_home:
        return int(row["FTHG"]), int(row["FTAG"])
    else:
        return int(row["FTAG"]), int(row["FTHG"])


def match_xg(row, team_is_home: bool):
    xgh = safe_float(row.get("xG_home"))
    xga = safe_float(row.get("xG_away"))
    if xgh is None or xga is None:
        return 0.0, 0.0
    if team_is_home:
        return float(xgh), float(xga)
    else:
        return float(xga), float(xgh)


def venue_record(df: pd.DataFrame, team: str, hist_idxs: list, want_home: bool, n: int):
    played = wins = draws = losses = 0
    pts = gf = ga = 0

    for idx in reversed(hist_idxs):
        r = df.loc[idx]
        team_is_home = (r["HomeTeam"] == team)
        if want_home != team_is_home:
            continue

        played += 1
        pts += points_for_team(r["FTR"], team_is_home)
        gff, gaa = match_goals(r, team_is_home)
        gf += gff
        ga += gaa

        if r["FTR"] == "D":
            draws += 1
        elif (r["FTR"] == "H" and team_is_home) or (r["FTR"] == "A" and not team_is_home):
            wins += 1
        else:
            losses += 1

        if played >= n:
            break

    if played == 0:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0

    pts_per_game = pts / played
    win_rate = wins / played
    draw_rate = draws / played
    loss_rate = losses / played
    gd_per_game = (gf - ga) / played
    return played, pts_per_game, win_rate, draw_rate, loss_rate, gd_per_game


# ---------- Elo ----------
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


def normalise_dates(df: pd.DataFrame, col: str):
    df[col] = pd.to_datetime(df[col], dayfirst=True, errors="coerce", format="mixed")
    df = df.dropna(subset=[col]).copy()
    df[col] = df[col].dt.date
    return df


def apply_name_map(df: pd.DataFrame, league_col="League", home_col="HomeTeam", away_col="AwayTeam"):
    def fix(team, league):
        league_map = TEAM_NAME_MAP.get(league, {})
        return league_map.get(team, team)

    df[home_col] = [fix(t, lg) for t, lg in zip(df[home_col], df[league_col])]
    df[away_col] = [fix(t, lg) for t, lg in zip(df[away_col], df[league_col])]
    return df


def merge_understat_xg(matches: pd.DataFrame) -> pd.DataFrame:
    if not os.path.exists(UNDERSTAT_PATH):
        print(f"[!] Understat file not found at {UNDERSTAT_PATH}. Continuing without xG features.")
        matches["xG_home"] = 0.0
        matches["xG_away"] = 0.0
        matches["xg_merged"] = 0
        return matches

    us = pd.read_csv(UNDERSTAT_PATH)

    matches = normalise_dates(matches, "Date")
    us = normalise_dates(us, "Date")

    matches = apply_name_map(matches, "League", "HomeTeam", "AwayTeam")
    us = apply_name_map(us, "League", "HomeTeam", "AwayTeam")

    merged = matches.merge(
        us[["League", "Season", "Date", "HomeTeam", "AwayTeam", "xG_home", "xG_away"]],
        on=["League", "Season", "Date", "HomeTeam", "AwayTeam"],
        how="left",
    )

    merged["xg_merged"] = (~merged["xG_home"].isna()).astype(int)
    merged["xG_home"] = merged["xG_home"].fillna(0.0).astype(float)
    merged["xG_away"] = merged["xG_away"].fillna(0.0).astype(float)

    merge_rate = merged["xg_merged"].mean() if len(merged) else 0.0
    print(f"✅ Understat merge rate: {merge_rate:.2%} (exact matches)")
    return merged


# ---------- NEW: form score + rest days + elite helpers ----------
def is_elite(league: str, team: str) -> int:
    return 1 if team in ELITE_TEAMS.get(league, set()) else 0


def form_score_from_points(points: int, n: int) -> float:
    # points range [0, 3n] => score [0,1]
    denom = max(3 * n, 1)
    return float(np.clip(points / denom, 0.0, 1.0))


def last_played_date(df: pd.DataFrame, hist_idxs: list) -> object:
    if not hist_idxs:
        return None
    # hist_idxs are indices in df; take last idx and return its date
    last_idx = hist_idxs[-1]
    return df.loc[last_idx, "Date"]


def rest_days(cur_date, prev_date) -> int:
    if prev_date is None:
        return 7
    try:
        d0 = pd.to_datetime(prev_date)
        d1 = pd.to_datetime(cur_date)
        return max(int((d1 - d0).days), 0)
    except Exception:
        return 7


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df[df["FTR"].isin(["H", "D", "A"])].copy()
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce")
    df = df.dropna(subset=["FTHG", "FTAG"]).copy()

    for c in ["B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA", "PSH", "PSD", "PSA"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).copy()
    df = df.sort_values(["League", "Season", "Date"]).reset_index(drop=True)

    team_hist = {}
    pair_hist = {}

    # standings per league-season
    standings = {}
    for (lg, ss), g in df.groupby(["League", "Season"]):
        teams = sorted(set(g["HomeTeam"]).union(set(g["AwayTeam"])))
        for t in teams:
            standings[(lg, ss, t)] = {"pts": 0, "gf": 0, "ga": 0}

    # elo per league-season
    elo = {}
    for (lg, ss), g in df.groupby(["League", "Season"]):
        teams = sorted(set(g["HomeTeam"]).union(set(g["AwayTeam"])))
        for t in teams:
            elo[(lg, ss, t)] = 1500.0

    def table_positions(lg, ss):
        teams = [k[2] for k in standings.keys() if k[0] == lg and k[1] == ss]
        table = []
        for t in teams:
            s = standings[(lg, ss, t)]
            gd = s["gf"] - s["ga"]
            table.append((t, s["pts"], gd, s["gf"]))
        table.sort(key=lambda x: (-x[1], -(x[2]), -(x[3]), x[0]))
        return {t: i + 1 for i, (t, *_rest) in enumerate(table)}

    rows = []

    for i, row in df.iterrows():
        league = row["League"]
        season = row["Season"]
        home = row["HomeTeam"]
        away = row["AwayTeam"]
        ftr = row["FTR"]
        cur_date = row["Date"]

        # market odds -> implied probs
        pH, pD, pA, market_src, odds_missing = pick_market_probs(row)
        ent = entropy3(pH, pD, pA)
        fav_prob = max(pH, pD, pA)
        second_prob = sorted([pH, pD, pA], reverse=True)[1]
        market_spread = fav_prob - second_prob

        # league table snapshot pre-match
        pos_map = table_positions(league, season)
        home_pos = pos_map[home]
        away_pos = pos_map[away]

        home_s = standings[(league, season, home)]
        away_s = standings[(league, season, away)]
        home_pts_total = home_s["pts"]
        away_pts_total = away_s["pts"]
        home_gd_total = home_s["gf"] - home_s["ga"]
        away_gd_total = away_s["gf"] - away_s["ga"]

        # elo snapshot pre-match
        home_elo = float(elo[(league, season, home)])
        away_elo = float(elo[(league, season, away)])
        elo_diff = home_elo - away_elo

        # histories
        home_hist = team_hist.get((league, season, home), [])
        away_hist = team_hist.get((league, season, away), [])
        a, b = sorted([home, away])
        h2h_hist = pair_hist.get((league, season, a, b), [])

        # venue records (pre-match)
        home_home_played, home_home_ppg, home_home_wr, home_home_dr, home_home_lr, home_home_gdpg = venue_record(
            df, home, home_hist, want_home=True, n=VENUE_N
        )
        away_away_played, away_away_ppg, away_away_wr, away_away_dr, away_away_lr, away_away_gdpg = venue_record(
            df, away, away_hist, want_home=False, n=VENUE_N
        )

        # --- NEW: rest days ---
        home_prev_date = last_played_date(df, home_hist)
        away_prev_date = last_played_date(df, away_hist)
        home_rest = rest_days(cur_date, home_prev_date)
        away_rest = rest_days(cur_date, away_prev_date)

        # Only create a feature row if we have enough history
        if len(home_hist) >= FORM_N and len(away_hist) >= FORM_N:
            home_idx = home_hist[-FORM_N:]
            away_idx = away_hist[-FORM_N:]

            home_lastN_pts = away_lastN_pts = 0
            home_lastN_gf = home_lastN_ga = 0
            away_lastN_gf = away_lastN_ga = 0

            home_lastN_xgf = home_lastN_xga = 0.0
            away_lastN_xgf = away_lastN_xga = 0.0

            home_xg_obs = 0
            away_xg_obs = 0

            for idx in home_idx:
                r = df.loc[idx]
                team_is_home = (r["HomeTeam"] == home)
                home_lastN_pts += points_for_team(r["FTR"], team_is_home)
                gf, ga = match_goals(r, team_is_home)
                home_lastN_gf += gf
                home_lastN_ga += ga

                xgf, xga = match_xg(r, team_is_home)
                home_lastN_xgf += xgf
                home_lastN_xga += xga
                if xgf > 0.0 or xga > 0.0:
                    home_xg_obs += 1

            for idx in away_idx:
                r = df.loc[idx]
                team_is_home = (r["HomeTeam"] == away)
                away_lastN_pts += points_for_team(r["FTR"], team_is_home)
                gf, ga = match_goals(r, team_is_home)
                away_lastN_gf += gf
                away_lastN_ga += ga

                xgf, xga = match_xg(r, team_is_home)
                away_lastN_xgf += xgf
                away_lastN_xga += xga
                if xgf > 0.0 or xga > 0.0:
                    away_xg_obs += 1

            # per-game (hybrid-aligned)
            home_gfpg = home_lastN_gf / FORM_N
            away_gfpg = away_lastN_gf / FORM_N
            combined_avg_scored = home_gfpg + away_gfpg

            home_xgfpg = home_lastN_xgf / FORM_N
            home_xgapg = home_lastN_xga / FORM_N
            away_xgfpg = away_lastN_xgf / FORM_N
            away_xgapg = away_lastN_xga / FORM_N

            # draw-aware signals you already had
            table_pos_abs_diff = abs(home_pos - away_pos)
            table_pts_abs_diff = abs(home_pts_total - away_pts_total)
            abs_lastN_pts_diff = abs(home_lastN_pts - away_lastN_pts)

            strength_gap_abs = abs(elo_diff)
            draw_strength_signal = 1.0 / (1.0 + strength_gap_abs)

            xg_gap_abs = abs((home_lastN_xgf - home_lastN_xga) - (away_lastN_xgf - away_lastN_xga))
            xg_balance_signal = 1.0 / (1.0 + xg_gap_abs)

            xg_close_ind = 1 if abs((home_xgfpg - home_xgapg) - (away_xgfpg - away_xgapg)) < 0.25 else 0
            low_scoring_ind = 1 if combined_avg_scored < 2.2 else 0
            tight_table_ind = 1 if table_pos_abs_diff <= 3 else 0
            tight_form_ind = 1 if abs_lastN_pts_diff <= 2 else 0

            # --- NEW: elite + form score features (hybrid idea but learned) ---
            home_is_elite = is_elite(league, home)
            away_is_elite = is_elite(league, away)

            home_form_score_5 = form_score_from_points(home_lastN_pts, FORM_N)
            away_form_score_5 = form_score_from_points(away_lastN_pts, FORM_N)

            # soft strength boosts (the model learns how much they matter)
            elite_form_boost_home = float(home_is_elite) * home_form_score_5
            elite_form_boost_away = float(away_is_elite) * away_form_score_5
            elite_form_boost_diff = elite_form_boost_home - elite_form_boost_away

            # H2H
            h2h_n = min(H2H_MAX_N, len(h2h_hist))
            home_h2h_pts = 0
            away_h2h_pts = 0
            if h2h_n > 0:
                for idx in h2h_hist[-h2h_n:]:
                    r = df.loc[idx]
                    if r["HomeTeam"] == home and r["AwayTeam"] == away:
                        home_h2h_pts += points_for_team(r["FTR"], True)
                        away_h2h_pts += points_for_team(r["FTR"], False)
                    elif r["HomeTeam"] == away and r["AwayTeam"] == home:
                        home_h2h_pts += points_for_team(r["FTR"], False)
                        away_h2h_pts += points_for_team(r["FTR"], True)

            rows.append({
                "Date": cur_date,
                "Season": season,
                "League": league,
                "HomeTeam": home,
                "AwayTeam": away,


                # Market
                "p_home": pH,
                "p_draw": pD,
                "p_away": pA,
                "market_entropy": ent,
                "market_spread": market_spread,
                "odds_missing": odds_missing,

                "market_src_B365": 1 if market_src == "B365" else 0,
                "market_src_Avg": 1 if market_src == "Avg" else 0,
                "market_src_PS": 1 if market_src == "PS" else 0,
                "market_src_None": 1 if market_src == "None" else 0,

                # Table
                "home_table_pos": home_pos,
                "away_table_pos": away_pos,
                "table_pos_abs_diff": table_pos_abs_diff,
                "table_pts_abs_diff": table_pts_abs_diff,
                "table_pts_diff": home_pts_total - away_pts_total,
                "table_gd_diff": (home_gd_total - away_gd_total),

                # Elo
                "home_elo": home_elo,
                "away_elo": away_elo,
                "elo_diff": elo_diff,

                # Venue form
                "home_home_played": home_home_played,
                "away_away_played": away_away_played,
                "home_home_ppg": home_home_ppg,
                "away_away_ppg": away_away_ppg,
                "home_home_win_rate": home_home_wr,
                "home_home_draw_rate": home_home_dr,
                "home_home_loss_rate": home_home_lr,
                "away_away_win_rate": away_away_wr,
                "away_away_draw_rate": away_away_dr,
                "away_away_loss_rate": away_away_lr,
                "venue_ppg_diff": home_home_ppg - away_away_ppg,
                "venue_gdpg_diff": home_home_gdpg - away_away_gdpg,

                # Classic form (points)
                "home_last5_points": home_lastN_pts,
                "away_last5_points": away_lastN_pts,
                "last5_points_diff": home_lastN_pts - away_lastN_pts,
                "combined_avg_scored_last5": combined_avg_scored,

                # Rolling xG trends (hybrid-aligned per-game)
                "home_xgfpg_last5": home_xgfpg,
                "home_xgapg_last5": home_xgapg,
                "away_xgfpg_last5": away_xgfpg,
                "away_xgapg_last5": away_xgapg,
                "xgfpg_diff_last5": home_xgfpg - away_xgfpg,
                "xgapg_diff_last5": home_xgapg - away_xgapg,
                "xg_balance_diff_last5": (home_xgfpg - home_xgapg) - (away_xgfpg - away_xgapg),
                "home_xg_obs_last5": home_xg_obs,
                "away_xg_obs_last5": away_xg_obs,

                # Draw-aware
                "xg_close_ind": xg_close_ind,
                "draw_strength_signal": draw_strength_signal,
                "xg_balance_signal": xg_balance_signal,
                "low_scoring_ind": low_scoring_ind,
                "tight_table_ind": tight_table_ind,
                "tight_form_ind": tight_form_ind,

                # NEW: Rest days
                "home_rest_days": float(home_rest),
                "away_rest_days": float(away_rest),
                "rest_days_diff": float(home_rest - away_rest),

                # NEW: Elite & form-score features
                "home_is_elite": float(home_is_elite),
                "away_is_elite": float(away_is_elite),
                "elite_flag_diff": float(home_is_elite - away_is_elite),
                "home_form_score_5": float(home_form_score_5),
                "away_form_score_5": float(away_form_score_5),
                "form_score_diff_5": float(home_form_score_5 - away_form_score_5),
                "elite_form_boost_home": float(elite_form_boost_home),
                "elite_form_boost_away": float(elite_form_boost_away),
                "elite_form_boost_diff": float(elite_form_boost_diff),

                # H2H
                "h2h_n": h2h_n,
                "home_h2h_points": home_h2h_pts,
                "away_h2h_points": away_h2h_pts,
                "h2h_points_diff": home_h2h_pts - away_h2h_pts,

                "result": ftr
            })

        # Update histories
        team_hist.setdefault((league, season, home), []).append(i)
        team_hist.setdefault((league, season, away), []).append(i)
        pair_hist.setdefault((league, season, a, b), []).append(i)

        # Update standings (with this match result)
        gf_h, ga_h = int(row["FTHG"]), int(row["FTAG"])
        standings[(league, season, home)]["gf"] += gf_h
        standings[(league, season, home)]["ga"] += ga_h
        standings[(league, season, home)]["pts"] += points_for_team(ftr, True)

        standings[(league, season, away)]["gf"] += ga_h
        standings[(league, season, away)]["ga"] += gf_h
        standings[(league, season, away)]["pts"] += points_for_team(ftr, False)

        # Update Elo
        new_home, new_away = update_elo(home_elo, away_elo, ftr)
        elo[(league, season, home)] = new_home
        elo[(league, season, away)] = new_away

    feats = pd.DataFrame(rows)

# ensure numeric types
    non_numeric_keep = ["Date", "Season", "League", "HomeTeam", "AwayTeam", "result"]

    for c in feats.columns:
         if c not in non_numeric_keep and feats[c].dtype == object:
             feats[c] = pd.to_numeric(feats[c], errors="coerce")

# fill missing numeric values
    feats = feats.fillna(0)

    return feats


def eval_and_print(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average="macro")
    weighted = f1_score(y_true, y_pred, average="weighted")

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"Macro F1: {macro:.4f}")
    print(f"Weighted F1: {weighted:.4f}")
    print(classification_report(y_true, y_pred, digits=4))
    print("Confusion Matrix (labels H/D/A):")
    print(confusion_matrix(y_true, y_pred, labels=["H", "D", "A"]))

    return {"accuracy": float(acc), "macro_f1": float(macro), "weighted_f1": float(weighted)}


def _build_xy(feats_df: pd.DataFrame):
    drop_cols = ["result", "Season", "Date", "HomeTeam", "AwayTeam"]
    drop_cols = [c for c in drop_cols if c in feats_df.columns]

    X = pd.get_dummies(
        feats_df.drop(columns=drop_cols),
        columns=["League"],
        drop_first=True
    )
    y = feats_df["result"].values
    return X, y


def _align_test_to_train(X_train: pd.DataFrame, X_any: pd.DataFrame):
    return X_any.reindex(columns=X_train.columns, fill_value=0)


def predict_with_draw_threshold(model, X, thr=0.30):
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    if "D" not in classes:
        return model.predict(X)

    iD = classes.index("D")
    preds = []
    for p in proba:
        if p[iD] >= thr:
            preds.append("D")
        else:
            preds.append(classes[int(np.argmax(p))])
    return np.array(preds)


def tune_draw_threshold(model, X_val, y_val, thresholds=None):
    if thresholds is None:
        thresholds = [0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38]

    best_thr = None
    best_macro = -1.0
    best_acc = -1.0

    for thr in thresholds:
        preds = predict_with_draw_threshold(model, X_val, thr=thr)
        acc = accuracy_score(y_val, preds)
        macro = f1_score(y_val, preds, average="macro")
        if (macro > best_macro) or (macro == best_macro and acc > best_acc):
            best_macro = macro
            best_acc = acc
            best_thr = thr

    return best_thr, float(best_acc), float(best_macro)


def _season_weights_for_rows(seasons_series: pd.Series):
    return seasons_series.map(SEASON_SAMPLE_WEIGHTS).fillna(1.0).astype(float).values


def main():
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Missing: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)
    df = merge_understat_xg(df)

    feats = build_features(df)
    if feats.empty:
        raise RuntimeError("No feature rows created. Check FORM_N/VENUE_N or your dataset integrity.")

    os.makedirs("data/processed", exist_ok=True)
    feats.to_csv(FEATURES_OUT, index=False)

    print(f"\n✅ Features saved to: {FEATURES_OUT}")
    print(f"Feature rows: {len(feats)}")
    print("Seasons:", sorted(feats["Season"].unique().tolist()))
    print("Leagues:", sorted(feats["League"].unique().tolist()))

    train_all = feats[feats["Season"].isin(TRAIN_SEASONS)].copy()
    test = feats[feats["Season"].isin(TEST_SEASONS)].copy()

    print(f"Train rows ({TRAIN_SEASONS}): {len(train_all)}")
    print(f"Test rows ({TEST_SEASONS}): {len(test)}")

    X_train_all, y_train_all = _build_xy(train_all)
    X_test, y_test = _build_xy(test)
    X_test = _align_test_to_train(X_train_all, X_test)

    os.makedirs(MODELS_DIR, exist_ok=True)

    metrics = {
        "train_seasons": TRAIN_SEASONS,
        "test_seasons": TEST_SEASONS,
        "n_train": int(len(train_all)),
        "n_test": int(len(test)),
        "form_n": FORM_N,
        "h2h_max_n": H2H_MAX_N,
        "venue_n": VENUE_N,
        "feature_count": int(X_train_all.shape[1]),
        "understat_merge_used": int("home_xgfpg_last5" in X_train_all.columns),
        "season_sample_weights": SEASON_SAMPLE_WEIGHTS,
        "elite_teams_used": {k: sorted(list(v)) for k, v in ELITE_TEAMS.items()},
    }

    sample_w = _season_weights_for_rows(train_all["Season"])

    # ---------------------------
    # Logistic Regression
    # ---------------------------
    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=8000,
            class_weight="balanced",
            C=0.8
        ))
    ])
    logreg.fit(X_train_all, y_train_all, model__sample_weight=sample_w)
    metrics["logreg_balanced"] = eval_and_print(
        "Logistic Regression (balanced + recency weights)", y_test, logreg.predict(X_test)
    )

    # ---------------------------
    # Random Forest baseline
    # ---------------------------
    rf_base = RandomForestClassifier(
        n_estimators=2400,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True
    )
    rf_base.fit(X_train_all, y_train_all, sample_weight=sample_w)
    metrics["rf_balanced"] = eval_and_print(
        "Random Forest (balanced + recency weights)", y_test, rf_base.predict(X_test)
    )

    # ---------------------------
    # Random Forest tuning (macro F1)
    # ---------------------------
    rf_tuned = None
    if SCIPY_OK:
        groups = train_all["Season"].values
        n_splits = min(5, len(pd.unique(groups)))
        cv = GroupKFold(n_splits=n_splits)

        rf_search_base = RandomForestClassifier(
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
            bootstrap=True
        )

        param_dist = {
            "n_estimators": randint(600, 2400),
            "max_depth": [None, 8, 12, 16, 20, 28, 36],
            "min_samples_split": randint(2, 20),
            "min_samples_leaf": randint(1, 10),
            "max_features": ["sqrt", "log2", 0.35, 0.45, 0.6, 0.8],
        }

        print("\n[RF] Running RandomizedSearchCV (scoring=macro_f1, grouped by Season)...")
        rf_search = RandomizedSearchCV(
            rf_search_base,
            param_distributions=param_dist,
            n_iter=50,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            random_state=42
        )
        rf_search.fit(X_train_all, y_train_all, groups=groups)
        rf_tuned = rf_search.best_estimator_
        metrics["rf_tuned_params"] = rf_search.best_params_
        print("✅ Best RF params:", rf_search.best_params_)

        rf_tuned.fit(X_train_all, y_train_all, sample_weight=sample_w)
        metrics["rf_tuned"] = eval_and_print(
            "Random Forest (tuned, macro_f1 CV)", y_test, rf_tuned.predict(X_test)
        )
    else:
        print("\n[!] scipy not available -> skipping RandomizedSearchCV tuning.")
        metrics["rf_tuned"] = {"skipped": "scipy not installed"}

    # ---------------------------
    # RF Feature selection (top-K importance)
    # ---------------------------
    rf_fs = None
    top_feats = None
    if rf_tuned is not None:
        imp = rf_tuned.feature_importances_
        feat_names = np.array(X_train_all.columns)
        imp_df = pd.DataFrame({"feature": feat_names, "importance": imp}).sort_values("importance", ascending=False)

        TOP_K = 25
        top_feats = imp_df.head(TOP_K)["feature"].tolist()

        X_train_fs = X_train_all[top_feats]
        X_test_fs = X_test[top_feats]

        rf_fs = RandomForestClassifier(
            **metrics["rf_tuned_params"],
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
            bootstrap=True
        )
        rf_fs.fit(X_train_fs, y_train_all, sample_weight=sample_w)

        metrics["rf_tuned_topk"] = eval_and_print(
            f"RF tuned + top{TOP_K} feats", y_test, rf_fs.predict(X_test_fs)
        )
        metrics["rf_topk_features"] = top_feats

    # ---------------------------
    # RF Probability calibration
    # ---------------------------
    rf_cal = None
    rf_for_cal = rf_fs if rf_fs is not None else rf_tuned if rf_tuned is not None else rf_base
    X_train_for_cal = X_train_all if (rf_fs is None or top_feats is None) else X_train_all[top_feats]
    X_test_for_cal = X_test if (rf_fs is None or top_feats is None) else X_test[top_feats]

    try:
        rf_cal = CalibratedClassifierCV(rf_for_cal, method="isotonic", cv=3)
        rf_cal.fit(X_train_for_cal, y_train_all, sample_weight=sample_w)
        metrics["rf_calibrated"] = eval_and_print(
            "RF (calibrated)", y_test, rf_cal.predict(X_test_for_cal)
        )
    except Exception as e:
        print("\n[!] Calibration skipped (error):", str(e))
        metrics["rf_calibrated"] = {"error": str(e)}
        rf_cal = None

    # ---------------------------
    # Draw threshold tuning
    # ---------------------------
    draw_thr = None
    if rf_cal is not None and all(s in TRAIN_SEASONS for s in (INNER_TRAIN_SEASONS + INNER_VAL_SEASONS)):
        inner_train = feats[feats["Season"].isin(INNER_TRAIN_SEASONS)].copy()
        inner_val = feats[feats["Season"].isin(INNER_VAL_SEASONS)].copy()

        if len(inner_train) > 0 and len(inner_val) > 0:
            X_it, y_it = _build_xy(inner_train)
            X_iv, y_iv = _build_xy(inner_val)

            X_it = _align_test_to_train(X_train_all, X_it)
            X_iv = _align_test_to_train(X_train_all, X_iv)

            if top_feats is not None:
                X_it = X_it[top_feats]
                X_iv = X_iv[top_feats]

            w_it = _season_weights_for_rows(inner_train["Season"])

            rf_cal_inner = CalibratedClassifierCV(rf_for_cal, method="isotonic", cv=3)
            rf_cal_inner.fit(X_it, y_it, sample_weight=w_it)

            draw_thr, val_acc, val_macro = tune_draw_threshold(rf_cal_inner, X_iv, y_iv)
            metrics["rf_draw_threshold_tuning"] = {
                "inner_train_seasons": INNER_TRAIN_SEASONS,
                "inner_val_seasons": INNER_VAL_SEASONS,
                "best_thr": float(draw_thr),
                "val_acc": float(val_acc),
                "val_macro_f1": float(val_macro)
            }

            y_pred_thr = predict_with_draw_threshold(rf_cal, X_test_for_cal, thr=draw_thr)
            metrics["rf_calibrated_draw_threshold"] = eval_and_print(
                f"RF calibrated + draw_thr={draw_thr}", y_test, y_pred_thr
            )
        else:
            metrics["rf_draw_threshold_tuning"] = {"skipped": "inner train/val seasons empty"}
    else:
        metrics["rf_draw_threshold_tuning"] = {"skipped": "calibrated model not available or inner seasons mismatch"}

    # ---------------------------
    # XGBoost (label-encoded)
    # ---------------------------
    xgb_model = None
    xgb_label_map = None
    try:
        from xgboost import XGBClassifier

        label_order = ["H", "D", "A"]
        xgb_label_map = {lab: i for i, lab in enumerate(label_order)}
        inv_map = {i: lab for lab, i in xgb_label_map.items()}
        y_train_enc = np.array([xgb_label_map[v] for v in y_train_all])
        y_test_enc = np.array([xgb_label_map[v] for v in y_test])

        xgb_model = XGBClassifier(
            n_estimators=1600,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=42
        )
        xgb_model.fit(X_train_all, y_train_enc, sample_weight=sample_w)
        pred_enc = np.argmax(xgb_model.predict_proba(X_test), axis=1)
        pred = np.array([inv_map[i] for i in pred_enc])

        metrics["xgboost"] = eval_and_print("XGBoost (label-encoded)", y_test, pred)

    except Exception as e:
        print("\n[!] XGBoost not run (not installed or error).")
        print("    Install with: python3 -m pip install xgboost")
        metrics["xgboost"] = {"error": str(e)}

    # ---------------------------
    # Choose best by macro F1
    # ---------------------------
    candidates = {
        "logreg_balanced": (metrics["logreg_balanced"]["macro_f1"], logreg, list(X_train_all.columns), None, None),
        "rf_balanced": (metrics["rf_balanced"]["macro_f1"], rf_base, list(X_train_all.columns), None, None),
    }

    if isinstance(metrics.get("rf_tuned"), dict) and "macro_f1" in metrics["rf_tuned"] and rf_tuned is not None:
        candidates["rf_tuned"] = (metrics["rf_tuned"]["macro_f1"], rf_tuned, list(X_train_all.columns), None, None)

    if isinstance(metrics.get("rf_tuned_topk"), dict) and "macro_f1" in metrics["rf_tuned_topk"] and rf_fs is not None:
        candidates["rf_tuned_topk"] = (metrics["rf_tuned_topk"]["macro_f1"], rf_fs, top_feats, None, None)

    if isinstance(metrics.get("rf_calibrated"), dict) and "macro_f1" in metrics["rf_calibrated"] and rf_cal is not None:
        cand_cols = list(X_train_all.columns) if top_feats is None else top_feats
        candidates["rf_calibrated"] = (metrics["rf_calibrated"]["macro_f1"], rf_cal, cand_cols, None, None)

    if isinstance(metrics.get("rf_calibrated_draw_threshold"), dict) and "macro_f1" in metrics["rf_calibrated_draw_threshold"] and rf_cal is not None and draw_thr is not None:
        cand_cols = list(X_train_all.columns) if top_feats is None else top_feats
        candidates["rf_calibrated_draw_threshold"] = (metrics["rf_calibrated_draw_threshold"]["macro_f1"], rf_cal, cand_cols, float(draw_thr), None)

    if isinstance(metrics.get("xgboost"), dict) and "macro_f1" in metrics["xgboost"] and xgb_model is not None:
        candidates["xgboost"] = (metrics["xgboost"]["macro_f1"], xgb_model, list(X_train_all.columns), None, xgb_label_map)

    best_name, (best_score, best_model, best_cols, best_draw_thr, best_xgb_map) = max(
        candidates.items(), key=lambda kv: kv[1][0]
    )

    bundle = {
        "model_name": best_name,
        "model": best_model,
        "feature_cols": list(best_cols),
        "draw_threshold": best_draw_thr,
        "xgb_label_map": best_xgb_map,
        "metrics": metrics,
    }

    out_path = os.path.join(MODELS_DIR, "best_model.pkl")
    joblib.dump(bundle, out_path)

    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n✅ Best model:", best_name, "| Macro F1:", best_score)
    if best_draw_thr is not None:
        print("✅ Draw threshold saved:", best_draw_thr)
    print("✅ Saved:", out_path)
    print("✅ Metrics:", METRICS_OUT)

    best_metrics = metrics.get(best_name, {})

    best_acc = best_metrics.get("accuracy")
    best_macro = best_metrics.get("macro_f1")
    best_weighted = best_metrics.get("weighted_f1")

    insert_model_run(
        model_name=best_name,
        accuracy=best_acc,
        macro_f1=best_macro,
        weighted_f1=best_weighted,
        trained_on=f"{', '.join(TRAIN_SEASONS)} -> tested on {', '.join(TEST_SEASONS)}",
        notes="Best model selected automatically from train_model.py"
    )

    print("✅ Model run saved to database.")

    best_acc = metrics[best_name]["accuracy"]
    best_macro = metrics[best_name]["macro_f1"]

    insert_model_run(best_name, best_acc, best_macro)

    print("✅ Model run saved to database.")


if __name__ == "__main__":
    main()