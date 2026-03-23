import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

from src.predict_remaining_hybrid import (
    normalise_date_col,
    expected_goals_from_table,
    lastn_form,
    venue_stats,
    update_elo,
    model_proba_hda,
    poisson_predict_one,
    blend_probs,
    pick_pred,
    tune_weight_on_played_2526,
)

MATCHES_PATH = "data/processed/matches_combined.csv"
POISSON_BUNDLE_PATH = "models/poisson_model.pkl"
FIXTURES_MODEL_BUNDLE_PATH = "models/fixtures_model.pkl"

SEASON_LABEL = "25/26"
LEAGUES = ["EPL", "LaLiga"]
FORM_N = 5
VENUE_N = 8

def main():
    matches = pd.read_csv(MATCHES_PATH)
    matches = normalise_date_col(matches, "Date")

    # played matches only
    matches = matches[matches["FTR"].isin(["H", "D", "A"])].copy()
    matches = matches[matches["Season"].astype(str) == SEASON_LABEL].copy()
    matches = matches[matches["League"].isin(LEAGUES)].copy()

    if matches.empty:
        print("No played matches found for 25/26 in matches_combined.csv")
        return

    matches = matches.sort_values(["League", "Date"]).reset_index(drop=True)

    poisson_bundle = joblib.load(POISSON_BUNDLE_PATH)
    fixtures_bundle = joblib.load(FIXTURES_MODEL_BUNDLE_PATH)
    model = fixtures_bundle["model"]
    feature_cols = list(fixtures_bundle.get("feature_cols", []))

    # Tune hybrid weight using early 25/26 played matches (your existing method)
    w_poisson = tune_weight_on_played_2526(matches, fixtures_bundle, poisson_bundle, feature_cols)
    if w_poisson is None:
        w_poisson = 0.40
        print(f"[Hybrid Backtest] Not enough matches to tune. Using default w_poisson={w_poisson:.2f}")
    else:
        print(f"[Hybrid Backtest] Tuned w_poisson={w_poisson:.2f}")

    # Walk-forward Elo per league-season
    elo = {}
    for lg in LEAGUES:
        teams = sorted(set(matches.loc[matches["League"] == lg, "HomeTeam"]).union(
                       set(matches.loc[matches["League"] == lg, "AwayTeam"])))
        for t in teams:
            elo[(lg, t)] = 1500.0

    y_true = []
    y_pred = []

    evaluated = 0

    for i, m in matches.iterrows():
        lg = m["League"]
        d = m["Date"]
        home = m["HomeTeam"]
        away = m["AwayTeam"]
        actual = m["FTR"]

        # History before this match (walk-forward)
        league_hist = matches[(matches["League"] == lg) & (matches["Date"] < d)].copy()

        # Need enough history to create stable features (same idea as your tuning)
        if len(league_hist) < 6:
            # update Elo using the REAL result, then continue
            rh = elo.get((lg, home), 1500.0)
            ra = elo.get((lg, away), 1500.0)
            nh, na = update_elo(rh, ra, actual)
            elo[(lg, home)] = nh
            elo[(lg, away)] = na
            continue

        table_feats = expected_goals_from_table(league_hist, home, away)
        home_form = lastn_form(league_hist, home, FORM_N)
        away_form = lastn_form(league_hist, away, FORM_N)
        home_venue = venue_stats(league_hist, home, want_home=True, n=VENUE_N)
        away_venue = venue_stats(league_hist, away, want_home=False, n=VENUE_N)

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

        # ML probs
        Xr = pd.DataFrame([feat_row])
        Xr = pd.get_dummies(Xr, columns=["League"], drop_first=True)
        if feature_cols:
            Xr = Xr.reindex(columns=feature_cols, fill_value=0)
        p_ml = model_proba_hda(model, Xr)

        # Poisson probs
        lam_h, lam_a, ph, pd_, pa = poisson_predict_one(poisson_bundle, lg, home, away)
        p_pois = {"H": ph, "D": pd_, "A": pa}

        # Blend + pick
        p_final = blend_probs(p_pois, p_ml, w_poisson=w_poisson)
        pred = pick_pred(p_final)

        y_true.append(actual)
        y_pred.append(pred)
        evaluated += 1

        # Update Elo with REAL result (walk-forward)
        rh = elo.get((lg, home), 1500.0)
        ra = elo.get((lg, away), 1500.0)
        nh, na = update_elo(rh, ra, actual)
        elo[(lg, home)] = nh
        elo[(lg, away)] = na

    if evaluated == 0:
        print("Evaluated 0 matches (not enough history).")
        return

    print(f"\nEvaluated matches: {evaluated}")

    acc = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {acc:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=["H", "D", "A"]))

    print("Confusion Matrix (H/D/A):")
    print(confusion_matrix(y_true, y_pred, labels=["H", "D", "A"]))


if __name__ == "__main__":
    main()