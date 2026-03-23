# src/evaluate_hybrid.py

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from predict_remaining_hybrid import (
    normalise_date_col,
    update_elo,
    expected_goals_from_table,
    lastn_form,
    venue_stats,
    poisson_predict_one,
    model_proba_hda,
    blend_probs,
    pick_pred,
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

    matches = matches[
        (matches["Season"].astype(str) == SEASON_LABEL) &
        (matches["League"].isin(LEAGUES)) &
        (matches["FTR"].isin(["H", "D", "A"]))
    ].copy()

    matches = matches.sort_values(["League", "Date"]).reset_index(drop=True)

    poisson_bundle = joblib.load(POISSON_BUNDLE_PATH)
    fixtures_bundle = joblib.load(FIXTURES_MODEL_BUNDLE_PATH)

    model = fixtures_bundle["model"]
    feature_cols = fixtures_bundle["feature_cols"]

    # Elo initialisation
    elo = {}
    for (lg, ss), g in matches.groupby(["League", "Season"]):
        teams = sorted(set(g["HomeTeam"]).union(set(g["AwayTeam"])))
        for t in teams:
            elo[(lg, ss, t)] = 1500.0

    y_true = []
    pred_pois = []
    pred_ml = []
    pred_hybrid = []

    for i, m in matches.iterrows():

        lg = m["League"]
        ss = m["Season"]
        d = m["Date"]
        home = m["HomeTeam"]
        away = m["AwayTeam"]
        actual = m["FTR"]

        hist = matches[
            (matches["League"] == lg) &
            (matches["Season"] == ss) &
            (matches["Date"] < d)
        ]

        if len(hist) < 6:
            continue

        # Features
        table_feats = expected_goals_from_table(hist, home, away)
        home_form = lastn_form(hist, home, FORM_N)
        away_form = lastn_form(hist, away, FORM_N)
        home_venue = venue_stats(hist, home, True, VENUE_N)
        away_venue = venue_stats(hist, away, False, VENUE_N)

        home_elo = elo[(lg, ss, home)]
        away_elo = elo[(lg, ss, away)]
        elo_diff = home_elo - away_elo

        feat_row = {
            "League": lg,
            "elo_diff": elo_diff,
            "home_elo": home_elo,
            "away_elo": away_elo,
            "home_last5_points": home_form["lastn_pts"],
            "away_last5_points": away_form["lastn_pts"],
            "last5_points_diff": home_form["lastn_pts"] - away_form["lastn_pts"],
            "home_gfpg_last5": home_form["lastn_gf"],
            "away_gfpg_last5": away_form["lastn_gf"],
            "home_gapg_last5": home_form["lastn_ga"],
            "away_gapg_last5": away_form["lastn_ga"],
            "home_home_ppg": home_venue["venue_ppg"],
            "away_away_ppg": away_venue["venue_ppg"],
            "venue_ppg_diff": home_venue["venue_ppg"] - away_venue["venue_ppg"],
            "home_home_gdpg": home_venue["venue_gdpg"],
            "away_away_gdpg": away_venue["venue_gdpg"],
            "venue_gdpg_diff": home_venue["venue_gdpg"] - away_venue["venue_gdpg"],
            **table_feats
        }

        Xr = pd.DataFrame([feat_row])
        Xr = pd.get_dummies(Xr, columns=["League"], drop_first=True)
        Xr = Xr.reindex(columns=feature_cols, fill_value=0)

        # ML
        p_ml = model_proba_hda(model, Xr)
        ml_pred = pick_pred(p_ml)

        # Poisson
        _, _, ph, pd_, pa = poisson_predict_one(poisson_bundle, lg, home, away)
        p_pois = {"H": ph, "D": pd_, "A": pa}
        pois_pred = pick_pred(p_pois)

        # Hybrid (using tuned weight 0.4 as baseline)
        p_final = blend_probs(p_pois, p_ml, w_poisson=0.4)
        hybrid_pred = pick_pred(p_final)

        y_true.append(actual)
        pred_ml.append(ml_pred)
        pred_pois.append(pois_pred)
        pred_hybrid.append(hybrid_pred)

        # Update Elo
        new_h, new_a = update_elo(home_elo, away_elo, actual)
        elo[(lg, ss, home)] = new_h
        elo[(lg, ss, away)] = new_a

    print("\n--- MODEL COMPARISON (25/26 Backtest) ---")
    print("Poisson Accuracy:", accuracy_score(y_true, pred_pois))
    print("ML Accuracy:", accuracy_score(y_true, pred_ml))
    print("Hybrid Accuracy:", accuracy_score(y_true, pred_hybrid))
    print()
    print("Poisson Macro F1:", f1_score(y_true, pred_pois, average="macro"))
    print("ML Macro F1:", f1_score(y_true, pred_ml, average="macro"))
    print("Hybrid Macro F1:", f1_score(y_true, pred_hybrid, average="macro"))


if __name__ == "__main__":
    main()