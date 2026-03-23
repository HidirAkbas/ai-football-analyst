# src/models/train_fixtures_model.py
# DROP-IN REPLACEMENT (improved fixtures-compatible model)

import os
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score

MATCHES_PATH = "data/processed/matches_combined.csv"
OUT_MODEL_PATH = "models/fixtures_model.pkl"

TRAIN_SEASONS = ["23/24", "24/25"]
TEST_SEASONS = ["25/26"]

FORM_N = 5
VENUE_N = 8


def normalise_date(df, col="Date"):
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


# Elo helpers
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
    # last N matches at requested venue (home-only or away-only)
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
    return {
        "venue_ppg": pts / played,
        "venue_gdpg": (gf - ga) / played,
        "venue_played": played
    }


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


def expected_goals_from_table(league_hist: pd.DataFrame, home: str, away: str) -> dict:
    """
    More realistic expected-goals proxy from in-season history.

    Key fixes:
    - if league history is empty, return sensible defaults
    - if a team has no prior matches, use neutral strengths (1.0), not zeros
    - use a realistic minimum xG floor
    - stop extreme collapse to 0.05
    """
    if league_hist.empty:
        return {
            "league_home_avg": 1.40,
            "league_away_avg": 1.10,
            "home_ppg": 0.0,
            "away_ppg": 0.0,
            "ppg_diff": 0.0,
            "expected_home_goals": 1.35,
            "expected_away_goals": 1.15,
            "expected_total_goals": 2.50,
            "xg_diff": 0.20,
        }

    league_home_avg = float(league_hist["FTHG"].mean())
    league_away_avg = float(league_hist["FTAG"].mean())

    league_home_avg = league_home_avg if league_home_avg > 0 else 1.40
    league_away_avg = league_away_avg if league_away_avg > 0 else 1.10

    def gf_ga_pg(team: str):
        tm = league_hist[
            (league_hist["HomeTeam"] == team) | (league_hist["AwayTeam"] == team)
        ]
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

    # Neutral fallback if team history is missing
    home_att = 1.0 if home_gf_pg is None else (home_gf_pg / max(league_home_avg, 0.01))
    away_att = 1.0 if away_gf_pg is None else (away_gf_pg / max(league_away_avg, 0.01))

    home_def = 1.0 if home_ga_pg is None else (home_ga_pg / max(league_away_avg, 0.01))
    away_def = 1.0 if away_ga_pg is None else (away_ga_pg / max(league_home_avg, 0.01))

    home_ppg = 0.0 if home_ppg is None else float(home_ppg)
    away_ppg = 0.0 if away_ppg is None else float(away_ppg)

    ehg = league_home_avg * home_att * away_def
    eag = league_away_avg * away_att * home_def

    # Realistic bounds
    ehg = float(max(0.60, min(ehg, 4.50)))
    eag = float(max(0.60, min(eag, 4.50)))

    # Extra protection for elite fixtures
    elite_teams = {
        "Arsenal",
        "Manchester City",
        "Liverpool",
        "Chelsea",
        "Manchester United",
        "Real Madrid",
        "Barcelona",
        "Atletico Madrid",
        "Villarreal",
    }

    if home in elite_teams and away in elite_teams:
        ehg = max(ehg, 0.95)
        eag = max(eag, 0.95)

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


def build_features_all_matches(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["League", "Season", "Date"]).reset_index(drop=True)

    # Elo per league-season-team
    elo = {}
    for (lg, ss), g in df.groupby(["League", "Season"]):
        teams = sorted(set(g["HomeTeam"]).union(set(g["AwayTeam"])))
        for t in teams:
            elo[(lg, ss, t)] = 1500.0

    rows = []
    for _, m in df.iterrows():
        if m.get("FTR") not in ["H", "D", "A"]:
            continue

        lg = m["League"]
        ss = m["Season"]
        d = m["Date"]
        home = m["HomeTeam"]
        away = m["AwayTeam"]

        hist = df[
            (df["League"] == lg) &
            (df["Season"] == ss) &
            (df["Date"] < d) &
            (df["FTR"].isin(["H", "D", "A"]))
        ].copy()

        # if no history yet, skip (early-season cold start)
        if len(hist) < 6:
            # still update Elo after match, so future matches have signal
            rh = elo[(lg, ss, home)]
            ra = elo[(lg, ss, away)]
            new_h, new_a = update_elo(rh, ra, m["FTR"])
            elo[(lg, ss, home)] = new_h
            elo[(lg, ss, away)] = new_a
            continue

        table_feats = expected_goals_from_table(hist, home, away)

        home_form = lastn_form(hist, home, FORM_N)
        away_form = lastn_form(hist, away, FORM_N)

        home_venue = venue_stats(hist, home, want_home=True, n=VENUE_N)
        away_venue = venue_stats(hist, away, want_home=False, n=VENUE_N)

        home_elo = elo[(lg, ss, home)]
        away_elo = elo[(lg, ss, away)]
        elo_diff = home_elo - away_elo

        rows.append({
            "League": lg,
            "Season": ss,
            "Date": d,
            "HomeTeam": home,
            "AwayTeam": away,
            "result": m["FTR"],

            "elo_diff": float(elo_diff),
            "home_elo": float(home_elo),
            "away_elo": float(away_elo),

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
        })

        # update Elo after match
        rh = elo[(lg, ss, home)]
        ra = elo[(lg, ss, away)]
        new_h, new_a = update_elo(rh, ra, m["FTR"])
        elo[(lg, ss, home)] = new_h
        elo[(lg, ss, away)] = new_a

    return pd.DataFrame(rows)


def main():
    if not os.path.exists(MATCHES_PATH):
        raise FileNotFoundError(f"Missing {MATCHES_PATH}")

    df = pd.read_csv(MATCHES_PATH)
    df = normalise_date(df, "Date")

    df = df[df["FTR"].isin(["H", "D", "A"])].copy()
    df = df[df["League"].isin(["EPL", "LaLiga"])].copy()

    feats = build_features_all_matches(df)
    if feats.empty:
        raise RuntimeError("No training rows built (check data/date parsing).")

    X = feats.drop(columns=["result", "Date", "Season", "HomeTeam", "AwayTeam"], errors="ignore").copy()
    X = pd.get_dummies(X, columns=["League"], drop_first=True)
    y = feats["result"].astype(str)

    feature_cols = list(X.columns)

    train_mask = feats["Season"].isin(TRAIN_SEASONS)
    test_mask = feats["Season"].isin(TEST_SEASONS)

    X_train = X.loc[train_mask].copy()
    y_train = y.loc[train_mask].copy()
    X_test = X.loc[test_mask].copy()
    y_test = y.loc[test_mask].copy()

    if len(X_test) == 0:
        print("⚠ No 25/26 rows found for testing. Training anyway.")
    else:
        # Align columns
        X_test = X_test.reindex(columns=feature_cols, fill_value=0)

    rf = RandomForestClassifier(
        n_estimators=1400,
        random_state=42,
        max_depth=16,
        min_samples_leaf=2,
        min_samples_split=4,
        max_features=0.6,
        class_weight="balanced_subsample",
        n_jobs=-1
    )
    rf.fit(X_train, y_train)

    if len(X_test) > 0:
        preds = rf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro")

        print("\n=== Fixtures Model Evaluation (train 23/24+24/25, test 25/26) ===")
        print("Test rows:", len(X_test))
        print("Accuracy:", round(acc, 4))
        print("Macro F1:", round(macro_f1, 4))
        print(classification_report(y_test, preds))
    else:
        acc = macro_f1 = None

    os.makedirs("models", exist_ok=True)
    bundle = {
        "model_name": "fixtures_rf_v2",
        "model": rf,
        "feature_cols": feature_cols,
        "train_seasons": TRAIN_SEASONS,
        "test_seasons": TEST_SEASONS,
        "notes": "Fixtures-compatible RF with Elo + form + venue + expected-goals-from-table."
    }
    joblib.dump(bundle, OUT_MODEL_PATH)
    print(f"✅ Saved fixtures model to: {OUT_MODEL_PATH}")


if __name__ == "__main__":
    main()