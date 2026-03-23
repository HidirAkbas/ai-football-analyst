# src/models/poisson_model.py
# DROP-IN REPLACEMENT (adds Dixon–Coles rho correction + better constraints)

import os
import math
import joblib
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Tuple, List
from scipy.optimize import minimize

INPUT_PATH = "data/processed/matches_combined.csv"
OUT_DIR = "models"
OUT_FILE = os.path.join(OUT_DIR, "poisson_model.pkl")

TRAIN_SEASONS = ["23/24", "24/25"]
TEST_SEASONS = ["25/26"]

SEASON_WEIGHTS = {"23/24": 0.8, "24/25": 1.0, "25/26": 1.2}


@dataclass
class FitConfig:
    max_goals: int = 10
    reg_lambda: float = 0.01


def poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 0.0
    return math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))


def dc_tau(hg: int, ag: int, lam_h: float, lam_a: float, rho: float) -> float:
    # Dixon–Coles adjustment for low scores
    if hg == 0 and ag == 0:
        return 1 - (lam_h * lam_a * rho)
    if hg == 0 and ag == 1:
        return 1 + (lam_h * rho)
    if hg == 1 and ag == 0:
        return 1 + (lam_a * rho)
    if hg == 1 and ag == 1:
        return 1 - rho
    return 1.0


def outcome_probs(lam_h: float, lam_a: float, rho: float, max_goals: int = 10) -> Tuple[float, float, float]:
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


def build_team_index(df_league: pd.DataFrame) -> Dict[str, int]:
    teams = sorted(set(df_league["HomeTeam"]).union(set(df_league["AwayTeam"])))
    return {t: i for i, t in enumerate(teams)}


def fit_league_poisson(df_league: pd.DataFrame, cfg: FitConfig):
    team_to_idx = build_team_index(df_league)
    n = len(team_to_idx)

    home_idx = df_league["HomeTeam"].map(team_to_idx).values
    away_idx = df_league["AwayTeam"].map(team_to_idx).values
    home_goals = df_league["FTHG"].astype(int).values
    away_goals = df_league["FTAG"].astype(int).values
    weights = df_league["Season"].map(SEASON_WEIGHTS).fillna(1.0).astype(float).values

    # params: attack[n], defence[n], log_home_adv, mu, rho
    x0 = np.zeros(2 * n + 3)
    x0[-3] = math.log(1.10)   # log_home_adv
    x0[-2] = 0.0             # mu
    x0[-1] = 0.0             # rho

    def nll(params):
        attack = params[:n]
        defence = params[n:2*n]
        log_home_adv = params[-3]
        mu = params[-2]
        rho = params[-1]

        # keep rho in a sane range to avoid negative probs
        rho = float(np.clip(rho, -0.25, 0.25))

        home_adv = math.exp(log_home_adv)

        lam_h = home_adv * np.exp(mu + attack[home_idx] - defence[away_idx])
        lam_a = np.exp(mu + attack[away_idx] - defence[home_idx])

        # log-likelihood with DC tau adjustment (only impacts low-score terms; we apply via match probability)
        ll = 0.0
        for i in range(len(home_goals)):
            hg = int(home_goals[i])
            ag = int(away_goals[i])
            tau = dc_tau(hg, ag, float(lam_h[i]), float(lam_a[i]), rho)
            if tau <= 0:
                return 1e9
            ll_i = (
                hg * math.log(float(lam_h[i]) + 1e-12) - float(lam_h[i]) - math.lgamma(hg + 1)
                + ag * math.log(float(lam_a[i]) + 1e-12) - float(lam_a[i]) - math.lgamma(ag + 1)
                + math.log(tau)
            )
            ll += ll_i * float(weights[i])

        reg = cfg.reg_lambda * (float(np.sum(attack**2)) + float(np.sum(defence**2)))
        return -float(ll) + float(reg)

    # identifiability constraints: sum(attack)=0, sum(defence)=0
    cons = (
        {"type": "eq", "fun": lambda p: float(np.sum(p[:n]))},
        {"type": "eq", "fun": lambda p: float(np.sum(p[n:2*n]))},
    )

    res = minimize(
        nll,
        x0,
        method="SLSQP",
        constraints=cons,
        options={"maxiter": 2500, "ftol": 1e-8, "disp": False}
    )

    fitted = {
        "success": bool(res.success),
        "message": str(res.message),
        "team_to_idx": team_to_idx,
        "params": res.x,
        "cfg": cfg.__dict__,
    }

    fitted["home_adv"] = float(math.exp(res.x[-3]))
    fitted["mu"] = float(res.x[-2])
    fitted["rho"] = float(np.clip(res.x[-1], -0.25, 0.25))

    return fitted


def predict_one(fitted, home: str, away: str, cfg: FitConfig):
    team_to_idx = fitted["team_to_idx"]
    n = len(team_to_idx)
    params = fitted["params"]

    attack = params[:n]
    defence = params[n:2*n]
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

    ph, pd_, pa = outcome_probs(lam_h, lam_a, rho, cfg.max_goals)
    return lam_h, lam_a, ph, pd_, pa


def evaluate_on_test(df_test: pd.DataFrame, model_by_league, cfg: FitConfig):
    if df_test.empty:
        return {"accuracy": 0.0, "macro_f1": 0.0}

    preds = []
    y_true = df_test["FTR"].values

    for _, r in df_test.iterrows():
        fitted = model_by_league.get(r["League"])
        if fitted is None:
            preds.append("D")
            continue

        _, _, ph, pd_, pa = predict_one(fitted, r["HomeTeam"], r["AwayTeam"], cfg)
        pred = "H" if ph >= pd_ and ph >= pa else ("D" if pd_ >= pa else "A")
        preds.append(pred)

    preds = np.array(preds)
    acc = float(np.mean(preds == y_true))

    def f1_for(label):
        tp = np.sum((preds == label) & (y_true == label))
        fp = np.sum((preds == label) & (y_true != label))
        fn = np.sum((preds != label) & (y_true == label))
        if tp == 0:
            return 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        if prec + rec == 0:
            return 0.0
        return 2 * prec * rec / (prec + rec)

    f1_macro = float((f1_for("H") + f1_for("D") + f1_for("A")) / 3.0)
    return {"accuracy": acc, "macro_f1": f1_macro}


def main():
    cfg = FitConfig()

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Missing: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    needed = {"Date", "League", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"matches_combined.csv missing columns: {sorted(missing)}")

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce", format="mixed")
    df = df.dropna(subset=["Date"])
    df = df[df["FTR"].isin(["H", "D", "A"])].copy()
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce")
    df = df.dropna(subset=["FTHG", "FTAG"])

    df_train = df[df["Season"].isin(TRAIN_SEASONS)].copy()
    df_test = df[df["Season"].isin(TEST_SEASONS)].copy()

    print("Train rows:", len(df_train), "Test rows:", len(df_test))
    print("Leagues:", sorted(df["League"].unique().tolist()))

    model_by_league = {}
    for league in sorted(df_train["League"].unique()):
        df_l = df_train[df_train["League"] == league].copy()
        fitted = fit_league_poisson(df_l, cfg)
        model_by_league[league] = fitted
        print(f"\n=== {league} Poisson Fit (DC) ===")
        print("success:", fitted["success"], "|", fitted["message"])
        print("mu:", round(fitted["mu"], 4), "home_adv:", round(fitted["home_adv"], 4), "rho:", round(fitted["rho"], 4))

    eval_res = evaluate_on_test(df_test, model_by_league, cfg)
    print("\n=== Poisson Evaluation (25/26) ===")
    print("Accuracy:", round(eval_res["accuracy"], 4))
    print("Macro F1:", round(eval_res["macro_f1"], 4))

    os.makedirs(OUT_DIR, exist_ok=True)
    bundle = {
        "model_by_league": model_by_league,
        "train_seasons": TRAIN_SEASONS,
        "test_seasons": TEST_SEASONS,
        "season_weights": SEASON_WEIGHTS,
        "cfg": cfg.__dict__,
    }
    joblib.dump(bundle, OUT_FILE)
    print(f"\n✅ Saved Poisson model bundle to {OUT_FILE}")


if __name__ == "__main__":
    main()