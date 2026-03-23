# src/data/fetch_fixtures.py

import os
import sys
import requests
import datetime as dt
import pandas as pd

OUT_PATH = "data/processed/upcoming_fixtures.csv"

# football-data.org v4 competition codes:
# Premier League: PL
# La Liga: PD
COMPETITIONS = {
    "EPL": "PL",
    "LaLiga": "PD",
}

# Your project season label -> football-data.org "season" parameter (start year)
# 25/26 => 2025
SEASON_LABEL = "25/26"
SEASON_YEAR = 2025

API_BASE = "https://api.football-data.org/v4"

# Optional name mapping to match your dataset naming (keep consistent with predict_remaining.py)
TEAM_NAME_MAP = {
    "EPL": {
        "AFC Bournemouth": "Bournemouth",
        "Brighton & Hove Albion": "Brighton",
        "Manchester City": "Manchester City",
        "Manchester United": "Manchester United",
        "Newcastle United": "Newcastle",
        "Nottingham Forest": "Nottingham Forest",
        "Sunderland AFC": "Sunderland",
        "West Ham United": "West Ham",
        "Wolverhampton Wanderers": "Wolves",

        # keep your existing ones too
        "Manchester City FC": "Manchester City",
        "Leeds United FC": "Leeds",
        "Manchester United FC": "Manchester United",
        "Tottenham Hotspur FC": "Tottenham",
        "Wolverhampton Wanderers FC": "Wolverhampton Wanderers",
        "Nottingham Forest FC": "Nottingham Forest",
        "Sheffield United FC": "Sheffield United",
    },
    "LaLiga": {
        "Athletic Club": "Athletic Club",
        "CA Osasuna": "Osasuna",
        "Club Atlético de Madrid": "Atletico Madrid",
        "Deportivo Alavés": "Alavés",
        "Getafe CF": "Getafe",
        "Levante UD": "Levante",
        "RC Celta de Vigo": "Celta",
        "RCD Espanyol de Barcelona": "Espanyol",
        "RCD Mallorca": "Mallorca",
        "Rayo Vallecano de Madrid": "Rayo Vallecano",
        "Real Betis Balompié": "Betis",
        "Real Oviedo": "Oviedo",
        "Real Sociedad de Fútbol": "Real Sociedad",
        "Villarreal CF": "Villarreal",
        "Elche CF": "Elche",

        # keep your existing ones too
        "Atlético de Madrid": "Atletico Madrid",
        "FC Barcelona": "Barcelona",
        "Real Madrid CF": "Real Madrid",
        "Valencia CF": "Valencia",
        "Sevilla FC": "Sevilla",
    }
}


def fix_team_name(league: str, name: str) -> str:
    if not isinstance(name, str):
        return name
    return TEAM_NAME_MAP.get(league, {}).get(name, name.replace(" FC", "").strip())


def fetch_competition_matches(token: str, comp_code: str, date_from: str, date_to: str) -> list:
    url = f"{API_BASE}/competitions/{comp_code}/matches"
    headers = {"X-Auth-Token": token}
    params = {
        "dateFrom": date_from,
        "dateTo": date_to,
        "status": "SCHEDULED",
    }
    r = requests.get(url, headers=headers, params=params, timeout=30)
    r.raise_for_status()
    return r.json().get("matches", [])


def main():
    token = os.getenv("FOOTBALL_DATA_TOKEN")
    if not token:
        print(
            "❌ Missing API token.\n"
            "Set it like this (replace YOUR_TOKEN):\n"
            "  export FOOTBALL_DATA_TOKEN='YOUR_TOKEN'\n\n"
            "You can get a free token from football-data.org. :contentReference[oaicite:7]{index=7}"
        )
        sys.exit(1)

    os.makedirs("data/processed", exist_ok=True)

    today = dt.date.today().isoformat()

    rows = []
    total_raw = 0

    for league_label, comp_code in COMPETITIONS.items():
        print(f"Fetching {league_label} (competition={comp_code}) remaining fixtures from {today}...")

        date_to = (dt.date.today() + dt.timedelta(days=180)).isoformat()
        matches = fetch_competition_matches(token, comp_code, today, date_to)
        total_raw += len(matches)

        for m in matches:
            status = m.get("status")
            # Future fixtures are typically SCHEDULED or TIMED :contentReference[oaicite:8]{index=8}
            if status not in ("SCHEDULED", "TIMED"):
                continue

            utc_date = m.get("utcDate")
            if not utc_date:
                continue

            match_date = pd.to_datetime(utc_date, utc=True).date().isoformat()

            home = m.get("homeTeam", {}).get("name")
            away = m.get("awayTeam", {}).get("name")
            if not home or not away:
                continue

            home = fix_team_name(league_label, home)
            away = fix_team_name(league_label, away)

            rows.append({
                "Date": match_date,
                "League": league_label,
                "Season": SEASON_LABEL,
                "HomeTeam": home,
                "AwayTeam": away,
            })

    df = pd.DataFrame(rows).drop_duplicates().sort_values(["League", "Date", "HomeTeam"]).reset_index(drop=True)

    df.to_csv(OUT_PATH, index=False)

    print("\n✅ Saved upcoming fixtures to:", OUT_PATH)
    print("Raw matches returned:", total_raw)
    print("Remaining fixtures saved:", len(df))
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()