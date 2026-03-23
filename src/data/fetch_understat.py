# src/data/fetch_understat.py

"""
Fetch historical match results (including xG) from Understat
for EPL and La Liga, then save to:

data/processed/understat_results.csv
"""

import os
import asyncio

import pandas as pd
from understat import Understat

# Seasons must match your project seasons
SEASONS = {
    "23/24": "2023",
    "24/25": "2024",
    "25/26": "2025"
}

# Understat league names
LEAGUES = {
    "EPL": "epl",
    "LaLiga": "la_liga"
}

OUT_PATH = "data/processed/understat_results.csv"


async def fetch_league_data():
    results = []

    async with aiohttp.ClientSession() as session:
        understat = Understat(session)

        for league_label, league_code in LEAGUES.items():
            for season_label, season_year in SEASONS.items():
                print(f"Fetching {league_label} {season_label}...")

                try:
                    league_results = await understat.get_league_results(
                        league_name=league_code,
                        season=season_year
                    )
                except Exception as e:
                    print(f"Failed for {league_label} {season_label}: {e}")
                    continue

                for match in league_results:
                    # Only keep finished matches
                    if match.get("isResult") != True:
                        continue

                    results.append({
                        "League": league_label,
                        "Season": season_label,
                        "Date": match["datetime"],
                        "HomeTeam": match["h"]["title"],
                        "AwayTeam": match["a"]["title"],
                        "FTHG": int(match["goals"]["h"]),
                        "FTAG": int(match["goals"]["a"]),
                        "xG_home": float(match["xG"]["h"]),
                        "xG_away": float(match["xG"]["a"]),
                    })

    return results


def main():
    os.makedirs("data/processed", exist_ok=True)

    loop = asyncio.get_event_loop()
    results = loop.run_until_complete(fetch_league_data())

    if not results:
        print("No data fetched.")
        return

    df = pd.DataFrame(results)

    # Convert date format to match your main dataset
    df["Date"] = pd.to_datetime(df["Date"]).dt.date

    df.to_csv(OUT_PATH, index=False)

    print("\n✅ Understat data saved to:", OUT_PATH)
    print("Rows:", len(df))
    print("Leagues:", df["League"].unique())
    print("Seasons:", df["Season"].unique())


if __name__ == "__main__":
    main()