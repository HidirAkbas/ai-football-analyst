
import os
import requests
import pandas as pd

TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")
BASE = "https://api.football-data.org/v4"

COMPETITIONS = {
    "EPL": "PL",
    "LaLiga": "PD",
}

SEASON = 2025  # start year for 25/26 on football-data

def fetch_comp_matches(code: str, league_name: str) -> pd.DataFrame:
    url = f"{BASE}/competitions/{code}/matches"
    headers = {"X-Auth-Token": TOKEN}
    params = {"season": SEASON}

    print(f"\nDownloading {league_name} fixtures (code={code}, season={SEASON})...")
    r = requests.get(url, headers=headers, params=params)
    print("HTTP:", r.status_code)

    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")

    data = r.json()

    matches = data.get("matches", [])
    print("Matches returned:", len(matches))

    rows = []
    for m in matches:
        utc_date = m.get("utcDate")
        date = utc_date[:10] if isinstance(utc_date, str) else None

        home = (m.get("homeTeam") or {}).get("name")
        away = (m.get("awayTeam") or {}).get("name")
        status = m.get("status")  # SCHEDULED / TIMED / FINISHED, etc.

        score = (m.get("score") or {}).get("fullTime") or {}
        fthg = score.get("home")
        ftag = score.get("away")

        ftr = None
        if status == "FINISHED" and fthg is not None and ftag is not None:
            if fthg > ftag:
                ftr = "H"
            elif fthg < ftag:
                ftr = "A"
            else:
                ftr = "D"

        rows.append({
            "Date": date,
            "League": league_name,
            "Season": SEASON,
            "HomeTeam": home,
            "AwayTeam": away,
            "FTHG": fthg,
            "FTAG": ftag,
            "FTR": ftr,
            "Status": status,
        })

    return pd.DataFrame(rows)

def main():
    if not TOKEN:
        raise RuntimeError("FOOTBALL_DATA_TOKEN not set. export FOOTBALL_DATA_TOKEN='...'")

    dfs = []
    for league_name, code in COMPETITIONS.items():
        dfs.append(fetch_comp_matches(code, league_name))

    out = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    os.makedirs("data/processed", exist_ok=True)
    path = f"data/processed/full_season_fixtures_{SEASON}_football_data.csv"
    out.to_csv(path, index=False)

    print(f"\n✅ Saved: {path}")
    print("Rows:", len(out))

if __name__ == "__main__":
    main()
