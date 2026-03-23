import pandas as pd
from datetime import datetime

OUTPUT = "data/processed/upcoming_fixtures.csv"

SOURCES = {
    "EPL": "https://www.football-data.co.uk/mmz4281/2425/E0.csv",
    "LaLiga": "https://www.football-data.co.uk/mmz4281/2425/SP1.csv",
}

rows = []
today = datetime.today()

for league, url in SOURCES.items():

    print("Loading:", league)

    try:
        df = pd.read_csv(url)
    except Exception as e:
        print("Failed to load:", url)
        print(e)
        continue

    if "Date" not in df.columns:
        print("No Date column found for", league)
        continue

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")

    df = df[df["Date"] >= today]

    print("Future matches found:", len(df))

    for _, r in df.iterrows():
        rows.append({
            "Date": r["Date"].strftime("%Y-%m-%d"),
            "Season": "25/26",
            "League": league,
            "HomeTeam": r.get("HomeTeam", ""),
            "AwayTeam": r.get("AwayTeam", "")
        })

if len(rows) == 0:
    print("No upcoming fixtures found from football-data.")
    fixtures = pd.DataFrame(columns=["Date","Season","League","HomeTeam","AwayTeam"])
else:
    fixtures = pd.DataFrame(rows)
    fixtures = fixtures.sort_values("Date")

fixtures.to_csv(OUTPUT, index=False)

print("Saved fixtures:", len(fixtures))
print("Output file:", OUTPUT)
