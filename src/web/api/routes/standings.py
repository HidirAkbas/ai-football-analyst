from __future__ import annotations

import os
from functools import lru_cache

import requests
from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException

print("LOADED STANDINGS ROUTER")

load_dotenv()

router = APIRouter(prefix="/api/v1", tags=["standings"])

BASE_URL = "https://api.football-data.org/v4"

LEAGUE_CODE_MAP = {
    "EPL": "PL",
    "LaLiga": "PD",
}


def get_api_key() -> str:
    key = os.getenv("FOOTBALL_DATA_API_KEY", "").strip()
    if not key:
        raise HTTPException(
            status_code=500,
            detail="Missing FOOTBALL_DATA_API_KEY in environment.",
        )
    return key


@lru_cache(maxsize=4)
def fetch_standings_from_api(league: str) -> dict:
    if league not in LEAGUE_CODE_MAP:
        raise HTTPException(status_code=400, detail="Unsupported league.")

    competition_code = LEAGUE_CODE_MAP[league]
    url = f"{BASE_URL}/competitions/{competition_code}/standings"

    try:
        response = requests.get(
            url,
            headers={"X-Auth-Token": get_api_key()},
            timeout=20,
        )
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to contact football-data API: {str(exc)}",
        )

    if response.status_code != 200:
        raise HTTPException(
            status_code=response.status_code,
            detail=f"football-data API error: {response.text}",
        )

    return response.json()


@router.get("/standings/ping")
def standings_ping():
    return {"status": "standings router loaded"}


@router.get("/standings")
def get_standings(league: str):
    data = fetch_standings_from_api(league)

    standings = data.get("standings", [])
    if not standings:
        raise HTTPException(status_code=404, detail="No standings returned.")

    total_table = next(
        (entry for entry in standings if entry.get("type") == "TOTAL"),
        standings[0],
    )

    competition = data.get("competition", {}) or {}

    table_rows = []
    for row in total_table.get("table", []):
        team = row.get("team", {}) or {}

        table_rows.append(
            {
                "pos": row.get("position"),
                "team": team.get("name"),
                "logo": team.get("crest"),
                "played": row.get("playedGames"),
                "won": row.get("won"),
                "draw": row.get("draw"),
                "lost": row.get("lost"),
                "gf": row.get("goalsFor"),
                "ga": row.get("goalsAgainst"),
                "gd": row.get("goalDifference"),
                "pts": row.get("points"),
            }
        )

    return {
        "league": league,
        "league_name": competition.get("name"),
        "league_logo": competition.get("emblem"),
        "source": "football-data.org",
        "table": table_rows,
    }