from fastapi import APIRouter
import requests
import os

router = APIRouter()

API_KEY = os.getenv("FOOTBALL_DATA_API_KEY")

LEAGUE_CODES = {
    "EPL": "PL",
    "LaLiga": "PD"
}


@router.get("/api/v1/stats/top-players")
def get_top_players(league: str):
    
    code = LEAGUE_CODES.get(league)

    if not code:
        return {"error": "League not supported"}

    url = f"https://api.football-data.org/v4/competitions/{code}/scorers?season=2025"

    headers = {
        "X-Auth-Token": API_KEY
    }

    r = requests.get(url, headers=headers)

    data = r.json()

    players = []

    for s in data.get("scorers", [])[:10]:
        players.append({
            "player": s["player"]["name"],
            "team": s["team"]["name"],
            "team_logo": s["team"]["crest"],
            "goals": s["goals"],
            "assists": s["assists"] if s["assists"] else 0
        })

    return {
        "league": league,
        "players": players
    }