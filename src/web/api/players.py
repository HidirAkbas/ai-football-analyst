from __future__ import annotations

import os
from functools import lru_cache

import requests
from fastapi import APIRouter, HTTPException
from dotenv import load_dotenv

load_dotenv()

router = APIRouter(prefix="/api/v1/players", tags=["players"])

SPORTSDB_API_KEY = os.getenv("SPORTSDB_API_KEY", "123").strip()
SPORTSDB_BASE = f"https://www.thesportsdb.com/api/v1/json/{SPORTSDB_API_KEY}"

LEAGUE_PLAYER_MAP = {
    "EPL": [
        "Erling Haaland",
        "Mohamed Salah",
        "Bukayo Saka",
        "Cole Palmer",
        "Bruno Fernandes",
        "Martin Odegaard",
    ],
    "LaLiga": [
        "Jude Bellingham",
        "Robert Lewandowski",
        "Antoine Griezmann",
        "Vinicius Junior",
        "Lamine Yamal",
        "Pedri",
        "Federico Valverde",
    ],
}


def sportsdb_get(endpoint: str, params: dict | None = None) -> dict:
    url = f"{SPORTSDB_BASE}/{endpoint}"
    try:
        response = requests.get(url, params=params or {}, timeout=20)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"TheSportsDB request failed: {exc}")

    if response.status_code != 200:
        raise HTTPException(
            status_code=response.status_code,
            detail=f"TheSportsDB error: {response.text}",
        )

    return response.json()


@lru_cache(maxsize=64)
def fetch_player_by_name(player_name: str) -> dict | None:
    data = sportsdb_get("searchplayers.php", {"p": player_name})
    players = data.get("player")
    if not players:
        return None

    soccer_players = [
        p for p in players
        if str(p.get("strSport", "")).lower() == "soccer"
    ]
    return soccer_players[0] if soccer_players else players[0]


def build_impact_score(player: dict) -> float:
    has_image = 1.0 if player.get("strCutout") or player.get("strThumb") else 0.0
    has_description = 1.0 if player.get("strDescriptionEN") else 0.0
    has_number = 1.0 if player.get("strNumber") else 0.0

    score = (has_image * 4.0) + (has_description * 3.0) + (has_number * 1.5)

    position = str(player.get("strPosition", "") or "").lower()
    if "forward" in position or "striker" in position or "wing" in position:
        score += 1.5
    elif "midfield" in position:
        score += 1.0
    elif "defender" in position:
        score += 0.6

    return round(score, 2)


@router.get("/top")
def get_top_players(league: str):
    if league not in LEAGUE_PLAYER_MAP:
        raise HTTPException(status_code=400, detail="League must be EPL or LaLiga.")

    player_names = LEAGUE_PLAYER_MAP[league]
    players_out = []

    for name in player_names:
        player = fetch_player_by_name(name)
        if not player:
            continue

        players_out.append(
            {
                "player": player.get("strPlayer"),
                "team": player.get("strTeam"),
                "position": player.get("strPosition"),
                "nationality": player.get("strNationality"),
                "birth_date": player.get("dateBorn"),
                "shirt_number": player.get("strNumber"),
                "thumb": player.get("strThumb"),
                "cutout": player.get("strCutout"),
                "render": player.get("strRender"),
                "fanart": player.get("strFanart1"),
                "description": player.get("strDescriptionEN"),
                "impact_score": build_impact_score(player),
                "source": "TheSportsDB",
            }
        )

    players_out.sort(key=lambda x: x["impact_score"], reverse=True)

    return {
        "league": league,
        "source": "TheSportsDB",
        "count": len(players_out),
        "players": players_out,
    }