from __future__ import annotations

import json
import os
from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/v1/meta", tags=["meta"])

LEAGUES = ["EPL", "LaLiga"]
SEASONS = ["23/24", "24/25", "25/26"]

# Optional: load teams from a JSON file so /teams isn't always empty.
# Format example:
# { "EPL": ["Arsenal", "Man City", ...], "LaLiga": ["Real Madrid", ...] }
TEAMS_PATH = os.getenv("TEAMS_PATH", "").strip()

TEAMS: dict[str, list[str]] = {"EPL": [], "LaLiga": []}
if TEAMS_PATH and os.path.exists(TEAMS_PATH):
    try:
        with open(TEAMS_PATH, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        for k in TEAMS:
            if isinstance(loaded.get(k), list):
                TEAMS[k] = loaded[k]
    except Exception:
        # Keep API up even if teams file is malformed
        pass


@router.get("/leagues")
def leagues():
    return {"leagues": LEAGUES}


@router.get("/seasons")
def seasons():
    return {"seasons": SEASONS}


@router.get("/teams/{league}")
def teams(league: str):
    if league not in TEAMS:
        raise HTTPException(status_code=404, detail=f"Unknown league '{league}'")
    return {"league": league, "teams": TEAMS[league]}