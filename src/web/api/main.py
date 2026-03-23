from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.web.api.players import router as players_router
from src.web.api.routes.health import router as health_router
from src.web.api.routes.meta import router as meta_router
from src.web.api.routes.predict import router as predict_router
from src.web.api.routes.standings import router as standings_router
from src.web.api.routes.stats import router as stats_router

app = FastAPI(
    title="AI Football Match Analyst API",
    version="1.0.0",
    description="Premier League + LaLiga predictions with explainable features.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(meta_router)
app.include_router(predict_router)
app.include_router(standings_router)
app.include_router(players_router)
app.include_router(stats_router)