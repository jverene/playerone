"""FastAPI application entrypoint (PRD §8, §11)."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.analyze import router as analyze_router
from .api.players import router as players_router
from .api.results import router as results_router
from .config import get_settings

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Seed the reference NHL players and warm the FAISS index on startup.
    from .db.player_store import PlayerStore
    from .db.seed import seed_players
    from .similarity.index import PlayerVectorIndex

    store = PlayerStore()
    seeded = seed_players(store)
    log.info("seeded %d reference players", len(seeded))
    idx = PlayerVectorIndex(store)
    n = idx.rebuild()
    log.info("FAISS index built with %d vectors", n)
    yield


def create_app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = FastAPI(
        title="BladeMatch API",
        version="0.1.0",
        description="Hockey biomechanics player matcher — PRD §8",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(analyze_router)
    app.include_router(results_router)
    app.include_router(players_router)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "data_dir": str(get_settings().data_dir)}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    s = get_settings()
    uvicorn.run("app.main:app", host=s.host, port=s.port, reload=True)
