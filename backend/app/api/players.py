"""GET /api/v1/players and /api/v1/players/{id}/biomechanics (PRD §8.3)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from ..db.player_store import PlayerStore
from ..models.schemas import PlayerRecord, PlayerSummary

router = APIRouter(prefix="/api/v1", tags=["players"])


@router.get("/players", response_model=list[PlayerSummary])
def list_players(
    position: str | None = Query(None, description="Filter by position code"),
    min_clips: int = Query(0, ge=0, description="Minimum total clip count"),
) -> list[PlayerSummary]:
    store = PlayerStore()
    return store.list_summaries(position=position, min_clips=min_clips)


@router.get("/players/{player_id}", response_model=PlayerRecord)
def get_player(player_id: str) -> PlayerRecord:
    store = PlayerStore()
    rec = store.get(player_id)
    if rec is None:
        raise HTTPException(404, f"player not found: {player_id}")
    return rec


@router.get("/players/{player_id}/biomechanics", response_model=PlayerRecord)
def get_player_biomechanics(player_id: str) -> PlayerRecord:
    """Alias for the full record (vectors included). PRD §8.3."""
    return get_player(player_id)
