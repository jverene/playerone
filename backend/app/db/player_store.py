"""JSON file-based player database store (PRD §6.3).

Persists ``PlayerRecord`` objects as one JSON file per player under
``data/players/``. For the MVP scale (tens of players) this is simpler than
Postgres+pgvector; the schema matches §6.3 so a later migration is a drop-in.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from ..config import get_settings
from ..models.schemas import ActionVector, PlayerRecord, PlayerSummary


class PlayerStore:
    def __init__(self, players_dir: Path | None = None) -> None:
        self.dir = (players_dir or get_settings().players_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, player_id: str) -> Path:
        return self.dir / f"{player_id}.json"

    def upsert(self, record: PlayerRecord) -> None:
        with self._lock:
            self._path(record.player_id).write_text(record.model_dump_json(indent=2))

    def get(self, player_id: str) -> PlayerRecord | None:
        p = self._path(player_id)
        if not p.exists():
            return None
        return PlayerRecord(**json.loads(p.read_text()))

    def delete(self, player_id: str) -> bool:
        p = self._path(player_id)
        with self._lock:
            if p.exists():
                p.unlink()
                return True
            return False

    def list_all(self) -> list[PlayerRecord]:
        records: list[PlayerRecord] = []
        for p in sorted(self.dir.glob("*.json")):
            try:
                records.append(PlayerRecord(**json.loads(p.read_text())))
            except Exception:
                continue
        return records

    def list_summaries(
        self, position: str | None = None, min_clips: int = 0
    ) -> list[PlayerSummary]:
        """Return filtered summaries (PRD §8.3 query params)."""
        out: list[PlayerSummary] = []
        for r in self.list_all():
            if position and r.position != position:
                continue
            clip_counts = {k: v.clip_count for k, v in r.vectors.items()}
            total = sum(clip_counts.values())
            if total < min_clips:
                continue
            out.append(PlayerSummary(
                player_id=r.player_id,
                first_name=r.first_name,
                last_name=r.last_name,
                position=r.position,
                team=r.team,
                jersey_number=r.jersey_number,
                clip_counts=clip_counts,
            ))
        return out

    def upsert_vector(
        self, player_id: str, action_type: str, vector: ActionVector
    ) -> None:
        with self._lock:
            r = self.get(player_id)
            if r is None:
                raise KeyError(f"player not found: {player_id}")
            r.vectors[action_type] = vector
            self._path(player_id).write_text(r.model_dump_json(indent=2))

    def get_vector(self, player_id: str, action_type: str) -> ActionVector | None:
        r = self.get(player_id)
        if r is None:
            return None
        return r.vectors.get(action_type)


# Module-level singleton for convenience.
def get_store() -> PlayerStore:
    return PlayerStore()
