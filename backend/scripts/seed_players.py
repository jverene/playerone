"""Seed the player database with the 4 reference NHL skaters (Phase 0, PRD §10).

Usage:
    python -m scripts.seed_players
"""
from __future__ import annotations

import logging

from app.db.player_store import PlayerStore
from app.db.seed import seed_players


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    store = PlayerStore()
    seeded = seed_players(store)
    print(f"seeded {len(seeded)} reference players:")
    for r in seeded:
        clips = sum(v.clip_count for v in r.vectors.values())
        print(f"  {r.first_name} {r.last_name} ({r.team} #{r.jersey_number}) — {clips} clips")


if __name__ == "__main__":
    main()
