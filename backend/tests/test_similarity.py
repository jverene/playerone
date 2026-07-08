"""Tests for the player store, FAISS index, and similarity matcher (PRD §6, §7)."""
from __future__ import annotations

import numpy as np
import pytest
from app.db.player_store import PlayerStore
from app.db.seed import _HUGHES, seed_players
from app.models.schemas import ActionVector, PlayerRecord
from app.pipeline.features.skating import FEATURE_NAMES
from app.similarity.index import PlayerVectorIndex
from app.similarity.matcher import SimilarityMatcher


@pytest.fixture()
def fresh_store(tmp_path) -> PlayerStore:
    return PlayerStore(players_dir=tmp_path / "players")


@pytest.fixture()
def seeded_store(fresh_store) -> PlayerStore:
    seed_players(fresh_store)
    return fresh_store


def test_store_upsert_and_get(fresh_store):
    rec = PlayerRecord(
        player_id="test-player", first_name="Test", last_name="Player",
        position="F", team="TST", jersey_number=1, height_cm=180, weight_kg=80,
        handedness="L", vectors={}, last_updated="2026-07-07", season="2025-26",
    )
    fresh_store.upsert(rec)
    got = fresh_store.get("test-player")
    assert got is not None
    assert got.first_name == "Test"
    assert fresh_store.get("nope") is None


def test_seed_creates_four_players(seeded_store):
    recs = seeded_store.list_all()
    assert len(recs) == 4
    ids = {r.player_id for r in recs}
    assert "quinn-hughes" in ids
    assert "connor-mcdavid" in ids


def test_index_rebuild_and_search(seeded_store):
    idx = PlayerVectorIndex(seeded_store)
    total = idx.rebuild()
    assert total == 4
    query = np.array([_HUGHES[n] for n in FEATURE_NAMES], dtype=np.float32)
    results = idx.search("skating", query, k=4)
    assert len(results) == 4
    # Hughes's own vector should be the top match (cosine ~1.0).
    top_id, top_sim = results[0]
    assert top_id == "quinn-hughes"
    assert top_sim > 0.99


def test_matcher_returns_softmax_probabilities(seeded_store):
    matcher = SimilarityMatcher(store=seeded_store, tau=0.1, top_k=5)
    query = np.array([_HUGHES[n] for n in FEATURE_NAMES], dtype=np.float32)
    result = matcher.match(query, "skating", input_position="D", query_quality=0.9,
                           feature_names=FEATURE_NAMES)
    # Position filter (§7.2) restricts D queries to defensemen only.
    assert len(result.matches) == 2
    # Probabilities sum to ~1.0 (softmax) over the comparable set.
    total = sum(m.similarity for m in result.matches)
    assert total == pytest.approx(1.0, abs=0.02)
    # Top match is Hughes (query == his own vector) with the larger share.
    assert result.matches[0].player == "Quinn Hughes"
    assert result.matches[0].similarity > result.matches[1].similarity


def test_matcher_position_filter_excludes_cross_position(seeded_store):
    """A defenseman query should not return forwards (McDavid/Matthews)."""
    matcher = SimilarityMatcher(store=seeded_store, tau=0.1, top_k=5)
    query = np.array([_HUGHES[n] for n in FEATURE_NAMES], dtype=np.float32)
    result = matcher.match(query, "skating", input_position="D", query_quality=0.9)
    names = {m.player for m in result.matches}
    assert "Connor McDavid" not in names
    assert "Auston Matthews" not in names
    assert "Quinn Hughes" in names
    assert "Cale Makar" in names


def test_matcher_empty_when_no_data(fresh_store):
    matcher = SimilarityMatcher(store=fresh_store, tau=0.1, top_k=5)
    query = np.zeros(20, dtype=np.float32)
    result = matcher.match(query, "skating", input_position="F")
    assert result.matches == []


def test_upsert_vector_updates_store(seeded_store):
    new_vec = ActionVector(mean=[0.1]*20, std=[0.01]*20, clip_count=5, quality_score=0.7)
    seeded_store.upsert_vector("quinn-hughes", "shot_wrist", new_vec)
    got = seeded_store.get_vector("quinn-hughes", "shot_wrist")
    assert got is not None
    assert got.clip_count == 5
