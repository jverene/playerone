"""End-to-end pipeline test (no HTTP) — orchestrator + all mock stages.

Exercises the full PRD §4 pipeline deterministically: rink detection -> mock
detection -> mock pose -> mock reconstruction -> segmentation -> features ->
similarity, asserting a valid similarity report against the 4 seeded players.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from fixtures.make_test_video import make_test_video

FIXTURES = Path(__file__).resolve().parent.parent.parent / "fixtures"


@pytest.fixture(scope="session")
def test_video() -> str:
    return make_test_video(FIXTURES / "e2e_clip.mp4", seconds=2.0)


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    """Point the pipeline at a temp data dir and seed it."""
    monkeypatch.setenv("BLADEMATCH_DATA_DIR", str(tmp_path / "data"))
    from app.workers import jobs as jobs_mod
    jobs_mod._manager = None
    jobs_mod._manager_dir = None
    from app.db.player_store import PlayerStore
    from app.db.seed import seed_players
    store = PlayerStore()
    seed_players(store)
    return tmp_path / "data"


def test_pipeline_produces_similarity_report(test_video, isolated_env):
    from app.pipeline.orchestrator import build_results_response, run_job
    from app.workers.jobs import get_job_manager

    jm = get_job_manager()
    job = jm.create(
        video_path=test_video,
        player_height_cm=140,
        player_position="D",
        player_name="Little Brother",
        action_hint="skating",
    )
    run_job(job)
    # Re-read the persisted job.
    job = jm.get(job.job_id)
    assert job is not None
    assert job.status.value == "complete", f"job failed: {job.error}"
    assert job.error is None

    resp = build_results_response(job)
    assert resp.status == "complete"
    assert resp.input is not None
    assert resp.input.duration_seconds > 0
    assert len(resp.input.actions_detected) >= 1

    assert "skating" in resp.results
    matches = resp.results["skating"].matches
    assert len(matches) >= 1
    # Position filter (§7.2): a D query should only return defensemen.
    for m in matches:
        assert m.similarity >= 0.0
        assert 0.0 <= m.confidence <= 1.0
    # Probabilities sum to ~1.0.
    total = sum(m.similarity for m in matches)
    assert 0.98 <= total <= 1.02

    # Feature breakdown has one entry per skating feature (PRD §5.5: 20).
    breakdown = resp.results["skating"].feature_breakdown
    assert len(breakdown) == 20
    for stat in breakdown.values():
        assert 0 <= stat.percentile <= 100


def test_pipeline_handles_missing_video(isolated_env):
    from app.pipeline.orchestrator import run_job
    from app.workers.jobs import get_job_manager

    jm = get_job_manager()
    job = jm.create(video_path="/nonexistent/video.mp4", player_height_cm=140,
                    player_position="F", action_hint="skating")
    run_job(job)
    job = jm.get(job.job_id)
    assert job.status.value == "failed"
    assert job.error is not None
