"""API integration tests (PRD §8) via FastAPI TestClient.

All ML stages are mocked (the default config), so these run without weights
or a GPU and exercise the full HTTP contract end-to-end.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure fixtures module is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from fixtures.make_test_video import make_test_video  # noqa: E402

FIXTURES = Path(__file__).resolve().parent.parent.parent / "fixtures"


@pytest.fixture(scope="session")
def test_video(tmp_path_factory) -> str:
    return make_test_video(FIXTURES / "test_clip.mp4", seconds=2.0)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    """Shared temp data dir for the whole API test session."""
    return tmp_path_factory.mktemp("bladematch_data")


@pytest.fixture(scope="session")
def client(data_dir):
    # All consumers read paths via get_settings() at call time, so setting the
    # env once (session-scoped) propagates everywhere. Using the TestClient as
    # a context manager runs the lifespan, which seeds the DB and warms FAISS.
    import os
    os.environ["BLADEMATCH_DATA_DIR"] = str(data_dir)
    from app.main import app
    with TestClient(app) as c:
        yield c


def _wait_for_complete(client: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    """Poll the status endpoint until the job is complete or failed."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/v1/jobs/{job_id}/status").json()
        if r["status"] in ("complete", "failed"):
            return r
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not finish within {timeout}s")


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_players_seeded(client):
    r = client.get("/api/v1/players")
    assert r.status_code == 200
    names = {p["player_id"] for p in r.json()}
    assert "quinn-hughes" in names
    assert len(names) == 4


def test_player_detail(client):
    r = client.get("/api/v1/players/quinn-hughes")
    assert r.status_code == 200
    p = r.json()
    assert p["first_name"] == "Quinn"
    assert "skating" in p["vectors"]


def test_analyze_and_results(client, test_video):
    with open(test_video, "rb") as f:
        r = client.post(
            "/api/v1/analyze",
            files={"video": ("test.mp4", f, "video/mp4")},
            data={
                "player_height_cm": 140,
                "player_position": "D",
                "player_name": "Little Brother",
                "action_hint": "skating",
            },
        )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert len(job_id) > 0

    status = _wait_for_complete(client, job_id)
    assert status["status"] == "complete", status

    r = client.get(f"/api/v1/results/{job_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "complete"
    assert "skating" in body["results"]
    matches = body["results"]["skating"]["matches"]
    assert len(matches) >= 1
    # Each match has player, similarity, confidence.
    for m in matches:
        assert "player" in m and "similarity" in m and "confidence" in m


def test_results_404_for_unknown_job(client):
    r = client.get("/api/v1/results/nope12345")
    assert r.status_code == 404


def test_analyze_rejects_bad_extension(client):
    r = client.post(
        "/api/v1/analyze",
        files={"video": ("bad.txt", b"hello", "text/plain")},
        data={"player_height_cm": 140, "player_position": "F"},
    )
    assert r.status_code == 415
