"""Integration tests that exercise real YOLO + MediaPipe (skippable).

These are marked ``integration`` and skipped unless the models/weights are
available and the user opts in via ``BLADEMATCH_RUN_INTEGRATION=1``. They
verify the real CV stages produce output on a synthetic video, but are not
required for the default test run.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("BLADEMATCH_RUN_INTEGRATION") != "1",
    reason="set BLADEMATCH_RUN_INTEGRATION=1 to run real-ML integration tests",
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from fixtures.make_test_video import make_test_video

FIXTURES = Path(__file__).resolve().parent.parent.parent / "fixtures"


@pytest.fixture(scope="module")
def test_video() -> str:
    return make_test_video(FIXTURES / "integration_clip.mp4", seconds=2.0)


def test_yolo_detector_runs(test_video):
    from app.pipeline.detection.yolo import YOLOPlayerDetector

    det = YOLOPlayerDetector()
    tracks = det.detect(test_video)
    # testsrc has no real persons, so this may be empty — we only assert it
    # doesn't crash and returns a list.
    assert isinstance(tracks, list)


def test_mediapipe_pose_runs(test_video):
    from app.pipeline.detection.mock import MockPlayerDetector
    from app.pipeline.pose.mediapipe import MediaPipePoseEstimator

    det = MockPlayerDetector()
    tracks = det.detect(test_video)
    pose = MediaPipePoseEstimator()
    seq = pose.estimate(test_video, tracks[0])
    assert seq.track_id == tracks[0].track_id
    # On synthetic testsrc footage BlazePose will likely find no pose; that's
    # acceptable. We assert the call completes without error.
