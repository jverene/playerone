"""Tests for rink geometry and homography (PRD §5.1, §14)."""
from __future__ import annotations

import numpy as np
import pytest
from app.pipeline.rink.geometry import (
    CANONICAL_RINK,
    NHL_RINK_LENGTH_M,
    NHL_RINK_WIDTH_M,
)
from app.pipeline.rink.homography import compute_homography


def test_rink_dimensions_match_prd():
    assert pytest.approx(NHL_RINK_LENGTH_M, abs=0.01) == 60.96
    assert pytest.approx(NHL_RINK_WIDTH_M, abs=0.01) == 25.91


def test_canonical_rink_has_landmarks():
    names = {p.name for p in CANONICAL_RINK.points}
    assert "center_top" in names
    assert "blue_l_top" in names
    assert "dot_center" in names
    # 9 faceoff dots + line points.
    assert len(CANONICAL_RINK.points) >= 15


def test_homography_on_synthetic_rink(synthetic_rink_path):
    img = __import__("cv2").imread(synthetic_rink_path)
    res = compute_homography(img)
    assert res.H.shape == (3, 3)
    # On a clean synthetic rink we expect RANSAC, not fallback.
    assert res.source == "ransac"
    assert res.confidence > 0.0
    assert res.scale > 0.0


def test_homography_fallback_on_blank():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    res = compute_homography(img)
    assert res.source == "fallback"
    assert res.confidence == 0.0
    # Identity-ish: image center maps near rink origin.
    center = res.image_to_rink(np.array([[640.0, 360.0]]))
    assert np.linalg.norm(center) < 1.0
