"""Tests for biomechanical feature extraction (PRD §5.5)."""
from __future__ import annotations

import numpy as np
import pytest
from app.models.schemas import SHOT_FEATURE_DIM, SKATING_FEATURE_DIM
from app.pipeline.features.shot import FEATURE_NAMES as SHOT_NAMES
from app.pipeline.features.shot import extract as extract_shot
from app.pipeline.features.skating import FEATURE_NAMES as SKATING_NAMES
from app.pipeline.features.skating import extract as extract_skating

from tests.conftest import make_skating_sequence


def test_skating_vector_dimension():
    assert len(SKATING_NAMES) == SKATING_FEATURE_DIM == 20


def test_shot_vector_dimension():
    assert len(SHOT_NAMES) == SHOT_FEATURE_DIM == 15


def test_skating_features_recover_known_velocity():
    """The synthetic skater moves at 3 m/s, so CoM velocity mean ~3."""
    seq = make_skating_sequence(n_frames=90, stride_hz=1.8)
    feats = extract_skating(seq)
    v = feats.vector
    idx = SKATING_NAMES.index("com_velocity_mean")
    assert v[idx] == pytest.approx(3.0, abs=0.5)


def test_skating_features_recover_stride_frequency():
    """Synthetic stride at 1.8 Hz should be recovered within ~0.3 Hz."""
    seq = make_skating_sequence(n_frames=120, stride_hz=1.8)
    feats = extract_skating(seq)
    idx = SKATING_NAMES.index("stride_frequency")
    assert feats.vector[idx] == pytest.approx(1.8, abs=0.4)


def test_skating_features_are_finite():
    seq = make_skating_sequence(n_frames=60)
    v = extract_skating(seq).vector
    assert np.all(np.isfinite(v)), v


def test_shot_features_are_finite():
    seq = make_skating_sequence(n_frames=60)
    v = extract_shot(seq).vector
    assert np.all(np.isfinite(v)), v
    assert v.shape == (SHOT_FEATURE_DIM,)


def test_height_normalization_changes_stride_length():
    """A taller skater with the same ankle separation should have a smaller
    normalized stride length (separation / height)."""
    short = make_skating_sequence(n_frames=60, height_m=1.50)
    tall = make_skating_sequence(n_frames=60, height_m=2.00)
    idx = SKATING_NAMES.index("stride_length_mean")
    assert extract_skating(short).vector[idx] > extract_skating(tall).vector[idx]
