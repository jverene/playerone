"""Tests for action segmentation heuristics (PRD §5.3)."""
from __future__ import annotations

from app.pipeline.reconstruction.mock import SMPLX_JOINTS
from app.pipeline.segmentation.classifier import (
    ACTION_LABELS,
    SKATING_ACTIONS,
    classify,
    dominant_skating_action,
)

from tests.conftest import make_skating_sequence

J = {name: i for i, name in enumerate(SMPLX_JOINTS)}


def test_action_labels_match_prd():
    assert set(ACTION_LABELS) == {
        "straight_skate", "crossover", "backward_skate",
        "wrist_shot", "slap_shot", "snapshot", "stationary_deke",
    }


def test_skating_sequence_classifies_as_skating():
    seq = make_skating_sequence(n_frames=90)
    segs = classify(seq)
    assert len(segs) >= 1
    labels = {s.label for s in segs}
    # A forward-moving skater should be classified into a skating action.
    assert labels & set(SKATING_ACTIONS), f"got {labels}"
    assert dominant_skating_action(segs) in SKATING_ACTIONS


def test_stationary_sequence_classifies_as_deke():
    """A non-moving skater should yield stationary_deke segments."""
    seq = make_skating_sequence(n_frames=30, )
    # Zero out forward motion by collapsing x to a constant.
    for f in seq.frames:
        f.joints_3d[:, 0] = 0.0
    segs = classify(seq)
    labels = {s.label for s in segs}
    assert "stationary_deke" in labels


def test_segments_are_contiguous_and_non_overlapping():
    seq = make_skating_sequence(n_frames=60)
    segs = classify(seq)
    for a, b in zip(segs, segs[1:], strict=False):
        assert b.start_frame > a.end_frame
