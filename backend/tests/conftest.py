"""Pytest fixtures: synthetic rink images, videos, and trajectories."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
from app.pipeline.reconstruction.mock import SMPLX_JOINTS
from app.pipeline.types import ReconstructedFrame, ReconstructedSequence

J = {name: i for i, name in enumerate(SMPLX_JOINTS)}

FIXTURES = Path(__file__).resolve().parent.parent.parent / "fixtures"


def _set(joints: np.ndarray, name: str, x: float, y: float, z: float) -> None:
    joints[J[name]] = [x, y, z]


def make_skating_sequence(
    n_frames: int = 60,
    height_m: float = 1.75,
    fps: float = 30.0,
    stride_hz: float = 1.8,
) -> ReconstructedSequence:
    """Build a synthetic skating sequence with a known gait cycle.

    The skater translates forward (+x) at ~3 m/s with a sinusoidal stride,
    so stride frequency and CoM velocity are recoverable by the feature
    extractor and testable against known values.
    """
    frames: list[ReconstructedFrame] = []
    v_forward = 3.0  # m/s
    for i in range(n_frames):
        t = i / fps
        x = v_forward * t
        # Lateral sway + stride oscillation.
        phase = 2 * math.pi * stride_hz * t
        y = 0.1 * math.sin(phase)
        # Ankle separation oscillates with the stride.
        ankle_sep = 0.25 + 0.10 * math.sin(phase)
        joints = np.zeros((len(SMPLX_JOINTS), 3))
        _set(joints, "pelvis", x, y, height_m * 0.53)
        _set(joints, "left_hip", x, y - 0.10, height_m * 0.53)
        _set(joints, "right_hip", x, y + 0.10, height_m * 0.53)
        _set(joints, "left_knee", x - 0.02, y - 0.08, height_m * 0.28)
        _set(joints, "right_knee", x + 0.02, y + 0.08, height_m * 0.28)
        _set(joints, "left_ankle", x, y - ankle_sep / 2, height_m * 0.04)
        _set(joints, "right_ankle", x, y + ankle_sep / 2, height_m * 0.04)
        _set(joints, "left_foot", x + 0.05, y - ankle_sep / 2, 0.0)
        _set(joints, "right_foot", x + 0.05, y + ankle_sep / 2, 0.0)
        _set(joints, "neck", x, y, height_m * 0.82)
        _set(joints, "left_shoulder", x, y - 0.18, height_m * 0.82)
        _set(joints, "right_shoulder", x, y + 0.18, height_m * 0.82)
        _set(joints, "left_elbow", x - 0.05, y - 0.20, height_m * 0.70)
        _set(joints, "right_elbow", x + 0.05, y + 0.20, height_m * 0.70)
        _set(joints, "left_wrist", x - 0.10, y - 0.22, height_m * 0.58)
        _set(joints, "right_wrist", x + 0.10, y + 0.22, height_m * 0.58)
        _set(joints, "head", x, y, height_m * 0.90)
        _set(joints, "nose", x, y, height_m * 0.93)
        frames.append(ReconstructedFrame(
            frame_index=i, joints_3d=joints,
            body_pose=np.zeros((24, 3)), global_orient=np.zeros(3),
            trans=joints[J["pelvis"]], betas=np.zeros(10), confidence=0.9,
        ))
    return ReconstructedSequence(track_id=0, frames=frames, scale=20.0, subject_height_m=height_m)


@pytest.fixture(scope="session")
def skating_seq() -> ReconstructedSequence:
    return make_skating_sequence()


@pytest.fixture(scope="session")
def synthetic_rink_image() -> np.ndarray:
    """A 1280x720 frame with red center line and two blue lines, drawn to scale."""
    FIXTURES.mkdir(parents=True, exist_ok=True)
    img = np.full((720, 1280, 3), 240, dtype=np.uint8)  # white ice
    cx = 640
    # Red center line (12px thick).
    cv2.line(img, (cx, 0), (cx, 720), (0, 0, 255), 12)
    # Blue lines at ±25ft of a 200ft rink => ±1/8 of width.
    bx = int(1280 * 25 / 200)
    cv2.line(img, (cx - bx, 0), (cx - bx, 720), (255, 0, 0), 8)
    cv2.line(img, (cx + bx, 0), (cx + bx, 720), (255, 0, 0), 8)
    return img


@pytest.fixture(scope="session")
def synthetic_rink_path(synthetic_rink_image: np.ndarray) -> str:
    p = FIXTURES / "rink_synthetic.png"
    cv2.imwrite(str(p), synthetic_rink_image)
    return str(p)
