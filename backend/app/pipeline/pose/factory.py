"""Factory for selecting a pose estimator implementation by config."""
from __future__ import annotations

from ...config import get_settings
from .base import PoseEstimator


def get_pose_estimator(name: str | None = None) -> PoseEstimator:
    name = (name or get_settings().pose).lower()
    if name == "mock":
        from .mock import MockPoseEstimator

        return MockPoseEstimator()
    if name == "mediapipe":
        from .mediapipe import MediaPipePoseEstimator

        return MediaPipePoseEstimator()
    raise ValueError(f"unknown pose estimator: {name!r} (expected 'mock' or 'mediapipe')")
