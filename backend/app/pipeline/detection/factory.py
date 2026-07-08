"""Factory for selecting a player detector implementation by config."""
from __future__ import annotations

from ...config import get_settings
from .base import PlayerDetector


def get_detector(name: str | None = None) -> PlayerDetector:
    name = (name or get_settings().detector).lower()
    if name == "mock":
        from .mock import MockPlayerDetector

        return MockPlayerDetector()
    if name == "yolo":
        from .yolo import YOLOPlayerDetector

        return YOLOPlayerDetector()
    raise ValueError(f"unknown detector: {name!r} (expected 'mock' or 'yolo')")
