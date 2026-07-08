"""Factory for selecting a pose reconstructor implementation by config."""
from __future__ import annotations

from ...config import get_settings
from .base import PoseReconstructor


def get_reconstructor(name: str | None = None) -> PoseReconstructor:
    name = (name or get_settings().reconstructor).lower()
    if name == "mock":
        from .mock import MockReconstructor

        return MockReconstructor()
    if name == "wham":
        from .wham import WhamReconstructor

        return WhamReconstructor()
    raise ValueError(f"unknown reconstructor: {name!r} (expected 'mock' or 'wham')")
