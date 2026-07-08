"""Mock player detector — generates a synthetic centered track.

Used so the full pipeline runs without YOLO weights. The mock produces a
realistic-ish bounding box that drifts across the frame, matching the shape
of real detector output for downstream stages.
"""
from __future__ import annotations

import math

from ..types import BBox, Track
from ..video import read_video_meta
from .base import PlayerDetector


class MockPlayerDetector(PlayerDetector):
    """Emit a single track centered in the frame with a gentle drift."""

    def detect(self, video_path: str, target_index: int | None = None) -> list[Track]:
        meta = read_video_meta(video_path)
        n = max(1, meta.frame_count)
        boxes: list[BBox] = []
        cx, cy = meta.width / 2.0, meta.height / 2.0
        # Box roughly 15% of frame height — a typical player size at mid-frame.
        h = meta.height * 0.30
        w = h * 0.5
        for i in range(n):
            # Lissajous drift so motion looks like skating, not a static box.
            t = (i / max(1, n - 1)) * 2 * math.pi
            dx = math.sin(t * 1.5) * meta.width * 0.15
            dy = math.cos(t * 0.7) * meta.height * 0.05
            x1 = max(0.0, cx + dx - w / 2)
            y1 = max(0.0, cy + dy - h / 2)
            x2 = min(float(meta.width), x1 + w)
            y2 = min(float(meta.height), y1 + h)
            boxes.append(BBox(x1, y1, x2, y2))
        return [Track(track_id=0, boxes=boxes, frame_indices=list(range(n)))]
