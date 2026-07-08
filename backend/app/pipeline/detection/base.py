"""Player detection interface (PRD §5.2)."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import Track


class PlayerDetector(ABC):
    """Detect and track players across a video clip.

    Implementations return one ``Track`` per tracked player. The orchestrator
    then selects the subject track (closest to frame center by default, per
    PRD §5.2).
    """

    @abstractmethod
    def detect(self, video_path: str, target_index: int | None = None) -> list[Track]:
        """Run detection + tracking.

        ``target_index`` optionally hints which detected player is the subject
        (0-based); ``None`` means "pick closest to frame center".
        """
        raise NotImplementedError

    @classmethod
    def select_subject(cls, tracks: list[Track], frame_w: int, frame_h: int) -> Track | None:
        """Return the track whose mean bbox center is nearest the frame center."""
        if not tracks:
            return None
        cx, cy = frame_w / 2.0, frame_h / 2.0
        best, best_d = None, float("inf")
        for t in tracks:
            if not t.boxes:
                continue
            mcx = sum(b.cx for b in t.boxes) / len(t.boxes)
            mcy = sum(b.cy for b in t.boxes) / len(t.boxes)
            d = (mcx - cx) ** 2 + (mcy - cy) ** 2
            if d < best_d:
                best, best_d = t, d
        return best or tracks[0]
