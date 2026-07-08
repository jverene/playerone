"""3D pose estimation interface (PRD §11: MediaPipe / RTMPose)."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import PoseSequence, Track


class PoseEstimator(ABC):
    """Estimate per-frame 3D pose (in image space) for a tracked player.

    The estimator receives the cropped player region per frame (derived from
    the detector's bounding boxes) and returns a ``PoseSequence``. Output is
    in image pixel coordinates + relative depth; metric reconstruction is the
    job of the ``PoseReconstructor`` stage.
    """

    @abstractmethod
    def estimate(self, video_path: str, track: Track) -> PoseSequence:
        raise NotImplementedError
