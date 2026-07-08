"""3D reconstruction interface (PRD §5.4 — the WHAM seam).

Input : a pose sequence (image space) + rink homography (metric scale).
Output: a ``ReconstructedSequence`` of metric, world-grounded SMPL-X-like
        body parameters per frame.

This interface is the contract real WHAM will satisfy when run on a GPU box.
On this Mac we use ``MockReconstructor``, which lifts the 2D pose into a
plausible metric 3D skeleton using the homography scale.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..rink.homography import HomographyResult
from ..types import PoseSequence, ReconstructedSequence


class PoseReconstructor(ABC):
    """Reconstruct metric world-grounded 3D motion from image-space pose."""

    @abstractmethod
    def reconstruct(
        self,
        pose: PoseSequence,
        homography: HomographyResult,
        subject_height_m: float,
    ) -> ReconstructedSequence:
        raise NotImplementedError
