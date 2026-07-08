"""Shared data structures passed between pipeline stages.

These types decouple the pipeline orchestrator from any specific ML backend.
Each stage (detection, pose, reconstruction) consumes the previous stage's
output and produces the next. Heavy ML models and their mock counterparts
both emit the same types, so the orchestrator is backend-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class BBox:
    """Axis-aligned bounding box in image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class Track:
    """A single player track across a clip."""

    track_id: int
    # Per-frame bounding boxes, aligned with the frame index of the clip.
    boxes: list[BBox] = field(default_factory=list)
    # The frame index each box corresponds to (may skip frames).
    frame_indices: list[int] = field(default_factory=list)


@dataclass
class PoseFrame:
    """3D pose for one frame.

    ``keypoints`` is (J, 3) in **camera/image** pixel space + a relative depth,
    as emitted by 2D/3D pose estimators like MediaPipe BlazePose (33 joints)
    or RTMPose. ``joint_names`` labels each row. ``confidence`` is the mean
    keypoint confidence for the frame.
    """

    frame_index: int
    keypoints: np.ndarray             # (J, 3)
    joint_names: tuple[str, ...]
    confidence: float = 0.0


@dataclass
class PoseSequence:
    """A tracked player's pose across a clip, in image space."""

    track_id: int
    frames: list[PoseFrame] = field(default_factory=list)

    def joint_count(self) -> int:
        if not self.frames:
            return 0
        return self.frames[0].keypoints.shape[0]


@dataclass
class ReconstructedFrame:
    """One frame of metric, world-grounded body parameters (PRD §5.4).

    Mirrors the WHAM/SMPL-X output contract: ``body_pose`` (24 joints x 3,
    axis-angle), ``global_orient`` (root orientation), ``trans`` (root
    translation in world meters), ``betas`` (10 shape params). ``joints_3d``
    is the derived 3D joint positions in world meters (24, 3) for downstream
    feature extraction — the field feature extractors actually consume.
    """

    frame_index: int
    joints_3d: np.ndarray             # (24, 3) world meters, Z=0 = ice
    body_pose: np.ndarray             # (24, 3) axis-angle
    global_orient: np.ndarray         # (3,) axis-angle
    trans: np.ndarray                 # (3,) meters
    betas: np.ndarray                 # (10,)
    confidence: float = 0.0


@dataclass
class ReconstructedSequence:
    """A tracked player's reconstructed 3D motion across a clip (PRD §5.4)."""

    track_id: int
    frames: list[ReconstructedFrame] = field(default_factory=list)
    # Metric scale applied (pixels-per-meter from homography).
    scale: float = 1.0
    # Subject standing height in meters, used for normalization.
    subject_height_m: float = 1.75
