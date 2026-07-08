"""Mock pose estimator — synthesizes BlazePose-shaped keypoints.

Generates a plausible standing/skating skeleton inside the track's bounding
box per frame, so downstream reconstruction and feature extraction have
realistic-shaped input without running MediaPipe.
"""
from __future__ import annotations

import math

import numpy as np

from ..types import PoseFrame, PoseSequence, Track
from .base import PoseEstimator
from .joints import BLAZEPOSE_JOINTS, J


def _skeleton_in_box(box, t: float, phase: float) -> np.ndarray:
    """Build a 33x3 keypoint set filling ``box`` with a skating gait cycle."""
    x1, y1, x2, y2 = box.x1, box.x2, box.y1, box.y2  # unpack carefully below
    x1, y1, x2, y2 = box.x1, box.y1, box.x2, box.y2
    cx = (x1 + x2) / 2.0
    w = x2 - x1
    h = y2 - y1
    # Vertical layout: head at top, feet at bottom of box.
    head_y = y1 + h * 0.08
    shoulder_y = y1 + h * 0.22
    hip_y = y1 + h * 0.55
    knee_y = y1 + h * 0.78
    ankle_y = y1 + h * 0.95

    # Leg swing: left/right ankle x offset by a sinusoid (gait).
    swing = math.sin(phase) * w * 0.12
    shoulder_w = w * 0.32
    hip_w = w * 0.22

    pts = np.zeros((len(BLAZEPOSE_JOINTS), 3), dtype=np.float64)
    # Face
    pts[J["nose"]] = [cx, head_y, 0]
    pts[J["left_eye"]] = [cx - w * 0.04, head_y, 0]
    pts[J["right_eye"]] = [cx + w * 0.04, head_y, 0]
    pts[J["left_ear"]] = [cx - w * 0.08, head_y + h * 0.02, 0]
    pts[J["right_ear"]] = [cx + w * 0.08, head_y + h * 0.02, 0]
    # Shoulders & arms (arms swing opposite to legs)
    pts[J["left_shoulder"]] = [cx - shoulder_w, shoulder_y, 0]
    pts[J["right_shoulder"]] = [cx + shoulder_w, shoulder_y, 0]
    arm_swing = math.sin(phase + math.pi) * w * 0.10
    pts[J["left_elbow"]] = [cx - shoulder_w - arm_swing, shoulder_y + h * 0.15, 0]
    pts[J["right_elbow"]] = [cx + shoulder_w + arm_swing, shoulder_y + h * 0.15, 0]
    pts[J["left_wrist"]] = [cx - shoulder_w - arm_swing * 1.5, shoulder_y + h * 0.28, 0]
    pts[J["right_wrist"]] = [cx + shoulder_w + arm_swing * 1.5, shoulder_y + h * 0.28, 0]
    # Hips
    pts[J["left_hip"]] = [cx - hip_w, hip_y, 0]
    pts[J["right_hip"]] = [cx + hip_w, hip_y, 0]
    # Knees (slight flex)
    pts[J["left_knee"]] = [cx - hip_w + swing * 0.3, knee_y, 0]
    pts[J["right_knee"]] = [cx + hip_w - swing * 0.3, knee_y, 0]
    # Ankles (gait)
    pts[J["left_ankle"]] = [cx - hip_w + swing, ankle_y, 0]
    pts[J["right_ankle"]] = [cx + hip_w - swing, ankle_y, 0]
    # Feet
    pts[J["left_heel"]] = [cx - hip_w + swing, ankle_y + h * 0.02, 0]
    pts[J["right_heel"]] = [cx + hip_w - swing, ankle_y + h * 0.02, 0]
    pts[J["left_foot_index"]] = [cx - hip_w + swing + w * 0.04, ankle_y + h * 0.01, 0]
    pts[J["right_foot_index"]] = [cx + hip_w - swing + w * 0.04, ankle_y + h * 0.01, 0]
    # Fill unused face landmarks with nose coords to avoid zeros.
    for name in ("left_eye_inner", "left_eye_outer", "right_eye_inner", "right_eye_outer",
                 "mouth_left", "mouth_right", "left_pinky", "right_pinky",
                 "left_index", "right_index", "left_thumb", "right_thumb"):
        pts[J[name]] = pts[J["nose"]]
    return pts


class MockPoseEstimator(PoseEstimator):
    """Synthesize a gait-cycled skeleton inside each track bbox."""

    def estimate(self, video_path: str, track: Track) -> PoseSequence:
        frames: list[PoseFrame] = []
        # ~1.8 Hz stride cadence, mapped onto the track's frame count.
        for k, (fi, box) in enumerate(zip(track.frame_indices, track.boxes, strict=False)):
            phase = (k * 2 * math.pi) / 16.0  # 16-frame gait cycle
            kp = _skeleton_in_box(box, 0.0, phase)
            frames.append(
                PoseFrame(
                    frame_index=fi,
                    keypoints=kp,
                    joint_names=BLAZEPOSE_JOINTS,
                    confidence=0.85,
                )
            )
        return PoseSequence(track_id=track.track_id, frames=frames)
