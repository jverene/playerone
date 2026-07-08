"""Mock 3D reconstructor — lifts image-space pose into metric world space.

This is the non-WHAM fallback anticipated by PRD §12. It does NOT produce
true SMPL-X parameters; instead it projects the 2D pose onto the ice plane
via the rink homography, recovers a plausible standing height from the
subject's known height, and emits a 24-joint world skeleton good enough for
the heuristic feature extractors to compute meaningful skating metrics.

When a CUDA box is available, drop in ``WhamReconstructor`` behind the same
interface (``app.pipeline.reconstruction.wham``).
"""
from __future__ import annotations

import numpy as np

from ..pose.joints import SMPLX_JOINTS
from ..pose.joints import J as MP  # MediaPipe joint indices
from ..rink.homography import HomographyResult
from ..types import PoseFrame, PoseSequence, ReconstructedFrame, ReconstructedSequence
from .base import PoseReconstructor
from .one_euro import OneEuroFilterArray

# Map SMPL-X joint names -> a BlazePose landmark we'll lift from. Approximate
# but sufficient for skating-feature heuristics.
_SMPLX_TO_MP: dict[str, str] = {
    "pelvis": "left_hip",          # averaged with right_hip below
    "left_hip": "left_hip",
    "right_hip": "right_hip",
    "left_knee": "left_knee",
    "right_knee": "right_knee",
    "left_ankle": "left_ankle",
    "right_ankle": "right_ankle",
    "left_foot": "left_foot_index",
    "right_foot": "right_foot_index",
    "neck": "nose",
    "left_shoulder": "left_shoulder",
    "right_shoulder": "right_shoulder",
    "left_elbow": "left_elbow",
    "right_elbow": "right_elbow",
    "left_wrist": "left_wrist",
    "right_wrist": "right_wrist",
    "head": "nose",
    "nose": "nose",
}


def _joint_xyz(frame: PoseFrame, name: str) -> np.ndarray:
    return frame.keypoints[MP[name]].copy()


def _lift_frame(
    frame: PoseFrame, homography: HomographyResult, subject_height_m: float
) -> np.ndarray:
    """Produce a 24x3 world-space joint set for one frame.

    Strategy: project ankle/hip midpoint onto the rink plane via homography to
    get the world (x, y) ground position. Then build the skeleton vertically
    using proportional segment lengths derived from ``subject_height_m``.
    """
    # Ground point: midpoint of the two ankles, projected to rink meters.
    l_ankle = _joint_xyz(frame, "left_ankle")[:2]
    r_ankle = _joint_xyz(frame, "right_ankle")[:2]
    ground_px = np.array([(l_ankle + r_ankle) / 2.0])  # (1, 2)
    ground_m = homography.image_to_rink(ground_px)[0]  # (2,) x,y in meters
    ground_cx = float(ground_px[0, 0])

    # Proportional heights above ice (fraction of standing height).
    # Biomechanically-plausible ratios for a standing skater.
    frac = {
        "left_ankle": 0.04, "right_ankle": 0.04,
        "left_foot": 0.01, "right_foot": 0.01,
        "left_knee": 0.28, "right_knee": 0.28,
        "left_hip": 0.53, "right_hip": 0.53,
        "pelvis": 0.53,
        "neck": 0.82, "head": 0.90, "nose": 0.93,
        "left_shoulder": 0.82, "right_shoulder": 0.82,
        "left_elbow": 0.70, "right_elbow": 0.70,
        "left_wrist": 0.58, "right_wrist": 0.58,
    }
    # Lateral offsets from the pelvis (meters), derived from box width.
    l_sh = _joint_xyz(frame, "left_shoulder")[:2]
    r_sh = _joint_xyz(frame, "right_shoulder")[:2]
    l_hip = _joint_xyz(frame, "left_hip")[:2]
    r_hip = _joint_xyz(frame, "right_hip")[:2]
    hip_half = float(np.linalg.norm(l_hip - r_hip) / 2.0) / max(1.0, homography.scale)
    sh_half = float(np.linalg.norm(l_sh - r_sh) / 2.0) / max(1.0, homography.scale)

    out = np.zeros((len(SMPLX_JOINTS), 3), dtype=np.float64)
    gx, gy = float(ground_m[0]), float(ground_m[1])

    # Walk direction: from left ankle to right ankle rotated 90deg = forward.
    ankle_vec = r_ankle - l_ankle
    if np.linalg.norm(ankle_vec) > 1e-3:
        fwd = np.array([-ankle_vec[1], ankle_vec[0]])
        fwd = fwd / (np.linalg.norm(fwd) + 1e-9) / max(1.0, homography.scale)
    else:
        fwd = np.array([1.0, 0.0])

    # Knee/ankle forward/back offset using gait phase proxy from box x deltas.
    l_knee = _joint_xyz(frame, "left_knee")[:2]
    r_knee = _joint_xyz(frame, "right_knee")[:2]
    l_off = float(l_knee[0] - ground_cx) / max(1.0, homography.scale) * 0.3
    r_off = float(r_knee[0] - ground_cx) / max(1.0, homography.scale) * 0.3

    for i, name in enumerate(SMPLX_JOINTS):
        z = frac.get(name, 0.5) * subject_height_m
        if name in ("left_hip", "left_knee", "left_ankle", "left_foot", "left_shoulder",
                    "left_elbow", "left_wrist"):
            side = -1.0
        elif name in ("right_hip", "right_knee", "right_ankle", "right_foot", "right_shoulder",
                      "right_elbow", "right_wrist"):
            side = 1.0
        else:
            side = 0.0

        if "hip" in name or "shoulder" in name:
            lat = hip_half if "hip" in name else sh_half
            out[i, 0] = gx + side * lat
            out[i, 1] = gy
            out[i, 2] = z
        elif name in ("left_knee", "right_knee"):
            out[i, 0] = gx + side * hip_half * 0.6 + (l_off if side < 0 else r_off)
            out[i, 1] = gy
            out[i, 2] = z
        elif name in ("left_ankle", "right_ankle", "left_foot", "right_foot"):
            out[i, 0] = gx + side * hip_half * 0.4 + (l_off if side < 0 else r_off) * 1.5
            out[i, 1] = gy
            out[i, 2] = z
        else:
            out[i, 0] = gx
            out[i, 1] = gy
            out[i, 2] = z
    return out


class MockReconstructor(PoseReconstructor):
    """Lift 2D pose to metric 3D using homography scale + height priors."""

    def reconstruct(
        self,
        pose: PoseSequence,
        homography: HomographyResult,
        subject_height_m: float,
    ) -> ReconstructedSequence:
        frames: list[ReconstructedFrame] = []
        smoother: OneEuroFilterArray | None = None

        for k, pf in enumerate(pose.frames):
            t = float(k) / 30.0  # assume 30fps output (PRD §14)
            joints = _lift_frame(pf, homography, subject_height_m)
            # Foot contact correction: clamp feet to ice (z >= 0).
            for name in ("left_foot", "right_foot", "left_ankle", "right_ankle"):
                idx = SMPLX_JOINTS.index(name)
                joints[idx, 2] = max(0.0, joints[idx, 2])

            # Temporal smoothing (1-Euro) on joint positions.
            if smoother is None:
                smoother = OneEuroFilterArray(
                    joints.shape, t, joints, min_cutoff=1.5, beta=0.05
                )
            else:
                joints = smoother(t, joints)

            frames.append(
                ReconstructedFrame(
                    frame_index=pf.frame_index,
                    joints_3d=joints,
                    body_pose=np.zeros((24, 3)),
                    global_orient=np.zeros(3),
                    trans=joints[SMPLX_JOINTS.index("pelvis")],
                    betas=np.zeros(10),
                    confidence=pf.confidence,
                )
            )
        return ReconstructedSequence(
            track_id=pose.track_id,
            frames=frames,
            scale=homography.scale,
            subject_height_m=subject_height_m,
        )
