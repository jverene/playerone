"""Shot biomechanical feature extraction (PRD §5.5).

Produces a height-normalized 15-dimensional vector summarizing a shot
segment (wrist/slap/snapshot). Canonical feature order:

   0  hand_separation        ratio   (wrist-to-wrist / shoulder width)
   1  stick_flex_depth       ratio   (shaft curvature / stick length)
   2  weight_transfer        %       (back->front CoP shift)
   3  release_height         ratio   (bottom hand height at release / height)
   4  puck_contact_duration  s       (stick blade with puck)
   5  shoulder_rotation      degrees (thorax rotation during load)
   6  hip_shoulder_separation degrees (pelvis-thorax rot diff at load)
   7  follow_through_angle   degrees (stick trajectory post-release)
   8  wind_up_time           s       (prep to release)
   9  release_velocity       m/s     (stick tip speed at contact)
  10  release_height_std     ratio
  11  shoulder_rotation_std  degrees
  12  weight_transfer_max    %
  13  hand_separation_std    ratio
  14  stick_tip_speed_mean   m/s
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...models.schemas import SHOT_FEATURE_DIM
from ..reconstruction.mock import SMPLX_JOINTS
from ..types import ReconstructedSequence

J = {name: i for i, name in enumerate(SMPLX_JOINTS)}

FEATURE_NAMES: tuple[str, ...] = (
    "hand_separation", "stick_flex_depth", "weight_transfer",
    "release_height", "puck_contact_duration", "shoulder_rotation",
    "hip_shoulder_separation", "follow_through_angle", "wind_up_time",
    "release_velocity", "release_height_std", "shoulder_rotation_std",
    "weight_transfer_max", "hand_separation_std", "stick_tip_speed_mean",
)
assert len(FEATURE_NAMES) == SHOT_FEATURE_DIM


@dataclass
class ShotFeatures:
    vector: np.ndarray   # (15,)
    names: tuple[str, ...] = FEATURE_NAMES


def extract(seq: ReconstructedSequence, fps: float = 30.0) -> ShotFeatures:
    n = len(seq.frames)
    h = seq.subject_height_m
    if n == 0:
        return ShotFeatures(vector=np.zeros(SHOT_FEATURE_DIM))

    wrists = np.array([f.joints_3d[J["right_wrist"]] - f.joints_3d[J["left_wrist"]] for f in seq.frames])
    shoulders = np.array([f.joints_3d[J["right_shoulder"]] - f.joints_3d[J["left_shoulder"]] for f in seq.frames])
    sw = np.linalg.norm(shoulders[:, :2], axis=1)
    ww = np.linalg.norm(wrists[:, :2], axis=1)
    hand_sep = np.where(sw > 1e-9, ww / np.maximum(sw, 1e-9), 0.0)

    # Stick flex depth (proxy: variance of wrist midpoint path curvature).
    wrist_mid = np.array([(f.joints_3d[J["right_wrist"]] + f.joints_3d[J["left_wrist"]]) / 2.0 for f in seq.frames])
    if n >= 3:
        stick_len = float(np.mean(np.linalg.norm(wrists, axis=1))) + 1e-9
        diffs = np.diff(wrist_mid, axis=0)
        curv = np.linalg.norm(diffs, axis=1)
        stick_flex = float(np.std(curv)) / stick_len
    else:
        stick_flex = 0.0

    # Weight transfer: front/back shift of CoM (pelvis x) as % of range.
    com = np.array([f.joints_3d[J["pelvis"]] for f in seq.frames])
    cop_x = com[:, 0]
    if np.ptp(cop_x) > 1e-9:
        wt = (cop_x - cop_x.min()) / np.ptp(cop_x) * 100.0
    else:
        wt = np.zeros(n)

    # Release height: bottom-hand wrist z / height.
    rh = np.array([f.joints_3d[J["right_wrist"], 2] for f in seq.frames]) / max(h, 1e-9)

    # Thorax & pelvis rotation.
    thorax = np.array([np.degrees(np.arctan2(
        f.joints_3d[J["right_shoulder"], 1] - f.joints_3d[J["left_shoulder"], 1],
        f.joints_3d[J["right_shoulder"], 0] - f.joints_3d[J["left_shoulder"], 0],
    )) for f in seq.frames])
    pelvis = np.array([np.degrees(np.arctan2(
        f.joints_3d[J["right_hip"], 1] - f.joints_3d[J["left_hip"], 1],
        f.joints_3d[J["right_hip"], 0] - f.joints_3d[J["left_hip"], 0],
    )) for f in seq.frames])
    sep = np.abs(pelvis - thorax)

    # Stick tip speed (right wrist velocity).
    tip_vel = np.gradient(wrist_mid, axis=0) * fps
    tip_speed = np.linalg.norm(tip_vel, axis=1)

    # Wind-up time: time from start to max thorax rotation (proxy for load).
    load_idx = int(np.argmax(np.abs(thorax - thorax[0]))) if n > 0 else 0
    windup = load_idx / fps

    # Contact duration: fraction of frames where tip speed > median (puck on stick).
    contact = float(np.mean(tip_speed > np.median(tip_speed))) if n > 0 else 0.0
    contact_duration = contact * (n / fps)

    # Follow-through angle: change in wrist direction pre->post release.
    if n >= 4:
        pre = wrist_mid[load_idx] - wrist_mid[max(0, load_idx - 1)]
        post = wrist_mid[-1] - wrist_mid[load_idx]
        cos = np.clip(np.dot(pre, post) / (np.linalg.norm(pre) * np.linalg.norm(post) + 1e-9), -1.0, 1.0)
        follow = float(np.degrees(np.arccos(cos)))
    else:
        follow = 0.0

    vec = np.array([
        float(np.mean(hand_sep)), stick_flex, float(np.mean(wt)),
        float(np.mean(rh)), contact_duration, float(np.mean(np.abs(thorax))),
        float(np.mean(sep)), follow, windup,
        float(np.max(tip_speed)), float(np.std(rh)), float(np.std(thorax)),
        float(np.max(wt)), float(np.std(hand_sep)), float(np.mean(tip_speed)),
    ], dtype=np.float64)
    return ShotFeatures(vector=vec)
