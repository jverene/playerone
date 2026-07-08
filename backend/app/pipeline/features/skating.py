"""Skating biomechanical feature extraction (PRD §5.5).

Produces a height-normalized 20-dimensional vector summarizing a skating
segment. The canonical feature order is fixed below so that FAISS vectors
are comparable across players and uploads.

PRD §5.5 lists 13 skating metrics. We aggregate each into a single summary
statistic (mean unless noted), then add 7 secondary statistics for the most
discriminative metrics, yielding 20 dimensions total:

   0  stride_length_mean      % height       (ankle-to-ankle at toe-off)
   1  stride_length_std        % height
   2  stride_frequency         Hz             (ankle zero-crossings)
   3  stride_duty_factor       %              (foot on ground / cycle)
   4  knee_flexion_max         degrees        (3D thigh-shin angle)
   5  knee_flexion_min         degrees
   6  torso_lean_mean          degrees        (pelvis->shoulder vs vertical)
   7  torso_lean_std           degrees
   8  hip_angle_mean           degrees        (thigh vs vertical, sagittal)
   9  ankle_flexion_mean       degrees        (shin vs foot orientation)
  10  hip_shoulder_separation  degrees        (pelvis rot - thorax rot)
  11  com_velocity_mean        m/s
  12  com_velocity_max         m/s
  13  com_acceleration_mean    m/s^2
  14  lateral_sway             m              (mediolateral CoM amplitude)
  15  crossover_edge_angle     degrees        (ankle vs ice during crossover)
  16  arm_swing_symmetry       ratio          (L vs R shoulder amplitude)
  17  knee_flexion_std         degrees
  18  com_velocity_std         m/s
  19  stride_duty_std          %
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...models.schemas import SKATING_FEATURE_DIM
from ..reconstruction.mock import SMPLX_JOINTS
from ..types import ReconstructedSequence
from .normalize import joint_angle, normalize_by_height

J = {name: i for i, name in enumerate(SMPLX_JOINTS)}

FEATURE_NAMES: tuple[str, ...] = (
    "stride_length_mean", "stride_length_std",
    "stride_frequency", "stride_duty_factor",
    "knee_flexion_max", "knee_flexion_min",
    "torso_lean_mean", "torso_lean_std",
    "hip_angle_mean", "ankle_flexion_mean",
    "hip_shoulder_separation",
    "com_velocity_mean", "com_velocity_max",
    "com_acceleration_mean", "lateral_sway",
    "crossover_edge_angle", "arm_swing_symmetry",
    "knee_flexion_std", "com_velocity_std", "stride_duty_std",
)
assert len(FEATURE_NAMES) == SKATING_FEATURE_DIM


@dataclass
class SkatingFeatures:
    vector: np.ndarray   # (20,)
    names: tuple[str, ...] = FEATURE_NAMES


def _com(seq: ReconstructedSequence) -> np.ndarray:
    return np.array([f.joints_3d[J["pelvis"]] for f in seq.frames])


def _ankle_distance(seq: ReconstructedSequence) -> np.ndarray:
    out = []
    for f in seq.frames:
        d = np.linalg.norm(f.joints_3d[J["left_ankle"]] - f.joints_3d[J["right_ankle"]])
        out.append(d)
    return np.array(out)


def _stride_metrics(seq: ReconstructedSequence, fps: float = 30.0) -> tuple[float, float, float, float, float]:
    """Return (stride_len_mean, stride_len_std, freq_hz, duty_pct, duty_std)."""
    h = seq.subject_height_m
    ad = _ankle_distance(seq)
    # Stride length ~ peak ankle separation at toe-off, normalized by height.
    if ad.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    stride_len = float(np.max(ad))
    stride_len_norm = normalize_by_height(stride_len, h)

    # Frequency: zero crossings of ankle separation about its mean (PRD §5.5).
    # One gait cycle = one full oscillation = 2 zero crossings.
    if ad.size >= 3:
        sig = ad - float(np.mean(ad))
        signs = np.sign(sig)
        crossings = np.where(np.diff(signs) != 0)[0]
        duration = ad.size / fps
        freq = (len(crossings) / 2.0) / duration if duration > 0 else 0.0
    else:
        freq = 0.0

    # Duty factor: fraction of cycle the separation is below its mean (foot down).
    thr = float(np.mean(ad))
    below = float(np.mean(ad < thr))
    duty = below * 100.0
    duty_std = float(np.std(ad < thr)) * 100.0
    return stride_len_norm, float(np.std(ad) / max(h, 1e-9)), freq, duty, duty_std


def _knee_angles(seq: ReconstructedSequence) -> np.ndarray:
    out = []
    for f in seq.frames:
        # Right knee: hip -> knee -> ankle.
        ang = joint_angle(
            f.joints_3d[J["right_hip"]],
            f.joints_3d[J["right_knee"]],
            f.joints_3d[J["right_ankle"]],
        )
        out.append(ang)
    return np.array(out)


def _torso_lean(seq: ReconstructedSequence) -> np.ndarray:
    out = []
    for f in seq.frames:
        pelvis = f.joints_3d[J["pelvis"]]
        neck = f.joints_3d[J["neck"]]
        v = neck - pelvis
        # Lean = angle of torso vector from vertical (Z axis).
        if np.linalg.norm(v) < 1e-9:
            out.append(0.0)
            continue
        cos = np.clip(v[2] / (np.linalg.norm(v) + 1e-9), -1.0, 1.0)
        out.append(float(np.degrees(np.arccos(cos))))
    return np.array(out)


def _hip_angle(seq: ReconstructedSequence) -> np.ndarray:
    """Thigh vs vertical in sagittal plane, degrees."""
    out = []
    for f in seq.frames:
        hip = f.joints_3d[J["right_hip"]]
        knee = f.joints_3d[J["right_knee"]]
        thigh = knee - hip
        if np.linalg.norm(thigh) < 1e-9:
            out.append(0.0)
            continue
        cos = np.clip(thigh[2] / (np.linalg.norm(thigh) + 1e-9), -1.0, 1.0)
        out.append(float(np.degrees(np.arccos(cos))))
    return np.array(out)


def _ankle_flexion(seq: ReconstructedSequence) -> np.ndarray:
    out = []
    for f in seq.frames:
        ang = joint_angle(
            f.joints_3d[J["right_knee"]],
            f.joints_3d[J["right_ankle"]],
            f.joints_3d[J["right_foot"]],
        )
        out.append(ang)
    return np.array(out)


def _rotations(seq: ReconstructedSequence) -> tuple[np.ndarray, np.ndarray]:
    """Return (pelvis_rotation_deg, thorax_rotation_deg) per frame."""
    pelvis, thorax = [], []
    for f in seq.frames:
        lh, rh = f.joints_3d[J["left_hip"]], f.joints_3d[J["right_hip"]]
        ls, rs = f.joints_3d[J["left_shoulder"]], f.joints_3d[J["right_shoulder"]]
        pelvis.append(float(np.degrees(np.arctan2(rh[1] - lh[1], rh[0] - lh[0]))))
        thorax.append(float(np.degrees(np.arctan2(rs[1] - ls[1], rs[0] - ls[0]))))
    return np.array(pelvis), np.array(thorax)


def _arm_symmetry(seq: ReconstructedSequence) -> float:
    """Ratio of left vs right shoulder angular amplitude (1.0 = symmetric)."""
    l_amp, r_amp = [], []
    for f in seq.frames:
        l_amp.append(float(np.linalg.norm(f.joints_3d[J["left_wrist"]] - f.joints_3d[J["left_shoulder"]])))
        r_amp.append(float(np.linalg.norm(f.joints_3d[J["right_wrist"]] - f.joints_3d[J["right_shoulder"]])))
    la = float(np.std(l_amp)) if l_amp else 0.0
    ra = float(np.std(r_amp)) if r_amp else 0.0
    if la + ra < 1e-9:
        return 1.0
    return la / ra if ra > la else ra / la


def extract(seq: ReconstructedSequence, fps: float = 30.0) -> SkatingFeatures:
    n = len(seq.frames)
    if n == 0:
        return SkatingFeatures(vector=np.zeros(SKATING_FEATURE_DIM))

    com = _com(seq)
    vel = np.gradient(com, axis=0) * fps
    speed = np.linalg.norm(vel[:, :2], axis=1)
    accel = np.gradient(speed, axis=0) * fps

    sl_mean, sl_std, freq, duty, duty_std = _stride_metrics(seq, fps)
    knee = _knee_angles(seq)
    lean = _torso_lean(seq)
    hip_ang = _hip_angle(seq)
    ankle = _ankle_flexion(seq)
    pelvis_rot, thorax_rot = _rotations(seq)
    sep = np.abs(pelvis_rot - thorax_rot)
    lateral_sway = float(np.ptp(com[:, 1])) if n > 0 else 0.0
    edge = float(np.mean(np.abs(ankle)))  # crossover edge angle proxy

    vec = np.array([
        sl_mean, sl_std, freq, duty,
        float(np.max(knee)), float(np.min(knee)),
        float(np.mean(lean)), float(np.std(lean)),
        float(np.mean(hip_ang)), float(np.mean(ankle)),
        float(np.mean(sep)),
        float(np.mean(speed)), float(np.max(speed)),
        float(np.mean(accel)), lateral_sway,
        edge, _arm_symmetry(seq),
        float(np.std(knee)), float(np.std(speed)), duty_std,
    ], dtype=np.float64)
    return SkatingFeatures(vector=vec)
