"""Heuristic action segmentation (PRD §5.3).

Consumes a ``ReconstructedSequence`` and labels each frame (or contiguous
segment) with one of the PRD §5.3 action labels. Pure threshold-based
heuristics on 3D joint trajectories — sufficient for MVP; the PRD notes a
lightweight LSTM/Transformer as a future replacement.

Action detection criteria (PRD §5.3):
  straight_skate  : high CoM velocity, low lateral oscillation, rhythmic leg ext
  crossover       : lateral velocity spike + torso banking > 15 deg
  backward_skate  : CoM moving backward relative to facing direction
  wrist_shot      : stick above shoulder, hip rotation > 30 deg, weight transfer fwd
  slap_shot       : wind-up arc > 90 deg, stick contacts ice behind puck, full rotation
  snapshot        : short wind-up (<0.3s), quick release, minimal backswing
  stationary_deke : low CoM velocity, high hand/stick movement, minimal translation
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..reconstruction.mock import SMPLX_JOINTS  # 24-joint name index
from ..types import ReconstructedSequence

J = {name: i for i, name in enumerate(SMPLX_JOINTS)}


@dataclass
class ActionSegment:
    label: str
    start_frame: int
    end_frame: int
    confidence: float


# PRD §5.3 action label set.
ACTION_LABELS: tuple[str, ...] = (
    "straight_skate",
    "crossover",
    "backward_skate",
    "wrist_shot",
    "slap_shot",
    "snapshot",
    "stationary_deke",
)

# Map raw labels to the action_type keys used by the vectors store (§6.3).
SKATING_ACTIONS = ("straight_skate", "crossover", "backward_skate")
SHOT_ACTIONS = ("wrist_shot", "slap_shot", "snapshot")


def _com_trajectory(seq: ReconstructedSequence) -> np.ndarray:
    """Pelvis position per frame, (N, 3)."""
    return np.array([f.joints_3d[J["pelvis"]] for f in seq.frames])


def _velocity(pos: np.ndarray, fps: float = 30.0) -> np.ndarray:
    if pos.shape[0] < 2:
        return np.zeros_like(pos)
    v = np.gradient(pos, axis=0) * fps
    return v


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex b between vectors b->a and b->c, in degrees."""
    ba = a - b
    bc = c - b
    n1 = np.linalg.norm(ba)
    n2 = np.linalg.norm(bc)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos = np.clip(np.dot(ba, bc) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def _torso_bank(seq: ReconstructedSequence) -> np.ndarray:
    """Lateral lean of the torso per frame, degrees."""
    out = []
    for f in seq.frames:
        l_sh = f.joints_3d[J["left_shoulder"]]
        r_sh = f.joints_3d[J["right_shoulder"]]
        # Banking = shoulder line tilt out of horizontal (in the ground plane).
        sh_vec = r_sh - l_sh
        bank = float(np.degrees(np.arctan2(sh_vec[2], np.linalg.norm(sh_vec[:2]) + 1e-9)))
        out.append(bank)
    return np.array(out)


def _hip_rotation(seq: ReconstructedSequence) -> np.ndarray:
    """Pelvis rotation angle (deg) from the hip-line orientation per frame."""
    out = []
    for f in seq.frames:
        l_hip = f.joints_3d[J["left_hip"]]
        r_hip = f.joints_3d[J["right_hip"]]
        ang = float(np.degrees(np.arctan2(r_hip[1] - l_hip[1], r_hip[0] - l_hip[0])))
        out.append(ang)
    return np.array(out)


def classify(seq: ReconstructedSequence, fps: float = 30.0) -> list[ActionSegment]:
    """Label each frame, then merge contiguous same-label frames into segments."""
    n = len(seq.frames)
    if n == 0:
        return []

    com = _com_trajectory(seq)
    vel = _velocity(com, fps)
    speed = np.linalg.norm(vel[:, :2], axis=1)
    lateral = vel[:, 1]
    forward = vel[:, 0]
    bank = _torso_bank(seq)
    hip_rot = _hip_rotation(seq)

    # Wrist height (proxy for stick above shoulder) — use right wrist z.
    wrist_z = np.array([f.joints_3d[J["right_wrist"], 2] for f in seq.frames])
    shoulder_z = np.array([f.joints_3d[J["right_shoulder"], 2] for f in seq.frames])

    labels = ["straight_skate"] * n
    for i in range(n):
        # Stationary deke: low speed, default.
        if speed[i] < 0.5:
            labels[i] = "stationary_deke"
            continue
        # Crossover: lateral spike + torso banking > 15 deg (PRD §5.3).
        if abs(lateral[i]) > 1.0 and abs(bank[i]) > 15.0:
            labels[i] = "crossover"
            continue
        # Backward: CoM moving opposite facing direction (forward < 0).
        if forward[i] < -0.5:
            labels[i] = "backward_skate"
            continue
        # Shots: wrist above shoulder + hip rotation > 30 deg.
        if wrist_z[i] > shoulder_z[i] and abs(hip_rot[i]) > 30.0:
            # Slap vs snapshot vs wrist: distinguish by wind-up duration proxy.
            # We approximate wind-up with the recent hip-rotation range.
            lo = max(0, i - 9)  # ~0.3s at 30fps
            windup_range = float(np.ptp(hip_rot[lo : i + 1]))
            if windup_range > 90.0:
                labels[i] = "slap_shot"
            elif windup_range < 30.0 and (i - lo) < 9:
                labels[i] = "snapshot"
            else:
                labels[i] = "wrist_shot"
            continue
        labels[i] = "straight_skate"

    # Merge contiguous identical labels into segments.
    segments: list[ActionSegment] = []
    start = 0
    for i in range(1, n + 1):
        if i == n or labels[i] != labels[start]:
            # Confidence: fraction of the segment satisfying the label's key test.
            conf = _segment_confidence(labels[start], start, i, speed, lateral, bank, hip_rot)
            segments.append(
                ActionSegment(
                    label=labels[start],
                    start_frame=seq.frames[start].frame_index,
                    end_frame=seq.frames[i - 1].frame_index,
                    confidence=conf,
                )
            )
            if i < n:
                start = i
    return segments


def _segment_confidence(
    label: str,
    start: int,
    end: int,
    speed: np.ndarray,
    lateral: np.ndarray,
    bank: np.ndarray,
    hip_rot: np.ndarray,
) -> float:
    s = slice(start, end)
    if label == "straight_skate":
        return float(np.mean(speed[s] > 1.0))
    if label == "crossover":
        return float(np.mean((np.abs(lateral[s]) > 1.0) & (np.abs(bank[s]) > 15.0)))
    if label == "backward_skate":
        return float(np.mean(speed[s] > 0.5))
    if label == "wrist_shot":
        return float(np.mean(np.abs(hip_rot[s]) > 30.0))
    if label in ("slap_shot", "snapshot"):
        return 0.7
    if label == "stationary_deke":
        return float(np.mean(speed[s] < 0.5))
    return 0.5


def dominant_skating_action(segments: list[ActionSegment]) -> str:
    """Return the skating action covering the most frames (for MVP indexing)."""
    durations: dict[str, int] = {}
    for seg in segments:
        if seg.label in SKATING_ACTIONS:
            dur = seg.end_frame - seg.start_frame + 1
            durations[seg.label] = durations.get(seg.label, 0) + dur
    if not durations:
        return "straight_skate"
    return max(durations, key=durations.get)


def dominant_shot_action(segments: list[ActionSegment]) -> str | None:
    durations: dict[str, int] = {}
    for seg in segments:
        if seg.label in SHOT_ACTIONS:
            dur = seg.end_frame - seg.start_frame + 1
            durations[seg.label] = durations.get(seg.label, 0) + dur
    if not durations:
        return None
    return max(durations, key=durations.get)
