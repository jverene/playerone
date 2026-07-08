"""Height/limb-length normalization helpers (PRD §5.5, §12).

Skating/shot features are height-normalized so youth players compare fairly
to NHL adults. Most features are already ratios (e.g. stride length / height)
or angles (degrees) which are scale-invariant; linear distances in meters are
divided by standing height here.
"""
from __future__ import annotations

import numpy as np


def normalize_by_height(value_m: float, subject_height_m: float) -> float:
    """Express a linear distance as a fraction of standing height."""
    if subject_height_m <= 0:
        return 0.0
    return value_m / subject_height_m


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """3D angle (degrees) at vertex b between segments b->a and b->c."""
    ba = a - b
    bc = c - b
    n1 = np.linalg.norm(ba)
    n2 = np.linalg.norm(bc)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos = np.clip(np.dot(ba, bc) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def percentile_of(value: float, reference: np.ndarray) -> int:
    """Percentile rank of ``value`` within ``reference`` distribution (0..100)."""
    if reference.size == 0:
        return 50
    return int(round(100.0 * float(np.mean(reference <= value))))
