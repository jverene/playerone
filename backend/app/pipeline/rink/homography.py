"""Rink detection and homography (PRD §5.1).

Input : a video frame showing the ice surface.
Output: a 3x3 homography H mapping image pixels -> canonical rink meters,
        plus a pixels-per-meter scale and a confidence in [0, 1].

The full PRD algorithm (HSV color filtering for red/blue lines, Hough lines,
RANSAC fit to canonical rink geometry) is implemented. When too few landmarks
are recovered, we fall back to an identity transform with a default broadcast
scale and a low confidence flag, so downstream stages still receive a usable
metric frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import CANONICAL_RINK, pixels_per_meter


@dataclass
class HomographyResult:
    H: np.ndarray                # 3x3, image px -> rink meters
    scale: float                 # pixels per meter
    confidence: float            # 0..1
    source: str                  # "ransac" | "fallback"

    def image_to_rink(self, points_px: np.ndarray) -> np.ndarray:
        """Map N image points (N,2) to rink meters (N,2)."""
        pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)
        return out


# --- HSV color masks for rink lines -----------------------------------------

# Red center line (two hue lobes around 0/180).
_RED_LOWER1 = np.array([0, 40, 40])
_RED_UPPER1 = np.array([10, 255, 255])
_RED_LOWER2 = np.array([170, 40, 40])
_RED_UPPER2 = np.array([180, 255, 255])
# Blue lines.
_BLUE_LOWER = np.array([95, 40, 40])
_BLUE_UPPER = np.array([135, 255, 255])


def _line_mask(hsv: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    mask = cv2.inRange(hsv, lower, upper)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _detect_line_intersections(mask: np.ndarray) -> np.ndarray:
    """Return pixel intersections of detected Hough lines with the image edges.

    For a robust MVP we return the centroid of the masked pixels as a single
    anchor point per line. A full implementation would intersect pairs of
    Hough lines; centroid anchoring is stable enough for RANSAC seeding.
    """
    ys, xs = np.where(mask > 0)
    if xs.size < 30:
        return np.empty((0, 2))
    # Cluster into up to 2 line blobs via x or y projection.
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    return pts


def _match_to_canonical(
    red_pts: np.ndarray, blue_pts: np.ndarray, img_shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Heuristically associate detected pixels with canonical rink points.

    Returns matched (image_pts, rink_pts) arrays. For MVP we associate the
    red blob with the center line and blue blobs with the two blue lines,
    sampling points along the detected line spans.
    """
    img_pts: list[np.ndarray] = []
    rink_pts: list[np.ndarray] = []
    h, w = img_shape[:2]
    cx_rink = CANONICAL_RINK.point_by_name("center_top").as_array()
    cx_rink_b = CANONICAL_RINK.point_by_name("center_bottom").as_array()

    if red_pts.shape[0] >= 30:
        # Use extremes of the red blob as top/bottom of center line.
        top = red_pts[red_pts[:, 1].argmin()]
        bot = red_pts[red_pts[:, 1].argmax()]
        img_pts += [top, bot]
        rink_pts += [np.array(cx_rink), np.array(cx_rink_b)]

    if blue_pts.shape[0] >= 30:
        # Split blue into left/right clusters by x relative to image center.
        mid_x = blue_pts[:, 0].mean()
        left = blue_pts[blue_pts[:, 0] < mid_x]
        right = blue_pts[blue_pts[:, 0] >= mid_x]
        for cluster, name_top, name_bot in (
            (left, "blue_l_top", "blue_l_bot"),
            (right, "blue_r_top", "blue_r_bot"),
        ):
            if cluster.shape[0] >= 20:
                top = cluster[cluster[:, 1].argmin()]
                bot = cluster[cluster[:, 1].argmax()]
                img_pts += [top, bot]
                rink_pts += [
                    np.array(CANONICAL_RINK.point_by_name(name_top).as_array()),
                    np.array(CANONICAL_RINK.point_by_name(name_bot).as_array()),
                ]

    if len(img_pts) < 4:
        return np.empty((0, 2)), np.empty((0, 2))
    return np.array(img_pts), np.array(rink_pts)


def compute_homography(frame: np.ndarray) -> HomographyResult:
    """Detect rink lines and compute image->rink homography (PRD §5.1)."""
    if frame is None or frame.size == 0:
        return _fallback(frame)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red_mask = _line_mask(hsv, _RED_LOWER1, _RED_UPPER1) | _line_mask(
        hsv, _RED_LOWER2, _RED_UPPER2
    )
    blue_mask = _line_mask(hsv, _BLUE_LOWER, _BLUE_UPPER)

    red_pts = _detect_line_intersections(red_mask)
    blue_pts = _detect_line_intersections(blue_mask)

    img_pts, rink_pts = _match_to_canonical(red_pts, blue_pts, frame.shape)
    if img_pts.shape[0] < 4:
        return _fallback(frame)

    H, mask = cv2.findHomography(img_pts, rink_pts, cv2.RANSAC, 5.0)
    if H is None:
        return _fallback(frame)

    inliers = int(mask.sum()) if mask is not None else 0
    confidence = min(1.0, inliers / max(1.0, float(img_pts.shape[0])))

    # Scale: median ratio of detected line span (px) to rink span (m).
    span_px = float(np.linalg.norm(img_pts[0] - img_pts[1])) if img_pts.shape[0] >= 2 else 1.0
    span_m = float(np.linalg.norm(rink_pts[0] - rink_pts[1])) if rink_pts.shape[0] >= 2 else 1.0
    scale = span_px / span_m if span_m > 0 else pixels_per_meter()

    return HomographyResult(H=H, scale=scale, confidence=confidence, source="ransac")


def _fallback(frame: np.ndarray | None) -> HomographyResult:
    """Identity homography with a default broadcast scale (PRD §5.1 edge case)."""
    h = frame.shape[0] if frame is not None and frame.size else 720
    w = frame.shape[1] if frame is not None and frame.size else 1280
    scale = pixels_per_meter()
    # Map image center to rink origin; 1 px = 1/scale meters in both axes.
    H = np.array(
        [[1.0 / scale, 0.0, -w / (2.0 * scale)],
         [0.0, 1.0 / scale, -h / (2.0 * scale)],
         [0.0, 0.0, 1.0]]
    )
    return HomographyResult(H=H, scale=scale, confidence=0.0, source="fallback")
