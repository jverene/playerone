"""Generate a synthetic NHL rink image for rink-detection tests/visualization.

Draws the red center line, two blue lines, and faceoff dots to canonical NHL
proportions (PRD §14) so the homography RANSAC has clean targets.
"""
from __future__ import annotations

import cv2
import numpy as np

FIXTURES = __import__("pathlib").Path(__file__).resolve().parent


def make_rink_image(width: int = 1280, height: int = 720) -> np.ndarray:
    img = np.full((height, width, 3), 240, dtype=np.uint8)  # white ice
    cx = width // 2

    # Red center line.
    cv2.line(img, (cx, 0), (cx, height), (0, 0, 255), 12)
    # Blue lines at ±25ft of a 200ft rink.
    bx = int(width * 25 / 200)
    cv2.line(img, (cx - bx, 0), (cx - bx, height), (255, 0, 0), 8)
    cv2.line(img, (cx + bx, 0), (cx + bx, height), (255, 0, 0), 8)
    # Goal lines at ±(200-22)/2 ft.
    gx = int(width * (200 - 22) / 2 / 200)
    cv2.line(img, (cx - gx, 0), (cx - gx, height), (200, 200, 200), 4)
    cv2.line(img, (cx + gx, 0), (cx + gx, height), (200, 200, 200), 4)

    # Faceoff dots (9 total).
    dot_r = 6
    cv2.circle(img, (cx, height // 2), dot_r, (0, 0, 200), -1)
    for sx in (-1, 1):
        for sy in (-1, 1):
            dx = cx + sx * int(width * 20 / 200)
            dy = height // 2 + sy * int(height * 22 / 85)
            cv2.circle(img, (dx, dy), dot_r, (0, 0, 200), -1)
            dx2 = cx + sx * int(width * 54 / 200)
            cv2.circle(img, (dx2, dy), dot_r, (0, 0, 200), -1)

    return img


if __name__ == "__main__":
    img = make_rink_image()
    out = FIXTURES / "rink_synthetic.png"
    cv2.imwrite(str(out), img)
    print(f"wrote {out}")
