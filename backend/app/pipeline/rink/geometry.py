"""Canonical NHL rink geometry (PRD §14).

All dimensions are in meters. The canonical rink coordinate frame places
the center of the ice at the origin, +X toward one end (length axis) and
+Y toward the side boards (width axis). The ice surface lies in the Z=0
plane (Z+ up).
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --- PRD §14 constants, converted to meters ---------------------------------

FT_TO_M = 0.3048

NHL_RINK_LENGTH_M = 200 * FT_TO_M          # 60.96 m
NHL_RINK_WIDTH_M = 85 * FT_TO_M            # 25.91 m
BLUE_LINE_TO_CENTER_M = 25 * FT_TO_M       # 7.62 m
GOAL_LINE_TO_BOARDS_M = 11 * FT_TO_M       # 3.35 m

# Goal line sits 11 ft from end boards; rink length 200 ft goal-to-goal.
GOAL_LINE_X = (NHL_RINK_LENGTH_M / 2.0) - (11 * FT_TO_M)   # ≈ 27.43 m from center
BLUE_LINE_X = 25 * FT_TO_M                                 # 7.62 m from center

# Faceoff dots: 4 in each end zone + 1 at center. End-zone dots are 20ft from
# goal line and 22ft off-center (NHL rule). Center dot is at origin.
DOT_OFFSET_FROM_GOAL_X = 20 * FT_TO_M     # 6.096 m
DOT_OFFSET_FROM_CENTER_Y = 22 * FT_TO_M   # 6.706 m


@dataclass(frozen=True)
class RinkPoint:
    """A named landmark on the canonical rink, in meters (Z=0)."""

    name: str
    x: float
    y: float
    z: float = 0.0

    def as_array(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class CanonicalRink:
    """Canonical NHL rink landmark set, used as homography reference."""

    length_m: float = NHL_RINK_LENGTH_M
    width_m: float = NHL_RINK_WIDTH_M
    points: list[RinkPoint] = field(default_factory=list)

    def __post_init__(self) -> None:
        W = self.width_m / 2.0
        gx = GOAL_LINE_X
        bx = BLUE_LINE_X
        dx = DOT_OFFSET_FROM_GOAL_X
        dy = DOT_OFFSET_FROM_CENTER_Y

        self.points = [
            # Center line intersections with side boards
            RinkPoint("center_top", 0.0, W),
            RinkPoint("center_bottom", 0.0, -W),
            # Blue line intersections (both sides, both lines)
            RinkPoint("blue_l_top", -bx, W),
            RinkPoint("blue_l_bot", -bx, -W),
            RinkPoint("blue_r_top", bx, W),
            RinkPoint("blue_r_bot", bx, -W),
            # Goal line intersections with side boards
            RinkPoint("goal_l_top", -gx, W),
            RinkPoint("goal_l_bot", -gx, -W),
            RinkPoint("goal_r_top", gx, W),
            RinkPoint("goal_r_bot", gx, -W),
            # Faceoff dots (9 total: 1 center + 4 per end zone)
            RinkPoint("dot_center", 0.0, 0.0),
            RinkPoint("dot_l_near", -(gx - dx), dy),
            RinkPoint("dot_l_near_far", -(gx - dx), -dy),
            RinkPoint("dot_l_far", -(gx + dx), dy),
            RinkPoint("dot_l_far_far", -(gx + dx), -dy),
            RinkPoint("dot_r_near", (gx - dx), dy),
            RinkPoint("dot_r_near_far", (gx - dx), -dy),
            RinkPoint("dot_r_far", (gx + dx), dy),
            RinkPoint("dot_r_far_far", (gx + dx), -dy),
        ]

    def point_by_name(self, name: str) -> RinkPoint:
        for p in self.points:
            if p.name == name:
                return p
        raise KeyError(name)


CANONICAL_RINK = CanonicalRink()


def pixels_per_meter(scale_hint: float | None = None) -> float:
    """Default pixels-per-meter when homography scale is unavailable.

    ``scale_hint`` may carry a detected scale; otherwise we assume a
    broadcast-style ~60 m rink spanning ~1280 px wide.
    """
    if scale_hint and scale_hint > 0:
        return scale_hint
    return 1280.0 / NHL_RINK_LENGTH_M
