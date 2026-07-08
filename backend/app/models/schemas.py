"""Pydantic schemas for BladeMatch.

Mirrors the contracts in PRD §6.3 (player database record) and §8 (API).
Action types and feature vector dimensions follow PRD §5.5 / §14.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

# --- Constants from PRD §14 -------------------------------------------------

SKATING_FEATURE_DIM = 20
SHOT_FEATURE_DIM = 15

# Per PRD §5.5, vectors are stored per action type. Keys here match the
# ``vectors`` object in the §6.3 schema and the ``results`` object in §8.2.
ACTION_TYPES: tuple[str, ...] = (
    "skating",
    "crossover",          # treated as a skating sub-action for indexing
    "shot_wrist",
    "shot_slap",
    "shot_snapshot",
)

SHOT_ACTION_TYPES: tuple[str, ...] = ("shot_wrist", "shot_slap", "shot_snapshot")


class Position(str, Enum):
    FORWARD = "F"
    DEFENSE = "D"
    CENTER = "C"
    LEFT_WING = "LW"
    RIGHT_WING = "RW"


class ActionHint(str, Enum):
    AUTO = "auto"
    SKATING = "skating"
    SHOT = "shot"
    BOTH = "both"


# --- Player database record (PRD §6.3) --------------------------------------


class ActionVector(BaseModel):
    """Aggregated feature vector for one action type (PRD §6.3)."""

    mean: list[float]
    std: list[float]
    clip_count: int
    quality_score: float = Field(ge=0.0, le=1.0)


class PlayerRecord(BaseModel):
    player_id: str
    first_name: str
    last_name: str
    position: str
    team: str
    jersey_number: int
    height_cm: int
    weight_kg: int
    handedness: str
    vectors: dict[str, ActionVector] = Field(default_factory=dict)
    last_updated: str
    season: str


# --- API: analyze (PRD §8.1) ------------------------------------------------


class AnalyzeRequest(BaseModel):
    """Metadata accompanying a video upload (PRD §8.1 body fields)."""

    player_height_cm: int = Field(ge=80, le=230)
    player_position: Position = Position.FORWARD
    player_name: str | None = None
    action_hint: ActionHint = ActionHint.AUTO


class AnalyzeResponse(BaseModel):
    job_id: str
    status: str = "processing"
    estimated_seconds: int = 120


# --- API: results (PRD §8.2) ------------------------------------------------


class Match(BaseModel):
    player: str
    similarity: float          # 0..1 fraction (PRD shows 0.342 for 34.2%)
    confidence: float


class FeatureStat(BaseModel):
    value: float
    percentile: int


class ActionResult(BaseModel):
    matches: list[Match]
    feature_breakdown: dict[str, FeatureStat] = Field(default_factory=dict)


class ResultsInput(BaseModel):
    duration_seconds: float
    actions_detected: list[str]
    quality_score: float


class ResultsResponse(BaseModel):
    status: str
    input: ResultsInput | None = None
    results: dict[str, ActionResult] = Field(default_factory=dict)
    visualization_url: str | None = None
    error: str | None = None


# --- API: players (PRD §8.3) ------------------------------------------------


class PlayerSummary(BaseModel):
    player_id: str
    first_name: str
    last_name: str
    position: str
    team: str
    jersey_number: int
    clip_counts: dict[str, int] = Field(default_factory=dict)
