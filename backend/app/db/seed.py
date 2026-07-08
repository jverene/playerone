"""Seed the player database with 4 reference NHL skaters (Phase 0, PRD §10).

These vectors are SYNTHETIC but plausible — hand-authored to be
distinguishable so similarity reports are meaningful. They stand in for real
WHAM-extracted vectors until the scraper + batch pipeline is populated.

Replace via ``scripts/batch_process.py`` once real clips are processed.
"""
from __future__ import annotations

from datetime import date

from ..models.schemas import ActionVector, PlayerRecord

# Feature order matches app.pipeline.features.skating.FEATURE_NAMES.
# Values are plausible NHL ranges; each player has a distinct signature.

_HUGHES = {
    # Hughes: elite edge work, high stride freq, deep knee flex, low lean.
    "stride_length_mean": 0.32, "stride_length_std": 0.03,
    "stride_frequency": 2.1, "stride_duty_factor": 58.0,
    "knee_flexion_max": 150.0, "knee_flexion_min": 95.0,
    "torso_lean_mean": 16.0, "torso_lean_std": 3.0,
    "hip_angle_mean": 42.0, "ankle_flexion_mean": 28.0,
    "hip_shoulder_separation": 18.0,
    "com_velocity_mean": 9.2, "com_velocity_max": 11.5,
    "com_acceleration_mean": 4.8, "lateral_sway": 0.22,
    "crossover_edge_angle": 38.0, "arm_swing_symmetry": 0.92,
    "knee_flexion_std": 12.0, "com_velocity_std": 1.8, "stride_duty_std": 6.0,
}

_MAKAR = {
    # Makar: smooth, efficient, high velocity, moderate cadence.
    "stride_length_mean": 0.36, "stride_length_std": 0.04,
    "stride_frequency": 1.85, "stride_duty_factor": 55.0,
    "knee_flexion_max": 145.0, "knee_flexion_min": 92.0,
    "torso_lean_mean": 14.0, "torso_lean_std": 2.5,
    "hip_angle_mean": 40.0, "ankle_flexion_mean": 26.0,
    "hip_shoulder_separation": 15.0,
    "com_velocity_mean": 9.5, "com_velocity_max": 12.0,
    "com_acceleration_mean": 5.0, "lateral_sway": 0.20,
    "crossover_edge_angle": 35.0, "arm_swing_symmetry": 0.90,
    "knee_flexion_std": 11.0, "com_velocity_std": 1.7, "stride_duty_std": 5.5,
}

_MCDAVID = {
    # McDavid: explosive, highest velocity, long stride.
    "stride_length_mean": 0.40, "stride_length_std": 0.04,
    "stride_frequency": 2.0, "stride_duty_factor": 52.0,
    "knee_flexion_max": 148.0, "knee_flexion_min": 90.0,
    "torso_lean_mean": 18.0, "torso_lean_std": 3.2,
    "hip_angle_mean": 44.0, "ankle_flexion_mean": 30.0,
    "hip_shoulder_separation": 20.0,
    "com_velocity_mean": 10.2, "com_velocity_max": 13.0,
    "com_acceleration_mean": 6.0, "lateral_sway": 0.25,
    "crossover_edge_angle": 40.0, "arm_swing_symmetry": 0.88,
    "knee_flexion_std": 13.0, "com_velocity_std": 2.0, "stride_duty_std": 6.5,
}

_MATTHEWS = {
    # Matthews: powerful forward, heavier stride, strong shot base.
    "stride_length_mean": 0.34, "stride_length_std": 0.035,
    "stride_frequency": 1.75, "stride_duty_factor": 57.0,
    "knee_flexion_max": 142.0, "knee_flexion_min": 88.0,
    "torso_lean_mean": 17.0, "torso_lean_std": 2.8,
    "hip_angle_mean": 41.0, "ankle_flexion_mean": 25.0,
    "hip_shoulder_separation": 16.0,
    "com_velocity_mean": 8.8, "com_velocity_max": 10.5,
    "com_acceleration_mean": 4.5, "lateral_sway": 0.21,
    "crossover_edge_angle": 33.0, "arm_swing_symmetry": 0.85,
    "knee_flexion_std": 10.5, "com_velocity_std": 1.6, "stride_duty_std": 5.0,
}


def _skating_vector(features: dict, clip_count: int, quality: float) -> ActionVector:
    from ..pipeline.features.skating import FEATURE_NAMES
    mean = [features[n] for n in FEATURE_NAMES]
    std = [0.05 * v for v in mean]  # plausible small std
    return ActionVector(mean=mean, std=std, clip_count=clip_count, quality_score=quality)


def seed_players(store) -> list[PlayerRecord]:
    """Idempotently insert the 4 reference players if absent."""
    from ..pipeline.features.skating import FEATURE_NAMES  # noqa: F401

    today = date.today().isoformat()
    season = "2025-26"
    specs = [
        dict(player_id="quinn-hughes", first_name="Quinn", last_name="Hughes",
             position="D", team="VAN", jersey_number=43, height_cm=178,
             weight_kg=84, handedness="L", feats=_HUGHES, clips=34, quality=0.91),
        dict(player_id="caleb-makar", first_name="Cale", last_name="Makar",
             position="D", team="COL", jersey_number=8, height_cm=180,
             weight_kg=84, handedness="R", feats=_MAKAR, clips=31, quality=0.93),
        dict(player_id="connor-mcdavid", first_name="Connor", last_name="McDavid",
             position="C", team="EDM", jersey_number=97, height_cm=185,
             weight_kg=88, handedness="R", feats=_MCDAVID, clips=42, quality=0.95),
        dict(player_id="auston-matthews", first_name="Auston", last_name="Matthews",
             position="C", team="TOR", jersey_number=34, height_cm=191,
             weight_kg=98, handedness="R", feats=_MATTHEWS, clips=38, quality=0.90),
    ]
    inserted: list[PlayerRecord] = []
    for s in specs:
        existing = store.get(s["player_id"])
        if existing is not None:
            inserted.append(existing)
            continue
        rec = PlayerRecord(
            player_id=s["player_id"],
            first_name=s["first_name"], last_name=s["last_name"],
            position=s["position"], team=s["team"], jersey_number=s["jersey_number"],
            height_cm=s["height_cm"], weight_kg=s["weight_kg"], handedness=s["handedness"],
            vectors={"skating": _skating_vector(s["feats"], s["clips"], s["quality"])},
            last_updated=today, season=season,
        )
        store.upsert(rec)
        inserted.append(rec)
    return inserted
