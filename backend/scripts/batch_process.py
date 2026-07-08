"""Batch processing scaffold (PRD §10 Phase 1).

Runs the feature-extraction pipeline over a directory of clips for one player
and upserts the aggregated vectors into the player store. This is the framework
that real WHAM processing will populate the 800-player database through.

Usage:
    python -m scripts.batch_process --player-id quinn-hughes --clips data/videos/raw/quinn-hughes/
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from app.db.player_store import PlayerStore
from app.models.schemas import ActionVector
from app.pipeline.detection.factory import get_detector
from app.pipeline.features import skating as skating_features
from app.pipeline.pose.factory import get_pose_estimator
from app.pipeline.reconstruction.factory import get_reconstructor
from app.pipeline.rink.homography import compute_homography
from app.pipeline.segmentation.classifier import (
    SKATING_ACTIONS,
    classify,
)
from app.pipeline.video import first_frame, read_video_meta

log = logging.getLogger(__name__)


def process_clip(video_path: str, subject_height_m: float = 1.80) -> np.ndarray | None:
    """Run the pipeline on a single clip, returning the skating feature vector."""
    meta = read_video_meta(video_path)
    frame0 = first_frame(video_path)
    homography = compute_homography(frame0)

    detector = get_detector()
    tracks = detector.detect(video_path)
    if not tracks:
        log.warning("no tracks in %s", video_path)
        return None
    from app.pipeline.detection.base import PlayerDetector
    subject = PlayerDetector.select_subject(tracks, meta.width, meta.height) or tracks[0]

    pose = get_pose_estimator().estimate(video_path, subject)
    recon = get_reconstructor().reconstruct(pose, homography, subject_height_m)
    segments = classify(recon, fps=meta.fps or 30.0)
    if not any(s.label in SKATING_ACTIONS for s in segments):
        log.info("no skating actions in %s", video_path)
        return None
    return skating_features.extract(recon, fps=meta.fps or 30.0).vector


def batch_upsert_player(
    player_id: str,
    clips_dir: str | Path,
    subject_height_m: float = 1.80,
    store: PlayerStore | None = None,
) -> int:
    """Aggregate skating vectors across all clips for a player and upsert."""
    store = store or PlayerStore()
    rec = store.get(player_id)
    if rec is None:
        raise KeyError(f"player {player_id} not in store; create the record first")

    clips = sorted(Path(clips_dir).glob("*.mp4"))
    if not clips:
        log.warning("no clips found in %s", clips_dir)
        return 0

    vectors: list[np.ndarray] = []
    for clip in clips:
        v = process_clip(str(clip), subject_height_m)
        if v is not None:
            vectors.append(v)

    if not vectors:
        return 0
    mat = np.stack(vectors)
    action_type = "skating"
    vec = ActionVector(
        mean=mat.mean(axis=0).tolist(),
        std=mat.std(axis=0).tolist(),
        clip_count=len(vectors),
        quality_score=0.85,
    )
    store.upsert_vector(player_id, action_type, vec)
    log.info("upserted %d-clip skating vector for %s", len(vectors), player_id)
    return len(vectors)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Batch-process clips for one NHL player (PRD §10).")
    ap.add_argument("--player-id", required=True)
    ap.add_argument("--clips", required=True, help="Directory of .mp4 clips")
    ap.add_argument("--height-m", type=float, default=1.80)
    args = ap.parse_args()

    n = batch_upsert_player(args.player_id, args.clips, args.height_m)
    print(f"processed {n} clips for {args.player_id}")


if __name__ == "__main__":
    main()
