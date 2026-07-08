"""Pipeline orchestrator — wires all stages into a single job run (PRD §4).

Run order matches the PRD §4 architecture diagram:
  rink detection -> player detection -> pose -> 3D reconstruction ->
  action segmentation -> feature extraction -> similarity matching.
"""
from __future__ import annotations

import logging

import numpy as np

from ..models.schemas import ActionResult, FeatureStat, Match, ResultsInput, ResultsResponse
from ..similarity.matcher import SimilarityMatcher
from ..workers.jobs import PIPELINE_STEPS, Job, JobStatus
from .detection.factory import get_detector
from .features import shot as shot_features
from .features import skating as skating_features
from .pose.factory import get_pose_estimator
from .reconstruction.factory import get_reconstructor
from .rink.homography import compute_homography
from .segmentation.classifier import (
    SHOT_ACTIONS,
    SKATING_ACTIONS,
    classify,
    dominant_shot_action,
)
from .video import first_frame, read_video_meta

log = logging.getLogger(__name__)


def _percentile(value: float, reference: np.ndarray) -> int:
    if reference.size == 0:
        return 50
    return int(round(100.0 * float(np.mean(reference <= value))))


def run_job(job: Job) -> None:
    """Execute the full pipeline for one job, mutating ``job`` in place."""
    try:
        job.status = JobStatus.PROCESSING
        job.step = PIPELINE_STEPS[0]
        job.progress = 0.05
        from ..workers.jobs import get_job_manager
        get_job_manager().update(job)

        meta = read_video_meta(job.video_path)

        # 1. Rink detection + homography (PRD §5.1)
        job.step = PIPELINE_STEPS[0]
        job.progress = 0.10
        from ..workers.jobs import get_job_manager as _jm
        _jm().update(job)
        frame0 = first_frame(job.video_path)
        homography = compute_homography(frame0)

        # 2. Player detection + tracking (PRD §5.2)
        job.step = PIPELINE_STEPS[1]
        job.progress = 0.25
        _jm().update(job)
        detector = get_detector()
        tracks = detector.detect(job.video_path)
        if not tracks:
            raise RuntimeError("no players detected in video")
        from .detection.base import PlayerDetector
        subject = PlayerDetector.select_subject(tracks, meta.width, meta.height) or tracks[0]

        # 3. Pose estimation (PRD §5.3 input)
        job.step = PIPELINE_STEPS[2]
        job.progress = 0.40
        _jm().update(job)
        pose_est = get_pose_estimator()
        pose_seq = pose_est.estimate(job.video_path, subject)

        # 4. 3D reconstruction (PRD §5.4)
        job.step = PIPELINE_STEPS[3]
        job.progress = 0.55
        _jm().update(job)
        reconstructor = get_reconstructor()
        recon_seq = reconstructor.reconstruct(
            pose_seq, homography, subject_height_m=job.player_height_cm / 100.0
        )

        # 5. Action segmentation (PRD §5.3)
        job.step = PIPELINE_STEPS[4]
        job.progress = 0.70
        _jm().update(job)
        segments = classify(recon_seq, fps=meta.fps or 30.0)
        actions_detected = sorted({s.label for s in segments})
        if not actions_detected:
            actions_detected = ["straight_skate"]

        # 6. Feature extraction (PRD §5.5)
        job.step = PIPELINE_STEPS[5]
        job.progress = 0.80
        _jm().update(job)
        results: dict[str, ActionResult] = {}

        # Skating features -> match.
        if any(a in SKATING_ACTIONS for a in actions_detected) or job.action_hint in (
            "auto", "skating", "both"
        ):
            sf = skating_features.extract(recon_seq, fps=meta.fps or 30.0)
            matcher = SimilarityMatcher()
            mr = matcher.match(
                sf.vector, "skating", job.player_position,
                query_quality=0.85, feature_names=skating_features.FEATURE_NAMES,
            )
            results["skating"] = _to_action_result(mr, sf.vector, skating_features.FEATURE_NAMES)

        # Shot features -> match (if a shot was detected or hinted).
        if any(a in SHOT_ACTIONS for a in actions_detected) or job.action_hint in ("shot", "both"):
            shf = shot_features.extract(recon_seq, fps=meta.fps or 30.0)
            shot_type = dominant_shot_action(segments) or "shot_wrist"
            matcher = SimilarityMatcher()
            mr = matcher.match(
                shf.vector, shot_type, job.player_position,
                query_quality=0.80, feature_names=shot_features.FEATURE_NAMES,
            )
            results[shot_type] = _to_action_result(mr, shf.vector, shot_features.FEATURE_NAMES)

        # 7. Done
        job.step = "complete"
        job.progress = 1.0
        job.status = JobStatus.COMPLETE
        job.result = {
            "status": "complete",
            "input": {
                "duration_seconds": meta.duration_seconds,
                "actions_detected": actions_detected,
                "quality_score": 0.85,
            },
            "results": {k: v.model_dump() for k, v in results.items()},
        }
        _jm().update(job)
        log.info("job %s complete: %d action groups", job.job_id, len(results))

    except Exception as e:
        log.exception("job %s failed", job.job_id)
        job.status = JobStatus.FAILED
        job.error = str(e)
        job.step = "failed"
        from ..workers.jobs import get_job_manager
        get_job_manager().update(job)


def _to_action_result(mr, query_vec: np.ndarray, names: tuple[str, ...]) -> ActionResult:
    """Build an ActionResult with feature percentiles vs the player DB.

    Percentiles are computed against the mean vectors of all stored players
    for the action type (PRD §8.2 ``feature_breakdown``).
    """
    from ..db.player_store import PlayerStore
    store = PlayerStore()
    # Build a reference matrix per feature for percentile ranking.
    matches = [Match(player=m.player, similarity=m.similarity, confidence=m.confidence) for m in mr.matches]

    breakdown: dict[str, FeatureStat] = {}
    # Determine which action_type this result corresponds to from the names.
    action_type = "skating" if names == skating_features.FEATURE_NAMES else "shot_wrist"
    ref_vectors = []
    for r in store.list_all():
        v = r.vectors.get(action_type)
        if v is not None and len(v.mean) == len(names):
            ref_vectors.append(v.mean)
    ref = np.array(ref_vectors) if ref_vectors else np.empty((0, len(names)))

    for name, val in zip(names, query_vec, strict=False):
        col = ref[:, names.index(name)] if ref.size else np.empty(0)
        breakdown[name] = FeatureStat(value=float(val), percentile=_percentile(float(val), col))

    return ActionResult(matches=matches, feature_breakdown=breakdown)


def build_results_response(job: Job) -> ResultsResponse:
    """Rehydrate a finished job's stored result into the §8.2 response schema."""
    if job.status == JobStatus.FAILED:
        return ResultsResponse(status="failed", error=job.error)
    if job.status != JobStatus.COMPLETE:
        return ResultsResponse(status=job.status.value)
    r = job.result
    inp = r.get("input", {})
    results_raw = r.get("results", {})
    results = {
        k: ActionResult(
            matches=[Match(**m) for m in v.get("matches", [])],
            feature_breakdown={
                fn: FeatureStat(**fv) for fn, fv in v.get("feature_breakdown", {}).items()
            },
        )
        for k, v in results_raw.items()
    }
    return ResultsResponse(
        status="complete",
        input=ResultsInput(
            duration_seconds=inp.get("duration_seconds", 0.0),
            actions_detected=inp.get("actions_detected", []),
            quality_score=inp.get("quality_score", 0.0),
        ),
        results=results,
    )
