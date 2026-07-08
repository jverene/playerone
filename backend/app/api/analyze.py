"""POST /api/v1/analyze — upload video and start processing (PRD §8.1)."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..config import get_settings
from ..models.schemas import AnalyzeResponse
from ..pipeline.orchestrator import run_job
from ..workers.jobs import get_job_manager

router = APIRouter(prefix="/api/v1", tags=["analyze"])

ALLOWED_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


@router.post("/analyze", response_model=AnalyzeResponse, status_code=202)
async def analyze(
    video: UploadFile = File(...),
    player_height_cm: int = Form(...),
    player_position: str = Form("F"),
    player_name: str | None = Form(None),
    action_hint: str = Form("auto"),
) -> AnalyzeResponse:
    s = get_settings()
    ext = Path(video.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(415, f"unsupported file type: {ext} (allowed: {ALLOWED_EXTS})")

    data = await video.read()
    if len(data) > s.max_video_bytes:
        raise HTTPException(413, "video exceeds 500MB limit (PRD §8.1)")

    jm = get_job_manager()
    job = jm.create(
        video_path="",  # filled after save
        player_height_cm=player_height_cm,
        player_position=player_position,
        player_name=player_name,
        action_hint=action_hint,
    )
    video_path = s.videos_dir / f"{job.job_id}{ext}"
    video_path.write_bytes(data)
    job.video_path = str(video_path)
    jm.update(job)

    # Run the pipeline in the background.
    jm.submit(job.job_id, run_job)

    return AnalyzeResponse(
        job_id=job.job_id, status="processing", estimated_seconds=120
    )
