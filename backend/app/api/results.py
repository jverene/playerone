"""GET /api/v1/results/{job_id} — fetch analysis results (PRD §8.2)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..models.schemas import ResultsResponse
from ..pipeline.orchestrator import build_results_response
from ..workers.jobs import get_job_manager

router = APIRouter(prefix="/api/v1", tags=["results"])


@router.get("/results/{job_id}", response_model=ResultsResponse)
def get_results(job_id: str) -> ResultsResponse:
    job = get_job_manager().get(job_id)
    if job is None:
        raise HTTPException(404, f"job not found: {job_id}")
    return build_results_response(job)


@router.get("/jobs/{job_id}/status")
def get_status(job_id: str) -> dict:
    """Lightweight status poll for the UI progress stepper (PRD §9.1)."""
    job = get_job_manager().get(job_id)
    if job is None:
        raise HTTPException(404, f"job not found: {job_id}")
    return {
        "job_id": job.job_id,
        "status": job.status.value if hasattr(job.status, "value") else job.status,
        "step": job.step,
        "progress": job.progress,
        "error": job.error,
    }
