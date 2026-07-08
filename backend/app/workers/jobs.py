"""In-process job queue and status store (PRD §8).

For the MVP we run jobs in a ``ThreadPoolExecutor`` and persist status as JSON
under ``data/jobs/``. No Redis/Celery — sufficient for single-host dev and
keeps the deployment story simple. The orchestrator updates ``step`` and
``progress`` fields as it advances through the PRD §9.1 pipeline stages.
"""
from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from ..config import get_settings


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    status: JobStatus = JobStatus.QUEUED
    step: str = "queued"
    progress: float = 0.0           # 0..1
    video_path: str = ""
    player_height_cm: int = 175
    player_position: str = "F"
    player_name: str | None = None
    action_hint: str = "auto"
    created_at: float = 0.0
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


# PRD §9.1 processing steps (for the progress UI).
PIPELINE_STEPS: tuple[str, ...] = (
    "detecting_rink",
    "tracking_player",
    "estimating_pose",
    "3d_reconstruction",
    "action_segmentation",
    "feature_extraction",
    "matching",
)


class JobManager:
    def __init__(self, jobs_dir: Path | None = None, max_workers: int | None = None) -> None:
        s = get_settings()
        self.dir = jobs_dir or s.jobs_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._executor = ThreadPoolExecutor(max_workers=max_workers or s.job_workers)
        self._futures: dict[str, Future] = {}
        self._lock = threading.Lock()

    def create(self, video_path: str, **params) -> Job:
        job = Job(
            job_id=uuid.uuid4().hex[:12],
            video_path=video_path,
            player_height_cm=params.get("player_height_cm", 175),
            player_position=params.get("player_position", "F"),
            player_name=params.get("player_name"),
            action_hint=params.get("action_hint", "auto"),
            created_at=__import__("time").time(),
        )
        self._save(job)
        return job

    def submit(self, job_id: str, fn: Callable[[Job], None]) -> None:
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        with self._lock:
            self._futures[job_id] = self._executor.submit(fn, job)

    def get(self, job_id: str) -> Job | None:
        p = self._path(job_id)
        if not p.exists():
            return None
        data = json.loads(p.read_text())
        data["status"] = JobStatus(data["status"])
        return Job(**data)

    def update(self, job: Job) -> None:
        self._save(job)

    def _path(self, job_id: str) -> Path:
        return self.dir / f"{job_id}.json"

    def _save(self, job: Job) -> None:
        with self._lock:
            self._path(job.job_id).write_text(json.dumps(job.to_dict(), indent=2))


# Module-level singleton (recreated if the data dir changes, for test isolation).
_manager: JobManager | None = None
_manager_dir: Path | None = None


def get_job_manager() -> JobManager:
    global _manager, _manager_dir
    current = get_settings().jobs_dir.resolve()
    if _manager is None or _manager_dir != current:
        _manager = JobManager()
        _manager_dir = current
    return _manager
