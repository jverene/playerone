"""Application configuration loaded from environment variables.

All ML stage selections default to ``mock`` so the full pipeline runs
end-to-end without weights or a GPU. Set the env vars (see ``.env.example``)
to switch in real implementations.

``get_settings()`` returns a fresh ``Settings`` instance each call so that
runtime env changes (e.g. in tests) are always observed. The module-level
``settings`` is kept for backward compatibility but consumers that need the
current value should call ``get_settings()``.
"""
from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel


class Settings(BaseModel):
    # Paths
    data_dir: Path = Path(os.getenv("BLADEMATCH_DATA_DIR", "./data"))
    videos_dir: Path = Path("")
    jobs_dir: Path = Path("")
    players_dir: Path = Path("")
    faiss_dir: Path = Path("")

    # Server
    host: str = os.getenv("BLADEMATCH_HOST", "127.0.0.1")
    port: int = int(os.getenv("BLADEMATCH_PORT", "8000"))

    # Pipeline implementation selection
    detector: str = os.getenv("BLADEMATCH_DETECTOR", "mock")
    pose: str = os.getenv("BLADEMATCH_POSE", "mock")
    reconstructor: str = os.getenv("BLADEMATCH_RECONSTRUCTOR", "mock")

    # YOLO
    yolo_weights: str = os.getenv("BLADEMATCH_YOLO_WEIGHTS", "yolov8n.pt")
    yolo_device: str = os.getenv("BLADEMATCH_YOLO_DEVICE", "")

    # Similarity
    tau: float = float(os.getenv("BLADEMATCH_TAU", "0.1"))
    top_k: int = int(os.getenv("BLADEMATCH_TOP_K", "5"))

    # Upload / jobs
    max_video_bytes: int = int(os.getenv("BLADEMATCH_MAX_VIDEO_BYTES", str(500 * 1024 * 1024)))
    job_workers: int = int(os.getenv("BLADEMATCH_JOB_WORKERS", "2"))

    def model_post_init(self, __context: object) -> None:  # type: ignore[override]
        # Resolve data subdirectories once.
        base = self.data_dir.resolve()
        self.videos_dir = base / "videos"
        self.jobs_dir = base / "jobs"
        self.players_dir = base / "players"
        self.faiss_dir = base / "faiss"
        for d in (base, self.videos_dir, self.jobs_dir, self.players_dir, self.faiss_dir):
            d.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a Settings instance reflecting the current environment."""
    return Settings()


# Module-level convenience instance (snapshot at import).
settings = get_settings()

