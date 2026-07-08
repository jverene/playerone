"""YOLOv8 player detector + ByteTrack tracking (PRD §5.2, §11).

Runs Ultralytics YOLOv8 with built-in ByteTrack (``model.track``). Uses the
COCO ``person`` class — hockey players in full equipment are detected
reliably as persons. Fine-tuning on jerseys/equipment is a Phase 2 task.

Device selection: honors ``BLADEMATCH_YOLO_DEVICE``; otherwise auto-selects
MPS on Apple Silicon, CUDA if available, else CPU. Weights download on first
use (``yolov8n.pt``) and are cached by Ultralytics.
"""
from __future__ import annotations

import logging

from ...config import get_settings
from ..types import BBox, Track
from .base import PlayerDetector

log = logging.getLogger(__name__)

# COCO class id 0 == "person".
_PERSON_CLASS = 0


def _auto_device() -> str:
    s = get_settings()
    if s.yolo_device:
        return s.yolo_device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class YOLOPlayerDetector(PlayerDetector):
    def __init__(self, weights: str | None = None, device: str | None = None) -> None:
        from ultralytics import YOLO

        self._weights = weights or get_settings().yolo_weights
        self._device = device or _auto_device()
        log.info("loading YOLO weights=%s device=%s", self._weights, self._device)
        self._model = YOLO(self._weights)

    def detect(self, video_path: str, target_index: int | None = None) -> list[Track]:
        # ``persist=True`` keeps the tracker state across the call.
        results = self._model.track(
            source=video_path,
            classes=[_PERSON_CLASS],
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
            stream=True,
        )

        # Gather per-track boxes. ByteTrack assigns ids in result[].boxes.id.
        tracks: dict[int, Track] = {}
        for frame_index, res in enumerate(results):
            if res.boxes is None or res.boxes.id is None:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()      # (N, 4)
            ids = res.boxes.id.cpu().numpy().astype(int)  # (N,)
            for box, tid in zip(xyxy, ids, strict=False):
                x1, y1, x2, y2 = (float(v) for v in box)
                t = tracks.setdefault(int(tid), Track(track_id=int(tid)))
                t.boxes.append(BBox(x1, y1, x2, y2))
                t.frame_indices.append(frame_index)

        track_list = list(tracks.values())
        if not track_list:
            log.warning("YOLO detected no persons in %s", video_path)
        return track_list
