"""MediaPipe BlazePose pose estimator (PRD §11).

Runs Google's BlazePose (33 3D landmarks) on each cropped player frame.
``landmark.visibility`` is folded into confidence; landmarks come back in
*normalized* image coords (0..1) plus a relative-depth z — we convert x/y
to pixels so downstream stages see the same image-space contract as the mock.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from ..types import PoseFrame, PoseSequence, Track
from ..video import iter_frames
from .base import PoseEstimator
from .joints import BLAZEPOSE_JOINTS

log = logging.getLogger(__name__)


class MediaPipePoseEstimator(PoseEstimator):
    def __init__(self, model_complexity: int = 1) -> None:
        import mediapipe as mp

        self._mp_pose = mp.solutions.pose
        self._complexity = model_complexity

    def estimate(self, video_path: str, track: Track) -> PoseSequence:
        # Index track boxes by frame for O(1) lookup.
        box_by_frame = dict(zip(track.frame_indices, track.boxes, strict=False))
        frames: list[PoseFrame] = []

        with self._mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self._complexity,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            for fi, img in iter_frames(video_path):
                if fi not in box_by_frame:
                    continue
                box = box_by_frame[fi]
                # Crop with padding for context.
                h, w = img.shape[:2]
                pad = 0.1
                x1 = max(0, int(box.x1 - (box.x2 - box.x1) * pad))
                y1 = max(0, int(box.y1 - (box.y2 - box.y1) * pad))
                x2 = min(w, int(box.x2 + (box.x2 - box.x1) * pad))
                y2 = min(h, int(box.y2 + (box.y2 - box.y1) * pad))
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                res = pose.process(rgb)
                if res.pose_landmarks is None:
                    continue
                kp = np.zeros((len(BLAZEPOSE_JOINTS), 3), dtype=np.float64)
                vis = []
                for i, lm in enumerate(res.pose_landmarks.landmark):
                    # Normalized crop coords -> full-image pixel coords.
                    kp[i, 0] = (lm.x * crop.shape[1]) + x1
                    kp[i, 1] = (lm.y * crop.shape[0]) + y1
                    kp[i, 2] = lm.z * crop.shape[1]  # relative depth, scaled
                    vis.append(lm.visibility)
                frames.append(
                    PoseFrame(
                        frame_index=fi,
                        keypoints=kp,
                        joint_names=BLAZEPOSE_JOINTS,
                        confidence=float(np.mean(vis)) if vis else 0.0,
                    )
                )
        log.info("mediapipe: %d/%d frames produced poses", len(frames), len(box_by_frame))
        return PoseSequence(track_id=track.track_id, frames=frames)
