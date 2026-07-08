"""BlazePose 33-landmark joint definitions (MediaPipe).

Reference: https://github.com/google-ai-edge/mediapipe (pose module).
The 33 landmarks cover face, arms, torso, legs. For hockey biomechanics we
primarily consume the body joints (shoulders, elbows, wrists, hips, knees,
ankles, feet).
"""
from __future__ import annotations

# Index -> name. Order matches MediaPipe Pose output exactly.
BLAZEPOSE_JOINTS: tuple[str, ...] = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)

# Convenient index aliases used by feature extractors.
J = {name: i for i, name in enumerate(BLAZEPOSE_JOINTS)}

# 24-joint SMPL-X body skeleton indices (used by the reconstruction layer).
SMPLX_JOINTS: tuple[str, ...] = (
    "pelvis", "left_hip", "right_hip", "spine1",
    "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3",
    "left_foot", "right_foot", "neck",
    "left_collar", "right_collar",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hand", "right_hand",
    "head", "nose",
)
