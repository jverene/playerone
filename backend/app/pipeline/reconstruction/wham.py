"""WHAM reconstructor — the real 3D reconstruction drop-in (PRD §5.4).

WHAM (World-grounded Humans with Accurate Motion, Shin et al. 2023) produces
metric, world-grounded SMPL-X parameters from monocular video. It requires:

  - Ubuntu 20.04/22.04 + CUDA GPU (officially tested configs)
  - Python 3.9 conda env (the official repo)
  - SMPL body-model files (free registration at https://smpl.is.tue.mpg.de)

On this development host (Apple Silicon, no NVIDIA GPU) the constructor
raises ``NotImplementedError`` so the pipeline fails loudly rather than
silently degrading. Switch ``BLADEMATCH_RECONSTRUCTOR=wham`` on a suitable
GPU box and provide the SMPL weights to enable it.

Reference: https://github.com/yohanshin/WHAM
"""
from __future__ import annotations

import logging
import os

from ..rink.homography import HomographyResult
from ..types import PoseSequence, ReconstructedSequence
from .base import PoseReconstructor

log = logging.getLogger(__name__)


class WhamReconstructor(PoseReconstructor):
    def __init__(self) -> None:
        smpl_dir = os.getenv("SMPL_MODEL_DIR", "")
        if not smpl_dir or not os.path.isdir(smpl_dir):
            raise NotImplementedError(
                "WHAM requires SMPL body-model files. Set SMPL_MODEL_DIR to a "
                "directory containing SMPL_{NEUTRAL,MALE,FEMALE}.pkl (register at "
                "https://smpl.is.tue.mpg.de)."
            )
        try:
            import torch  # noqa: F401
        except Exception as e:  # pragma: no cover
            raise NotImplementedError(f"WHAM needs PyTorch with CUDA: {e}") from e
        if not _cuda_available():
            raise NotImplementedError(
                "WHAM requires an NVIDIA CUDA GPU. This host has none; use "
                "BLADEMATCH_RECONSTRUCTOR=mock instead."
            )
        # Real model loading would happen here on a suitable host.
        raise NotImplementedError(
            "WHAM integration is a stub. Load the pretrained checkpoint and wrap "
            "the official ``wham.api.WHAM`` inference call in reconstruct()."
        )

    def reconstruct(
        self, pose: PoseSequence, homography: HomographyResult, subject_height_m: float
    ) -> ReconstructedSequence:  # pragma: no cover - never reached without GPU
        raise NotImplementedError


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False
