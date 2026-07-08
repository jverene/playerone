# BladeMatch 🏒

Upload any video of a hockey player and receive a 3D biomechanical similarity report against current NHL skaters. No specialized hardware — pure public video + 3D reconstruction.

> **Status:** Phase 0 (Proof of Concept) + Phase 1 architecture — see `PRD.md`.

## What runs today

- **Rink detection + homography** (OpenCV, PRD §5.1) — HSV line detection, RANSAC fit to canonical NHL rink.
- **Player detection & tracking** — YOLOv8 + ByteTrack (real, runs on Mac MPS) **or** mock.
- **3D pose** — MediaPipe BlazePose (real, runs on Mac) **or** mock.
- **3D reconstruction** — mock lifts pose to metric world space using the rink homography. **WHAM is a stub** (see below).
- **Action segmentation** — heuristic classifier on 3D trajectories (PRD §5.3).
- **Biomechanical features** — 20-dim skating + 15-dim shot, height-normalized (PRD §5.5).
- **FAISS similarity** — cosine + softmax matching with position filtering (PRD §7).
- **FastAPI** — `/analyze`, `/results`, `/players` (PRD §8).
- **Streamlit UI** — upload, progress, donut + radar results dashboard (PRD §9).
- **4 seeded NHL players**: Hughes, Makar, McDavid, Matthews.

All ML stages sit behind interfaces with mock implementations, so the **entire pipeline runs end-to-end without weights or a GPU** and is fully testable in CI.

## Setup

Requires Python 3.11 (PRD §11). macOS Apple Silicon is the dev target; no NVIDIA GPU needed for the mock pipeline.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run

```bash
# Terminal 1 — backend (seeds DB + warms FAISS on startup)
PYTHONPATH=backend uvicorn app.main:app --reload

# Terminal 2 — UI
streamlit run frontend/streamlit_app.py
```

Open http://localhost:8501, upload a video (or use the test clip), enter player height/position, and click Analyze.

Generate a test clip: `python backend/fixtures/make_test_video.py`

## Test

```bash
PYTHONPATH=backend pytest backend/tests/
```

30 tests cover rink geometry, homography, segmentation, features, similarity, API, and a full end-to-end pipeline run — all with mocked ML stages. Real YOLO + MediaPipe integration tests are skipped by default:

```bash
BLADEMATCH_RUN_INTEGRATION=1 PYTHONPATH=backend pytest -m integration
```

## Seed / batch

```bash
PYTHONPATH=backend python -m scripts.seed_players                    # 4 reference players
PYTHONPATH=backend python -m scripts.scrape_youtube --first Quinn --last Hughes --max-clips 10
PYTHONPATH=backend python -m scripts.batch_process --player-id quinn-hughes --clips data/videos/raw/quinn-hughes/
```

## Switching in real ML

Set environment variables (see `.env.example`):

| Stage           | Env var                        | `mock` (default) | real            |
|-----------------|--------------------------------|------------------|-----------------|
| Detection       | `BLADEMATCH_DETECTOR`          | ✅               | `yolo`          |
| Pose            | `BLADEMATCH_POSE`              | ✅               | `mediapipe`     |
| Reconstruction  | `BLADEMATCH_RECONSTRUCTOR`     | ✅               | `wham` (GPU)    |

### WHAM (the 3D reconstruction drop-in)

`app/pipeline/reconstruction/wham.py` is the seam for real WHAM inference. It requires:
- Ubuntu 20.04/22.04 + CUDA GPU (officially tested config)
- SMPL body-model files (free registration at https://smpl.is.tue.mpg.de; set `SMPL_MODEL_DIR`)

On this Mac it raises `NotImplementedError` by design — fail loud, not silent. To enable: run on a CUDA box with `BLADEMATCH_RECONSTRUCTOR=wham` and complete the `reconstruct()` method by wrapping the official `wham.api.WHAM` call. The orchestrator and feature extractors are unchanged.

Reference: https://github.com/yohanshin/WHAM

## Architecture

```
video -> rink homography -> detect -> pose -> reconstruct -> segment -> features -> FAISS match -> report
```

Every stage is an interface (`PlayerDetector`, `PoseEstimator`, `PoseReconstructor`) with a mock + real implementation behind a factory. The orchestrator (`app/pipeline/orchestrator.py`) wires them; the FastAPI app exposes them; Streamlit consumes the API.

See `PRD.md` for the full specification.

## Project layout

```
backend/app/         FastAPI app, pipeline stages, similarity, db, workers
backend/scripts/     seed, scrape, batch processing
backend/tests/       unit + e2e tests
frontend/            Streamlit UI
fixtures/            synthetic rink image + test video generators
data/                gitignored: videos, jobs, players, faiss (created on run)
```

## Non-goals this pass

Real WHAM inference, shot-mechanics UI wiring, 800-player DB, React/Three.js, jersey OCR / face / audio verification, LiveBarn, mobile, wearables. See `PRD.md` §10 for the phase roadmap.
