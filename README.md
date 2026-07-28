# BladeMatch

Upload a video of a hockey player and receive a 3D biomechanical similarity report against NHL skaters. The system uses public video and 3D reconstruction. No special hardware is required.

See `PRD.md` for the full specification.

## What runs today

- Rink detection and homography (OpenCV, HSV line detection, RANSAC fit)
- Player detection and tracking (YOLOv8 with ByteTrack, runs on Mac MPS)
- 3D pose estimation (MediaPipe BlazePose, runs on Mac)
- 3D reconstruction (mock implementation using rink homography)
- Action segmentation from 3D trajectories
- Biomechanical features (20-dim skating, 15-dim shot, height-normalized)
- FAISS similarity search (cosine with softmax and position filtering)
- FastAPI endpoints (`/analyze`, `/results`, `/players`)
- Streamlit UI with upload, progress, and results dashboard
- 4 seeded NHL players: Hughes, Makar, McDavid, Matthews

All ML stages use mock implementations by default. The pipeline runs end-to-end without model weights or a GPU.

## Setup

Requires Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run

```bash
# Terminal 1 (backend)
PYTHONPATH=backend uvicorn app.main:app --reload

# Terminal 2 (UI)
streamlit run frontend/streamlit_app.py
```

Open http://localhost:8501. Upload a video, enter player height and position, then click Analyze.

Generate a test clip:

```bash
python backend/fixtures/make_test_video.py
```

## Test

```bash
PYTHONPATH=backend pytest backend/tests/
```

30 tests cover rink geometry, homography, segmentation, features, similarity, API, and an end-to-end pipeline. All use mocked ML stages.

Run integration tests with real models:

```bash
BLADEMATCH_RUN_INTEGRATION=1 PYTHONPATH=backend pytest -m integration
```

## Seed data

```bash
PYTHONPATH=backend python -m scripts.seed_players
PYTHONPATH=backend python -m scripts.scrape_youtube --first Quinn --last Hughes --max-clips 10
PYTHONPATH=backend python -m scripts.batch_process --player-id quinn-hughes --clips data/videos/raw/quinn-hughes/
```

## Use real ML stages

Set environment variables to switch from mock to real implementations.

| Stage | Variable | Mock | Real |
|-------|----------|------|------|
| Detection | `BLADEMATCH_DETECTOR` | `mock` | `yolo` |
| Pose | `BLADEMATCH_POSE` | `mock` | `mediapipe` |
| Reconstruction | `BLADEMATCH_RECONSTRUCTOR` | `mock` | `wham` (GPU) |

WHAM requires Ubuntu 20.04+ with a CUDA GPU and SMPL model files. On macOS, it raises `NotImplementedError`. Reference: https://github.com/yohanshin/WHAM

## Architecture

```
video -> rink homography -> detect -> pose -> reconstruct -> segment -> features -> FAISS match -> report
```

Each stage is an interface (`PlayerDetector`, `PoseEstimator`, `PoseReconstructor`) with mock and real implementations behind a factory. The orchestrator at `app/pipeline/orchestrator.py` wires them together.

## Project layout

```
backend/app/         FastAPI app, pipeline, similarity, database, workers
backend/scripts/     Seed, scrape, batch processing
backend/tests/       Unit and end-to-end tests
frontend/            Streamlit UI
fixtures/            Synthetic rink image and test video generators
data/                Videos, jobs, players, FAISS index (gitignored)
```
