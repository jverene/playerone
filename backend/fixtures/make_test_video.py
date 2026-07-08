"""Generate a tiny synthetic test video via ffmpeg (for API/e2e tests)."""
from __future__ import annotations

import subprocess
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent


def make_test_video(path: str | Path, seconds: float = 2.0, fps: int = 30) -> str:
    """Create a short MP4 with a moving circle on white background."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # lavfi testsrc gives a deterministic, decodable video without a camera.
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=640x480:rate={fps}",
        "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path),
    ]
    subprocess.run(cmd, check=True)
    return str(path)


if __name__ == "__main__":
    out = make_test_video(FIXTURES / "test_clip.mp4", seconds=2.0)
    print(f"wrote {out}")
