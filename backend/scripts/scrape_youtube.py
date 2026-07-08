"""YouTube clip scraper scaffold (PRD §6.1).

Downloads public highlight clips for NHL players using yt-dlp. Output is
organized under ``data/videos/raw/<player_id>/`` for the batch processor.

Usage:
    python -m scripts.scrape_youtube --player quinn-hughes "Quinn Hughes" --max-clips 10
    python -m scripts.scrape_youtube --roster data/roster.csv

Legal note (PRD §12): YouTube ToS / copyright is an open risk. This scaffold
downloads for analysis only. Consult legal before any commercial use. No
scraping is performed by the test suite.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

from app.config import get_settings

log = logging.getLogger(__name__)

# PRD §6.1 source query templates.
QUERY_TEMPLATES = (
    "{first} {last} highlights",
    "{last} goals {season}",
    "{last} skating",
    "{first} {last} celly",
)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def search_and_download(
    first_name: str,
    last_name: str,
    player_id: str | None = None,
    season: str = "2025-26",
    max_clips: int = 10,
    out_dir: Path | None = None,
) -> list[Path]:
    """Search YouTube and download up to ``max_clips`` clips for a player."""
    try:
        from yt_dlp import YoutubeDL
    except ImportError as e:
        raise RuntimeError("yt-dlp not installed: pip install yt-dlp") from e

    pid = player_id or _slug(f"{first_name} {last_name}")
    out_dir = out_dir or (get_settings().videos_dir / "raw" / pid)
    out_dir.mkdir(parents=True, exist_ok=True)

    queries = [t.format(first=first_name, last=last_name, season=season) for t in QUERY_TEMPLATES]
    downloaded: list[Path] = []
    seen_ids: set[str] = set()

    for q in queries:
        if len(downloaded) >= max_clips:
            break
        opts = {
            "quiet": True,
            "extract_flat": True,
            "default_search": "ytsearch5",
        }
        try:
            with YoutubeDL(opts) as ydl:
                result = ydl.extract_info(f"ytsearch5:{q}", download=False)
            entries = result.get("entries", []) if result else []
            for e in entries:
                if e is None or len(downloaded) >= max_clips:
                    continue
                vid = e.get("id")
                if not vid or vid in seen_ids:
                    continue
                seen_ids.add(vid)
                # Download this single clip.
                dl_opts = {
                    "quiet": True,
                    "outtmpl": str(out_dir / f"{vid}.%(ext)s"),
                    "format": "mp4[height<=720]/best",
                    "max_filesize": 200_000_000,
                }
                try:
                    with YoutubeDL(dl_opts) as ydl:
                        ydl.download([f"https://www.youtube.com/watch?v={vid}"])
                    meta = {
                        "video_id": vid,
                        "query": q,
                        "title": e.get("title"),
                        "uploader": e.get("uploader"),
                        "player_id": pid,
                    }
                    (out_dir / f"{vid}.meta.json").write_text(json.dumps(meta, indent=2))
                    downloaded.append(out_dir / f"{vid}.mp4")
                    log.info("downloaded %s for %s", vid, pid)
                except Exception as e:
                    log.warning("failed to download %s: %s", vid, e)
        except Exception as e:
            log.warning("search failed for %r: %s", q, e)

    return downloaded


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Scrape YouTube clips for an NHL player (PRD §6.1).")
    ap.add_argument("--first", help="Player first name")
    ap.add_argument("--last", help="Player last name")
    ap.add_argument("--player-id", help="Slug player id (default: derived from name)")
    ap.add_argument("--season", default="2025-26")
    ap.add_argument("--max-clips", type=int, default=10)
    args = ap.parse_args()

    if not (args.first and args.last):
        ap.error("--first and --last are required")

    files = search_and_download(
        args.first, args.last, args.player_id, args.season, args.max_clips
    )
    print(f"downloaded {len(files)} clips to {files[0].parent if files else 'N/A'}")


if __name__ == "__main__":
    main()
