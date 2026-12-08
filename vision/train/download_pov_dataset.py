#!/usr/bin/env python3
"""
POV Dataset Downloader for Scene Classifier
Downloads real construction worker POV / helmet-cam videos from YouTube
and extracts frames to build a proper first-person training dataset.

Also downloads first-person safe zone videos (walking in offices, malls, streets)
for the negative class.

Usage:
    python train/download_pov_dataset.py
    python train/download_pov_dataset.py --frames-per-video 150
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────

DATASET_DIR = Path(__file__).parent / "datasets" / "scene_classifier"
TRAIN_DIR   = DATASET_DIR / "train"
VAL_DIR     = DATASET_DIR / "val"

# ── Video Sources ─────────────────────────────────────────────────────────────
# Real construction worker POV / helmet cam / first-person site videos

CONSTRUCTION_POV_VIDEOS = [
    # POV: Day In The Life Of A Construction Foreman (17 min, real site footage)
    "https://www.youtube.com/watch?v=Qsdq9yEwgWs",
    # Construction worker helmet cam / site walkthrough
    "https://www.youtube.com/watch?v=Vs0H628mrUI",
    # Hard hat camera construction site
    "https://www.youtube.com/watch?v=btrtbAL8a28",
    # Construction site walkthrough POV
    "https://www.youtube.com/watch?v=1AqL0MJ4UYs",
    # Worker on site first person
    "https://www.youtube.com/watch?v=r9IbVcqQGlc",
]

# First-person safe zone videos — walking in offices, malls, streets, homes
SAFE_ZONE_POV_VIDEOS = [
    # First person walking in office / indoor
    "https://www.youtube.com/watch?v=NZjS6tJtPp8",
    # Walking in shopping mall POV
    "https://www.youtube.com/watch?v=BKDFYBFgx88",
    # First person street walking
    "https://www.youtube.com/watch?v=keQBxqukKb4",
    # Indoor walking POV
    "https://www.youtube.com/watch?v=OeIRVRobnCQ",
    # Office / home environment
    "https://www.youtube.com/watch?v=Wj5YS9hnh9w",
]

# ── Frame Extractor ───────────────────────────────────────────────────────────

def is_blurry(frame: np.ndarray, threshold: float = 80.0) -> bool:
    """Reject blurry frames using Laplacian variance."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def is_too_dark(frame: np.ndarray, threshold: float = 30.0) -> bool:
    """Reject frames that are too dark (transitions, cuts)."""
    return float(frame.mean()) < threshold


def extract_frames(
    video_path: Path,
    out_dir: Path,
    label: str,
    n_frames: int = 200,
    start_offset_sec: float = 5.0,
) -> int:
    """
    Extract N evenly-spaced, quality-filtered frames from a video.
    Skips the first start_offset_sec seconds (often title cards / intros).
    Returns number of frames saved.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [EXTRACT] Cannot open: {video_path.name}")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_frame  = int(start_offset_sec * fps)
    usable       = max(1, total_frames - start_frame)
    step         = max(1, usable // n_frames)

    saved = 0
    existing = len(list(out_dir.glob(f"{label}_*.jpg")))

    for i in range(n_frames):
        frame_idx = start_frame + i * step
        if frame_idx >= total_frames:
            break

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        if is_too_dark(frame) or is_blurry(frame):
            continue

        # Resize to consistent size
        frame = cv2.resize(frame, (640, 480))

        fname = out_dir / f"{label}_{existing + saved:05d}.jpg"
        cv2.imwrite(str(fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved += 1

    cap.release()
    return saved


def download_video(url: str, out_dir: Path) -> Path | None:
    """Download a YouTube video using yt-dlp. Returns path to downloaded file."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Download best quality up to 720p, prefer mp4
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--format", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]",
        "--merge-output-format", "mp4",
        "--output", str(out_dir / "%(id)s.%(ext)s"),
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        url,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    # Find the downloaded file
    mp4_files = list(out_dir.glob("*.mp4")) + list(out_dir.glob("*.webm")) + list(out_dir.glob("*.mkv"))
    if mp4_files:
        return max(mp4_files, key=lambda f: f.stat().st_mtime)

    if result.returncode != 0:
        print(f"  [DL] Error: {result.stderr[:200]}")
    return None


def split_to_train_val(src_dir: Path, class_name: str, val_ratio: float = 0.20) -> None:
    """Move images from raw dir into train/val split."""
    import random
    images = sorted(src_dir.glob("*.jpg"))
    if not images:
        return

    random.seed(42)
    random.shuffle(images)
    n_val = max(1, int(len(images) * val_ratio))

    for img in images[:n_val]:
        dst = VAL_DIR / class_name / img.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy(img, dst)

    for img in images[n_val:]:
        dst = TRAIN_DIR / class_name / img.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy(img, dst)

    n_train = len(images) - n_val
    print(f"  Split: {n_train} train / {n_val} val")


# ── Main ──────────────────────────────────────────────────────────────────────

def process_videos(
    video_urls: list[str],
    class_name: str,
    frames_per_video: int,
) -> None:
    raw_dir    = DATASET_DIR / "raw_pov" / class_name
    video_dir  = DATASET_DIR / "raw_pov" / f"{class_name}_videos"
    frames_dir = raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    for i, url in enumerate(video_urls):
        print(f"\n  Video {i+1}/{len(video_urls)}: {url}")

        # Download
        print(f"  Downloading...")
        try:
            video_path = download_video(url, video_dir)
        except subprocess.TimeoutExpired:
            print(f"  TIMEOUT — skipping")
            continue

        if video_path is None:
            print(f"  FAILED to download — skipping")
            continue

        size_mb = video_path.stat().st_size / 1024 / 1024
        print(f"  Downloaded: {video_path.name} ({size_mb:.1f}MB)")

        # Extract frames
        print(f"  Extracting {frames_per_video} frames...")
        n = extract_frames(video_path, frames_dir, class_name, n_frames=frames_per_video)
        print(f"  Extracted: {n} quality frames")

    total = len(list(frames_dir.glob("*.jpg")))
    print(f"\n  Total {class_name} frames: {total}")

    # Split into train/val
    print(f"  Splitting into train/val...")
    split_to_train_val(frames_dir, class_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download POV dataset for scene classifier")
    parser.add_argument("--frames-per-video", type=int, default=200,
                        help="Frames to extract per video (default: 200)")
    parser.add_argument("--construction-only", action="store_true",
                        help="Only download construction videos")
    parser.add_argument("--safe-only", action="store_true",
                        help="Only download safe zone videos")
    args = parser.parse_args()

    print("=" * 60)
    print("  Helmet Vision — POV Dataset Downloader")
    print("  Downloads real first-person construction site footage")
    print("=" * 60)
    print(f"  Frames per video : {args.frames_per_video}")
    print(f"  Output           : {DATASET_DIR}")
    print()

    if not args.safe_only:
        print(f"[1/2] CONSTRUCTION SITE POV videos ({len(CONSTRUCTION_POV_VIDEOS)} sources)")
        print("      Real helmet-cam / worker POV footage from YouTube")
        process_videos(CONSTRUCTION_POV_VIDEOS, "construction_site", args.frames_per_video)

    if not args.construction_only:
        print(f"\n[2/2] SAFE ZONE POV videos ({len(SAFE_ZONE_POV_VIDEOS)} sources)")
        print("      First-person indoor / street / office footage")
        process_videos(SAFE_ZONE_POV_VIDEOS, "safe_zone", args.frames_per_video)

    # Final summary
    print("\n" + "=" * 60)
    print("  Dataset Summary")
    print("=" * 60)
    total = 0
    for split in ("train", "val"):
        for cls in ("construction_site", "safe_zone"):
            d = DATASET_DIR / split / cls
            n = len(list(d.glob("*.jpg")))
            print(f"  {split:5s} / {cls:20s}: {n:5d} images")
            total += n
    print(f"  {'TOTAL':5s}                        : {total:5d} images")
    print()

    if total > 200:
        print("  ✅ Dataset ready. Now retrain:")
        print("     python train/train_scene_classifier.py --skip-download --epochs 25")
    else:
        print("  ⚠️  Low frame count — some videos may have failed to download.")
        print("  Try running again or add more video URLs to the script.")


if __name__ == "__main__":
    main()
