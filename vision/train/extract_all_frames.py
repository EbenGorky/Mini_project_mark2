#!/usr/bin/env python3
"""
Full Video Frame Extractor
Extracts frames from every downloaded POV video at 1 frame per second.
This gives full coverage of the entire video content without storing
redundant near-identical consecutive frames.

At 1fps:
  - 18 min video  → ~1080 frames
  - 15 min video  → ~900 frames
  - Total ~4000+ frames per class

Usage:
    python train/extract_all_frames.py
    python train/extract_all_frames.py --fps 2   # 2 frames per second
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────

DATASET_DIR = Path(__file__).parent / "datasets" / "scene_classifier"
TRAIN_DIR   = DATASET_DIR / "train"
VAL_DIR     = DATASET_DIR / "val"

CON_VIDEOS  = DATASET_DIR / "raw_pov" / "construction_site_videos"
SAFE_VIDEOS = DATASET_DIR / "raw_pov" / "safe_zone_videos"

# ── Quality Filters ───────────────────────────────────────────────────────────

def is_too_dark(frame: np.ndarray, threshold: float = 25.0) -> bool:
    return float(frame.mean()) < threshold

def is_too_bright(frame: np.ndarray, threshold: float = 245.0) -> bool:
    return float(frame.mean()) > threshold

def is_blurry(frame: np.ndarray, threshold: float = 60.0) -> bool:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold

# ── Extractor ─────────────────────────────────────────────────────────────────

def extract_video(
    video_path: Path,
    out_dir: Path,
    label: str,
    sample_fps: float = 1.0,
    start_offset_sec: float = 3.0,
) -> int:
    """
    Extract frames from a video at sample_fps frames per second.
    Skips the first start_offset_sec (title cards, intros).
    Applies quality filters to reject dark/blurry/overexposed frames.
    Returns number of frames saved.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"    Cannot open: {video_path.name}")
        return 0

    src_fps     = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total       = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s  = total / src_fps

    # How many source frames to skip between each saved frame
    step        = max(1, int(src_fps / sample_fps))
    start_frame = int(start_offset_sec * src_fps)

    existing    = len(list(out_dir.glob(f"{label}_*.jpg")))
    saved       = 0
    frame_idx   = 0

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_idx = start_frame

    print(f"    {video_path.name}: {total:,} frames, {duration_s/60:.1f} min, "
          f"sampling every {step} frames (~{sample_fps}fps) → "
          f"~{(total - start_frame) // step} output frames")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1

        # Only process every `step` frames
        if (frame_idx - start_frame) % step != 0:
            continue

        # Quality filters
        if is_too_dark(frame) or is_too_bright(frame) or is_blurry(frame):
            continue

        # Resize to consistent size (640x480 — matches ESP32-CAM output)
        frame = cv2.resize(frame, (640, 480))

        fname = out_dir / f"{label}_{existing + saved:06d}.jpg"
        cv2.imwrite(str(fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        saved += 1

    cap.release()
    return saved


def split_train_val(src_dir: Path, class_name: str, val_ratio: float = 0.15) -> None:
    """Split extracted frames into train/val."""
    import random

    # Clear old split data for this class
    for split_dir in [TRAIN_DIR / class_name, VAL_DIR / class_name]:
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(src_dir.glob("*.jpg"))
    if not images:
        print(f"    No images in {src_dir}")
        return

    # Shuffle with fixed seed for reproducibility
    random.seed(42)
    random.shuffle(images)

    n_val   = max(1, int(len(images) * val_ratio))
    val_imgs = images[:n_val]
    trn_imgs = images[n_val:]

    for img in val_imgs:
        shutil.copy(img, VAL_DIR / class_name / img.name)
    for img in trn_imgs:
        shutil.copy(img, TRAIN_DIR / class_name / img.name)

    print(f"    Split → {len(trn_imgs)} train / {len(val_imgs)} val")


def process_class(
    video_dir: Path,
    class_name: str,
    sample_fps: float,
) -> None:
    raw_frames_dir = DATASET_DIR / "raw_pov" / class_name
    raw_frames_dir.mkdir(parents=True, exist_ok=True)

    # Prefer _h264 converted versions where they exist (AV1 originals fail in OpenCV)
    all_vids = sorted(video_dir.glob("*.mp4")) + sorted(video_dir.glob("*.webm"))
    # Filter: if a _h264 version exists, skip the original
    originals_with_h264 = {v.stem.replace("_h264", "") for v in all_vids if "_h264" in v.stem}
    videos = [v for v in all_vids if v.stem not in originals_with_h264]
    if not videos:
        print(f"  No videos found in {video_dir}")
        return

    total_saved = 0
    for i, video in enumerate(videos):
        print(f"\n  [{i+1}/{len(videos)}] {video.name}")
        n = extract_video(video, raw_frames_dir, class_name, sample_fps=sample_fps)
        print(f"    Saved: {n} frames")
        total_saved += n

    print(f"\n  Total {class_name} frames: {total_saved:,}")
    print(f"  Splitting into train/val...")
    split_train_val(raw_frames_dir, class_name)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract all frames from POV videos")
    parser.add_argument("--fps", type=float, default=1.0,
                        help="Frames to extract per second of video (default: 1.0)")
    parser.add_argument("--construction-only", action="store_true")
    parser.add_argument("--safe-only",         action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("  Helmet Vision — Full Video Frame Extractor")
    print(f"  Sampling at {args.fps} frame(s) per second")
    print("=" * 60)

    if not args.safe_only:
        print(f"\n[1/2] CONSTRUCTION SITE videos → {CON_VIDEOS}")
        process_class(CON_VIDEOS, "construction_site", args.fps)

    if not args.construction_only:
        print(f"\n[2/2] SAFE ZONE videos → {SAFE_VIDEOS}")
        process_class(SAFE_VIDEOS, "safe_zone", args.fps)

    # Summary
    print("\n" + "=" * 60)
    print("  Final Dataset Summary")
    print("=" * 60)
    total = 0
    for split in ("train", "val"):
        for cls in ("construction_site", "safe_zone"):
            d = DATASET_DIR / split / cls
            n = len(list(d.glob("*.jpg")))
            print(f"  {split:5s} / {cls:20s}: {n:6,} images")
            total += n
    print(f"  {'TOTAL':5s}                        : {total:6,} images")
    print()
    print("  Now retrain:")
    print("  python train/train_scene_classifier.py --skip-download --epochs 25 --batch 64")


if __name__ == "__main__":
    main()
