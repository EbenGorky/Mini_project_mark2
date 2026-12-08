#!/usr/bin/env python3
"""
Dataset Downloader for Scene Classifier
Downloads construction site images and safe zone images from
Unsplash and Pexels (free, no API key needed for direct URLs).

Run this before training:
    python train/download_dataset.py
"""

from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────

DATASET_DIR = Path(__file__).parent / "datasets" / "scene_classifier"
TRAIN_DIR   = DATASET_DIR / "train"
VAL_DIR     = DATASET_DIR / "val"

# ── Image URLs ────────────────────────────────────────────────────────────────
# All images are from Unsplash (free to use) and Pexels (free to use).
# These are direct image URLs — no API key required.

CONSTRUCTION_URLS = [
    # Construction workers, hard hats, scaffolding, cranes, sites
    "https://images.unsplash.com/photo-1504307651254-35680f356dfd?w=640&q=80",
    "https://images.unsplash.com/photo-1581094794329-c8112a89af12?w=640&q=80",
    "https://images.unsplash.com/photo-1590496793929-36417d3117de?w=640&q=80",
    "https://images.unsplash.com/photo-1541888946425-d81bb19240f5?w=640&q=80",
    "https://images.unsplash.com/photo-1565008447742-97f6f38c985c?w=640&q=80",
    "https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=640&q=80",
    "https://images.unsplash.com/photo-1572981779307-38b8cabb2407?w=640&q=80",
    "https://images.unsplash.com/photo-1503387762-592deb58ef4e?w=640&q=80",
    "https://images.unsplash.com/photo-1486325212027-8081e485255e?w=640&q=80",
    "https://images.unsplash.com/photo-1517089596392-fb9a9033e05b?w=640&q=80",
    "https://images.unsplash.com/photo-1460472178825-e5240623afd5?w=640&q=80",
    "https://images.unsplash.com/photo-1587293852726-70cdb56c2866?w=640&q=80",
    "https://images.unsplash.com/photo-1621905251189-08b45d6a269e?w=640&q=80",
    "https://images.unsplash.com/photo-1562259949-e8e7689d7828?w=640&q=80",
    "https://images.unsplash.com/photo-1585771724684-38269d6639fd?w=640&q=80",
    "https://images.unsplash.com/photo-1600880292203-757bb62b4baf?w=640&q=80",
    "https://images.unsplash.com/photo-1519389950473-47ba0277781c?w=640&q=80",
    "https://images.unsplash.com/photo-1497366216548-37526070297c?w=640&q=80",
    "https://images.unsplash.com/photo-1504328345606-18bbc8c9d7d1?w=640&q=80",
    "https://images.unsplash.com/photo-1530124566582-a618bc2615dc?w=640&q=80",
    "https://images.unsplash.com/photo-1508450859948-4e04fabaa4ea?w=640&q=80",
    "https://images.unsplash.com/photo-1545259742-f9a2f8d7a8d8?w=640&q=80",
    "https://images.unsplash.com/photo-1518709268805-4e9042af9f23?w=640&q=80",
    "https://images.unsplash.com/photo-1504307651254-35680f356dfd?w=800&q=80",
    "https://images.pexels.com/photos/1216589/pexels-photo-1216589.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/159306/construction-site-build-construction-work-159306.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/2219024/pexels-photo-2219024.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/1078884/pexels-photo-1078884.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/585419/pexels-photo-585419.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/2760243/pexels-photo-2760243.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/3862365/pexels-photo-3862365.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/1463917/pexels-photo-1463917.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/2219024/pexels-photo-2219024.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/4491881/pexels-photo-4491881.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/4491882/pexels-photo-4491882.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/1117452/pexels-photo-1117452.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/2219024/pexels-photo-2219024.jpeg?auto=compress&w=960",
    "https://images.pexels.com/photos/3862132/pexels-photo-3862132.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/3862130/pexels-photo-3862130.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/3862131/pexels-photo-3862131.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/1216589/pexels-photo-1216589.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/159306/construction-site-build-construction-work-159306.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/2760243/pexels-photo-2760243.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/585419/pexels-photo-585419.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/1078884/pexels-photo-1078884.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/3862365/pexels-photo-3862365.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/1463917/pexels-photo-1463917.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/4491881/pexels-photo-4491881.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/1117452/pexels-photo-1117452.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/3862132/pexels-photo-3862132.jpeg?auto=compress&w=800",
]

SAFE_ZONE_URLS = [
    # Offices, canteens, homes, shopping malls, car parks, streets
    "https://images.unsplash.com/photo-1497366216548-37526070297c?w=640&q=80",
    "https://images.unsplash.com/photo-1497366811353-6870744d04b2?w=640&q=80",
    "https://images.unsplash.com/photo-1524758631624-e2822e304c36?w=640&q=80",
    "https://images.unsplash.com/photo-1497366754035-f200968a6e72?w=640&q=80",
    "https://images.unsplash.com/photo-1556761175-4b46a572b786?w=640&q=80",
    "https://images.unsplash.com/photo-1556761175-b413da4baf72?w=640&q=80",
    "https://images.unsplash.com/photo-1600585154340-be6161a56a0c?w=640&q=80",
    "https://images.unsplash.com/photo-1600566753190-17f0baa2a6c3?w=640&q=80",
    "https://images.unsplash.com/photo-1567767292278-a4f21aa2d36e?w=640&q=80",
    "https://images.unsplash.com/photo-1555041469-a586c61ea9bc?w=640&q=80",
    "https://images.unsplash.com/photo-1484154218962-a197022b5858?w=640&q=80",
    "https://images.unsplash.com/photo-1556909114-f6e7ad7d3136?w=640&q=80",
    "https://images.unsplash.com/photo-1414235077428-338989a2e8c0?w=640&q=80",
    "https://images.unsplash.com/photo-1517248135467-4c7edcad34c4?w=640&q=80",
    "https://images.unsplash.com/photo-1552566626-52f8b828329e?w=640&q=80",
    "https://images.unsplash.com/photo-1441986300917-64674bd600d8?w=640&q=80",
    "https://images.unsplash.com/photo-1472851294608-062f824d29cc?w=640&q=80",
    "https://images.unsplash.com/photo-1519389950473-47ba0277781c?w=640&q=80",
    "https://images.unsplash.com/photo-1522202176988-66273c2fd55f?w=640&q=80",
    "https://images.unsplash.com/photo-1497366216548-37526070297c?w=800&q=80",
    "https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=640&q=80",
    "https://images.unsplash.com/photo-1529156069898-49953e39b3ac?w=640&q=80",
    "https://images.unsplash.com/photo-1543269865-cbf427effbad?w=640&q=80",
    "https://images.unsplash.com/photo-1516321318423-f06f85e504b3?w=640&q=80",
    "https://images.pexels.com/photos/1170412/pexels-photo-1170412.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/260931/pexels-photo-260931.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/1181406/pexels-photo-1181406.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/380769/pexels-photo-380769.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/1640777/pexels-photo-1640777.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/1267320/pexels-photo-1267320.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/262978/pexels-photo-262978.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/1579739/pexels-photo-1579739.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/1181396/pexels-photo-1181396.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/3184291/pexels-photo-3184291.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/3184292/pexels-photo-3184292.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/3184293/pexels-photo-3184293.jpeg?auto=compress&w=640",
    "https://images.pexels.com/photos/1170412/pexels-photo-1170412.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/260931/pexels-photo-260931.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/1181406/pexels-photo-1181406.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/380769/pexels-photo-380769.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/1640777/pexels-photo-1640777.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/1267320/pexels-photo-1267320.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/262978/pexels-photo-262978.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/1579739/pexels-photo-1579739.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/1181396/pexels-photo-1181396.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/3184291/pexels-photo-3184291.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/3184292/pexels-photo-3184292.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/3184293/pexels-photo-3184293.jpeg?auto=compress&w=800",
    "https://images.pexels.com/photos/1170412/pexels-photo-1170412.jpeg?auto=compress&w=960",
    "https://images.pexels.com/photos/260931/pexels-photo-260931.jpeg?auto=compress&w=960",
]


# ── Downloader ────────────────────────────────────────────────────────────────

def download_images(urls: list[str], out_dir: Path, label: str) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    headers = {"User-Agent": "Mozilla/5.0 (compatible; HelmetVision/2.0)"}

    for i, url in enumerate(urls):
        fname = out_dir / f"{label}_{i:04d}.jpg"
        if fname.exists():
            ok += 1
            continue
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = resp.read()
            if len(data) < 5000:
                print(f"  [{i+1:3d}/{len(urls)}] SKIP (too small): {url[:60]}")
                continue
            fname.write_bytes(data)
            ok += 1
            print(f"  [{i+1:3d}/{len(urls)}] OK  ({len(data)//1024}KB)")
        except Exception as exc:
            print(f"  [{i+1:3d}/{len(urls)}] FAIL: {exc}")
        time.sleep(0.1)   # polite delay

    return ok


def split_train_val(src_dir: Path, class_name: str, val_ratio: float = 0.20) -> None:
    import random, shutil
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


def main() -> None:
    print("=" * 55)
    print("  Helmet Vision — Dataset Downloader")
    print("=" * 55)

    raw_construction = DATASET_DIR / "raw" / "construction_site"
    raw_safe         = DATASET_DIR / "raw" / "safe_zone"

    print(f"\n[1/4] Downloading CONSTRUCTION SITE images ({len(CONSTRUCTION_URLS)} URLs)...")
    n_con = download_images(CONSTRUCTION_URLS, raw_construction, "construction")
    print(f"      Downloaded: {n_con}/{len(CONSTRUCTION_URLS)}")

    print(f"\n[2/4] Downloading SAFE ZONE images ({len(SAFE_ZONE_URLS)} URLs)...")
    n_safe = download_images(SAFE_ZONE_URLS, raw_safe, "safe_zone")
    print(f"      Downloaded: {n_safe}/{len(SAFE_ZONE_URLS)}")

    print("\n[3/4] Splitting into train / val sets...")
    split_train_val(raw_construction, "construction_site")
    split_train_val(raw_safe,         "safe_zone")

    print("\n[4/4] Dataset summary:")
    total = 0
    for split in ("train", "val"):
        for cls in ("construction_site", "safe_zone"):
            d = DATASET_DIR / split / cls
            n = len(list(d.glob("*.jpg")))
            print(f"  {split:5s} / {cls:20s}: {n:4d} images")
            total += n
    print(f"  {'TOTAL':5s}                        : {total:4d} images")

    if total < 40:
        print("\n  ⚠️  Low image count. Some URLs may have failed.")
        print("  You can manually add images to:")
        print(f"  {TRAIN_DIR}/construction_site/")
        print(f"  {TRAIN_DIR}/safe_zone/")
    else:
        print("\n  ✅ Dataset ready. Run training:")
        print("     python train/train_scene_classifier.py --skip-download")


if __name__ == "__main__":
    main()
