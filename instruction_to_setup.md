# How to Download and Set Up Helmet Vision Mark 2 (`Mini_project_mark2`)

This guide explains how to download the full backup from GitHub, restore all data/images/datasets/videos, rebuild the Python virtual environment, verify file integrity, and run the project.

---

## 1. Repository Branch Overview

Because GitHub limits standard pushes to `2 GB` per push and `100 MB` per file, the backup is organized across `11` branches:

| Branch | Contents |
| --- | --- |
| `main` | Source code, configs, launch scripts, trained weights (`vision/models/scene_classifier.pt`, `vision/yolov8n.pt`), dependency lockfiles, `FILE_INVENTORY.txt`, `VIDEO_SHA256SUMS.txt`, and `restore_backup.sh` |
| `backup/logs-1` .. `backup/logs-5` | `vision/logs/` (`events.csv`, `events.jsonl`, and `37,737` snapshot `.jpg` files) |
| `backup/datasets-frames` | `vision/train/datasets/scene_classifier/{train,val,raw}/` (`10,472` files) |
| `backup/videos-1` .. `backup/videos-4` | `vision/train/datasets/scene_classifier/raw_pov/` and `simulator/videos/` (`14` `.mp4` files `> 85 MiB` stored as `.mp4.part-*` chunks + smaller files) |

---

## 2. Option A — Full Restore (Everything: Code, Logs, Snapshots, Datasets, Videos)

> **Disk space note:** Expect `~4.9 GB` for `.git/`, `~9.5 GB` for restored data, `~3.3 GB` temporarily for `.mp4.part-*` chunks (optional to delete after verification), and `~6.1 GB` for `venv/` (`~20.5–24 GB` total).

### Step 1: Clone the repository
```bash
git clone https://github.com/EbenGorky/Mini_project_mark2.git
cd Mini_project_mark2
```

### Step 2: Restore all data, images, datasets, and videos
```bash
chmod +x restore_backup.sh
./restore_backup.sh
```
What `./restore_backup.sh` does automatically:
1. Fetches all `10` `backup/*` branches from `origin`.
2. Extracts `vision/logs/`, `vision/train/datasets/`, and `simulator/videos/` via `git archive` without disturbing `main`.
3. Reassembles all `14` split `.mp4` files from their `*.mp4.part-*` chunks.
4. Verifies every reassembled `.mp4` against `VIDEO_SHA256SUMS.txt` using `sha256sum -c`.

### Step 3: (Optional) Free `~3.3 GB` by removing split `.part-*` chunks
Only run this **after** `VIDEO_SHA256SUMS.txt` reports `OK` for all `14` videos:
```bash
find vision/train/datasets simulator/videos -type f -name "*.mp4.part-*" -delete
```

### Step 4: Recreate the Python virtual environment
```bash
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r vision/requirements-lock.txt
```
> **Compatibility note:** `vision/requirements-lock.txt` was frozen from **Python `3.14.10`** (`torch==2.15.0`, `torchvision==0.29.2`, `ultralytics==8.4.215`, `opencv-python==5.0.0.93`, `numpy==2.5.5`). If you restore onto a different Python version or OS and exact pinned wheels fail to resolve, install the unpinned requirements instead:
> ```bash
> ./venv/bin/pip install -r vision/requirements.txt
> ```

---

## 3. Option B — Lightweight Restore (Code + Models + Simulator Only)

Use this if you only want to run the simulator and vision app without downloading `5.2 GB` of old log snapshots or `3.5 GB` of training datasets:

```bash
# 1. Clone only the main branch (~25 MB)
git clone --single-branch --branch main https://github.com/EbenGorky/Mini_project_mark2.git
cd Mini_project_mark2

# 2. (Optional) Restore only simulator/videos/ from backup/videos-1
git fetch origin backup/videos-1
git archive origin/backup/videos-1 simulator/videos | tar -xf -
for p in simulator/videos/*.mp4.part-00; do
    base="${p%.part-00}"
    cat "${base}.part-"* > "$base"
done
grep "simulator/videos/" VIDEO_SHA256SUMS.txt | sha256sum -c -
rm -f simulator/videos/*.mp4.part-*

# 3. Create Python virtual environment
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r vision/requirements-lock.txt
```

---

## 4. Hardware / Config Check (`vision/config.yaml`)

By default, `vision/config.yaml` is configured for NVIDIA CUDA:
```yaml
detection:
  model_path: "models/yolov8n.pt"
  device: "cuda:0"
```
- If your machine does **not** have an NVIDIA GPU / CUDA, edit `vision/config.yaml` and change `device: "cuda:0"` to `device: "cpu"`.
- `vision/app.py` checks `models/yolov8n.pt` and falls back to `vision/yolov8n.pt` (already tracked in `main`).

---

## 5. Run & Verify

### Start the POV Camera Simulator
```bash
./run_simulator.sh
```
- Stream URL: `http://localhost:4000/stream`
- Web Controls: `http://localhost:4000/`
- Logs / PID: `/tmp/helmet_simulator.log` and `/tmp/helmet_simulator.pid`

### Start Helmet Vision Mark 2
```bash
./run_vision.sh
```
- Keyboard controls in the OpenCV window: `F` = Force active, `S` = Standby, `Q` = Quit.

### Stop All Services
```bash
./stop_all.sh
```

---

## 6. Integrity Verification Checklist

```bash
# 1. Verify all 14 reassembled large videos match original SHA-256 hashes
sha256sum -c VIDEO_SHA256SUMS.txt

# 2. Verify restored file count (matches 58,648 entries in FILE_INVENTORY.txt minus any ungenerated __pycache__/*.pyc)
find . -path ./venv -prune -o -path ./.git -prune -o -name "*.mp4.part-*" -prune -o -type f | wc -l

# 3. Verify PyTorch, CUDA, Ultralytics, and OpenCV import cleanly
./venv/bin/python -c "import torch, torchvision, ultralytics, cv2; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"

# 4. Verify simulator HTTP server responds
./run_simulator.sh && sleep 2 && curl -sI http://localhost:4000/ | head -n 5
./stop_all.sh
```
