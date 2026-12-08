# Full Project Backup & Restore Guide (Pure Git Batches)

This repository backs up the entire **Helmet Vision Mark 2** project using standard `git push` without `github-cli` or `git-lfs`.

## Branch Layout
- `main` — Code, configs, scripts, docs, trained weights (`vision/models/scene_classifier.pt`, `vision/yolov8n.pt`), `vision/requirements-lock.txt`, `FILE_INVENTORY.txt`, `VIDEO_SHA256SUMS.txt`, and `restore_backup.sh`.
- `backup/logs-1` .. `backup/logs-5` — All `37,739` files in `vision/logs/` (`events.csv`, `events.jsonl`, and `37,737` snapshot images), `< 1.3 GiB` per branch.
- `backup/datasets-frames` — All `10,472` files in `vision/train/datasets/scene_classifier/{train,val,raw}/` (`~551 MB`).
- `backup/videos-1` .. `backup/videos-4` — All files in `vision/train/datasets/scene_classifier/raw_pov/` and `simulator/videos/`, with the 14 videos `> 85 MiB` split into `< 85 MiB` `.part-*` files (`< 1.2 GiB` per branch).

## Push Everything to GitHub (One Batch at a Time)

Each branch stays well below GitHub's `2 GB` single-push limit and `100 MB` per-file limit:

```bash
git push -u origin main
git push -u origin backup/logs-1
git push -u origin backup/logs-2
git push -u origin backup/logs-3
git push -u origin backup/logs-4
git push -u origin backup/logs-5
git push -u origin backup/datasets-frames
git push -u origin backup/videos-1
git push -u origin backup/videos-2
git push -u origin backup/videos-3
git push -u origin backup/videos-4
```

## Restore Everything on a Fresh Clone

```bash
git clone https://github.com/EbenGorky/Mini_project_mark2.git
cd Mini_project_mark2
./restore_backup.sh
python3 -m venv venv
./venv/bin/pip install -r vision/requirements-lock.txt
```
