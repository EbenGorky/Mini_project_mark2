# Full Project Backup & Restore Guide

This repository contains the complete Helmet Vision Mark 2 codebase, trained weights (`vision/models/scene_classifier.pt`, `vision/yolov8n.pt`), pinned Python dependencies (`vision/requirements-lock.txt`), full non-`venv` file inventory (`FILE_INVENTORY.txt`), archive checksums (`SHA256SUMS.txt`), and `restore_backup.sh`.

Heavy datasets, raw videos, and `37,737` log snapshots (`~9.5 GB` raw, `~7.1 GB` zstd-compressed) are packaged as `< 1.8 GiB` archives in `_backup_staging/` for upload to a GitHub Release (`backup-v1`) so the Git repository stays fast and well under GitHub's 100 MB per-file and 2 GB per-push limits.

## Upload to a New GitHub Repository

1. Install and authenticate GitHub CLI (Arch Linux):
   ```bash
   sudo pacman -S github-cli
   gh auth login
   gh auth setup-git
   ```
2. Push the `main` branch:
   ```bash
   git remote add origin <YOUR_NEW_GITHUB_REPO_URL>
   git push -u origin main
   ```
3. Upload all backup archives from `_backup_staging/` to GitHub Release `backup-v1`:
   ```bash
   gh release create backup-v1 _backup_staging/* \
     --title "Full Project Backup v1" \
     --notes "Complete backup of vision/logs, vision/train/datasets, and simulator/videos."
   ```

## Restore Everything on a Fresh Machine

```bash
git clone <YOUR_NEW_GITHUB_REPO_URL>
cd Mini_Project
./restore_backup.sh backup-v1
python3 -m venv venv
./venv/bin/pip install -r vision/requirements-lock.txt
```
