#!/usr/bin/env bash
set -euo pipefail

# Restore Mini_Project data, images, datasets, and videos from the backup/* Git branches
# and reassemble split >85 MiB .mp4.part-* files.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

BACKUP_BRANCHES=(
    backup/logs-1
    backup/logs-2
    backup/logs-3
    backup/logs-4
    backup/logs-5
    backup/datasets-frames
    backup/videos-1
    backup/videos-2
    backup/videos-3
    backup/videos-4
)

echo "Fetching backup branches from origin..."
git fetch origin "${BACKUP_BRANCHES[@]}"

for branch in "${BACKUP_BRANCHES[@]}"; do
    echo "Restoring files from origin/$branch..."
    for path in vision/logs vision/train/datasets simulator/videos; do
        if git cat-file -e "origin/${branch}:${path}" 2>/dev/null; then
            git archive "origin/$branch" "$path" | tar -xf - -C "$SCRIPT_DIR"
        fi
    done
done

echo "Reassembling split >85 MiB video files..."
while IFS= read -r first_part; do
    base_video="${first_part%.part-00}"
    echo "Reassembling $base_video..."
    cat "${base_video}.part-"* > "$base_video"
done < <(find vision/train/datasets simulator/videos -type f -name "*.mp4.part-00" | sort)

if [[ -f "$SCRIPT_DIR/VIDEO_SHA256SUMS.txt" ]]; then
    echo "Verifying reassembled video SHA-256 checksums..."
    sha256sum -c "$SCRIPT_DIR/VIDEO_SHA256SUMS.txt"
fi

echo "Restore complete. Recreate the Python environment if needed with:"
echo "  python3 -m venv venv && ./venv/bin/pip install -r vision/requirements-lock.txt"
