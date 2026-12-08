#!/usr/bin/env bash
set -euo pipefail

# Restore Mini_Project data archives (logs, snapshots, training datasets, simulator videos)
# from either a GitHub Release (default: backup-v1) or a local staging directory.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_TAG="${1:-backup-v1}"
STAGING_DIR="${STAGING_DIR:-$SCRIPT_DIR/_backup_staging}"

cd "$SCRIPT_DIR"

if [[ ! -d "$STAGING_DIR" ]] || [[ -z "$(ls -A "$STAGING_DIR" 2>/dev/null || true)" ]]; then
    if ! command -v gh >/dev/null 2>&1; then
        echo "Error: 'gh' (GitHub CLI) is required to download release assets when $STAGING_DIR is empty." >&2
        exit 1
    fi
    mkdir -p "$STAGING_DIR"
    echo "Downloading assets from GitHub Release '$RELEASE_TAG' into $STAGING_DIR..."
    gh release download "$RELEASE_TAG" --dir "$STAGING_DIR"
fi

echo "Verifying SHA-256 checksums..."
if [[ -f "$STAGING_DIR/SHA256SUMS.txt" ]]; then
    (cd "$STAGING_DIR" && sha256sum -c SHA256SUMS.txt)
elif [[ -f "$SCRIPT_DIR/SHA256SUMS.txt" ]]; then
    (cd "$STAGING_DIR" && sha256sum -c "$SCRIPT_DIR/SHA256SUMS.txt")
else
    echo "Warning: SHA256SUMS.txt not found; skipping checksum verification." >&2
fi

extract_split_or_single() {
    local base_name="$1"
    if ls "$STAGING_DIR/${base_name}.part-"* >/dev/null 2>&1; then
        echo "Restoring split archive ${base_name}.part-*..."
        cat "$STAGING_DIR/${base_name}.part-"* | zstd -d | tar -xf - -C "$SCRIPT_DIR"
    elif [[ -f "$STAGING_DIR/${base_name}" ]]; then
        echo "Restoring archive ${base_name}..."
        zstd -d -c "$STAGING_DIR/${base_name}" | tar -xf - -C "$SCRIPT_DIR"
    else
        echo "Error: Missing archive $base_name in $STAGING_DIR" >&2
        exit 1
    fi
}

extract_split_or_single "vision_logs.tar.zst"
extract_split_or_single "vision_train_raw_pov.tar.zst"
extract_split_or_single "vision_train_frames.tar.zst"
extract_split_or_single "simulator_videos.tar.zst"

echo "Restore complete. Recreate the Python environment if needed with:"
echo "  python3 -m venv venv && ./venv/bin/pip install -r vision/requirements-lock.txt"
