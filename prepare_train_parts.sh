#!/usr/bin/env bash
# под свой мак

set -euo pipefail

DATASETS_DIR="${1:-./datasets}"
mkdir -p "$DATASETS_DIR"

for i in $(seq 1 9); do
    TARFILE="$DATASETS_DIR/train_part_${i}.tar.gz"
    if [ -f "$TARFILE" ]; then
        echo "=== Extracting train_part_${i}.tar.gz ==="
        tar -xzf "$TARFILE" -C "$DATASETS_DIR/"
        echo "train_part_${i} extracted"
    else
        echo "[SKIP] $TARFILE not found"
    fi
done

echo ""
echo "=== Train data ready: $DATASETS_DIR/train/ ==="
echo "File count:"
find "$DATASETS_DIR/train" -name "*.flac" | wc -l
