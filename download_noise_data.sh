#!/usr/bin/env bash
# ============================================================
# Скачать датасеты для аугментации:
#   - MUSAN  (~10GB): шумы, музыка, речь
#   - RIRS_NOISES (~7GB): комнатные импульсные характеристики
#
# Запустить один раз перед обучением:
#   bash download_noise_data.sh ./datasets
# ============================================================

set -euo pipefail

DEST="${1:-./datasets}"
mkdir -p "$DEST"

echo "=== Downloading MUSAN ==="
if [ ! -d "$DEST/musan" ]; then
    wget -c --tries=5 \
        "https://openslr.org/resources/17/musan.tar.gz" \
        -O "$DEST/musan.tar.gz"
    echo "Extracting MUSAN..."
    tar -xzf "$DEST/musan.tar.gz" -C "$DEST/"
    rm "$DEST/musan.tar.gz"
    echo "MUSAN ready: $DEST/musan/"
else
    echo "MUSAN already exists, skipping."
fi

echo ""
echo "=== Downloading RIRS_NOISES ==="
if [ ! -d "$DEST/RIRS_NOISES" ]; then
    wget -c --tries=5 \
        "https://openslr.org/resources/28/rirs_noises.zip" \
        -O "$DEST/rirs_noises.zip"
    echo "Extracting RIRS_NOISES..."
    unzip -q "$DEST/rirs_noises.zip" -d "$DEST/"
    rm "$DEST/rirs_noises.zip"
    echo "RIRS_NOISES ready: $DEST/RIRS_NOISES/"
else
    echo "RIRS_NOISES already exists, skipping."
fi

echo ""
echo "=== Done ==="
echo "MUSAN  : $DEST/musan/"
echo "RIRS   : $DEST/RIRS_NOISES/"
echo ""
echo "Update configs/train_augmented_with_noise.json:"
echo "  \"musan_dir\": \"$DEST/musan\","
echo "  \"rir_dir\":   \"$DEST/RIRS_NOISES\""
