#!/usr/bin/env bash
# ============================================================
# Единая точка запуска инференса для соревнования.
#
# Использование:
#   bash run_inference.sh [MODEL_TYPE] [MODEL_PATH] [TEST_CSV] [DATA_DIR] [OUTPUT]
#
# Примеры:
#
#   # 1. Baseline ONNX (быстро, ~0.6 Prec@10)
#   bash run_inference.sh onnx datasets/baseline.onnx \
#       datasets/test_public.csv datasets/ submission_baseline.csv
#
#   # 2. SpeechBrain ECAPA (лучше, автоматически скачает модель)
#   bash run_inference.sh speechbrain speechbrain/spkrec-ecapa-voxceleb \
#       datasets/test_public.csv datasets/ submission_sb.csv
#
#   # 3. Наша дообученная модель (лучший результат)
#   bash run_inference.sh pytorch experiments/ecapa1024_aam/model_best.pt \
#       datasets/test_public.csv datasets/ submission_best.csv
#
# При запуске без аргументов — автовыбор лучшей доступной модели.
# ============================================================

set -euo pipefail

MODEL_TYPE="${1:-auto}"
MODEL_PATH="${2:-}"
TEST_CSV="${3:-datasets/test_public.csv}"
DATA_DIR="${4:-datasets/}"
OUTPUT="${5:-submission.csv}"

# ---------- auto-detect best available model ----------
if [ "$MODEL_TYPE" = "auto" ]; then
    if [ -f "experiments/ecapa1024_aam/model_best.pt" ]; then
        MODEL_TYPE="pytorch"
        MODEL_PATH="experiments/ecapa1024_aam/model_best.pt"
        echo "[auto] Using fine-tuned PyTorch model"
    elif python -c "import speechbrain" 2>/dev/null; then
        MODEL_TYPE="speechbrain"
        MODEL_PATH="speechbrain/spkrec-ecapa-voxceleb"
        echo "[auto] Using SpeechBrain pretrained model"
    elif python -c "import wespeaker" 2>/dev/null; then
        MODEL_TYPE="wespeaker"
        MODEL_PATH="english"
        echo "[auto] Using WeSpeaker pretrained model"
    else
        MODEL_TYPE="onnx"
        MODEL_PATH="datasets/baseline.onnx"
        echo "[auto] Falling back to baseline ONNX"
    fi
fi

echo "========================================"
echo " model_type : $MODEL_TYPE"
echo " model_path : $MODEL_PATH"
echo " test_csv   : $TEST_CSV"
echo " data_dir   : $DATA_DIR"
echo " output     : $OUTPUT"
echo "========================================"

# Build base command
CMD="python inference.py \
    --model_type  $MODEL_TYPE \
    --model_path  \"$MODEL_PATH\" \
    --test_csv    $TEST_CSV \
    --data_dir    $DATA_DIR \
    --output      $OUTPUT \
    --multi_chunk \
    --chunk_seconds 4.0 \
    --chunk_stride  2.0 \
    --mean_sub \
    --batch_size 64 \
    --topk 10"

if [ "$MODEL_TYPE" = "pytorch" ]; then
    CMD="$CMD --config configs/train_augmented.json"
fi

echo "[run] $CMD"
eval "$CMD"

echo ""
echo "[done] submission saved to: $OUTPUT"
