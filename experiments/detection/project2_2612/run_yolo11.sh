#!/usr/bin/env bash
# YOLO11s 三 seed 训练，默认执行 official 对齐版配置 yolo11s_official（可通过 MODEL_PREFIX=yolo11s 切回原基线）。
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_yolo11.sh
#   bash experiments/detection/project2_2612/run_yolo11.sh --fast                  # 快速初筛（每轮随机 20% train batch + 全量 val）
#   bash experiments/detection/project2_2612/run_yolo11.sh --fast --train-fraction 0.1 --epochs 150
#   MODEL_PREFIX=yolo11s bash experiments/detection/project2_2612/run_yolo11.sh --fast
#   PYTHON_BIN=/path/to/python DATA_DIR=/path/to/Det_Fly bash experiments/detection/project2_2612/run_yolo11.sh
#   bash experiments/detection/project2_2612/run_yolo11.sh --epochs 100

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
MODEL_PREFIX="${MODEL_PREFIX:-yolo11s_official}"
EXTRA_ARGS=(--set "dataset.data_dir=$DATA_DIR")

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    EXTRA_ARGS+=(--set "dataset.num_workers=0")
    ;;
esac

MODELS=("${MODEL_PREFIX}_seed42" "${MODEL_PREFIX}_seed43" "${MODEL_PREFIX}_seed44")

for model in "${MODELS[@]}"; do
  echo "========================================"
  echo "[$(date '+%F %T')] start: $model"
  echo "data: $DATA_DIR"
  echo "========================================"

  "$PYTHON_BIN" experiments/detection/project2_2612/train.py \
    -m "$model" \
    "${EXTRA_ARGS[@]}" \
    "$@"

  echo "[$(date '+%F %T')] done: $model"
  echo
done

echo "${MODEL_PREFIX} 三 seed 训练队列完成。"
