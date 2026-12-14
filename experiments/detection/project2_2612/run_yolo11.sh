#!/usr/bin/env bash
# 普通 YOLO11s 三 seed 训练，默认复用 project2_2611 / YOLOv5 的 Det_Fly 数据集。
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_yolo11.sh
#   bash experiments/detection/project2_2612/run_yolo11.sh --fast                  # 快速初筛（每轮随机 20% train batch + 全量 val）
#   bash experiments/detection/project2_2612/run_yolo11.sh --fast --train-fraction 0.1 --epochs 150
#   MODEL_PREFIX=yolo11s_dwhead bash experiments/detection/project2_2612/run_yolo11.sh --fast
#   PYTHON_BIN=/path/to/python DATA_DIR=/path/to/Det_Fly bash experiments/detection/project2_2612/run_yolo11.sh
#   bash experiments/detection/project2_2612/run_yolo11.sh --epochs 100

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
MODEL_PREFIX="${MODEL_PREFIX:-yolo11s}"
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

echo "YOLO11s 三 seed 训练队列完成。"
