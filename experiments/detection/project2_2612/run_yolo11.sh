#!/usr/bin/env bash
# 普通 YOLO11s 训练，默认复用 project2_2611 / YOLOv5 的 Det_Fly 数据集。
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_yolo11.sh
#   PYTHON_BIN=/path/to/python DATA_DIR=/path/to/Det_Fly bash experiments/detection/project2_2612/run_yolo11.sh
#   bash experiments/detection/project2_2612/run_yolo11.sh --epochs 100

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
EXTRA_ARGS=(--set "dataset.data_dir=$DATA_DIR")

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    EXTRA_ARGS+=(--set "dataset.num_workers=0")
    ;;
esac

MODEL="yolo11s"
echo "========================================"
echo "[$(date '+%F %T')] start: $MODEL"
echo "data: $DATA_DIR"
echo "========================================"

"$PYTHON_BIN" experiments/detection/project2_2612/train.py \
  -m "$MODEL" \
  "${EXTRA_ARGS[@]}" \
  "$@"

echo "[$(date '+%F %T')] done: $MODEL"
