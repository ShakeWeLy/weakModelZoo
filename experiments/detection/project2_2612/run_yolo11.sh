#!/usr/bin/env bash
# YOLO11s 消融三 seed 训练队列，默认依次执行 PConv 与 RepConv 两组消融：
#   yolo11s_official_pconv   (seed42/43/44)
#   yolo11s_official_repconv (seed42/43/44)
# 可通过 MODEL_PREFIX=<prefix> 只跑单组，或 MODEL_PREFIXES="..." 自定义多组。
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_yolo11.sh
#   bash experiments/detection/project2_2612/run_yolo11.sh --fast                  # 快速初筛（每轮随机 20% train batch + 全量 val）
#   bash experiments/detection/project2_2612/run_yolo11.sh --fast --train-fraction 0.1 --epochs 150
#   MODEL_PREFIX=yolo11s_official_pconv bash experiments/detection/project2_2612/run_yolo11.sh --fast
#   MODEL_PREFIX=yolo11s_official_repconv bash experiments/detection/project2_2612/run_yolo11.sh --fast
#   MODEL_PREFIX=yolo11s_official bash experiments/detection/project2_2612/run_yolo11.sh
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

if [[ -n "${MODEL_PREFIX:-}" ]]; then
  PREFIX_LIST=("$MODEL_PREFIX")
else
  read -r -a PREFIX_LIST <<< "${MODEL_PREFIXES:-yolo11s_official_pconv yolo11s_official_repconv}"
fi

MODELS=()
for prefix in "${PREFIX_LIST[@]}"; do
  MODELS+=("${prefix}_seed42" "${prefix}_seed43" "${prefix}_seed44")
done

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

echo "${PREFIX_LIST[*]} 三 seed 训练队列完成。"
