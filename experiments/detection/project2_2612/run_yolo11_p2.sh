#!/usr/bin/env bash
# YOLO11s official + Lite-Stage5 真 P2 (160x160, stride=4) 检测头消融训练队列：
#   默认运行 yolo11s_official_p23_lite5 (P2+P3 双头) 与 yolo11s_official_p2_lite5 (纯 P2 单头)，默认仅跑 seed42 方便快速验证；
#   完整三 seed 只需传入 SEEDS="42 43 44"。
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_yolo11_p2.sh --fast
#   bash experiments/detection/project2_2612/run_yolo11_p2.sh
#   SEEDS="42 43 44" bash experiments/detection/project2_2612/run_yolo11_p2.sh
#   MODEL_PREFIX=yolo11s_official_p23_lite5 bash experiments/detection/project2_2612/run_yolo11_p2.sh --fast
#   MODEL_PREFIX=yolo11s_official_p2_lite5 bash experiments/detection/project2_2612/run_yolo11_p2.sh --fast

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
  read -r -a PREFIX_LIST <<< "${MODEL_PREFIXES:-yolo11s_official_p23_lite5 yolo11s_official_p2_lite5}"
fi

read -r -a SEED_LIST <<< "${SEEDS:-42}"

MODELS=()
for prefix in "${PREFIX_LIST[@]}"; do
  for seed in "${SEED_LIST[@]}"; do
    MODELS+=("${prefix}_seed${seed}")
  done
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

echo "${PREFIX_LIST[*]} (seeds: ${SEED_LIST[*]}) 训练队列完成。"
