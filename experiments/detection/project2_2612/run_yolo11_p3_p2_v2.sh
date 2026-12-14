#!/usr/bin/env bash
# YOLO11s P3-only + P2->P3 轻量化消融训练队列：
#   默认依次运行三组：
#     1) yolo11s_official_p3_p2_pconv    (P3+P2 + PConv/FasterNet 块)
#     2) yolo11s_official_p3_p2_repconv  (P3+P2 + RepConv 重参数化)
#     3) yolo11s_official_p3_p2_lite5    (P3+P2 + Stage5 轻量化: stage5_scale=0.5, stage5_c3k=false)
#   另提供叠加组合配置：yolo11s_official_p3_p2_lite5_pconv / yolo11s_official_p3_p2_lite5_repconv
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_yolo11_p3_p2_v2.sh --fast
#   SEEDS="42" bash experiments/detection/project2_2612/run_yolo11_p3_p2_v2.sh --fast     # 先单 seed 快筛
#   MODEL_PREFIX=yolo11s_official_p3_p2_lite5 bash experiments/detection/project2_2612/run_yolo11_p3_p2_v2.sh --fast
#   MODEL_PREFIXES="yolo11s_official_p3_p2_lite5_pconv yolo11s_official_p3_p2_lite5_repconv" \
#     bash experiments/detection/project2_2612/run_yolo11_p3_p2_v2.sh --fast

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
  read -r -a PREFIX_LIST <<< "${MODEL_PREFIXES:-yolo11s_official_p3_p2_pconv yolo11s_official_p3_p2_repconv yolo11s_official_p3_p2_lite5}"
fi

read -r -a SEED_LIST <<< "${SEEDS:-42 43 44}"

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
