#!/usr/bin/env bash
# 干净无 VFL 组合消融队列（均保留 BCE + Mosaic=1.0，基于 yolo11s_official_p2_lite5，默认仅跑 seed42）：
#   1. yolo11s_official_p2_lite5_clsgain_nwd         : BCE cls=2.0 + NWD(w=0.5, C=12.0)（推理零增耗）
#   2. yolo11s_official_p2_lite5_clsgain_nwd_cv3w128 : BCE cls=2.0 + NWD(w=0.5, C=12.0) + cv3_min_ch=128
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_yolo11_p2_clean.sh --fast
#   bash experiments/detection/project2_2612/run_yolo11_p2_clean.sh
#   SEEDS="42 43 44" bash experiments/detection/project2_2612/run_yolo11_p2_clean.sh
#   MODEL_PREFIX=yolo11s_official_p2_lite5_clsgain_nwd bash experiments/detection/project2_2612/run_yolo11_p2_clean.sh --fast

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

DEFAULT_PREFIXES="yolo11s_official_p2_lite5_clsgain_nwd yolo11s_official_p2_lite5_clsgain_nwd_cv3w128"

if [[ -n "${MODEL_PREFIX:-}" ]]; then
  PREFIX_LIST=("$MODEL_PREFIX")
else
  read -r -a PREFIX_LIST <<< "${MODEL_PREFIXES:-$DEFAULT_PREFIXES}"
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

echo "${PREFIX_LIST[*]} (seeds: ${SEED_LIST[*]}) 干净组合消融队列完成。"
