#!/usr/bin/env bash
# P2 原创结构与光度/模糊消融队列（均基于当前冠军 yolo11s_official_p2_lite5_clsgain_nwd，默认仅跑 seed42）：
#   1. yolo11s_official_p2_lite5_clsgain_nwd_lce    : 仅加 P2 局部中心-邻域对比增强 (LocalContrastEnhance)
#   2. yolo11s_official_p2_lite5_clsgain_nwd_ti     : 仅加 Box->Cls 轻量任务交互对齐头 (TaskInteractBlock)
#   3. yolo11s_official_p2_lite5_clsgain_nwd_aug    : 仅加 HSV 光度抖动 + 随机方向运动模糊 (推理零开销)
#   4. yolo11s_official_p2_lite5_clsgain_nwd_lce_ti : 结构双原创组合 (LCE + TaskInteract)
#   5. yolo11s_official_p2_lite5_clsgain_nwd_pro    : 完整组合 (LCE + TaskInteract + HSV/MotionBlur)
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_yolo11_p2_orig.sh --fast
#   SEEDS="42 43 44" bash experiments/detection/project2_2612/run_yolo11_p2_orig.sh
#   MODEL_PREFIX=yolo11s_official_p2_lite5_clsgain_nwd_lce bash experiments/detection/project2_2612/run_yolo11_p2_orig.sh --fast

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

DEFAULT_PREFIXES="yolo11s_official_p2_lite5_clsgain_nwd_lce yolo11s_official_p2_lite5_clsgain_nwd_ti yolo11s_official_p2_lite5_clsgain_nwd_aug yolo11s_official_p2_lite5_clsgain_nwd_lce_ti yolo11s_official_p2_lite5_clsgain_nwd_pro"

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

echo "${PREFIX_LIST[*]} (seeds: ${SEED_LIST[*]}) 原创模块消融队列完成。"
