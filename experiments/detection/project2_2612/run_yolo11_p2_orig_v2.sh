#!/usr/bin/env bash
# P2 修正版原创结构消融队列（V2：基于 clsgain_nwd，剔除 MotionBlur，对比 Post-LCE 与 Detached-TaskInteract）：
#   1. yolo11s_official_p2_lite5_clsgain_nwd_lce_v2    : 融合后 PostContrastEnhance (p2_lce="post", 无通道崩塌)
#   2. yolo11s_official_p2_lite5_clsgain_nwd_ti_v2     : 单向梯度分离 TaskInteractBlock (task_interact="detach")
#   3. yolo11s_official_p2_lite5_clsgain_nwd_lce_ti_v2 : 结构双修正组合 (Post-LCE + Detached-TaskInteract)
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_yolo11_p2_orig_v2.sh --fast
#   SEEDS="42 43 44" bash experiments/detection/project2_2612/run_yolo11_p2_orig_v2.sh
#   MODEL_PREFIX=yolo11s_official_p2_lite5_clsgain_nwd_lce_v2 bash experiments/detection/project2_2612/run_yolo11_p2_orig_v2.sh --fast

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

DEFAULT_PREFIXES="yolo11s_official_p2_lite5_clsgain_nwd_lce_v2 yolo11s_official_p2_lite5_clsgain_nwd_ti_v2 yolo11s_official_p2_lite5_clsgain_nwd_lce_ti_v2"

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

echo "${PREFIX_LIST[*]} (seeds: ${SEED_LIST[*]}) 修正版消融队列完成。"
