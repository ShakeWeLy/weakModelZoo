#!/usr/bin/env bash
# YOLO11s 裁剪冗余头 + P2->P3 (SPD-Conv) 消融训练队列：
#   默认运行 yolo11s_official_p3_p2 (仅留 P3 头 + P2->P3 SPD-Conv 融合) 三 seed；
#   可通过 MODEL_PREFIX=yolo11s_official_p34_p2 切换至保留 P3+P4 版，
#   或 MODEL_PREFIXES="yolo11s_official_p3_p2 yolo11s_official_p34_p2" 依次跑两组。
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_yolo11_p3_p2.sh --fast
#   bash experiments/detection/project2_2612/run_yolo11_p3_p2.sh
#   MODEL_PREFIX=yolo11s_official_p34_p2 bash experiments/detection/project2_2612/run_yolo11_p3_p2.sh --fast
#   MODEL_PREFIXES="yolo11s_official_p3_p2 yolo11s_official_p34_p2" bash experiments/detection/project2_2612/run_yolo11_p3_p2.sh --fast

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
  read -r -a PREFIX_LIST <<< "${MODEL_PREFIXES:-yolo11s_official_p3_p2}"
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
