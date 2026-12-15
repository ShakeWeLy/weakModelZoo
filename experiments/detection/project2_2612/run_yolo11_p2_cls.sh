#!/usr/bin/env bash
# P2 单头 cls_low 专项消融队列（均基于 yolo11s_official_p2_lite5，默认仅跑 seed42）：
#   1. yolo11s_official_p2_lite5_clsgain : loss.cls = 2.0 (4x)
#   2. yolo11s_official_p2_lite5_vfl     : Varifocal Loss (alpha=0.75, gamma=2.0) + cls=2.0
#   3. yolo11s_official_p2_lite5_cv3w128 : Detect/cv3 最小通道放宽至 128
#   4. yolo11s_official_p2_lite5_m50     : mosaic_prob=0.5, close_mosaic=20
#   5. yolo11s_official_p2_lite5_clsplus : 组合版 (vfl + cls=2.0 + cv3w128 + m50)
#
# 训练后会自动执行 eval / feature / cost / head / fn (analyze_fn.py) 全链路归因，可直接对比 cls_low (167) 下降情况。
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_yolo11_p2_cls.sh --fast
#   SEEDS="42 43 44" bash experiments/detection/project2_2612/run_yolo11_p2_cls.sh
#   MODEL_PREFIX=yolo11s_official_p2_lite5_vfl bash experiments/detection/project2_2612/run_yolo11_p2_cls.sh --fast
#   MODEL_PREFIXES="yolo11s_official_p2_lite5_vfl yolo11s_official_p2_lite5_clsplus" bash experiments/detection/project2_2612/run_yolo11_p2_cls.sh --fast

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
  read -r -a PREFIX_LIST <<< "${MODEL_PREFIXES:-yolo11s_official_p2_lite5_clsgain yolo11s_official_p2_lite5_vfl yolo11s_official_p2_lite5_cv3w128 yolo11s_official_p2_lite5_m50 yolo11s_official_p2_lite5_clsplus}"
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

echo "${PREFIX_LIST[*]} (seeds: ${SEED_LIST[*]}) cls 消融队列完成。"
