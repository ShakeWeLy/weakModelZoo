#!/usr/bin/env bash
# P2 单头小目标夜间消融队列（均基于 yolo11s_official_p2_lite5，默认仅跑 seed42）：
#   1. yolo11s_official_p2_lite5_clsgain : loss.cls = 2.0 (4x)
#   2. yolo11s_official_p2_lite5_vfl     : Varifocal Loss (alpha=0.75, gamma=2.0) + cls=2.0
#   3. yolo11s_official_p2_lite5_cv3w128 : Detect/cv3 最小通道放宽至 128
#   4. yolo11s_official_p2_lite5_m50     : mosaic_prob=0.5, close_mosaic=20
#   5. yolo11s_official_p2_lite5_m0      : mosaic_prob=0.0 (关闭 Mosaic 缩图，保住 4-6px 目标)
#   6. yolo11s_official_p2_lite5_nwd     : TAL + Box Loss 混合 NWD (w=0.5, C=12.0, 推理零开销)
#   7. yolo11s_official_p2_lite5_nwd_vfl : NWD + VFL + cls=2.0 (纯训练配方升级，推理同速同体积)
#   8. yolo11s_official_p2_lite5_clsplus : VFL + cls=2.0 + cv3w128 + m50
#   9. yolo11s_official_p2_lite5_allin   : NWD + VFL + cls=2.0 + cv3w128 + m50
#
# 可选：传入 INCLUDE_OFFICIAL_FULL=1 可在队列末尾追加全量 100% 数据的 yolo11s_official 基线（不含 --fast）。
# 训练后会自动执行 eval / feature / cost / head / fn (analyze_fn.py) 全链路归因。
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_yolo11_p2_cls.sh --fast
#   INCLUDE_OFFICIAL_FULL=1 bash experiments/detection/project2_2612/run_yolo11_p2_cls.sh --fast
#   SEEDS="42 43 44" MODEL_PREFIX=yolo11s_official_p2_lite5_nwd_vfl bash experiments/detection/project2_2612/run_yolo11_p2_cls.sh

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

DEFAULT_PREFIXES="yolo11s_official_p2_lite5_clsgain yolo11s_official_p2_lite5_vfl yolo11s_official_p2_lite5_cv3w128 yolo11s_official_p2_lite5_m50 yolo11s_official_p2_lite5_m0 yolo11s_official_p2_lite5_nwd yolo11s_official_p2_lite5_nwd_vfl yolo11s_official_p2_lite5_clsplus yolo11s_official_p2_lite5_allin"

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

if [[ "${INCLUDE_OFFICIAL_FULL:-0}" == "1" ]]; then
  for seed in "${SEED_LIST[@]}"; do
    base_model="yolo11s_official_seed${seed}"
    echo "========================================"
    echo "[$(date '+%F %T')] start full-data baseline: $base_model"
    echo "data: $DATA_DIR"
    echo "========================================"

    "$PYTHON_BIN" experiments/detection/project2_2612/train.py \
      -m "$base_model" \
      "${EXTRA_ARGS[@]}"

    echo "[$(date '+%F %T')] done full-data baseline: $base_model"
    echo
  done
fi

echo "${PREFIX_LIST[*]} (seeds: ${SEED_LIST[*]}) 消融队列完成。"
