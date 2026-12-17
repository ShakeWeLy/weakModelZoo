#!/usr/bin/env bash
# 注意力对比 (--fast) + 全量主表对比一键串行队列：
#   Stage 1 (~1.9h)：2 组新 --fast (seed42) 注意力对照
#     - ctx_simam : MSContextDW + SimAM (无参 3D 能量注意力)
#     - ca        : 仅 CoordAtt (拆解单独坐标注意力贡献)
#   Stage 2 (~8.4h)：100% 全量定稿队列（clsgain_nwd 3-seed 已齐，补跑 ctx 与 ctx_ca 全量）
#     - yolo11s_official_p2_lite5_clsgain_nwd_ctx_seed42
#     - yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed42
#     - yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed43
#     - yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed44
#
# 用法（仓库根目录）：
#   nohup bash experiments/detection/project2_2612/run_yolo11_attn_full.sh > train_attn_full.log 2>&1 &
#   FULL_MODELS="yolo11s_official_p2_lite5_clsgain_nwd_ctx_seed42 yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed42" bash experiments/detection/project2_2612/run_yolo11_attn_full.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
BASE_ARGS=(--set "dataset.data_dir=$DATA_DIR")

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    BASE_ARGS+=(--set "dataset.num_workers=0")
    ;;
esac

DEFAULT_FAST_PREFIXES="yolo11s_official_p2_lite5_clsgain_nwd_ctx_simam yolo11s_official_p2_lite5_clsgain_nwd_ca"
read -r -a FAST_PREFIX_LIST <<< "${FAST_PREFIXES:-$DEFAULT_FAST_PREFIXES}"
read -r -a FAST_SEED_LIST <<< "${FAST_SEEDS:-42}"
DEFAULT_FULL_MODELS="yolo11s_official_p2_lite5_clsgain_nwd_ctx_seed42 yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed42 yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed43 yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed44"
read -r -a FULL_MODEL_LIST <<< "${FULL_MODELS:-$DEFAULT_FULL_MODELS}"

if [[ "${SKIP_FAST:-0}" != "1" ]]; then
  for prefix in "${FAST_PREFIX_LIST[@]}"; do
    for seed in "${FAST_SEED_LIST[@]}"; do
      model="${prefix}_seed${seed}"
      echo "========================================"
      echo "[$(date '+%F %T')] [Stage1 --fast] start: $model"
      echo "========================================"
      "$PYTHON_BIN" experiments/detection/project2_2612/train.py \
        -m "$model" \
        --fast \
        "${BASE_ARGS[@]}" \
        "$@"
      echo "[$(date '+%F %T')] [Stage1 --fast] done: $model"
      echo
    done
  done
fi

if [[ "${SKIP_FULL:-0}" != "1" ]]; then
  for model in "${FULL_MODEL_LIST[@]}"; do
    echo "========================================"
    echo "[$(date '+%F %T')] [Stage2 100% full] start: $model"
    echo "========================================"
    "$PYTHON_BIN" experiments/detection/project2_2612/train.py \
      -m "$model" \
      "${BASE_ARGS[@]}" \
      "$@"
    echo "[$(date '+%F %T')] [Stage2 100% full] done: $model"
    echo
  done
fi

echo "注意力对比与全量队列完成。"
