#!/usr/bin/env bash
# ctx 系列衍生消融 + 全量收尾队列：
#   Stage 1 (~2.8h)：3 组 ctx 衍生 --fast (seed42) 消融
#     - ctx_dec  : 解耦 alpha_ring(中心-环绕差分) + alpha_strip(独立条带系数)
#     - ctx_dual : cv3 两层双级递进视野 (cv3[0] d=2, cv3[1] d=3 + 1x7/7x1)
#     - ctx_ca   : MSContextDW + cv3 专用 Coordinate Attention
#   Stage 2 (~4.1h)：全量收尾
#     - yolo11s_official_p2_lite5_clsgain_nwd_seed44     : 补齐 clsgain_nwd 100% 三 seed 主表
#     - yolo11s_official_p2_lite5_clsgain_nwd_ctx_seed42 : 验证 ctx 在 100% 全量数据能否降 FP 反超基线
#
# 用法（仓库根目录）：
#   nohup bash experiments/detection/project2_2612/run_yolo11_ctx_day.sh > train_ctx_day.log 2>&1 &
#   SKIP_FULL=1 bash experiments/detection/project2_2612/run_yolo11_ctx_day.sh   # 只跑 Stage1 3组 --fast
#   SKIP_FAST=1 bash experiments/detection/project2_2612/run_yolo11_ctx_day.sh   # 只跑 Stage2 2组全量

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

DEFAULT_FAST_PREFIXES="yolo11s_official_p2_lite5_clsgain_nwd_ctx_dec yolo11s_official_p2_lite5_clsgain_nwd_ctx_dual yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca"
read -r -a FAST_PREFIX_LIST <<< "${FAST_PREFIXES:-$DEFAULT_FAST_PREFIXES}"
read -r -a FAST_SEED_LIST <<< "${FAST_SEEDS:-42}"
DEFAULT_FULL_MODELS="yolo11s_official_p2_lite5_clsgain_nwd_seed44 yolo11s_official_p2_lite5_clsgain_nwd_ctx_seed42"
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

echo "ctx 衍生消融与全量收尾队列完成。"
