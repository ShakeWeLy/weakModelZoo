#!/usr/bin/env bash
# 今晚通宵队列：
#   Stage 1 (~3.7h)：4 组新对症模块 --fast (seed42) 消融
#     - sg     : P3->P2 深层语义门控 (p2_sem_gate=true，压制浅层背景旁瓣)
#     - ctx    : Detect/cv3 多尺度空洞+条带上下文 (cls_context=true，打 cls_low)
#     - sam    : P2 融合后标准 CBAM 空间注意力 (p2_sam=true, kernel=7)
#     - sg_ctx : 语义门控 + 多尺度上下文分类头组合
#   Stage 2 (~6.2h)：冠军简洁基线 clsgain_nwd 100% 全量 3-seed (42 43 44) 主表定稿
#
# 用法（仓库根目录）：
#   nohup bash experiments/detection/project2_2612/run_yolo11_tonight.sh > train_tonight.log 2>&1 &
#   FULL_SEEDS="42 43" bash experiments/detection/project2_2612/run_yolo11_tonight.sh
#   FAST_PREFIXES="yolo11s_official_p2_lite5_clsgain_nwd_sam" FULL_SEEDS="42 43 44" bash experiments/detection/project2_2612/run_yolo11_tonight.sh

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

DEFAULT_FAST_PREFIXES="yolo11s_official_p2_lite5_clsgain_nwd_sg yolo11s_official_p2_lite5_clsgain_nwd_ctx yolo11s_official_p2_lite5_clsgain_nwd_sam yolo11s_official_p2_lite5_clsgain_nwd_sg_ctx"
read -r -a FAST_PREFIX_LIST <<< "${FAST_PREFIXES:-$DEFAULT_FAST_PREFIXES}"
read -r -a FAST_SEED_LIST <<< "${FAST_SEEDS:-42}"
read -r -a FULL_SEED_LIST <<< "${FULL_SEEDS:-42 43 44}"
FULL_PREFIX="${FULL_PREFIX:-yolo11s_official_p2_lite5_clsgain_nwd}"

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
  for seed in "${FULL_SEED_LIST[@]}"; do
    model="${FULL_PREFIX}_seed${seed}"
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

echo "今晚队列执行完成（Stage1 --fast: ${FAST_PREFIX_LIST[*]} | Stage2 full: ${FULL_PREFIX} seeds ${FULL_SEED_LIST[*]}）。"
