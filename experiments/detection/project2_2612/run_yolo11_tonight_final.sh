#!/usr/bin/env bash
# 收官通宵队列（总计约 8.9 小时）：
#   Stage 1 (~6.2h)：3 组 100% 全量定稿与验证
#     1. yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed43    (补齐 ctx_ca 3-seed)
#     2. yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed44    (补齐 ctx_ca 3-seed)
#     3. yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42   (验证 p2_lite5 + cls2.0 + NWD + cv3w128 全量表现)
#   Stage 2 (~2.7h)：clsgain 超参敏感度曲线 --fast (seed42)，配合已有 0.5(nwd) 与 2.0(clsgain_nwd) 凑齐 0.5/1.0/2.0/3.0/4.0
#     4. yolo11s_official_p2_lite5_cls10_nwd_seed42 --fast      (cls=1.0)
#     5. yolo11s_official_p2_lite5_cls30_nwd_seed42 --fast      (cls=3.0)
#     6. yolo11s_official_p2_lite5_cls40_nwd_seed42 --fast      (cls=4.0)
#
# 用法（仓库根目录）：
#   nohup bash experiments/detection/project2_2612/run_yolo11_tonight_final.sh > train_tonight_final.log 2>&1 &
#   SKIP_SWEEP=1 bash experiments/detection/project2_2612/run_yolo11_tonight_final.sh  # 只跑 3 组全量
#   SKIP_FULL=1  bash experiments/detection/project2_2612/run_yolo11_tonight_final.sh  # 只跑 3 组 --fast 敏感度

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

DEFAULT_FULL_MODELS="yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed43 yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed44 yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42"
DEFAULT_SWEEP_MODELS="yolo11s_official_p2_lite5_cls10_nwd_seed42 yolo11s_official_p2_lite5_cls30_nwd_seed42 yolo11s_official_p2_lite5_cls40_nwd_seed42"

read -r -a FULL_LIST <<< "${FULL_MODELS:-$DEFAULT_FULL_MODELS}"
read -r -a SWEEP_LIST <<< "${SWEEP_MODELS:-$DEFAULT_SWEEP_MODELS}"

if [[ "${SKIP_FULL:-0}" != "1" ]]; then
  for model in "${FULL_LIST[@]}"; do
    echo "========================================"
    echo "[$(date '+%F %T')] [Stage1 100% full] start: $model"
    echo "========================================"
    "$PYTHON_BIN" experiments/detection/project2_2612/train.py \
      -m "$model" \
      "${BASE_ARGS[@]}" \
      "$@"
    echo "[$(date '+%F %T')] [Stage1 100% full] done: $model"
    echo
  done
fi

if [[ "${SKIP_SWEEP:-0}" != "1" ]]; then
  for model in "${SWEEP_LIST[@]}"; do
    echo "========================================"
    echo "[$(date '+%F %T')] [Stage2 --fast sweep] start: $model"
    echo "========================================"
    "$PYTHON_BIN" experiments/detection/project2_2612/train.py \
      -m "$model" \
      --fast \
      "${BASE_ARGS[@]}" \
      "$@"
    echo "[$(date '+%F %T')] [Stage2 --fast sweep] done: $model"
    echo
  done
fi

echo "收官队列（全量 + clsgain 敏感度曲线）完成。"
