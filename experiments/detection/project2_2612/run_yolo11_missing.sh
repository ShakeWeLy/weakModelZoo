#!/usr/bin/env bash
# 补齐当前缺失全量实验队列（默认共 3 个 100% 全量模型，约 6.2 小时）：
#   Stage 1 (~4.1h)：补齐 cv3w128 的 3-seed（已有 seed42=94.20）
#     1. yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed43
#     2. yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed44
#   Stage 2 (~2.1h)：验证两大最有效改进叠加（cv3w128 + MSContext+CoordAtt）
#     3. yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ctx_ca_seed42
#   Stage 3 (可选，默认跳过)：如需补齐官方基线 seed43/44 3-seed，设 INCLUDE_OFFICIAL=1
#     4. yolo11s_official_seed43
#     5. yolo11s_official_seed44
#
# 用法（仓库根目录）：
#   nohup bash experiments/detection/project2_2612/run_yolo11_missing.sh > train_missing.log 2>&1 &
#   SKIP_COMBO=1 bash experiments/detection/project2_2612/run_yolo11_missing.sh      # 只补 cv3w128 seed43/44
#   SKIP_CV3W128=1 bash experiments/detection/project2_2612/run_yolo11_missing.sh    # 只跑 cv3w128+ctx_ca
#   INCLUDE_OFFICIAL=1 bash experiments/detection/project2_2612/run_yolo11_missing.sh # 顺便补齐 official seed43/44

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

DEFAULT_CV3W128_MODELS="yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed43 yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed44"
DEFAULT_COMBO_MODELS="yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ctx_ca_seed42"
DEFAULT_OFFICIAL_MODELS="yolo11s_official_seed43 yolo11s_official_seed44"

read -r -a CV3W128_LIST <<< "${CV3W128_MODELS:-$DEFAULT_CV3W128_MODELS}"
read -r -a COMBO_LIST <<< "${COMBO_MODELS:-$DEFAULT_COMBO_MODELS}"
read -r -a OFFICIAL_LIST <<< "${OFFICIAL_MODELS:-$DEFAULT_OFFICIAL_MODELS}"

run_full_list() {
  local stage_name="$1"
  local list_name="$2"
  shift 2
  eval "local -a models=(\"\${${list_name}[@]}\")"
  for model in "${models[@]}"; do
    echo "========================================"
    echo "[$(date '+%F %T')] [$stage_name] start: $model"
    echo "========================================"
    "$PYTHON_BIN" experiments/detection/project2_2612/train.py \
      -m "$model" \
      "${BASE_ARGS[@]}" \
      "$@"
    echo "[$(date '+%F %T')] [$stage_name] done: $model"
    echo
  done
}

if [[ "${SKIP_CV3W128:-0}" != "1" ]]; then
  run_full_list "Stage1 cv3w128 3-seed" CV3W128_LIST "$@"
fi

if [[ "${SKIP_COMBO:-0}" != "1" ]]; then
  run_full_list "Stage2 cv3w128+ctx_ca" COMBO_LIST "$@"
fi

if [[ "${INCLUDE_OFFICIAL:-0}" == "1" ]]; then
  run_full_list "Stage3 official 3-seed" OFFICIAL_LIST "$@"
fi

echo "补全队列完成。"
