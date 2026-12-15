#!/usr/bin/env bash
# 对指定 run（或多个 run）执行特征冗余分析 (analyze_features.py)、模块耗时分析 (analyze_cost.py) 与检测头归因分析 (analyze_heads.py)。
#
# 用法（仓库根目录）：
#   bash experiments/detection/project2_2612/run_analysis.sh experiments/detection/project2_2612/runs/YOLO11/<run-name>
#   bash experiments/detection/project2_2612/run_analysis.sh --device cuda <run1> <run2>
#   bash experiments/detection/project2_2612/run_analysis.sh --no-features <run>
#   bash experiments/detection/project2_2612/run_analysis.sh --no-cost <run>
#   bash experiments/detection/project2_2612/run_analysis.sh --no-heads <run>
#   RUN_FEATURES=1 RUN_COST=1 RUN_HEADS=1 DEVICE=cuda bash experiments/detection/project2_2612/run_analysis.sh <run>

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_FEATURES="${RUN_FEATURES:-1}"
RUN_COST="${RUN_COST:-1}"
RUN_HEADS="${RUN_HEADS:-1}"
DEVICE="${DEVICE:-cuda}"
CHECKPOINT="${CHECKPOINT:-best}"
SPLIT="${SPLIT:-val,test}"
MAX_IMAGES="${MAX_IMAGES:-64}"
ANALYSIS_SEED="${ANALYSIS_SEED:-42}"
BATCH_SIZE="${BATCH_SIZE:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-3}"
ITERATIONS="${ITERATIONS:-10}"

usage() {
  cat <<'EOF'
用法:
  bash experiments/detection/project2_2612/run_analysis.sh [选项] <run_dir>...

选项:
  --device <cuda|cpu>       计算设备，默认 cuda（无 CUDA 时脚本自动回退 cpu）
  --checkpoint <best|last>  权重类型，默认 best
  --split <val|test|train>  特征分析使用的数据 split，默认 val
  --max-images <N>          特征分析最多采样图片数，默认 64
  --batch-size <N>          耗时分析 batch size，默认 1
  --no-features             关闭特征冗余分析 (analyze_features.py)
  --no-cost                 关闭模块耗时与复杂度分析 (analyze_cost.py)
  --no-heads                关闭检测头与小目标归因分析 (analyze_heads.py)
  -h, --help                显示帮助
EOF
}

RUN_DIRS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --split)
      SPLIT="$2"
      shift 2
      ;;
    --max-images)
      MAX_IMAGES="$2"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --no-features)
      RUN_FEATURES=0
      shift
      ;;
    --no-cost)
      RUN_COST=0
      shift
      ;;
    --no-heads)
      RUN_HEADS=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      RUN_DIRS+=("$1")
      shift
      ;;
  esac
done

if [[ ${#RUN_DIRS[@]} -eq 0 ]]; then
  echo "[error] 请至少传入一个 run_dir。" >&2
  usage >&2
  exit 1
fi

for run_dir in "${RUN_DIRS[@]}"; do
  echo "========================================"
  echo "[$(date '+%F %T')] analyze: $run_dir"
  echo "device=$DEVICE | checkpoint=$CHECKPOINT | features=$RUN_FEATURES | cost=$RUN_COST | heads=$RUN_HEADS"
  echo "========================================"

  if [[ "$RUN_FEATURES" == "1" ]]; then
    IFS=',' read -r -a SPLIT_LIST <<< "$SPLIT"
    for sp in "${SPLIT_LIST[@]}"; do
      sp="${sp//[[:space:]]/}"
      [[ -z "$sp" ]] && continue
      "$PYTHON_BIN" experiments/detection/project2_2612/analyze_features.py \
        "$run_dir" \
        --checkpoint "$CHECKPOINT" \
        --split "$sp" \
        --max-images "$MAX_IMAGES" \
        --seed "$ANALYSIS_SEED" \
        --device "$DEVICE"
    done
  else
    echo "[skip] analyze_features.py (RUN_FEATURES=$RUN_FEATURES)"
  fi

  if [[ "$RUN_COST" == "1" ]]; then
    "$PYTHON_BIN" experiments/detection/project2_2612/analyze_cost.py \
      "$run_dir" \
      --checkpoint "$CHECKPOINT" \
      --batch-size "$BATCH_SIZE" \
      --device "$DEVICE" \
      --runs "$RUNS" \
      --warmup "$WARMUP" \
      --iterations "$ITERATIONS"
  else
    echo "[skip] analyze_cost.py (RUN_COST=$RUN_COST)"
  fi

  if [[ "$RUN_HEADS" == "1" ]]; then
    IFS=',' read -r -a HEAD_SPLIT_LIST <<< "$SPLIT"
    for sp in "${HEAD_SPLIT_LIST[@]}"; do
      sp="${sp//[[:space:]]/}"
      [[ -z "$sp" ]] && continue
      "$PYTHON_BIN" experiments/detection/project2_2612/analyze_heads.py \
        "$run_dir" \
        --checkpoint "$CHECKPOINT" \
        --split "$sp" \
        --vis-seed "$ANALYSIS_SEED" \
        --device "$DEVICE"
    done
  else
    echo "[skip] analyze_heads.py (RUN_HEADS=$RUN_HEADS)"
  fi

  echo "[$(date '+%F %T')] done: $run_dir"
  echo
done

echo "全部特征与复杂度分析完成。"
