#!/usr/bin/env bash
# Part II Step 2 补跑对照：cv3w128_ultra_tiny 同构通道（0.777M）纯随机初始化从头训练 vs Taylor1 剪枝微调。
#
# 结果写入：experiments/detection/project2_2612/prunes/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch/
# 日志写入：同模型目录下 run_<时间戳>.log 与 latest.log
#
# 默认先跑 100ep（标准从头训预算），如希望同步验证总算力等价的 150ep (100+50) 对照，可设置 ALSO_150EP=1：
#   EXPORT_AFTER=1 nohup bash experiments/detection/project2_2612/run_part2_step2_scratch.sh > /dev/null 2>&1 &
#   ALSO_150EP=1 EXPORT_AFTER=1 nohup bash experiments/detection/project2_2612/run_part2_step2_scratch.sh > /dev/null 2>&1 &

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
PRUNES_ROOT="$ROOT/$PROJ/prunes"
MODEL_CFG="${MODEL_CFG:-yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch_seed42}"
MODEL_GROUP="YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch"
MODEL_DIR="$PRUNES_ROOT/$MODEL_GROUP"
mkdir -p "$MODEL_DIR"

TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="$MODEL_DIR/run_${TS}.log"
LATEST_LOG="$MODEL_DIR/latest.log"
exec > >(tee -a "$LOG_FILE") 2>&1
ln -sfn "run_${TS}.log" "$LATEST_LOG" 2>/dev/null || cp "$LOG_FILE" "$LATEST_LOG"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$HOME/envs/train_/bin/python" ]]; then
    PYTHON_BIN="$HOME/envs/train_/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi
if [[ -z "${ORT_PYTHON:-}" ]]; then
  if [[ -x "$HOME/envs/ort_verify/bin/python" ]]; then
    ORT_PYTHON="$HOME/envs/ort_verify/bin/python"
  else
    ORT_PYTHON="$PYTHON_BIN"
  fi
fi

DATA_DIR="${DATA_DIR:-data/Det_Fly}"
EPOCHS="${EPOCHS:-100}"
ALSO_150EP="${ALSO_150EP:-0}"
EXPORT_AFTER="${EXPORT_AFTER:-1}"
EXPORT_ENGINES="${EXPORT_ENGINES:-fp16}"

run_once() {
  local ep="$1"
  local tag_suffix=""
  [[ "$ep" != "100" ]] && tag_suffix="_ep${ep}"
  local before_ts
  before_ts="$(date +%s)"

  echo "============================================================"
  echo "[$(date '+%F %T')] 同构从头训练 ($ep epochs): $MODEL_CFG"
  echo "============================================================"
  local extra_args=()
  [[ -n "$tag_suffix" ]] && extra_args+=(-n "$(date '+%Y-%m-%d')_001_YOLO11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch_seed42${tag_suffix}_V1")

  "$PYTHON_BIN" "$PROJ/train.py" \
    -m "$MODEL_CFG" \
    --epochs "$ep" \
    --set "dataset.data_dir=$DATA_DIR" \
    --set "experiments.runs_dir=$PRUNES_ROOT" \
    "${extra_args[@]}"

  if [[ "$EXPORT_AFTER" == "1" ]]; then
    local latest_run
    latest_run="$("$PYTHON_BIN" - "$MODEL_DIR" "$before_ts" << 'PYEOF'
import sys
from pathlib import Path
d, ts = Path(sys.argv[1]), float(sys.argv[2])
cands = [(p.stat().st_mtime, p.parent) for p in d.glob("*/summary.json") if p.stat().st_mtime >= ts - 5]
if cands:
    cands.sort(key=lambda x: x[0])
    print(str(cands[-1][1]))
PYEOF
)"
    if [[ -n "$latest_run" ]]; then
      echo ">>> 自动导出并压测 TensorRT ($EXPORT_ENGINES): $latest_run"
      "$PYTHON_BIN" "$PROJ/export.py" "$latest_run" --checkpoint best --engines "$EXPORT_ENGINES" --ort-python "$ORT_PYTHON"
      "$PYTHON_BIN" "$PROJ/analyze_export.py" "$latest_run" --checkpoint best --split test --data-dir "$DATA_DIR" --ort-python "$ORT_PYTHON"
    fi
  fi
}

run_once "$EPOCHS"
if [[ "$ALSO_150EP" == "1" ]]; then
  run_once 150
fi

cp "$LOG_FILE" "$LATEST_LOG" 2>/dev/null || true
echo "============================================================"
echo "同构重头训练对照完成: $(date '+%F %T')"
echo "日志: $LOG_FILE"
echo "============================================================"
