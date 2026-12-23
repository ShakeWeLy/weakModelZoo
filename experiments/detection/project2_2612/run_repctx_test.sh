#!/usr/bin/env bash
# RepCtx-W128 单项验证脚本（AELI-YOLO-Base + RepCtxDW 结构重参数化多尺度上下文分类头）：
#   1. 单元测试校验训练态 vs 部署融合态等价误差 < 1e-5、参数量与 ONNX 节点数 == W128 (366)
#   2. 训练 full 100ep (或 FAST=1 快速 20% 采样试水)
#   3. 自动导出 ONNX + TensorRT FP16 并对齐测速（验证融合后 366 节点不掉速！）
#
# 用法（仓库根目录）：
#   # 推荐先跑 FAST=1 快速摸底（约 25 分钟）：
#   FAST=1 nohup bash experiments/detection/project2_2612/run_repctx_test.sh > /dev/null 2>&1 &
#
#   # 全量 100ep + 自动导出 TRT FP16（约 2 小时）：
#   nohup bash experiments/detection/project2_2612/run_repctx_test.sh > /dev/null 2>&1 &
#   tail -f experiments/detection/project2_2612/runs/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_repctx/latest.log

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
MODEL_GROUP="YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_repctx"
CONFIG_NAME="yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_repctx_seed42"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
FAST="${FAST:-0}"
EXPORT_AFTER="${EXPORT_AFTER:-1}"
TS="$(date '+%Y%m%d_%H%M%S')"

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

OUT_DIR="$ROOT/$PROJ/runs/$MODEL_GROUP"
mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/run_${TS}.log"
ln -sfn "run_${TS}.log" "$OUT_DIR/latest.log" 2>/dev/null || true

{
  echo "============================================================"
  echo "RepCtx-W128 验证启动: $(date '+%F %T') | FAST=$FAST | EXPORT_AFTER=$EXPORT_AFTER"
  echo "============================================================"
  if "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
    "$PYTHON_BIN" -m pytest "$PROJ/tests/test_repctx_dw.py" -v
  fi

  BEFORE_TS="$(date +%s)"
  TRAIN_ARGS=(-m "$CONFIG_NAME" --set "dataset.data_dir=\"$DATA_DIR\"")
  [[ "$FAST" == "1" ]] && TRAIN_ARGS+=(--fast)
  "$PYTHON_BIN" "$PROJ/train.py" "${TRAIN_ARGS[@]}"

  LATEST_RUN="$("$PYTHON_BIN" - "$OUT_DIR" "$BEFORE_TS" << 'PYEOF'
import sys
from pathlib import Path
d = Path(sys.argv[1])
ts = float(sys.argv[2])
cands = [(p.stat().st_mtime, p.parent) for p in d.glob("*/summary.json") if p.stat().st_mtime >= ts - 5]
if cands:
    cands.sort(key=lambda x: x[0])
    print(str(cands[-1][1]))
PYEOF
)"
  if [[ -n "$LATEST_RUN" && "$EXPORT_AFTER" == "1" ]]; then
    echo ">>> 自动导出并压测 TRT FP16 (验证折叠后 366 节点与延迟): $LATEST_RUN"
    "$PYTHON_BIN" "$PROJ/export.py" "$LATEST_RUN" --checkpoint best --engines fp16 --ort-python "$ORT_PYTHON"
    "$PYTHON_BIN" "$PROJ/analyze_export.py" "$LATEST_RUN" --checkpoint best --split test --data-dir "$DATA_DIR" --ort-python "$ORT_PYTHON"
  fi
  echo "============================================================"
  echo "RepCtx-W128 验证完成: $(date '+%F %T') | run=$LATEST_RUN"
  echo "============================================================"
} 2>&1 | tee -a "$LOG_FILE"
