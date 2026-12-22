#!/usr/bin/env bash
# Stage 2 (人工审核 clusters/ 完成后运行): 按场景文件夹原子切分无泄漏 train/val/test 数据集
#
# 用法（在仓库根目录执行）:
#   bash tools/dataset_scene_split/run_det_fly_scene_split.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
REVIEW_DIR="${REVIEW_DIR:-$ROOT/data/Det_Fly_SceneReview}"
DEST_DIR="${DEST_DIR:-$ROOT/data/Det_Fly_SceneSplit}"
RATIOS="${RATIOS:-0.70,0.15,0.15}"
SEED="${SEED:-42}"
LINK_MODE="${LINK_MODE:-symlink}"

echo "============================================================"
echo "Stage 2: 生成场景隔离无泄漏数据集"
echo "  REVIEW_DIR : $REVIEW_DIR"
echo "  DEST_DIR   : $DEST_DIR"
echo "  RATIOS     : $RATIOS (seed=$SEED)"
echo "============================================================"

"$PYTHON_BIN" "$ROOT/tools/dataset_scene_split/scene_audit_split.py" split \
  --review-dir "$REVIEW_DIR" \
  --dest-dir "$DEST_DIR" \
  --ratios "$RATIOS" \
  --seed "$SEED" \
  --link-mode "$LINK_MODE" \
  --overwrite

echo ""
echo "完成！切分报告位于: $DEST_DIR/split_report.md"
