#!/usr/bin/env bash
# Stage 1 (服务器运行): Det_Fly 跨集泄漏审计 + 按场景聚合到子文件夹供人工审核（不生成 train/val/test）
#
# 用法（在仓库根目录执行）:
#   bash tools/dataset_scene_split/run_det_fly_scene_review.sh
# 可选覆盖环境变量:
#   DATA_DIR=/home/l0009/weakModelZoo/data/Det_Fly \
#   REVIEW_DIR=/home/l0009/weakModelZoo/data/Det_Fly_SceneReview \
#   COS_TH=0.985 GRAD_TH=0.85 L1_TH=0.08 \
#   bash tools/dataset_scene_split/run_det_fly_scene_review.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
DATA_DIR="${DATA_DIR:-$ROOT/data/Det_Fly}"
REVIEW_DIR="${REVIEW_DIR:-$ROOT/data/Det_Fly_SceneReview}"
COS_TH="${COS_TH:-0.985}"
GRAD_TH="${GRAD_TH:-0.85}"
L1_TH="${L1_TH:-0.08}"
LINK_MODE="${LINK_MODE:-symlink}"
WORKERS="${WORKERS:-16}"

echo "============================================================"
echo "Stage 1: Det_Fly 泄漏审计与场景文件夹聚合 (审核模式)"
echo "  DATA_DIR   : $DATA_DIR"
echo "  REVIEW_DIR : $REVIEW_DIR"
echo "  THRESHOLDS : cos>=$COS_TH, grad>=$GRAD_TH, l1<=$L1_TH"
echo "============================================================"

"$PYTHON_BIN" "$ROOT/tools/dataset_scene_split/scene_audit_split.py" group \
  --data-dir "$DATA_DIR" \
  --out-dir "$REVIEW_DIR" \
  --cos-th "$COS_TH" \
  --grad-th "$GRAD_TH" \
  --l1-th "$L1_TH" \
  --link-mode "$LINK_MODE" \
  --workers "$WORKERS" \
  --overwrite

echo ""
echo "============================================================"
echo "Stage 1 完成！请先审核以下内容（暂未生成 train/val/test）："
echo "  1. 泄漏体检报告: $REVIEW_DIR/leakage_audit.md"
echo "  2. 场景总览拼图: $REVIEW_DIR/montages/_overview_*.jpg"
echo "  3. 场景子文件夹: $REVIEW_DIR/clusters/scene_*/"
echo ""
echo "若发现同一场景被拆成两个文件夹，可直接在 clusters/ 中移动合并："
echo "  mv $REVIEW_DIR/clusters/scene_B/* $REVIEW_DIR/clusters/scene_A/ && rmdir $REVIEW_DIR/clusters/scene_B"
echo ""
echo "审核确认后，再运行 Stage 2 正式生成无泄漏数据集："
echo "  bash tools/dataset_scene_split/run_det_fly_scene_split.sh"
echo "============================================================"
