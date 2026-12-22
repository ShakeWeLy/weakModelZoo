#!/usr/bin/env bash
# Stage 2 (人工审核 clusters/ 完成后运行): 按场景文件夹原子切分无泄漏 train/val/test 数据集
#
# 默认启用“域与难度均衡 6 / 2 / 3 划分”（当 clusters/ 与 11 场景标准命名一致且未设 AUTO_SPLIT=1 时）：
#   - train (6 场景, 67.2%): 001(西坡) + 004(傍晚夜灯) + 002(云天) + 003(日落) + 005(操场) + 006(密林)
#   - val   (2 场景, 19.7%): 000(弯路暗山) + 007(俯拍聚落)
#   - test  (3 场景, 13.1%): 010(深夜强灯路口) + 009(校园+山) + 008(晴空)
#
# 用法（在仓库根目录执行）:
#   bash tools/dataset_scene_split/run_det_fly_scene_split.sh
#   AUTO_SPLIT=1 bash tools/dataset_scene_split/run_det_fly_scene_split.sh  # 改为自动搜索并强约束 004/010 互斥

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
REVIEW_DIR="${REVIEW_DIR:-$ROOT/data/Det_Fly_SceneReview}"
DEST_DIR="${DEST_DIR:-$ROOT/data/Det_Fly_SceneSplit}"
RATIOS="${RATIOS:-0.70,0.15,0.15}"
SEED="${SEED:-42}"
LINK_MODE="${LINK_MODE:-symlink}"
AUTO_SPLIT="${AUTO_SPLIT:-0}"
MUST_SPLIT_PAIRS="${MUST_SPLIT_PAIRS:-}"
EXPLICIT_ASSIGNMENT="${EXPLICIT_ASSIGNMENT:-}"

DEFAULT_BALANCED="train=scene_001_n1286,scene_004_n0806,scene_002_n1177,scene_003_n0922,scene_005_n0792,scene_006_n0692;val=scene_000_n1586,scene_007_n0380;test=scene_010_n0335,scene_009_n0378,scene_008_n0378"
EXPECTED_11=(
  scene_000_n1586 scene_001_n1286 scene_002_n1177 scene_003_n0922
  scene_004_n0806 scene_005_n0792 scene_006_n0692 scene_007_n0380
  scene_008_n0378 scene_009_n0378 scene_010_n0335
)

if [[ -z "$EXPLICIT_ASSIGNMENT" && "$AUTO_SPLIT" != "1" ]]; then
  all_present=1
  for sc in "${EXPECTED_11[@]}"; do
    if [[ ! -d "$REVIEW_DIR/clusters/$sc" ]]; then
      all_present=0
      break
    fi
  done
  if [[ "$all_present" == "1" ]]; then
    cluster_count="$(find "$REVIEW_DIR/clusters" -mindepth 1 -maxdepth 1 -type d ! -name '.*' | wc -l | tr -d ' ')"
    if [[ "$cluster_count" == "11" ]]; then
      EXPLICIT_ASSIGNMENT="$DEFAULT_BALANCED"
    fi
  fi
fi

EXTRA_FLAGS=()
if [[ -n "$EXPLICIT_ASSIGNMENT" ]]; then
  EXTRA_FLAGS+=(--explicit-assignment "$EXPLICIT_ASSIGNMENT")
elif [[ -n "$MUST_SPLIT_PAIRS" ]]; then
  EXTRA_FLAGS+=(--must-split-pairs "$MUST_SPLIT_PAIRS")
fi

echo "============================================================"
echo "Stage 2: 生成场景隔离无泄漏数据集"
echo "  REVIEW_DIR : $REVIEW_DIR"
echo "  DEST_DIR   : $DEST_DIR"
echo "  MODE       : $([[ -n "$EXPLICIT_ASSIGNMENT" ]] && echo "explicit (domain-balanced 6/2/3)" || echo "auto (ratios=$RATIOS, seed=$SEED)")"
echo "============================================================"

"$PYTHON_BIN" "$ROOT/tools/dataset_scene_split/scene_audit_split.py" split \
  --review-dir "$REVIEW_DIR" \
  --dest-dir "$DEST_DIR" \
  --ratios "$RATIOS" \
  --seed "$SEED" \
  --link-mode "$LINK_MODE" \
  --overwrite \
  "${EXTRA_FLAGS[@]}"

echo ""
echo "完成！切分报告位于: $DEST_DIR/split_report.md"
