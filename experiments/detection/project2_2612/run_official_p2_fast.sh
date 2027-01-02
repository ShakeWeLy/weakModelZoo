#!/usr/bin/env bash
# 真官方 Ultralytics YOLO11n-P2 探索矩阵 (--fast: 20% 训练, 100 ep, seed=42, FP32)
# 全部基于 100% 正宗官方 yolo11n Backbone (stem=16, P2=64, P3=128, P4=128, C3k2 e=0.25/0.5, C2PSA)：
#   #1  yolo11n_p2                     (2.659M, 四头 P2~P5, CIoU)           --fast 统一锚点 (FULL 94.09/61.03 已有)
#   #2  yolo11n_p2_nwd                 (2.659M, 四头 P2~P5, CIoU+NWD)       测纯 NWD 在官方四头上的净增益
#   #3  yolo11n_p2_only                (1.580M, 单头 P2, full5, CIoU)       测“砍 PAN + P3/P4/P5 头”
#   #4  yolo11n_p2_only_lite5          (0.847M, 单头 P2, lite5, CIoU)       测“Stage 5 减半 256->128”
#   #5  yolo11n_p2_only_lite5_nwd      (0.847M, 单头 P2, lite5, CIoU+NWD)   测 0.85M 单头 + NWD
#   #6  yolo11n_p2_only_lite5_clsstd_nwd (0.863M, #5 的 cv3 改普通 Conv3x3x2) 测去掉 DW+PW 是否解决分类偏弱
#   (可选 RUN_W64=1) #7 yolo11n_p2_only_lite5_w64_nwd (0.888M, Neck P2 32->64)
#   #8  yolo11n_p2_lite5               (~1.57M, 四头 P2~P5, lite5, CIoU)    测 4 头 + Lite5
#   #9  yolo11n_p23_lite5              (~0.96M, 双头 P2+P3 + 浅层 PAN, lite5, CIoU) 测 2 头 + Lite5 (4头->2头->1头阶梯)
#   #10 yolo11n_p2spd                  (~2.73M, 三头 P3~P5 + P2->SPD->P3, CIoU) 测 P2 无损下采样融进 P3 替代 P2 头
#   #11 yolo11n_p23_lite5_clsstd       (~1.00M, #9 的 cv3 改普通 Conv3x3x2, CIoU) 测双头底座上纯 cls_std 增益
#   #12 yolo11n_p23_lite5_w64          (~1.01M, #9 的 Neck P2 32->64ch, CIoU)   测双头底座上浅层 P2 通道重分配增益
#   #13 yolo11n_p23_lite5_clsstd_nwd025 (~1.00M, #11 + 修复后真 TAL+Box NWD w=0.25) 测温和 NWD 是否锦上添花
#   #14 yolo11n_p23_lite5_clsstd_nwd050 (~1.00M, #11 + 真 NWD w=0.50)              测 NWD w=0.50 vs 0.25
#   #15 yolo11n_p23_lite5_shared_std_nwd025 (~0.90M, #13 + P2/P3 共享检测头卷积权重 Std) 测共享权重降参+正则化
#   #16 yolo11n_p23_lite5_asymhead_nwd025   (~0.91M, ~6.7G, #13 + cv2 64->32 轻回归密分类非对称头) 测降算力+提速
#   #17  yolo11n_p23_lite5_dualshared_nwd025       (~0.85M, ~5.9G, 双共享半解耦头: P2/P3 + Box/Cls 共用 s0)
#   #17a yolo11n_p23_lite5_dualshared_gate_nwd025  (#17 + Task-Adaptive Gate 缓解跨任务冲突)
#   #17b yolo11n_p23_lite5_dualshared_scale_nwd025 (#17 + FCOS 可学习尺度因子 Scale_i 缓解跨尺度失配)
#   #17c yolo11n_p23_lite5_dualshared_rep_nwd025   (#17 + 训练期重参数化 RepConv 零推理开销增容)
#   #17d yolo11n_p23_lite5_dualshared_sem_nwd025   (#17 + FPN P2 入口 layer 18 语义引导门控去噪)
#   #17_noNWD  yolo11n_p23_lite5_dualshared        (#17 纯结构无 NWD 对照, 逐行打勾消融主表必需)
#   #17a_noNWD yolo11n_p23_lite5_dualshared_gate   (#17a 纯结构无 NWD 对照, 逐行打勾消融主表必需)
#   #18a yolo11n_p23_trunc5_17a                    (#17a 截断 Stage 5, 4-Stage 主干 SPPF+C2PSA 移至 P4)
#   #18b yolo11n_p23_adown_s596_17a                (#17a 深层 Conv5/7 换 ADown + Stage 5 压至 96ch)
#   #18c yolo11n_p23_scdown_noc2psa_17a            (#17a 深层 Conv5/7 换 SCDown + 删除 Stage 5 C2PSA)
#
# 用法（仓库根目录）：
#   # 默认 --fast 跑全 6 组（RTX 4090 约 65~75 min）：
#   nohup bash experiments/detection/project2_2612/run_official_p2_fast.sh > /dev/null 2>&1 &
#   tail -f experiments/detection/project2_2612/baselines/external/official_p2_latest.log
#
#   # 挑出胜出项跑 FULL 100ep 并导出 TRT FP16：
#   FAST=0 EXPORT_AFTER=1 RUN_P2_BASE=0 RUN_P2_NWD=1 RUN_P2_ONLY=0 RUN_LITE5=0 RUN_LITE5_NWD=1 RUN_CLSSTD_NWD=1 \
#     nohup bash experiments/detection/project2_2612/run_official_p2_fast.sh > /dev/null 2>&1 &

set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
EXT_ROOT="$ROOT/$PROJ/baselines/external"
SPECS_DIR="$ROOT/$PROJ/baselines/specs"
mkdir -p "$EXT_ROOT"

TS="$(date '+%Y%m%d_%H%M%S')"
QUEUE_LOG="$EXT_ROOT/official_p2_${TS}.log"
LATEST_LOG="$EXT_ROOT/official_p2_latest.log"
ln -sfn "official_p2_${TS}.log" "$LATEST_LOG" 2>/dev/null || cp /dev/null "$LATEST_LOG"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$QUEUE_LOG"
}

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$HOME/envs/train_/bin/python" ]]; then
    PYTHON_BIN="$HOME/envs/train_/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

FAST="${FAST:-1}"
FORCE="${FORCE:-0}"
EXPORT_AFTER="${EXPORT_AFTER:-0}"
EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-16}"
WORKERS="${WORKERS:-8}"
AMP="${AMP:-0}"
SEED="${SEED:-42}"
RUN_TESTS="${RUN_TESTS:-1}"

RUN_P2_BASE="${RUN_P2_BASE:-1}"
RUN_P2_NWD="${RUN_P2_NWD:-1}"
RUN_P2_ONLY="${RUN_P2_ONLY:-1}"
RUN_LITE5="${RUN_LITE5:-1}"
RUN_LITE5_NWD="${RUN_LITE5_NWD:-1}"
RUN_CLSSTD_NWD="${RUN_CLSSTD_NWD:-1}"
RUN_W64="${RUN_W64:-0}"
RUN_P2_LITE5="${RUN_P2_LITE5:-1}"
RUN_P23_LITE5="${RUN_P23_LITE5:-1}"
RUN_P2SPD="${RUN_P2SPD:-1}"
RUN_P23_CLSSTD="${RUN_P23_CLSSTD:-1}"
RUN_P23_W64="${RUN_P23_W64:-1}"
RUN_P23_CLSSTD_NWD025="${RUN_P23_CLSSTD_NWD025:-1}"
RUN_P23_CLSSTD_NWD050="${RUN_P23_CLSSTD_NWD050:-1}"
RUN_P23_SHARED_STD_NWD025="${RUN_P23_SHARED_STD_NWD025:-1}"
RUN_P23_ASYMHEAD_NWD025="${RUN_P23_ASYMHEAD_NWD025:-1}"
RUN_17_BASE="${RUN_17_BASE:-1}"
RUN_17A_GATE="${RUN_17A_GATE:-1}"
RUN_17B_SCALE="${RUN_17B_SCALE:-1}"
RUN_17C_REP="${RUN_17C_REP:-1}"
RUN_17D_SEM="${RUN_17D_SEM:-1}"
RUN_17_NONWD="${RUN_17_NONWD:-1}"
RUN_17A_NONWD="${RUN_17A_NONWD:-1}"
RUN_18A_TRUNC5="${RUN_18A_TRUNC5:-1}"
RUN_18B_ADOWN="${RUN_18B_ADOWN:-1}"
RUN_18C_SCDOWN="${RUN_18C_SCDOWN:-1}"
RUN_YOLO11N="${RUN_YOLO11N:-1}"
RUN_YOLO11S="${RUN_YOLO11S:-1}"
RUN_YOLOV8N="${RUN_YOLOV8N:-1}"
RUN_YOLOV10N="${RUN_YOLOV10N:-1}"

PASSED=()
SKIPPED=()
FAILED=()

log "============================================================"
log "Official Ultralytics YOLO11n-P2 探索队列启动 (PID=$$)"
log "FAST=$FAST | EPOCHS=$EPOCHS | BATCH=$BATCH | WORKERS=$WORKERS | AMP=$AMP | SEED=$SEED | EXPORT_AFTER=$EXPORT_AFTER | FORCE=$FORCE"
log "JOBS: base=$RUN_P2_BASE nwd=$RUN_P2_NWD p2_only=$RUN_P2_ONLY lite5=$RUN_LITE5 lite5_nwd=$RUN_LITE5_NWD clsstd_nwd=$RUN_CLSSTD_NWD w64=$RUN_W64 p2_lite5=$RUN_P2_LITE5 p23_lite5=$RUN_P23_LITE5 p2spd=$RUN_P2SPD p23_clsstd=$RUN_P23_CLSSTD p23_w64=$RUN_P23_W64 nwd025=$RUN_P23_CLSSTD_NWD025 nwd050=$RUN_P23_CLSSTD_NWD050 shared=$RUN_P23_SHARED_STD_NWD025 asym=$RUN_P23_ASYMHEAD_NWD025 | 17=$RUN_17_BASE 17a=$RUN_17A_GATE 17b=$RUN_17B_SCALE 17c=$RUN_17C_REP 17d=$RUN_17D_SEM 17_0=$RUN_17_NONWD 17a_0=$RUN_17A_NONWD | 18a=$RUN_18A_TRUNC5 18b=$RUN_18B_ADOWN 18c=$RUN_18C_SCDOWN | y11n=$RUN_YOLO11N y11s=$RUN_YOLO11S v8n=$RUN_YOLOV8N v10n=$RUN_YOLOV10N"
log "DATA_DIR=$DATA_DIR | PYTHON_BIN=$PYTHON_BIN"
log "============================================================"

if [[ "$RUN_TESTS" == "1" ]]; then
  if "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
    if "$PYTHON_BIN" -m pytest -q "$PROJ/tests/test_queue_4_1_2.py" >> "$QUEUE_LOG" 2>&1; then
      log "[Preflight] pytest PASSED"
    else
      log "[Preflight] pytest FAILED (aborting)"
      exit 1
    fi
  else
    log "[Preflight] pytest not installed in $PYTHON_BIN, skipping local unit test"
  fi
fi

has_completed_ext() {
  local model_name="$1"
  local want_fast="$2"
  "$PYTHON_BIN" - "$EXT_ROOT" "$model_name" "$want_fast" << 'PYEOF'
import json, sys
from pathlib import Path
root, model, want_fast = Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1"
gd = root / model
if not gd.is_dir():
    raise SystemExit(1)
for sp in sorted(gd.glob("*/summary.json")):
    if ("_fast_" in sp.parent.name) != want_fast:
        continue
    try:
        if json.loads(sp.read_text(encoding="utf-8")).get("status") == "completed":
            print(str(sp.parent))
            raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        pass
raise SystemExit(1)
PYEOF
}

run_job() {
  local label="$1"
  local model_name="$2"
  local spec="$3"
  local nwd_w="$4"
  local cls_std="$5"
  local shared_head="${6:-0}"
  local box_c2="${7:-0}"
  local extra_flags="${8:-}"

  local done_dir
  if [[ "$FORCE" != "1" ]] && done_dir="$(has_completed_ext "$model_name" "$FAST")"; then
    log "[SKIP] $label (completed: $(basename "$done_dir"))"
    SKIPPED+=("$label")
    return 0
  fi

  local cmd=("$PYTHON_BIN" "$PROJ/baselines/run_yolo11n_p2_nwd.py"
       --model "$model_name" --ultralytics-spec "$spec"
       --data-dir "$DATA_DIR" --out-root "$EXT_ROOT"
       --epochs "$EPOCHS" --batch-size "$BATCH" --num-workers "$WORKERS" --seed "$SEED"
       --nwd-weight "$nwd_w" --nwd-c 12.0)
  [[ "$cls_std" == "1" ]] && cmd+=(--cls-std)
  [[ "$box_c2" != "0" ]] && cmd+=(--box-c2 "$box_c2")
  [[ "$shared_head" == "1" ]] && cmd+=(--shared-head)
  if [[ -n "$extra_flags" ]]; then
    # shellcheck disable=SC2206
    local extra_arr=($extra_flags)
    cmd+=("${extra_arr[@]}")
  fi
  [[ "$AMP" == "1" ]] && cmd+=(--amp)
  [[ "$FAST" == "1" ]] && cmd+=(--fast)
  [[ "$EXPORT_AFTER" == "1" ]] && cmd+=(--export-trt)

  local t0
  t0="$(date +%s)"
  log "[START] $label (model=$model_name, nwd=$nwd_w, cls_std=$cls_std, box_c2=$box_c2, shared_head=$shared_head, extra='$extra_flags', ep=$EPOCHS, fast=$FAST)"
  if "${cmd[@]}" >> "$QUEUE_LOG" 2>&1; then
    local dt=$(( $(date +%s) - t0 ))
    log "[DONE] $label in ${dt}s"
    PASSED+=("$label")
  else
    log "[FAIL] $label (continuing; see $QUEUE_LOG)"
    FAILED+=("$label")
  fi
}

[[ "$RUN_P2_BASE" == "1" ]]    && run_job "#1_yolo11n_p2"                     "yolo11n_p2"                     "$SPECS_DIR/yolo11n-p2.yaml"               "0.0" "0"
[[ "$RUN_P2_NWD" == "1" ]]     && run_job "#2_yolo11n_p2_nwd"                 "yolo11n_p2_nwd"                 "$SPECS_DIR/yolo11n-p2.yaml"               "0.5" "0"
[[ "$RUN_P2_ONLY" == "1" ]]    && run_job "#3_yolo11n_p2_only"                "yolo11n_p2_only"                "$SPECS_DIR/yolo11n-p2-only.yaml"          "0.0" "0"
[[ "$RUN_LITE5" == "1" ]]      && run_job "#4_yolo11n_p2_only_lite5"          "yolo11n_p2_only_lite5"          "$SPECS_DIR/yolo11n-p2-only-lite5.yaml"    "0.0" "0"
[[ "$RUN_LITE5_NWD" == "1" ]]  && run_job "#5_yolo11n_p2_only_lite5_nwd"      "yolo11n_p2_only_lite5_nwd"      "$SPECS_DIR/yolo11n-p2-only-lite5.yaml"    "0.5" "0"
[[ "$RUN_CLSSTD_NWD" == "1" ]] && run_job "#6_yolo11n_p2_only_lite5_clsstd"   "yolo11n_p2_only_lite5_clsstd_nwd" "$SPECS_DIR/yolo11n-p2-only-lite5.yaml"  "0.5" "1"
[[ "$RUN_W64" == "1" ]]        && run_job "#7_yolo11n_p2_only_lite5_w64_nwd"  "yolo11n_p2_only_lite5_w64_nwd"  "$SPECS_DIR/yolo11n-p2-only-lite5-w64.yaml" "0.5" "0"
[[ "$RUN_P2_LITE5" == "1" ]]   && run_job "#8_yolo11n_p2_lite5"               "yolo11n_p2_lite5"               "$SPECS_DIR/yolo11n-p2-lite5.yaml"         "0.0" "0"
[[ "$RUN_P23_LITE5" == "1" ]]  && run_job "#9_yolo11n_p23_lite5"              "yolo11n_p23_lite5"              "$SPECS_DIR/yolo11n-p23-lite5.yaml"        "0.0" "0"
[[ "$RUN_P2SPD" == "1" ]]      && run_job "#10_yolo11n_p2spd"                 "yolo11n_p2spd"                  "$SPECS_DIR/yolo11n-p2spd.yaml"            "0.0" "0"
[[ "$RUN_P23_CLSSTD" == "1" ]]        && run_job "#11_yolo11n_p23_lite5_clsstd"        "yolo11n_p23_lite5_clsstd"        "$SPECS_DIR/yolo11n-p23-lite5.yaml"     "0.0"  "1"
[[ "$RUN_P23_W64" == "1" ]]           && run_job "#12_yolo11n_p23_lite5_w64"           "yolo11n_p23_lite5_w64"           "$SPECS_DIR/yolo11n-p23-lite5-w64.yaml" "0.0"  "0"
[[ "$RUN_P23_CLSSTD_NWD025" == "1" ]]     && run_job "#13_yolo11n_p23_lite5_clsstd_nwd025"     "yolo11n_p23_lite5_clsstd_nwd025"     "$SPECS_DIR/yolo11n-p23-lite5.yaml"     "0.25" "1" "0"
[[ "$RUN_P23_CLSSTD_NWD050" == "1" ]]     && run_job "#14_yolo11n_p23_lite5_clsstd_nwd050"     "yolo11n_p23_lite5_clsstd_nwd050"     "$SPECS_DIR/yolo11n-p23-lite5.yaml"     "0.5"  "1" "0"
[[ "$RUN_P23_SHARED_STD_NWD025" == "1" ]] && run_job "#15_yolo11n_p23_lite5_shared_std_nwd025" "yolo11n_p23_lite5_shared_std_nwd025" "$SPECS_DIR/yolo11n-p23-lite5.yaml"     "0.25" "1" "1" "0"
[[ "$RUN_P23_ASYMHEAD_NWD025" == "1" ]]   && run_job "#16_yolo11n_p23_lite5_asymhead_nwd025"   "yolo11n_p23_lite5_asymhead_nwd025"   "$SPECS_DIR/yolo11n-p23-lite5.yaml"     "0.25" "1" "0" "32"
[[ "$RUN_17_BASE" == "1" ]]               && run_job "#17_dualshared"                          "yolo11n_p23_lite5_dualshared_nwd025"       "$SPECS_DIR/yolo11n-p23-lite5.yaml" "0.25" "0" "0" "0" "--dual-shared-head"
[[ "$RUN_17A_GATE" == "1" ]]              && run_job "#17a_dualshared_gate"                    "yolo11n_p23_lite5_dualshared_gate_nwd025"  "$SPECS_DIR/yolo11n-p23-lite5.yaml" "0.25" "0" "0" "0" "--dual-shared-head --task-gate"
[[ "$RUN_17B_SCALE" == "1" ]]             && run_job "#17b_dualshared_scale"                   "yolo11n_p23_lite5_dualshared_scale_nwd025" "$SPECS_DIR/yolo11n-p23-lite5.yaml" "0.25" "0" "0" "0" "--dual-shared-head --head-scale"
[[ "$RUN_17C_REP" == "1" ]]               && run_job "#17c_dualshared_rep"                     "yolo11n_p23_lite5_dualshared_rep_nwd025"   "$SPECS_DIR/yolo11n-p23-lite5.yaml" "0.25" "0" "0" "0" "--dual-shared-head --head-repconv"
[[ "$RUN_17D_SEM" == "1" ]]               && run_job "#17d_dualshared_sem"                     "yolo11n_p23_lite5_dualshared_sem_nwd025"   "$SPECS_DIR/yolo11n-p23-lite5.yaml" "0.25" "0" "0" "0" "--dual-shared-head --p2-sem-gate"
[[ "$RUN_17_NONWD" == "1" ]]              && run_job "#17_dualshared_noNWD"                    "yolo11n_p23_lite5_dualshared"              "$SPECS_DIR/yolo11n-p23-lite5.yaml" "0.0"  "0" "0" "0" "--dual-shared-head"
[[ "$RUN_17A_NONWD" == "1" ]]             && run_job "#17a_dualshared_gate_noNWD"              "yolo11n_p23_lite5_dualshared_gate"         "$SPECS_DIR/yolo11n-p23-lite5.yaml" "0.0"  "0" "0" "0" "--dual-shared-head --task-gate"
[[ "$RUN_18A_TRUNC5" == "1" ]]            && run_job "#18a_trunc5_17a"                         "yolo11n_p23_trunc5_17a"                    "$SPECS_DIR/yolo11n-p23-trunc5.yaml"         "0.25" "0" "0" "0" "--dual-shared-head --task-gate"
[[ "$RUN_18B_ADOWN" == "1" ]]             && run_job "#18b_adown_s596_17a"                     "yolo11n_p23_adown_s596_17a"                "$SPECS_DIR/yolo11n-p23-adown-s596.yaml"     "0.25" "0" "0" "0" "--dual-shared-head --task-gate"
[[ "$RUN_18C_SCDOWN" == "1" ]]            && run_job "#18c_scdown_noc2psa_17a"                 "yolo11n_p23_scdown_noc2psa_17a"            "$SPECS_DIR/yolo11n-p23-scdown-noc2psa.yaml" "0.25" "0" "0" "0" "--dual-shared-head --task-gate"
[[ "$RUN_YOLO11N" == "1" ]]    && run_job "B1_yolo11n_true"                   "yolo11n_true"                   "yolo11n.yaml"                             "0.0" "0"
[[ "$RUN_YOLO11S" == "1" ]]    && run_job "B2_yolo11s_true"                   "yolo11s_true"                   "yolo11s.yaml"                             "0.0" "0"
[[ "$RUN_YOLOV8N" == "1" ]]    && run_job "B3_yolov8n_true"                   "yolov8n_true"                   "yolov8n.yaml"                             "0.0" "0"
[[ "$RUN_YOLOV10N" == "1" ]]   && run_job "B4_yolov10n_true"                  "yolov10n_true"                  "yolov10n.yaml"                            "0.0" "0"

log "--- Generating Official P2 Summary ---"
"$PYTHON_BIN" - "$EXT_ROOT" "$FAST" << 'PYEOF' | tee -a "$QUEUE_LOG"
import csv, json, sys
from pathlib import Path

ext_root, want_fast = Path(sys.argv[1]), sys.argv[2] == "1"
suf = "fast" if want_fast else "full"

items = [
    ("FULL Anchor: yolo11s_true (100%)", "yolo11s_true",                    False),
    ("FULL Anchor: yolo11n_true (100%)", "yolo11n_true",                    False),
    ("FULL Anchor: yolov8n_true (100%)", "yolov8n_true",                    False),
    ("FULL Anchor: yolov10n_true (100%)", "yolov10n_true",                  False),
    ("FULL Anchor: yolo11n_p2 (100%)",   "yolo11n_p2",                      False),
    ("B1 yolo11n_true (3-head)",         "yolo11n_true",                    want_fast),
    ("B2 yolo11s_true (3-head)",         "yolo11s_true",                    want_fast),
    ("B3 yolov8n_true (3-head)",         "yolov8n_true",                    want_fast),
    ("B4 yolov10n_true (3-head)",        "yolov10n_true",                   want_fast),
    ("#10 yolo11n_p2spd (3-head P2->P3)","yolo11n_p2spd",                   want_fast),
    ("#1 yolo11n_p2 (4-head)",           "yolo11n_p2",                      want_fast),
    ("#2 yolo11n_p2 + NWD",              "yolo11n_p2_nwd",                  want_fast),
    ("#8 yolo11n_p2_lite5 (4-head)",     "yolo11n_p2_lite5",                want_fast),
    ("#9 yolo11n_p23_lite5 (2-head)",    "yolo11n_p23_lite5",               want_fast),
    ("#11 #9 + cls Std Conv3x3x2",       "yolo11n_p23_lite5_clsstd",        want_fast),
    ("#13 #11 + true NWD (w=0.25)",      "yolo11n_p23_lite5_clsstd_nwd025",     want_fast),
    ("#14 #11 + true NWD (w=0.50)",      "yolo11n_p23_lite5_clsstd_nwd050",     want_fast),
    ("#15 #13 + shared P2/P3 Std head",  "yolo11n_p23_lite5_shared_std_nwd025", want_fast),
    ("#16 #13 + slim cv2=32 (AsymHead)", "yolo11n_p23_lite5_asymhead_nwd025",         want_fast),
    ("#17 DualShared Head (32ch)",       "yolo11n_p23_lite5_dualshared_nwd025",       want_fast),
    ("#17a #17 + Task-Adaptive Gate",    "yolo11n_p23_lite5_dualshared_gate_nwd025",  want_fast),
    ("#17_noNWD DualShared (w=0)",       "yolo11n_p23_lite5_dualshared",              want_fast),
    ("#17a_noNWD DualShared+Gate (w=0)", "yolo11n_p23_lite5_dualshared_gate",         want_fast),
    ("#18a #17a + Trunc5 (4-Stage)",     "yolo11n_p23_trunc5_17a",                    want_fast),
    ("#18b #17a + ADown + S5=96ch",      "yolo11n_p23_adown_s596_17a",                want_fast),
    ("#18c #17a + SCDown - C2PSA",       "yolo11n_p23_scdown_noc2psa_17a",            want_fast),
    ("#17b #17 + FCOS Scale_i",          "yolo11n_p23_lite5_dualshared_scale_nwd025", want_fast),
    ("#17c #17 + RepConv",               "yolo11n_p23_lite5_dualshared_rep_nwd025",   want_fast),
    ("#17d #17 + P3->P2 Semantic Gate",  "yolo11n_p23_lite5_dualshared_sem_nwd025",   want_fast),
    ("#12 #9 + Neck P2=64",              "yolo11n_p23_lite5_w64",           want_fast),
    ("#3 yolo11n_p2_only (1-head)",      "yolo11n_p2_only",                 want_fast),
    ("#4 yolo11n_p2_only_lite5 (1-head)","yolo11n_p2_only_lite5",           want_fast),
    ("#5 yolo11n_p2_only_lite5 + NWD",   "yolo11n_p2_only_lite5_nwd",       want_fast),
    ("#6 #5 + cls Std Conv3x3x2",        "yolo11n_p2_only_lite5_clsstd_nwd", want_fast),
    ("#7 #5 + Neck P2=64",               "yolo11n_p2_only_lite5_w64_nwd",   want_fast),
]
rows = []
seen_full = set()
for lbl, mn, ff in items:
    if not ff and mn in seen_full:
        continue
    gd = ext_root / mn
    if not gd.is_dir():
        continue
    cands = [sp.parent for sp in sorted(gd.glob("*/summary.json")) if ("_fast_" in sp.parent.name) == ff]
    if not cands:
        continue
    s = json.loads((cands[-1] / "summary.json").read_text(encoding="utf-8"))
    if s.get("status") != "completed":
        continue
    if not ff:
        seen_full.add(mn)
    v, t = s["eval"]["val"], s["eval"]["test"]
    c, ex = s.get("cost", {}), s.get("export", {})
    rows.append({
        "model": lbl,
        "params_m": c.get("params_m", "-"),
        "gflops": c.get("gflops", "-"),
        "torch_ms": c.get("latency_mean_ms", "-"),
        "trt_ms": ex.get("trt_fp16_mean_ms", "-"),
        "val": f"{v['map50']*100:.2f}/{v['map']*100:.2f}",
        "test": f"{t['map50']*100:.2f}/{t['map']*100:.2f}",
        "p_r": f"{t['precision']*100:.2f}/{t['recall']*100:.2f}",
        "tiny": f"{t['tiny_recall']*100:.2f}%",
        "fp_fn": f"{t['fp_at_conf']}/{t['fn_at_conf']}",
        "cls_std": s.get("cls_std", False),
        "nwd_w": s.get("nwd_weight", 0.0),
    })

if rows:
    md = [
        f"# Official Ultralytics YOLO11n-P2 探索汇总 ({suf})",
        "",
        "| 组别 | Params(M) | FLOPs(G) | Torch(ms) | TRT(ms) | val m50/m95 | test m50/m95 | P/R | `<16px`* | FP/FN |",
        "|---|---:|---:|---:|---:|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| **{r['model']}** | {r['params_m']} | {r['gflops']} | {r['torch_ms']} | {r['trt_ms']} | "
            f"{r['val']} | {r['test']} | {r['p_r']} | {r['tiny']} | {r['fp_fn']} |"
        )
    md.append("")
    md.append("> *Ultralytics 口径 `<16px` 按 `max(w,h)<16` (`tiny_gt=859`) 统计。")
    (ext_root / f"official_p2_summary_{suf}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with (ext_root / f"official_p2_summary_{suf}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(md))
PYEOF

log "============================================================"
log "结束 | PASSED(${#PASSED[@]}): ${PASSED[*]:-none} | SKIPPED(${#SKIPPED[@]}): ${SKIPPED[*]:-none} | FAILED(${#FAILED[@]}): ${FAILED[*]:-none}"
log "总日志: $QUEUE_LOG"
log "============================================================"
