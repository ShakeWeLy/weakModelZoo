#!/usr/bin/env bash
# P0 核心补训通宵队列脚本（专为挂机睡觉设计：防 SSH 断开、单项失败不中断整晚队列、断点自动跳过已完成项、晨起汇总一表看全）。
#
# 默认配置（约 8.5~9.5 小时，RTX 4090，21:30 启动预计次日 06:00~07:00 完成）：
#   Stage 1 [RUN_ULTRA_CORE=1]  真官方 Ultralytics 横向基准 (100 ep, FP32, 自动评测 + TRT FP16 导出)
#       - yolo11s_true      (~9.41M, cls=0.5)   -> 补齐真官方 YOLO11s 基准（解决 11.715M 疑点）
#       - yolo11n_true      (~2.58M, cls=0.5)   -> 同量级官方轻量基准
#       - yolov10n_true     (~2.7M,  cls=0.5)   -> 无 NMS 轻量 SOTA 基准
#       - yolo11n_cls0025   (~2.58M, cls=0.025) -> 强对照（排除“仅改分类权重”质疑）
#   Stage 2 [RUN_KD_SEED43=1]   第二阶段 seed=43 配对复现 (50 ep, lr=0.002, 同 pruned_init 起点)
#       - P-U FT s43 / P-U KD s43  (0.777M, exact ultra_tiny pruned_init.pth)
#       - P-N FT s43 / P-N KD s43  (0.523M, exact Taylor1-seed42 nano_p45 init)
#       - P-C FT s43               (1.097M, exact compact_p45 pruned_init.pth)
#
# 可选扩展阶段（默认关闭，次日白天或下一晚按需开启）：
#   Stage 3 [RUN_KD_SEED44=0]   补齐 seed=44 -> 构成完整 3-seed (42/43/44) mean±std
#   Stage 4 [RUN_KD_ABLATION=0] P-U seed=42 真蒸馏组件消融 (feat_only / dfl_only / cls_only / cwd_nomask)
#   Stage 5 [RUN_EXTRA_SOTA=0]  更多外部 SOTA (yolov8n_true / yolov8s_true / yolov10s_true / yolo11n_p2 / yolov5n_true / yolov5s_true / rtdetr_l)
#
# 推荐用法（在仓库根目录执行，SSH 断开不会终止）：
#   # 1. 今晚通宵 P0 核心补训（推荐！）
#   nohup bash experiments/detection/project2_2612/run_p0_tonight.sh > /dev/null 2>&1 &
#   tail -f experiments/detection/project2_2612/baselines/logs/p0_tonight_latest.log
#
#   # 2. 睡前可先用 3 分钟 FAST=1 冒烟验证链路无误：
#   FAST=1 EPOCHS_YOLO=1 EPOCHS_KD=1 RUN_KD_SEED43=0 bash experiments/detection/project2_2612/run_p0_tonight.sh
#
#   # 3. 次日补跑 seed=44 + 蒸馏组件消融：
#   RUN_ULTRA_CORE=0 RUN_KD_SEED43=0 RUN_KD_SEED44=1 RUN_KD_ABLATION=1 \
#     nohup bash experiments/detection/project2_2612/run_p0_tonight.sh > /dev/null 2>&1 &
#
#   # 4. 再补跑更多 SOTA（YOLOv8n/s, YOLOv10s, YOLO11n-P2, YOLOv5n/s, RT-DETR-L）：
#   RUN_ULTRA_CORE=0 RUN_KD_SEED43=0 RUN_EXTRA_SOTA=1 \
#     nohup bash experiments/detection/project2_2612/run_p0_tonight.sh > /dev/null 2>&1 &

set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
BASELINES_ROOT="${BASELINES_ROOT:-$ROOT/$PROJ/baselines}"
EXT_ROOT="$BASELINES_ROOT/external"
DISTILLS_ROOT="${DISTILLS_ROOT:-$ROOT/$PROJ/distills}"
LOG_DIR="$BASELINES_ROOT/logs"
mkdir -p "$EXT_ROOT" "$DISTILLS_ROOT" "$LOG_DIR"

TS="$(date '+%Y%m%d_%H%M%S')"
QUEUE_LOG="$LOG_DIR/p0_tonight_${TS}.log"
LATEST_LOG="$LOG_DIR/p0_tonight_latest.log"
ln -sfn "p0_tonight_${TS}.log" "$LATEST_LOG" 2>/dev/null || cp /dev/null "$LATEST_LOG"

log() {
  local msg="[$(date '+%F %T')] $*"
  echo "$msg" | tee -a "$QUEUE_LOG"
}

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

# 阶段开关
RUN_TESTS="${RUN_TESTS:-1}"
FAST="${FAST:-0}"
FORCE="${FORCE:-0}"
RUN_ULTRA_CORE="${RUN_ULTRA_CORE:-1}"
RUN_KD_SEED43="${RUN_KD_SEED43:-1}"
RUN_KD_SEED44="${RUN_KD_SEED44:-0}"
RUN_KD_ABLATION="${RUN_KD_ABLATION:-0}"
RUN_EXTRA_SOTA="${RUN_EXTRA_SOTA:-0}"

# 超参配置
EPOCHS_YOLO="${EPOCHS_YOLO:-100}"
EPOCHS_RTDETR="${EPOCHS_RTDETR:-50}"
EPOCHS_KD="${EPOCHS_KD:-50}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-8}"
LR_KD="${LR_KD:-0.002}"
EXPORT_TRT="${EXPORT_TRT:-1}"
EXPORT_KD_AFTER="${EXPORT_KD_AFTER:-0}" # 蒸馏多 seed 若想顺带导出 TRT FP16，设 1

# 自动定位历史锚点 Run（可由环境变量覆盖）
CV3W128_BASE="${CV3W128_BASE:-$ROOT/$PROJ/runs/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128/2026-12-18_001_YOLO11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42_V1}"
if [[ -z "${TEACHER_RUN:-}" ]]; then
  TEACHER_RUN="$(ls -dt "$ROOT/$PROJ/prunes/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_compact_p45"/*_V* 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "${ULTRA_STUDENT_RUN:-}" ]]; then
  ULTRA_STUDENT_RUN="$(ls -dt "$ROOT/$PROJ/prunes/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny"/*_V* 2>/dev/null | head -n 1 || true)"
fi

# 任务统计（失败不中断整晚队列）
PASSED=()
SKIPPED=()
FAILED=()

# ---------------- Pre-flight 环境自检 ----------------
log "============================================================"
log "P0 核心补训通宵队列启动 (PID=$$)"
log "ROOT=$ROOT | DATA_DIR=$DATA_DIR | FAST=$FAST | FORCE=$FORCE"
log "PYTHON_BIN=$PYTHON_BIN | ORT_PYTHON=$ORT_PYTHON"
log "STAGES: ULTRA_CORE=$RUN_ULTRA_CORE | KD_SEED43=$RUN_KD_SEED43 | KD_SEED44=$RUN_KD_SEED44 | KD_ABLATION=$RUN_KD_ABLATION | EXTRA_SOTA=$RUN_EXTRA_SOTA"
log "EPOCHS: YOLO=$EPOCHS_YOLO | RTDETR=$EPOCHS_RTDETR | KD=$EPOCHS_KD | BATCH=$BATCH_SIZE | EXPORT_TRT=$EXPORT_TRT"
log "CV3W128_BASE=$CV3W128_BASE"
log "TEACHER_RUN=$TEACHER_RUN"
log "ULTRA_STUDENT_RUN=$ULTRA_STUDENT_RUN"

"$PYTHON_BIN" - << 'PYEOF' 2>&1 | tee -a "$QUEUE_LOG"
import platform, shutil, subprocess, torch
print(f"Host: {platform.node()} | OS: {platform.platform()}")
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
if torch.cuda.is_available():
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"VRAM: {free_b/1e9:.1f} / {total_b/1e9:.1f} GB free")
du = shutil.disk_usage(".")
print(f"Disk: {du.free/1e9:.1f} / {du.total/1e9:.1f} GB free")
try:
    import ultralytics
    print(f"Ultralytics: {ultralytics.__version__}")
except Exception as e:
    print(f"[WARN] Ultralytics import failed: {e}")
try:
    rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    print(f"Git HEAD: {rev}")
except Exception:
    pass
PYEOF
log "============================================================"

# 预检依赖路径
if [[ ! -d "$ROOT/$DATA_DIR/images/train" ]]; then
  log "[ERROR] 数据集目录不存在: $ROOT/$DATA_DIR/images/train"
  exit 2
fi

if [[ "$RUN_TESTS" == "1" ]]; then
  if "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
    log "[Pre-check] 运行基线与蒸馏单元测试..."
    if ! "$PYTHON_BIN" -m pytest "$PROJ/tests/test_baselines.py" "$PROJ/tests/test_part2_step3_distill.py" -q 2>&1 | tee -a "$QUEUE_LOG"; then
      log "[WARN] 单元测试存在失败项，请检查上方日志（继续执行后续任务）"
    fi
  else
    log "[Pre-check] 未安装 pytest，跳过单元测试"
  fi
fi

# ---------------- 任务调度与断点跳过工具 ----------------
has_completed_ext() {
  local model_key="$1"
  local seed="$2"
  local fast_flag="$3"
  [[ "$FORCE" == "1" ]] && return 1
  "$PYTHON_BIN" - "$EXT_ROOT/$model_key" "$seed" "$fast_flag" << 'PYEOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
seed = int(sys.argv[2])
want_fast = sys.argv[3] == "1"
if not d.is_dir():
    sys.exit(1)
for sp in sorted(d.glob("*/summary.json")):
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
        if data.get("status") != "completed":
            continue
        if bool(data.get("fast", False)) != want_fast:
            continue
        if f"_seed{seed}" in sp.parent.name:
            sys.exit(0)
    except Exception:
        continue
sys.exit(1)
PYEOF
}

has_completed_distill() {
  local group="$1"
  local seed="$2"
  local fast_flag="$3"
  [[ "$FORCE" == "1" ]] && return 1
  "$PYTHON_BIN" - "$DISTILLS_ROOT/$group" "$seed" "$fast_flag" << 'PYEOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
seed = int(sys.argv[2])
want_fast = sys.argv[3] == "1"
if not d.is_dir():
    sys.exit(1)
for sp in sorted(d.glob("*/summary.json")):
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
        if data.get("status") != "completed":
            continue
        is_fast = "_fast_" in sp.parent.name or bool(data.get("fast", False))
        if is_fast != want_fast:
            continue
        if f"_seed{seed}_" in sp.parent.name or sp.parent.name.endswith(f"_seed{seed}"):
            sys.exit(0)
    except Exception:
        continue
sys.exit(1)
PYEOF
}

run_ext_job() {
  local model="$1"
  local tag="$2"
  local seed="$3"
  shift 3
  local model_key="$model"
  [[ -n "$tag" ]] && model_key="${model}_${tag}"

  if has_completed_ext "$model_key" "$seed" "$FAST"; then
    log "[SKIP] ${model_key} (seed=${seed}, fast=${FAST}) 已存在 completed 结果"
    SKIPPED+=("ext:${model_key}:s${seed}")
    return 0
  fi

  local job_dir="$EXT_ROOT/$model_key"
  mkdir -p "$job_dir"
  local job_log="$job_dir/queue_${TS}.log"
  local args=(
    -m "$model"
    --data-dir "$DATA_DIR"
    --out-root "$EXT_ROOT"
    --init-mode scratch
    --batch-size "$BATCH_SIZE"
    --num-workers "$NUM_WORKERS"
    --seed "$seed"
    --latency-warmup 20
    --latency-runs 100
  )
  [[ -n "$tag" ]] && args+=(--tag "$tag")
  [[ "$FAST" == "1" ]] && args+=(--fast)
  [[ "$EXPORT_TRT" == "1" && "$model" != rtdetr_* ]] && args+=(--export-trt)
  args+=("$@")

  log ">>> [START] External ${model_key} (seed=${seed}) -> log=$job_log"
  if "$PYTHON_BIN" "$PROJ/baselines/run_external_baselines.py" "${args[@]}" 2>&1 | tee -a "$job_log" >> "$QUEUE_LOG"; then
    log "<<< [DONE]  External ${model_key} (seed=${seed})"
    PASSED+=("ext:${model_key}:s${seed}")
  else
    local rc=$?
    log "<<< [FAIL]  External ${model_key} (seed=${seed}, exit=${rc}) -- 继续执行下一项！"
    FAILED+=("ext:${model_key}:s${seed}(rc=${rc})")
  fi
}

run_distill_job() {
  local label="$1"
  local group="$2"
  local seed="$3"
  shift 3

  if has_completed_distill "$group" "$seed" "$FAST"; then
    log "[SKIP] ${group} (seed=${seed}, fast=${FAST}) 已存在 completed 结果"
    SKIPPED+=("kd:${label}")
    return 0
  fi

  local gdir="$DISTILLS_ROOT/$group"
  mkdir -p "$gdir"
  local job_log="$gdir/run_${TS}.log"
  ln -sfn "run_${TS}.log" "$gdir/latest.log" 2>/dev/null || true

  local args=(
    --teacher-run "$TEACHER_RUN"
    --epochs "$EPOCHS_KD"
    --lr "$LR_KD"
    --seed "$seed"
    --distills-dir "$DISTILLS_ROOT"
    --data-dir "$DATA_DIR"
    "$@"
  )
  [[ "$FAST" == "1" ]] && args+=(--fast)

  local before_ts
  before_ts="$(date +%s)"
  log ">>> [START] Distill ${label} (${group}, seed=${seed}) -> log=$job_log"
  if "$PYTHON_BIN" "$PROJ/distill.py" "${args[@]}" 2>&1 | tee -a "$job_log" >> "$QUEUE_LOG"; then
    if [[ "$EXPORT_KD_AFTER" == "1" ]]; then
      local latest_run
      latest_run="$("$PYTHON_BIN" - "$gdir" "$before_ts" << 'PYEOF'
import sys
from pathlib import Path
d = Path(sys.argv[1])
ts = float(sys.argv[2])
cands = [(p.stat().st_mtime, p.parent) for p in d.glob("*/distill_report.json") if p.stat().st_mtime >= ts - 5]
if cands:
    cands.sort(key=lambda x: x[0])
    print(str(cands[-1][1]))
PYEOF
)"
      if [[ -n "$latest_run" ]]; then
        log "    [Export] 自动导出 TRT FP16: $latest_run"
        "$PYTHON_BIN" "$PROJ/export.py" "$latest_run" --checkpoint best --engines fp16 --ort-python "$ORT_PYTHON" >> "$job_log" 2>&1 || log "    [WARN] export.py 失败（不影响训练结果）"
        "$PYTHON_BIN" "$PROJ/analyze_export.py" "$latest_run" --checkpoint best --split test --data-dir "$DATA_DIR" --ort-python "$ORT_PYTHON" >> "$job_log" 2>&1 || log "    [WARN] analyze_export.py 失败"
      fi
    fi
    log "<<< [DONE]  Distill ${label}"
    PASSED+=("kd:${label}")
  else
    local rc=$?
    log "<<< [FAIL]  Distill ${label} (exit=${rc}) -- 继续执行下一项！"
    FAILED+=("kd:${label}(rc=${rc})")
  fi
}

# ============================================================
# Stage 1: 真官方 Ultralytics 核心横向基准 (~3.5~4.5 h)
# ============================================================
if [[ "$RUN_ULTRA_CORE" == "1" ]]; then
  log "================ STAGE 1: 真官方 Ultralytics 核心基准 ================"
  run_ext_job "yolo11s_true" ""        42 --epochs "$EPOCHS_YOLO"
  run_ext_job "yolo11n_true" ""        42 --epochs "$EPOCHS_YOLO"
  run_ext_job "yolov10n_true" ""       42 --epochs "$EPOCHS_YOLO"
  run_ext_job "yolo11n_true" "cls0025" 42 --epochs "$EPOCHS_YOLO" --cls-gain 0.025
fi

# ============================================================
# Stage 2: 第二阶段 seed=43 配对复现 (~4.5 h)
# ============================================================
run_kd_seed_block() {
  local S="$1"
  if [[ ! -d "$TEACHER_RUN" || ! -d "$ULTRA_STUDENT_RUN" || ! -d "$CV3W128_BASE" ]]; then
    log "[WARN] 缺少 TEACHER_RUN / ULTRA_STUDENT_RUN / CV3W128_BASE，跳过 seed=$S 蒸馏块"
    FAILED+=("kd_block:s${S}(missing_anchor)")
    return 0
  fi
  run_distill_job "pu_ft_s${S}" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny_ft" "$S" \
    --student-run "$ULTRA_STUDENT_RUN" --student-checkpoint pruned_init --no-kd --tag ft

  run_distill_job "pu_kd_s${S}" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny_kd" "$S" \
    --student-run "$ULTRA_STUDENT_RUN" --student-checkpoint pruned_init \
    --feat-mode cwd --feat-gain 0.25 --dfl-gain 0.5 --cls-gain 0.25 --tag kd

  run_distill_job "pn_ft_s${S}" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_ft" "$S" \
    --student-base-run "$CV3W128_BASE" --preset nano_p45 --criterion taylor1 --no-kd --tag ft

  run_distill_job "pn_kd_s${S}" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd" "$S" \
    --student-base-run "$CV3W128_BASE" --preset nano_p45 --criterion taylor1 \
    --feat-mode cwd --feat-gain 0.25 --dfl-gain 0.5 --cls-gain 0.25 --tag kd

  run_distill_job "pc_ft_s${S}" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_compact_p45_ft" "$S" \
    --student-run "$TEACHER_RUN" --student-checkpoint pruned_init --no-kd --tag ft
}

if [[ "$RUN_KD_SEED43" == "1" ]]; then
  log "================ STAGE 2: 第二阶段 seed=43 配对复现 ================"
  run_kd_seed_block 43
fi

# ============================================================
# Stage 3 (可选): 第二阶段 seed=44 补齐完整 3-seed (~4.5 h)
# ============================================================
if [[ "$RUN_KD_SEED44" == "1" ]]; then
  log "================ STAGE 3: 第二阶段 seed=44 补齐 3-seed ================"
  run_kd_seed_block 44
fi

# ============================================================
# Stage 4 (可选): 真蒸馏组件消融 (P-U, seed=42, ~3.6 h)
# ============================================================
if [[ "$RUN_KD_ABLATION" == "1" ]]; then
  log "================ STAGE 4: P-U seed=42 蒸馏组件消融 ================"
  if [[ ! -d "$TEACHER_RUN" || ! -d "$ULTRA_STUDENT_RUN" ]]; then
    log "[WARN] 缺少 TEACHER_RUN / ULTRA_STUDENT_RUN，跳过消融块"
    FAILED+=("kd_ablation(missing_anchor)")
  else
    run_distill_job "ab_feat_only" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny_ab_feat" 42 \
      --student-run "$ULTRA_STUDENT_RUN" --student-checkpoint pruned_init \
      --feat-mode cwd --feat-gain 0.25 --dfl-gain 0.0 --cls-gain 0.0 --tag ab_feat

    run_distill_job "ab_dfl_only" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny_ab_dfl" 42 \
      --student-run "$ULTRA_STUDENT_RUN" --student-checkpoint pruned_init \
      --feat-mode cwd --feat-gain 0.0 --dfl-gain 0.5 --cls-gain 0.0 --tag ab_dfl

    run_distill_job "ab_cls_only" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny_ab_cls" 42 \
      --student-run "$ULTRA_STUDENT_RUN" --student-checkpoint pruned_init \
      --feat-mode cwd --feat-gain 0.0 --dfl-gain 0.0 --cls-gain 0.25 --tag ab_cls

    run_distill_job "ab_cwd_nomask" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny_ab_nomask" 42 \
      --student-run "$ULTRA_STUDENT_RUN" --student-checkpoint pruned_init \
      --feat-mode cwd --feat-gain 0.25 --dfl-gain 0.0 --cls-gain 0.0 \
      --fg-mask-weight 1.0 --bg-mask-weight 1.0 --tag ab_nomask
  fi
fi

# ============================================================
# Stage 5 (可选): 更多外部 SOTA 横向基准 (~5+ h)
# ============================================================
if [[ "$RUN_EXTRA_SOTA" == "1" ]]; then
  log "================ STAGE 5: 更多外部 SOTA 基准 ================"
  run_ext_job "yolov8n_true"  "" 42 --epochs "$EPOCHS_YOLO"
  run_ext_job "yolov8s_true"  "" 42 --epochs "$EPOCHS_YOLO"
  run_ext_job "yolov10s_true" "" 42 --epochs "$EPOCHS_YOLO"
  run_ext_job "yolo11n_p2"    "" 42 --epochs "$EPOCHS_YOLO"
  run_ext_job "yolov5n_true"  "" 42 --epochs "$EPOCHS_YOLO"
  run_ext_job "yolov5s_true"  "" 42 --epochs "$EPOCHS_YOLO"
  run_ext_job "rtdetr_l"      "" 42 --epochs "$EPOCHS_RTDETR"
fi

# ============================================================
# 汇总全部结果 -> baselines/p0_tonight_summary.{csv,md}
# ============================================================
log "================ 汇总全部 P0 补训结果 ================"
"$PYTHON_BIN" - "$ROOT/$PROJ" "$EXT_ROOT" "$DISTILLS_ROOT" "$BASELINES_ROOT" << 'PYEOF' 2>&1 | tee -a "$QUEUE_LOG"
import csv, json, statistics, sys
from collections import defaultdict
from pathlib import Path

proj, ext_root, distills_root, out_dir = map(Path, sys.argv[1:5])
rows = []

# 1. External / true official Ultralytics baselines
for sp in sorted(ext_root.glob("*/*/summary.json")):
    try:
        d = json.loads(sp.read_text(encoding="utf-8"))
        if d.get("status") != "completed":
            continue
        t = (d.get("eval") or {}).get("test") or {}
        v = (d.get("eval") or {}).get("val") or {}
        c = d.get("cost") or {}
        ex = d.get("export") or {}
        rows.append({
            "group": d.get("framework", "external"),
            "model": sp.parents[1].name,
            "run": sp.parent.name,
            "params_m": c.get("params_m", "-"),
            "gflops": c.get("gflops", "-"),
            "torch_ms": c.get("latency_mean_ms", "-"),
            "trt_ms": ex.get("trt_fp16_mean_ms", "-"),
            "trt_mb": ex.get("trt_fp16_mb", "-"),
            "val_m50": round(v.get("map50", 0) * 100, 2) if v else "-",
            "test_m50": round(t.get("map50", 0) * 100, 2) if t else "-",
            "test_m50_95": round(t.get("map", 0) * 100, 2) if t else "-",
            "tiny_r": round(t.get("tiny_recall", 0) * 100, 2) if t else "-",
            "tp_fp_fn": f"{t.get('tp_at_conf','-')}/{t.get('fp_at_conf','-')}/{t.get('fn_at_conf','-')}",
        })
    except Exception:
        continue

# 2. Phase 2 prunes (seed=42 anchors) + distills (seed=42/43/44 + ablations)
kd_groups = defaultdict(list)
sources = [
    ("prune_s42", proj / "prunes" / "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_compact_p45"),
    ("prune_s42", proj / "prunes" / "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny"),
]
for d in sorted(distills_root.iterdir()):
    if d.is_dir():
        sources.append(("distill", d))

for tag_src, gpath in sources:
    if not gpath.is_dir():
        continue
    for sp in sorted(gpath.glob("*/summary.json")):
        try:
            rd = sp.parent
            s = json.loads(sp.read_text(encoding="utf-8"))
            if s.get("status") != "completed":
                continue
            t = (s.get("eval") or s.get("test_eval") or {}).get("test") or {}
            v = (s.get("eval") or {}).get("val") or {}
            pm = gf = lat = "-"
            cc = sorted(rd.glob("module_cost/best_img*_b1/summary.json"))
            if cc:
                for mod in json.loads(cc[-1].read_text(encoding="utf-8")).get("modules", []):
                    if mod.get("module") == "<root>":
                        pm = round(mod["parameters_total"] / 1e6, 3)
                        gf = round(mod["estimated_flops_per_forward"] / 1e9, 2)
                        lat = round(float(mod.get("graph_latency_mean_ms") or mod.get("latency_mean_ms") or 0), 2)
                        break
            tiny = "-"
            hp = rd / "head_analysis" / "test_best" / "head_summary.json"
            if hp.is_file():
                for sb in json.loads(hp.read_text(encoding="utf-8")).get("joint_attribution_by_scale", []):
                    if sb.get("bucket") == "tiny":
                        tiny = round(sb.get("recall", 0) * 100, 2)
                        break
            tp = fp = fn = "-"
            fnp = rd / "fn_analysis" / "test_best" / "fn_summary.json"
            if fnp.is_file():
                fd = json.loads(fnp.read_text(encoding="utf-8"))
                tp, fn = fd.get("total_tp", "-"), fd.get("total_fn", "-")
            pm_p = rd / "predictions" / "test" / "metrics.json"
            if pm_p.is_file():
                fp = json.loads(pm_p.read_text(encoding="utf-8")).get("fp_at_conf", fp)
            row = {
                "group": tag_src,
                "model": gpath.name,
                "run": rd.name,
                "params_m": pm,
                "gflops": gf,
                "torch_ms": lat,
                "trt_ms": "-",
                "trt_mb": "-",
                "val_m50": round(v.get("map50", 0) * 100, 2) if v else "-",
                "test_m50": round(t.get("map50", 0) * 100, 2) if t else "-",
                "test_m50_95": round(t.get("map", 0) * 100, 2) if t else "-",
                "tiny_r": tiny,
                "tp_fp_fn": f"{tp}/{fp}/{fn}",
            }
            rows.append(row)
            if t and "_fast_" not in rd.name and ("V1" in rd.name or "V2" in rd.name):
                if "kd_seed42_V1" in rd.name and "ultra_tiny_kd" in gpath.name:
                    continue  # skip legacy superseded run from mean/std
                stat_key = gpath.name
                if tag_src == "prune_s42" and not stat_key.endswith("_ft"):
                    stat_key = f"{stat_key}_ft"
                kd_groups[stat_key].append((row["test_m50"], row["test_m50_95"], tiny))
        except Exception:
            continue

if rows:
    csv_out = out_dir / "p0_tonight_summary.csv"
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = [
        "# P0 核心补训总表（晨起速查）",
        "",
        "| 来源 | 模型 | Run | Params(M) | FLOPs(G) | Torch(ms) | TRT(ms) | TRT(MB) | val m50 | test m50 | test m50:95 | `<16px` | TP/FP/FN |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md.append(
            f"| `{r['group']}` | `{r['model']}` | `{r['run']}` | {r['params_m']} | {r['gflops']} | "
            f"{r['torch_ms']} | {r['trt_ms']} | {r['trt_mb']} | {r['val_m50']} | {r['test_m50']} | "
            f"{r['test_m50_95']} | {r['tiny_r']} | {r['tp_fp_fn']} |"
        )
    multi = {k: v for k, v in kd_groups.items() if len(v) >= 2}
    if multi:
        md += ["", "## 多种子统计（mean ± std）", "", "| 模型 | n | mAP@0.5 (%) | mAP@0.5:0.95 (%) | `<16px` (%) |", "|---|---:|---:|---:|---:|"]
        for k, vals in sorted(multi.items()):
            m50s = [x[0] for x in vals if isinstance(x[0], (int, float))]
            m95s = [x[1] for x in vals if isinstance(x[1], (int, float))]
            trys = [x[2] for x in vals if isinstance(x[2], (int, float))]
            fmt = lambda a: f"{statistics.mean(a):.2f} ± {statistics.stdev(a):.2f}" if len(a) >= 2 else (f"{a[0]:.2f}" if a else "-")
            md.append(f"| `{k}` | {len(vals)} | {fmt(m50s)} | {fmt(m95s)} | {fmt(trys)} |")
    md_out = out_dir / "p0_tonight_summary.md"
    md_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"汇总已生成:\n  {csv_out}\n  {md_out}")
PYEOF

log "============================================================"
log "P0 核心补训通宵队列结束！"
log "  PASSED  (${#PASSED[@]}): ${PASSED[*]:-none}"
log "  SKIPPED (${#SKIPPED[@]}): ${SKIPPED[*]:-none}"
log "  FAILED  (${#FAILED[@]}): ${FAILED[*]:-none}"
log "完整日志: $QUEUE_LOG"
log "晨起总表: $BASELINES_ROOT/p0_tonight_summary.md"
log "============================================================"
# 仅在全军覆没时返回非零，便于监控
if [[ "${#PASSED[@]}" -eq 0 && "${#SKIPPED[@]}" -eq 0 && "${#FAILED[@]}" -gt 0 ]]; then
  exit 1
fi
exit 0
