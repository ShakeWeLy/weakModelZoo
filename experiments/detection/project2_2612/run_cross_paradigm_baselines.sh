#!/usr/bin/env bash
# 精简高性价比横向与跨范式基线补训脚本（4 个核心模型，预计 RTX 4090 总耗时 ~4.5~5.5 小时）：
#   1. yolo11n_p2          (scratch,  100 ep, bs=16, FP32, TRT FP16) -> 最关键强基线：回答“是否只是加了 P2 头？”
#   2. yolov8n_true        (scratch,  100 ep, bs=16, FP32, TRT FP16) -> 上一代主流轻量 YOLO 对照
#   3. fasterrcnn_r50_fpn  (backbone,  50 ep, bs=8,  FP32)           -> 经典两阶段 Anchor-based 对照（无外网设 TV_INIT_MODE=scratch）
#   4. rtdetr_l            (scratch,   50 ep, bs=8,  FP32)           -> 端到端 Transformer 检测器对照（可选 RTDETR_INIT_MODE=coco）
#
# 特性：
#   - 防 SSH 断开、单项失败不中断队列、已完成项自动 [SKIP] 断点续跑
#   - yolo11n_p2 优先尝试 ultralytics 内置 spec；若版本缺失则自动回退到仓库校验版 baselines/specs/yolo11n-p2.yaml
#   - 结束后自动合并所有 baselines/external/* 与现有锚点生成 baselines/cross_paradigm_summary.{csv,md}
#
# 用法（仓库根目录）：
#   # 默认跑完 4 个模型（挂机推荐）：
#   nohup bash experiments/detection/project2_2612/run_cross_paradigm_baselines.sh > /dev/null 2>&1 &
#   tail -f experiments/detection/project2_2612/baselines/logs/cross_paradigm_latest.log
#
#   # 冒烟检查（每模型 1 ep + fast 20% 数据）：
#   FAST=1 EPOCHS_YOLO=1 EPOCHS_TV=1 EPOCHS_RTDETR=1 \
#     bash experiments/detection/project2_2612/run_cross_paradigm_baselines.sh
#
#   # 若服务器无外网无法下载 ResNet50 ImageNet 预训练权重，改用 scratch：
#   TV_INIT_MODE=scratch nohup bash experiments/detection/project2_2612/run_cross_paradigm_baselines.sh > /dev/null 2>&1 &

set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
BASELINES_ROOT="${BASELINES_ROOT:-$ROOT/$PROJ/baselines}"
EXT_ROOT="$BASELINES_ROOT/external"
LOG_DIR="$BASELINES_ROOT/logs"
P2_FALLBACK_YAML="$ROOT/$PROJ/baselines/specs/yolo11n-p2.yaml"
mkdir -p "$EXT_ROOT" "$LOG_DIR"

TS="$(date '+%Y%m%d_%H%M%S')"
QUEUE_LOG="$LOG_DIR/cross_paradigm_${TS}.log"
LATEST_LOG="$LOG_DIR/cross_paradigm_latest.log"
ln -sfn "cross_paradigm_${TS}.log" "$LATEST_LOG" 2>/dev/null || cp /dev/null "$LATEST_LOG"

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

# 开关与超参
FAST="${FAST:-0}"
FORCE="${FORCE:-0}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-8}"
RUN_YOLO11N_P2="${RUN_YOLO11N_P2:-1}"
RUN_YOLOV8N="${RUN_YOLOV8N:-1}"
RUN_FASTERRCNN="${RUN_FASTERRCNN:-1}"
RUN_RTDETR="${RUN_RTDETR:-1}"

EPOCHS_YOLO="${EPOCHS_YOLO:-100}"
EPOCHS_TV="${EPOCHS_TV:-50}"
EPOCHS_RTDETR="${EPOCHS_RTDETR:-50}"
BATCH_YOLO="${BATCH_YOLO:-16}"
BATCH_HEAVY="${BATCH_HEAVY:-8}"       # Faster R-CNN / RT-DETR 在 24GB 显存 FP32 下用 bs=8 更稳，防 OOM
TV_INIT_MODE="${TV_INIT_MODE:-backbone}"
RTDETR_INIT_MODE="${RTDETR_INIT_MODE:-scratch}"
EXPORT_TRT="${EXPORT_TRT:-1}"

PASSED=()
SKIPPED=()
FAILED=()

log "============================================================"
log "跨范式与强基线 4 模型队列启动 (PID=$$)"
log "DATA_DIR=$DATA_DIR | FAST=$FAST | FORCE=$FORCE | SEED=$SEED"
log "JOBS: yolo11n_p2=$RUN_YOLO11N_P2 yolov8n_true=$RUN_YOLOV8N fasterrcnn=$RUN_FASTERRCNN rtdetr_l=$RUN_RTDETR"
log "EPOCHS: YOLO=$EPOCHS_YOLO (bs=$BATCH_YOLO) | TV=$EPOCHS_TV (bs=$BATCH_HEAVY, init=$TV_INIT_MODE) | RTDETR=$EPOCHS_RTDETR (bs=$BATCH_HEAVY, init=$RTDETR_INIT_MODE)"
log "EXPORT_TRT=$EXPORT_TRT | P2_FALLBACK_YAML=$P2_FALLBACK_YAML"

"$PYTHON_BIN" - << 'PYEOF' 2>&1 | tee -a "$QUEUE_LOG"
import platform, shutil, subprocess, torch
print(f"Host: {platform.node()} | PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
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

if [[ ! -d "$ROOT/$DATA_DIR/images/train" ]]; then
  log "[ERROR] 数据集目录不存在: $ROOT/$DATA_DIR/images/train"
  exit 2
fi

has_completed_ext() {
  local model_key="$1"
  local init_mode="$2"
  local seed="$3"
  local fast_flag="$4"
  [[ "$FORCE" == "1" ]] && return 1
  "$PYTHON_BIN" - "$EXT_ROOT/$model_key" "$init_mode" "$seed" "$fast_flag" << 'PYEOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
want_init = sys.argv[2]
seed = int(sys.argv[3])
want_fast = sys.argv[4] == "1"
if not d.is_dir():
    sys.exit(1)
for sp in sorted(d.glob("*/summary.json")):
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
        if data.get("status") != "completed":
            continue
        if bool(data.get("fast", False)) != want_fast:
            continue
        if data.get("init_mode") and data.get("init_mode") != want_init:
            continue
        if f"_seed{seed}" in sp.parent.name:
            sys.exit(0)
    except Exception:
        continue
sys.exit(1)
PYEOF
}

resolve_yolo11n_p2_spec() {
  "$PYTHON_BIN" - "$P2_FALLBACK_YAML" << 'PYEOF'
import sys
from pathlib import Path
fallback = Path(sys.argv[1])
try:
    from ultralytics import YOLO
    for cand in ("yolo11n-p2.yaml", "yolo11-p2.yaml"):
        try:
            m = YOLO(cand)
            n = sum(p.numel() for p in m.model.parameters())
            # Ensure we truly resolved scale n (~2.6~3.0M), not s/m default
            if 1_500_000 <= n <= 4_000_000:
                print(cand)
                sys.exit(0)
        except Exception:
            continue
except Exception:
    pass
print(str(fallback))
PYEOF
}

run_job() {
  local model="$1"
  local init_mode="$2"
  local epochs="$3"
  local bs="$4"
  local extra_trt="$5"
  shift 5

  if has_completed_ext "$model" "$init_mode" "$SEED" "$FAST"; then
    log "[SKIP] ${model} (init=${init_mode}, seed=${SEED}, fast=${FAST}) 已存在 completed 结果"
    SKIPPED+=("${model}:${init_mode}")
    return 0
  fi

  local job_dir="$EXT_ROOT/$model"
  mkdir -p "$job_dir"
  local job_log="$job_dir/queue_${TS}.log"
  local args=(
    -m "$model"
    --data-dir "$DATA_DIR"
    --out-root "$EXT_ROOT"
    --init-mode "$init_mode"
    --epochs "$epochs"
    --batch-size "$bs"
    --num-workers "$NUM_WORKERS"
    --seed "$SEED"
    --latency-warmup 20
    --latency-runs 100
  )
  [[ "$FAST" == "1" ]] && args+=(--fast)
  [[ "$extra_trt" == "1" && "$EXPORT_TRT" == "1" ]] && args+=(--export-trt)
  args+=("$@")

  log ">>> [START] ${model} (init=${init_mode}, ep=${epochs}, bs=${bs}) -> log=$job_log"
  if "$PYTHON_BIN" "$PROJ/baselines/run_external_baselines.py" "${args[@]}" 2>&1 | tee -a "$job_log" >> "$QUEUE_LOG"; then
    log "<<< [DONE]  ${model}"
    PASSED+=("${model}:${init_mode}")
  else
    local rc=$?
    log "<<< [FAIL]  ${model} (exit=${rc}) -- 继续执行下一项！"
    FAILED+=("${model}:${init_mode}(rc=${rc})")
  fi
}

if [[ "$RUN_YOLO11N_P2" == "1" ]]; then
  P2_SPEC="$(resolve_yolo11n_p2_spec)"
  log "[Spec] yolo11n_p2 -> $P2_SPEC"
  run_job "yolo11n_p2" "scratch" "$EPOCHS_YOLO" "$BATCH_YOLO" 1 --ultralytics-spec "$P2_SPEC"
fi

if [[ "$RUN_YOLOV8N" == "1" ]]; then
  run_job "yolov8n_true" "scratch" "$EPOCHS_YOLO" "$BATCH_YOLO" 1
fi

if [[ "$RUN_FASTERRCNN" == "1" ]]; then
  run_job "fasterrcnn_r50_fpn" "$TV_INIT_MODE" "$EPOCHS_TV" "$BATCH_HEAVY" 0
fi

if [[ "$RUN_RTDETR" == "1" ]]; then
  run_job "rtdetr_l" "$RTDETR_INIT_MODE" "$EPOCHS_RTDETR" "$BATCH_HEAVY" 0
fi

# 汇总所有外部基准（含昨晚已跑完的 yolo11s_true / yolo11n_true / yolov10n_true + 本轮新增 4 个）
log "================ 汇总跨范式基准对比总表 ================"
"$PYTHON_BIN" - "$EXT_ROOT" "$BASELINES_ROOT" << 'PYEOF' 2>&1 | tee -a "$QUEUE_LOG"
import csv, json, sys
from pathlib import Path

ext_root, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for sp in sorted(ext_root.glob("*/*/summary.json")):
    try:
        d = json.loads(sp.read_text(encoding="utf-8"))
        if d.get("status") != "completed" or bool(d.get("fast", False)) or "_fast_" in sp.parent.name:
            continue
        t = (d.get("eval") or {}).get("test") or {}
        v = (d.get("eval") or {}).get("val") or {}
        c = d.get("cost") or {}
        ex = d.get("export") or {}
        rows.append({
            "framework": d.get("framework", "external"),
            "model": sp.parents[1].name,
            "init": d.get("init_mode", "-"),
            "spec": d.get("spec", "-"),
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

if rows:
    csv_out = out_dir / "cross_paradigm_summary.csv"
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = [
        "# 跨范式与外部强基线汇总总表（全量 Det_Fly，不含 fast）",
        "",
        "| 框架 | 模型 | 初始化 | Params(M) | FLOPs(G) | Torch(ms) | TRT(ms) | TRT(MB) | val m50 | test m50 | test m50:95 | `<16px` | TP/FP/FN |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md.append(
            f"| `{r['framework']}` | `{r['model']}` | `{r['init']}` | {r['params_m']} | {r['gflops']} | "
            f"{r['torch_ms']} | {r['trt_ms']} | {r['trt_mb']} | {r['val_m50']} | {r['test_m50']} | "
            f"{r['test_m50_95']} | {r['tiny_r']} | {r['tp_fp_fn']} |"
        )
    md_out = out_dir / "cross_paradigm_summary.md"
    md_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n汇总已保存:\n  {csv_out}\n  {md_out}")
PYEOF

log "============================================================"
log "跨范式与强基线 4 模型队列结束！"
log "  PASSED  (${#PASSED[@]}): ${PASSED[*]:-none}"
log "  SKIPPED (${#SKIPPED[@]}): ${SKIPPED[*]:-none}"
log "  FAILED  (${#FAILED[@]}): ${FAILED[*]:-none}"
log "完整日志: $QUEUE_LOG"
log "汇总总表: $BASELINES_ROOT/cross_paradigm_summary.md"
log "============================================================"
if [[ "${#PASSED[@]}" -eq 0 && "${#SKIPPED[@]}" -eq 0 && "${#FAILED[@]}" -gt 0 ]]; then
  exit 1
fi
exit 0
