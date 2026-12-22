#!/usr/bin/env bash
# Det_Fly_SceneSplit 无泄漏跨场景泛化对照队列脚本（默认 --fast 试水，FAST=0 可切全量 100%）
#
# 目录隔离（完全不污染原 Det_Fly 实验的 runs/ prunes/ distills/）：
#   - 基座重训: experiments/detection/project2_2612/scene_split/runs/<Model>/<Run>/
#   - 分层剪枝: experiments/detection/project2_2612/scene_split/prunes/<Model>/<Run>/
#   - 知识蒸馏: experiments/detection/project2_2612/scene_split/distills/<Model>/<Run>/
#   - 跨梯汇总: experiments/detection/project2_2612/scene_split/scene_split_summary.{csv,md}
#
# 7 组核心梯度（均在无泄漏 Det_Fly_SceneSplit 上从零链路构建，严禁复用旧集权重）：
#   Stage A (Base):
#     1. yolo11s_official_seed42                           (11.715M 原版基线)
#     2. yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42 (3.345M Part I 满血基座)
#   Stage B (Prune from Stage-A cv3w128):
#     3. compact_p45                                       (1.097M 中度剪枝 + Teacher)
#     4. ultra_tiny                                        (0.777M 轻量化纯微调)
#   Stage C (Distill & Extreme from Stage-A/B):
#     5. nano_p45_ft                                       (0.523M 极限剪枝纯微调)
#     6. nano_p45_kd                                       (0.523M 极限剪枝 + 修复版三维 KD)
#     7. ultra_tiny_kd                                     (0.777M 同 pruned_init 起点 + 修复版三维 KD)
#
# 用法（仓库根目录）:
#   # 默认 FAST=1 试水（train/val/test=6/2/3 无泄漏集，Base=100ep*20%, Prune/KD=30ep*20%，约 2.5h）
#   nohup bash experiments/detection/project2_2612/run_scene_split_benchmark.sh > /dev/null 2>&1 &
#
#   # 极速摸底（Base 也压到 50ep*20%，约 1.5h）
#   BASE_EPOCHS=50 nohup bash experiments/detection/project2_2612/run_scene_split_benchmark.sh > /dev/null 2>&1 &
#
#   # 正式全量跑（100% batch: Base=100ep, Prune/KD=50ep）
#   FAST=0 nohup bash experiments/detection/project2_2612/run_scene_split_benchmark.sh > /dev/null 2>&1 &

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DATA_DIR="${DATA_DIR:-data/Det_Fly_SceneSplit}"
OUT_DIR="${OUT_DIR:-scene_split}"
OUT_ROOT="$ROOT/$PROJ/$OUT_DIR"
[[ "$OUT_DIR" = /* ]] && OUT_ROOT="$OUT_DIR"

RUNS_ROOT="$OUT_ROOT/runs"
PRUNES_ROOT="$OUT_ROOT/prunes"
DISTILLS_ROOT="$OUT_ROOT/distills"
LOG_DIR="$OUT_ROOT/logs"
mkdir -p "$RUNS_ROOT" "$PRUNES_ROOT" "$DISTILLS_ROOT" "$LOG_DIR"

TS="$(date '+%Y%m%d_%H%M%S')"
QUEUE_LOG="$LOG_DIR/scene_split_${TS}.log"
LATEST_QUEUE_LOG="$LOG_DIR/latest.log"
ACTIVE_LOG="$QUEUE_LOG"

on_error() {
  local rc=$?
  local line=$1
  echo "" | tee -a "$QUEUE_LOG"
  echo "============================================================" | tee -a "$QUEUE_LOG"
  echo "[ERROR] run_scene_split_benchmark.sh 在第 ${line} 行失败 (exit=${rc})" | tee -a "$QUEUE_LOG"
  echo "队列日志: $QUEUE_LOG" | tee -a "$QUEUE_LOG"
  echo "当前模型日志: $ACTIVE_LOG" | tee -a "$QUEUE_LOG"
  echo "============================================================" | tee -a "$QUEUE_LOG"
  cp "$QUEUE_LOG" "$LATEST_QUEUE_LOG" 2>/dev/null || true
  exit "$rc"
}
trap 'on_error $LINENO' ERR

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$HOME/envs/train_/bin/python" ]]; then
    PYTHON_BIN="$HOME/envs/train_/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

if [[ ! -f "$ROOT/$DATA_DIR/data.yaml" && ! -f "$DATA_DIR/data.yaml" ]]; then
  echo "[ERROR] 未找到场景隔离数据集: $DATA_DIR（请先运行 run_det_fly_scene_split.sh）" >&2
  exit 2
fi

FAST="${FAST:-1}"
BASE_EPOCHS="${BASE_EPOCHS:-}"
if [[ "$FAST" == "1" ]]; then
  SUB_EPOCHS="${SUB_EPOCHS:-30}"
else
  SUB_EPOCHS="${SUB_EPOCHS:-50}"
fi
SUB_LR="${SUB_LR:-0.002}"
CRITERION="${CRITERION:-taylor1}"
CALIB_BATCHES="${CALIB_BATCHES:-16}"
CALIB_BS="${CALIB_BS:-8}"

OFFICIAL_MODEL="${OFFICIAL_MODEL:-yolo11s_official_seed42}"
CV3W128_MODEL="${CV3W128_MODEL:-yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42}"

RUN_BASE="${RUN_BASE:-1}"
RUN_PRUNE="${RUN_PRUNE:-1}"
RUN_DISTILL="${RUN_DISTILL:-1}"

# 可通过环境变量直接指定已有 Stage A/B run（断点续跑用）
EXISTING_CV3W128_RUN="${EXISTING_CV3W128_RUN:-}"
EXISTING_COMPACT_RUN="${EXISTING_COMPACT_RUN:-}"
EXISTING_ULTRA_RUN="${EXISTING_ULTRA_RUN:-}"

init_job_log() {
  local base_dir="$1"
  local model_group="$2"
  local mdir="$base_dir/$model_group"
  mkdir -p "$mdir"
  local mlog="$mdir/run_${TS}.log"
  ACTIVE_LOG="$mlog"
  {
    echo "============================================================"
    echo "Model    : $model_group"
    echo "DataDir  : $DATA_DIR"
    echo "Fast     : $FAST"
    echo "Started  : $(date '+%F %T')"
    echo "============================================================"
  } > "$mlog"
  echo "$mlog"
}

sync_job_log() {
  local base_dir="$1"
  local model_group="$2"
  local mlog="$3"
  cp "$mlog" "$base_dir/$model_group/latest.log" 2>/dev/null || true
}

find_latest_run() {
  local model_dir="$1"
  local marker="$2"
  local since_ts="$3"
  "$PYTHON_BIN" - "$model_dir" "$marker" "$since_ts" << 'PYEOF'
import sys
from pathlib import Path
d, marker, since = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
cands = [
    (p.stat().st_mtime, p.parent)
    for p in d.glob(f"*/{marker}")
    if p.stat().st_mtime >= since - 5
]
if not cands:
    cands = [(p.stat().st_mtime, p.parent) for p in d.glob(f"*/{marker}")]
if cands:
    cands.sort(key=lambda x: x[0])
    print(str(cands[-1][1]))
PYEOF
}

{
  echo "============================================================"
  echo "Det_Fly_SceneSplit 无泄漏跨场景对比实验启动: $(date '+%F %T')"
  echo "ROOT        : $ROOT"
  echo "DATA_DIR    : $DATA_DIR"
  echo "OUT_ROOT    : $OUT_ROOT"
  echo "PYTHON_BIN  : $PYTHON_BIN"
  echo "FAST        : $FAST (BASE_EPOCHS=${BASE_EPOCHS:-model_default}, SUB_EPOCHS=$SUB_EPOCHS, SUB_LR=$SUB_LR)"
  echo "STAGES      : RUN_BASE=$RUN_BASE RUN_PRUNE=$RUN_PRUNE RUN_DISTILL=$RUN_DISTILL"
  echo "============================================================"
} | tee -a "$QUEUE_LOG"

# ------------------------------------------------------------
# Stage A: 从头训练 2 个基座模型（YOLO11_official vs cv3w128）
# ------------------------------------------------------------
CV3W128_RUN="$EXISTING_CV3W128_RUN"

if [[ "$RUN_BASE" == "1" ]]; then
  for mname in "$OFFICIAL_MODEL" "$CV3W128_MODEL"; do
    MODEL_DISPLAY="$("$PYTHON_BIN" - "$PROJ/configs/models/${mname}.toml" << 'PYEOF'
import sys, tomllib
from pathlib import Path
cfg = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(cfg.get("model", {}).get("display_name") or sys.argv[1])
PYEOF
)"
    MLOG="$(init_job_log "$RUNS_ROOT" "$MODEL_DISPLAY")"
    BEFORE_TS="$(date +%s)"
    {
      echo ">>> [$(date '+%F %T')] Stage A 训练: $mname -> $RUNS_ROOT/$MODEL_DISPLAY"
      TRAIN_ARGS=(
        -m "$mname"
        --set "dataset.data_dir=\"$DATA_DIR\""
        --set "experiments.runs_dir=\"$RUNS_ROOT\""
      )
      [[ "$FAST" == "1" ]] && TRAIN_ARGS+=(--fast)
      [[ -n "$BASE_EPOCHS" ]] && TRAIN_ARGS+=(--epochs "$BASE_EPOCHS")
      "$PYTHON_BIN" "$PROJ/train.py" "${TRAIN_ARGS[@]}"
      echo ">>> [$(date '+%F %T')] Stage A 完成: $mname"
    } 2>&1 | tee -a "$MLOG" "$QUEUE_LOG"
    sync_job_log "$RUNS_ROOT" "$MODEL_DISPLAY" "$MLOG"

    if [[ "$mname" == "$CV3W128_MODEL" && -z "$CV3W128_RUN" ]]; then
      CV3W128_RUN="$(find_latest_run "$RUNS_ROOT/$MODEL_DISPLAY" "summary.json" "$BEFORE_TS")"
    fi
  done
elif [[ -z "$CV3W128_RUN" ]]; then
  CV3W128_RUN="$(find_latest_run "$RUNS_ROOT/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128" "summary.json" 0)"
fi

if [[ "$RUN_PRUNE" == "1" || "$RUN_DISTILL" == "1" ]]; then
  if [[ -z "$CV3W128_RUN" || ! -d "$CV3W128_RUN" ]]; then
    echo "[ERROR] 未定位到 Stage A cv3w128 run 目录: $CV3W128_RUN" | tee -a "$QUEUE_LOG" >&2
    exit 2
  fi
  echo ">>> 锁定 Stage A cv3w128 基座: $CV3W128_RUN" | tee -a "$QUEUE_LOG"
fi

# ------------------------------------------------------------
# Stage B: 基于场景隔离版 cv3w128 执行分层剪枝 (compact_p45 / ultra_tiny)
# ------------------------------------------------------------
COMPACT_RUN="$EXISTING_COMPACT_RUN"
ULTRA_RUN="$EXISTING_ULTRA_RUN"

if [[ "$RUN_PRUNE" == "1" ]]; then
  for preset in compact_p45 ultra_tiny; do
    MODEL_GROUP="YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_${preset}"
    MLOG="$(init_job_log "$PRUNES_ROOT" "$MODEL_GROUP")"
    BEFORE_TS="$(date +%s)"
    {
      echo ">>> [$(date '+%F %T')] Stage B 剪枝: preset=$preset <- $(basename "$CV3W128_RUN")"
      PRUNE_ARGS=(
        "$CV3W128_RUN"
        --preset "$preset"
        --criterion "$CRITERION"
        --calib-batches "$CALIB_BATCHES"
        --calib-batch-size "$CALIB_BS"
        --finetune-epochs "$SUB_EPOCHS"
        --lr "$SUB_LR"
        --prunes-dir "$PRUNES_ROOT"
        --data-dir "$DATA_DIR"
      )
      [[ "$FAST" == "1" ]] && PRUNE_ARGS+=(--fast)
      "$PYTHON_BIN" "$PROJ/prune.py" "${PRUNE_ARGS[@]}"
      echo ">>> [$(date '+%F %T')] Stage B 完成: $MODEL_GROUP"
    } 2>&1 | tee -a "$MLOG" "$QUEUE_LOG"
    sync_job_log "$PRUNES_ROOT" "$MODEL_GROUP" "$MLOG"

    if [[ "$preset" == "compact_p45" && -z "$COMPACT_RUN" ]]; then
      COMPACT_RUN="$(find_latest_run "$PRUNES_ROOT/$MODEL_GROUP" "prune_report.json" "$BEFORE_TS")"
    elif [[ "$preset" == "ultra_tiny" && -z "$ULTRA_RUN" ]]; then
      ULTRA_RUN="$(find_latest_run "$PRUNES_ROOT/$MODEL_GROUP" "prune_report.json" "$BEFORE_TS")"
    fi
  done
else
  [[ -z "$COMPACT_RUN" ]] && COMPACT_RUN="$(find_latest_run "$PRUNES_ROOT/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_compact_p45" "prune_report.json" 0)"
  [[ -z "$ULTRA_RUN" ]] && ULTRA_RUN="$(find_latest_run "$PRUNES_ROOT/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny" "prune_report.json" 0)"
fi

# ------------------------------------------------------------
# Stage C: 知识蒸馏 + nano_p45 极限对照 (0.777M KD + 0.523M FT/KD)
# ------------------------------------------------------------
if [[ "$RUN_DISTILL" == "1" ]]; then
  if [[ -z "$COMPACT_RUN" || ! -d "$COMPACT_RUN" ]]; then
    echo "[ERROR] 未定位到 Stage B compact_p45 Teacher run: $COMPACT_RUN" | tee -a "$QUEUE_LOG" >&2
    exit 2
  fi
  if [[ -z "$ULTRA_RUN" || ! -d "$ULTRA_RUN" ]]; then
    echo "[ERROR] 未定位到 Stage B ultra_tiny run: $ULTRA_RUN" | tee -a "$QUEUE_LOG" >&2
    exit 2
  fi

  COMMON_KD_ARGS=(
    --teacher-run "$COMPACT_RUN"
    --feat-mode cwd
    --feat-gain 0.25
    --dfl-gain 0.5
    --cls-gain 0.25
    --epochs "$SUB_EPOCHS"
    --lr "$SUB_LR"
    --distills-dir "$DISTILLS_ROOT"
    --data-dir "$DATA_DIR"
  )
  [[ "$FAST" == "1" ]] && COMMON_KD_ARGS+=(--fast)

  run_stage_c() {
    local model_group="$1"; shift
    local mlog
    mlog="$(init_job_log "$DISTILLS_ROOT" "$model_group")"
    {
      echo ">>> [$(date '+%F %T')] Stage C 启动: $model_group"
      "$PYTHON_BIN" "$PROJ/distill.py" "$@"
      echo ">>> [$(date '+%F %T')] Stage C 完成: $model_group"
    } 2>&1 | tee -a "$mlog" "$QUEUE_LOG"
    sync_job_log "$DISTILLS_ROOT" "$model_group" "$mlog"
  }

  run_stage_c "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_ft" \
    --student-base-run "$CV3W128_RUN" --preset nano_p45 --criterion "$CRITERION" --no-kd --tag ft \
    "${COMMON_KD_ARGS[@]}"

  run_stage_c "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd" \
    --student-base-run "$CV3W128_RUN" --preset nano_p45 --criterion "$CRITERION" --tag kd \
    "${COMMON_KD_ARGS[@]}"

  run_stage_c "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny_kd" \
    --student-run "$ULTRA_RUN" --student-checkpoint pruned_init --tag kd \
    "${COMMON_KD_ARGS[@]}"
fi

# ------------------------------------------------------------
# 汇总全部无泄漏场景隔离对照结果
# ------------------------------------------------------------
echo "" | tee -a "$QUEUE_LOG"
echo "== 汇总无泄漏跨场景对比表 ($OUT_ROOT/scene_split_summary.{csv,md})" | tee -a "$QUEUE_LOG"
"$PYTHON_BIN" - "$OUT_ROOT" << 'EOF' | tee -a "$QUEUE_LOG"
import csv, json, sys
from pathlib import Path

out_root = Path(sys.argv[1])
rows = []
for stage in ("runs", "prunes", "distills"):
    for sum_p in sorted((out_root / stage).glob("*/*/summary.json")):
        rd = sum_p.parent
        s = json.loads(sum_p.read_text(encoding="utf-8"))
        if s.get("status") != "completed":
            continue
        ev = s.get("eval") or s.get("test_eval") or {}
        val_m = ev.get("val") or {}
        tst_m = ev.get("test") or {}

        pm = gf = "-"
        cc = sorted(rd.glob("module_cost/best_img*_b1/summary.json"))
        if cc:
            for mod in json.loads(cc[-1].read_text(encoding="utf-8")).get("modules", []):
                if mod.get("module") == "<root>":
                    pm = f"{mod['parameters_total'] / 1e6:.3f}"
                    gf = f"{mod['estimated_flops_per_forward'] / 1e9:.2f}"
                    break

        tiny = "-"
        hp = rd / "head_analysis" / "test_best" / "head_summary.json"
        if hp.is_file():
            for sb in json.loads(hp.read_text(encoding="utf-8")).get("joint_attribution_by_scale", []):
                if sb.get("bucket") == "tiny":
                    tiny = f"{sb.get('recall', 0) * 100:.2f}%"
                    break

        tp = fn = cls_low = no_resp = "-"
        fnp = rd / "fn_analysis" / "test_best" / "fn_summary.json"
        if fnp.is_file():
            fd = json.loads(fnp.read_text(encoding="utf-8"))
            tp, fn = fd.get("total_tp", "-"), fd.get("total_fn", "-")
            bmap = {b["cause"]: b["fn_count"] for b in fd.get("breakdown", [])}
            cls_low = bmap.get("cls_low", "-")
            no_resp = bmap.get("no_response", "-")

        rows.append({
            "stage": stage,
            "model_group": rd.parent.name,
            "run_name": rd.name,
            "params_m": pm,
            "gflops": gf,
            "val_map50_pct": f"{val_m.get('map50', 0) * 100:.2f}" if val_m else "-",
            "val_map50_95_pct": f"{val_m.get('map', 0) * 100:.2f}" if val_m else "-",
            "test_map50_pct": f"{tst_m.get('map50', 0) * 100:.2f}" if tst_m else "-",
            "test_map50_95_pct": f"{tst_m.get('map', 0) * 100:.2f}" if tst_m else "-",
            "test_p_pct": f"{tst_m.get('precision', 0) * 100:.2f}" if tst_m else "-",
            "test_r_pct": f"{tst_m.get('recall', 0) * 100:.2f}" if tst_m else "-",
            "tiny_recall": tiny,
            "tp": tp,
            "fn": fn,
            "cls_low": cls_low,
            "no_response": no_resp,
        })

if rows:
    csv_out = out_root / "scene_split_summary.csv"
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        "# Det_Fly_SceneSplit 无泄漏跨场景泛化对照汇总",
        "",
        "| Stage | 模型组 | Params(M) | FLOPs(G) | val mAP50 | val mAP50-95 | test mAP50 | test mAP50-95 | P / R | `<16px` | TP/FN (cls_low / no_resp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['stage']}` | `{r['model_group']}` | {r['params_m']} | {r['gflops']} | "
            f"{r['val_map50_pct']}% | {r['val_map50_95_pct']}% | "
            f"{r['test_map50_pct']}% | {r['test_map50_95_pct']}% | "
            f"{r['test_p_pct']}% / {r['test_r_pct']}% | {r['tiny_recall']} | "
            f"{r['tp']}/{r['fn']} ({r['cls_low']} / {r['no_resp']}) |"
        )
    md_out = out_root / "scene_split_summary.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
EOF

cp "$QUEUE_LOG" "$LATEST_QUEUE_LOG" 2>/dev/null || true
echo "============================================================" | tee -a "$QUEUE_LOG"
echo "全部无泄漏跨场景实验完成: $(date '+%F %T')" | tee -a "$QUEUE_LOG"
echo "汇总文件: $OUT_ROOT/scene_split_summary.md" | tee -a "$QUEUE_LOG"
echo "============================================================" | tee -a "$QUEUE_LOG"
