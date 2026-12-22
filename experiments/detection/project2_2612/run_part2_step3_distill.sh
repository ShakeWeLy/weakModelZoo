#!/usr/bin/env bash
# Part II 第三小节（知识蒸馏 + nano_p45 极限对照）服务器一键队列脚本。
#
# 目录与日志约定：
#   1. 所有结果写入独立根目录：experiments/detection/project2_2612/distills/<Model>/<Run>/
#   2. 每个模型的完整终端日志写入对应模型目录下：distills/<Model>/run_<时间戳>.log 与 latest.log
#   3. 自动生成跨实验汇总表：distills/part2_step3_summary.{csv,md}
#
# 默认队列（使用 cv3w128_prune_compact_p45 [1.097M, mAP50=94.92%, mAP=60.78%] 作为 Teacher）：
#   - 对照 1：nano_p45 (~0.523M, 8.83G FLOPs) 剪枝后直接微调 50ep（--no-kd）
#   - 对照 2：nano_p45 (~0.523M, 8.83G FLOPs) 同起点剪枝 + 三维蒸馏 50ep（Masked P2 CWD + DFL KL + Hard-BG Cls KD）
#   - 对照 3：cv3w128_prune_ultra_tiny (0.777M) 同起点 pruned_init + 三维蒸馏 50ep（精炼压 FP / 冲高 IoU）
#   - 可选 EXPORT_AFTER=1 自动导出 TensorRT FP16 引擎并压测对齐精度与耗时
#
# 用法（仓库根目录）：
#   # 推荐：全量 50ep 跑通 3 组对照并自动导出 TRT FP16
#   EXPORT_AFTER=1 nohup bash experiments/detection/project2_2612/run_part2_step3_distill.sh > /dev/null 2>&1 &
#
#   # 单独补跑某一项（例如仅补跑 nano_p45_kd 并自动导出 TRT FP16）
#   RUN_NANO_FT=0 RUN_NANO_KD=1 RUN_ULTRA_KD=0 EXPORT_AFTER=1 nohup bash experiments/detection/project2_2612/run_part2_step3_distill.sh > /dev/null 2>&1 &
#
#   # 先 --fast 30ep 快速试跑验证链路
#   FAST=1 EPOCHS=30 nohup bash experiments/detection/project2_2612/run_part2_step3_distill.sh > /dev/null 2>&1 &

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DISTILLS_DIR="${DISTILLS_DIR:-distills}"
DISTILLS_ROOT="$ROOT/$PROJ/$DISTILLS_DIR"
[[ "$DISTILLS_DIR" = /* ]] && DISTILLS_ROOT="$DISTILLS_DIR"
mkdir -p "$DISTILLS_ROOT"
TS="$(date '+%Y%m%d_%H%M%S')"
ACTIVE_LOG=""

on_error() {
  local rc=$?
  local line=$1
  echo ""
  echo "============================================================"
  echo "[ERROR] Part II Step 3 在第 ${line} 行失败 (exit=${rc})"
  [[ -n "$ACTIVE_LOG" ]] && echo "模型日志文件: $ACTIVE_LOG"
  echo "============================================================"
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

if [[ -z "${ORT_PYTHON:-}" ]]; then
  if [[ -x "$HOME/envs/ort_verify/bin/python" ]]; then
    ORT_PYTHON="$HOME/envs/ort_verify/bin/python"
  else
    ORT_PYTHON="$PYTHON_BIN"
  fi
fi

DATA_DIR="${DATA_DIR:-data/Det_Fly}"
RUN_TESTS="${RUN_TESTS:-1}"
FAST="${FAST:-0}"
EPOCHS="${EPOCHS:-50}"
LR="${LR:-0.002}"
RUN_NANO_PAIR="${RUN_NANO_PAIR:-1}"
RUN_NANO_FT="${RUN_NANO_FT:-$RUN_NANO_PAIR}"
RUN_NANO_KD="${RUN_NANO_KD:-$RUN_NANO_PAIR}"
RUN_ULTRA_KD="${RUN_ULTRA_KD:-1}"
EXPORT_AFTER="${EXPORT_AFTER:-0}"
EXPORT_ENGINES="${EXPORT_ENGINES:-fp16}"

FEAT_MODE="${FEAT_MODE:-cwd}"
FEAT_GAIN="${FEAT_GAIN:-0.25}"
DFL_GAIN="${DFL_GAIN:-0.5}"
CLS_GAIN="${CLS_GAIN:-0.25}"

# 自动定位最新已完成的基座、Teacher 与 UltraTiny run 目录
CV3W128_BASE="${CV3W128_BASE:-$ROOT/$PROJ/runs/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128/2026-12-18_001_YOLO11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42_V1}"
if [[ -z "${TEACHER_RUN:-}" ]]; then
  TEACHER_RUN="$(ls -dt "$ROOT/$PROJ/prunes/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_compact_p45"/*_V* 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "${ULTRA_STUDENT_RUN:-}" ]]; then
  ULTRA_STUDENT_RUN="$(ls -dt "$ROOT/$PROJ/prunes/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny"/*_V* 2>/dev/null | head -n 1 || true)"
fi

ENV_HEADER="$("$PYTHON_BIN" - << 'EOF'
import platform, subprocess, torch
lines = [
    f"host={platform.node()} os={platform.platform()}",
    f"torch={torch.__version__} cuda={torch.cuda.is_available()} device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
]
try:
    rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    lines.append(f"git={rev}")
except Exception:
    pass
print("\n".join(lines))
EOF
)"

echo "============================================================"
echo "Part II Step 3 (知识蒸馏 + nano_p45 对照) 开始: $(date '+%F %T')"
echo "DISTILLS_ROOT     : $DISTILLS_ROOT"
echo "TEACHER_RUN       : $TEACHER_RUN"
echo "ULTRA_STUDENT_RUN : $ULTRA_STUDENT_RUN"
echo "CV3W128_BASE      : $CV3W128_BASE"
echo "RUN JOBS          : nano_ft=$RUN_NANO_FT nano_kd=$RUN_NANO_KD ultra_kd=$RUN_ULTRA_KD"
echo "EPOCHS / LR / FAST: $EPOCHS / $LR / $FAST"
echo "KD WEIGHTS        : mode=$FEAT_MODE feat=$FEAT_GAIN dfl=$DFL_GAIN cls=$CLS_GAIN"
echo "EXPORT_AFTER      : $EXPORT_AFTER ($EXPORT_ENGINES)"
echo "$ENV_HEADER"
echo "============================================================"

if [[ "$RUN_TESTS" == "1" ]]; then
  if "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
    echo "== [Pre-check] 运行 Part II Step 3 蒸馏单元测试"
    "$PYTHON_BIN" -m pytest "$PROJ/tests/test_part2_step3_distill.py" "$PROJ/tests/test_part2_step2_prune.py" -v
  else
    echo "[warn] 当前环境未安装 pytest，跳过单元测试"
  fi
  echo ""
fi

init_model_log() {
  local model_group="$1"
  local model_dir="$DISTILLS_ROOT/$model_group"
  mkdir -p "$model_dir"
  local mlog="$model_dir/run_${TS}.log"
  local latest="$model_dir/latest.log"
  ACTIVE_LOG="$mlog"
  {
    echo "============================================================"
    echo "Model  : $model_group"
    echo "Started: $(date '+%F %T')"
    echo "Teacher: $TEACHER_RUN"
    echo "Data   : $DATA_DIR | FAST=$FAST | EPOCHS=$EPOCHS | LR=$LR"
    echo "$ENV_HEADER"
    echo "============================================================"
  } > "$mlog"
  ln -sfn "run_${TS}.log" "$latest" 2>/dev/null || cp "$mlog" "$latest"
  echo "$mlog"
}

run_distill_job() {
  local model_group="$1"
  shift
  local mlog
  mlog="$(init_model_log "$model_group")"
  local before_ts
  before_ts="$(date +%s)"
  {
    echo ">>> [$(date '+%F %T')] 启动: $model_group"
    "$PYTHON_BIN" "$PROJ/distill.py" "$@" --distills-dir "$DISTILLS_ROOT" --data-dir "$DATA_DIR"

    local latest_run
    latest_run="$("$PYTHON_BIN" - "$DISTILLS_ROOT/$model_group" "$before_ts" << 'PYEOF'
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
    if [[ -n "$latest_run" && "$EXPORT_AFTER" == "1" ]]; then
      echo ">>> 自动导出并压测 TensorRT ($EXPORT_ENGINES): $latest_run"
      "$PYTHON_BIN" "$PROJ/export.py" "$latest_run" --checkpoint best --engines "$EXPORT_ENGINES" --ort-python "$ORT_PYTHON"
      "$PYTHON_BIN" "$PROJ/analyze_export.py" "$latest_run" --checkpoint best --split test --data-dir "$DATA_DIR" --ort-python "$ORT_PYTHON"
    fi
    echo ">>> [$(date '+%F %T')] 完成: $model_group"
  } 2>&1 | tee -a "$mlog"
}

if [[ ! -d "$TEACHER_RUN" ]]; then
  echo "[ERROR] Teacher run 不存在: $TEACHER_RUN" >&2
  exit 2
fi

COMMON_KD_ARGS=(
  --teacher-run "$TEACHER_RUN"
  --feat-mode "$FEAT_MODE"
  --feat-gain "$FEAT_GAIN"
  --dfl-gain "$DFL_GAIN"
  --cls-gain "$CLS_GAIN"
  --epochs "$EPOCHS"
  --lr "$LR"
)
[[ "$FAST" == "1" ]] && COMMON_KD_ARGS+=(--fast)

# 1. nano_p45 极限对照：同起点纯微调 (ft) vs 三维蒸馏 (kd)
if [[ "$RUN_NANO_FT" == "1" || "$RUN_NANO_KD" == "1" ]]; then
  if [[ ! -d "$CV3W128_BASE" ]]; then
    echo "[ERROR] cv3w128 基座 run 不存在: $CV3W128_BASE" >&2
    exit 2
  fi
  if [[ "$RUN_NANO_FT" == "1" ]]; then
    run_distill_job "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_ft" \
      --student-base-run "$CV3W128_BASE" --preset nano_p45 --criterion taylor1 --no-kd --tag ft \
      "${COMMON_KD_ARGS[@]}"
  fi
  if [[ "$RUN_NANO_KD" == "1" ]]; then
    run_distill_job "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd" \
      --student-base-run "$CV3W128_BASE" --preset nano_p45 --criterion taylor1 --tag kd \
      "${COMMON_KD_ARGS[@]}"
  fi
fi

# 2. ultra_tiny 精炼：从剪枝初态 pruned_init 出发做三维蒸馏 (目标：压 FP + 提 mAP50:95)
if [[ "$RUN_ULTRA_KD" == "1" ]]; then
  if [[ ! -d "$ULTRA_STUDENT_RUN" ]]; then
    echo "[ERROR] ultra_tiny run 不存在: $ULTRA_STUDENT_RUN" >&2
    exit 2
  fi
  run_distill_job "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny_kd" \
    --student-run "$ULTRA_STUDENT_RUN" --student-checkpoint pruned_init --tag kd \
    "${COMMON_KD_ARGS[@]}"
fi

# 汇总 Step 3 实验结果（对照 prunes/ 中的 compact_p45 Teacher 与 ultra_tiny 纯微调）
echo ""
echo "== 汇总 Part II Step 3 蒸馏对照总表 ($DISTILLS_ROOT/part2_step3_summary.{csv,md})"
"$PYTHON_BIN" - "$ROOT/$PROJ/runs" "$ROOT/$PROJ/prunes" "$DISTILLS_ROOT" << 'EOF'
import csv, json, sys
from pathlib import Path

runs_root, prunes_root, distills_root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = []

sources = []
for src_root, group in (
    (runs_root, "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128"),
    (prunes_root, "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_compact_p45"),
    (prunes_root, "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny"),
):
    sources.extend((src_root.name, p) for p in sorted((src_root / group).glob("*/summary.json")))
sources.extend(("distills", p) for p in sorted(distills_root.glob("*/*/summary.json")))

for tag_root, sum_p in sources:
    rd = sum_p.parent
    s = json.loads(sum_p.read_text(encoding="utf-8"))
    if s.get("status") != "completed":
        continue
    t = (s.get("eval") or s.get("test_eval") or {}).get("test") or {}

    cc = sorted(rd.glob("module_cost/best_img*_b1/summary.json"))
    pm = gf = ms = "-"
    if cc:
        for mod in json.loads(cc[-1].read_text(encoding="utf-8")).get("modules", []):
            if mod.get("module") == "<root>":
                pm = f"{mod['parameters_total'] / 1e6:.3f}"
                gf = f"{mod['estimated_flops_per_forward'] / 1e9:.2f}"
                ms = f"{(mod.get('graph_latency_mean_ms') or mod.get('latency_mean_ms') or 0):.2f}"
                break

    tiny = "-"
    hp = rd / "head_analysis" / "test_best" / "head_summary.json"
    if hp.is_file():
        for sb in json.loads(hp.read_text(encoding="utf-8")).get("joint_attribution_by_scale", []):
            if sb.get("bucket") == "tiny":
                tiny = f"{sb.get('recall', 0) * 100:.2f}%"
                break

    tp = fp = fn = "-"
    fnp = rd / "fn_analysis" / "test_best" / "fn_summary.json"
    if fnp.is_file():
        fd = json.loads(fnp.read_text(encoding="utf-8"))
        tp, fn = fd.get("total_tp", "-"), fd.get("total_fn", "-")
    pred_p = rd / "predictions" / "test" / "metrics.json"
    if pred_p.is_file():
        pm_d = json.loads(pred_p.read_text(encoding="utf-8"))
        fp = pm_d.get("fp_at_conf", fp)

    rows.append({
        "root": tag_root,
        "model_group": rd.parent.name,
        "run_name": rd.name,
        "params_m": pm,
        "gflops": gf,
        "torch_ms": ms,
        "map50_pct": f"{t.get('map50', 0) * 100:.2f}" if t else "-",
        "map50_95_pct": f"{t.get('map', 0) * 100:.2f}" if t else "-",
        "precision_pct": f"{t.get('precision', 0) * 100:.2f}" if t else "-",
        "recall_pct": f"{t.get('recall', 0) * 100:.2f}" if t else "-",
        "tiny_recall": tiny,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    })

if rows:
    csv_out = distills_root / "part2_step3_summary.csv"
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        "# Part II Step 3 知识蒸馏与 nano_p45 极限压缩实验汇总",
        "",
        "| 目录 | 模型组 | Run | Params(M) | FLOPs(G) | mAP@0.5 | mAP@50:95 | P / R | `<16px` | TP / FP / FN |",
        "|---|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['root']}` | `{r['model_group']}` | `{r['run_name']}` | {r['params_m']} | {r['gflops']} | "
            f"{r['map50_pct']}% | {r['map50_95_pct']}% | {r['precision_pct']}% / {r['recall_pct']}% | "
            f"{r['tiny_recall']} | {r['tp']} / {r['fp']} / {r['fn']} |"
        )
    md_out = distills_root / "part2_step3_summary.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"已生成汇总:\n  {csv_out}\n  {md_out}")
EOF

echo "============================================================"
echo "Part II Step 3 全部完成: $(date '+%F %T')"
echo "各模型独立日志位于: $DISTILLS_ROOT/<Model>/latest.log"
echo "============================================================"
