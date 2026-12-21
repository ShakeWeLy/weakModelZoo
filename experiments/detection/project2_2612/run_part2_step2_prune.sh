#!/usr/bin/env bash
# Part II 第二小节（Detect/cv2 算力减负 + Stage4/5 + c3k2_p4 分层保护式结构剪枝）服务器一键队列脚本。
#
# 目录与日志约定：
#   1. 所有结果统一写入独立根目录（不进入 runs/）：
#        experiments/detection/project2_2612/prunes/<Model>/<Run>/
#   2. 每个模型的完整运行日志直接保存在对应的模型目录下：
#        experiments/detection/project2_2612/prunes/<Model>/run_<时间戳>.log
#        experiments/detection/project2_2612/prunes/<Model>/latest.log
#      同时单次运行目录内保留：prune.log / train.log / eval.log。
#   3. 跨模型汇总报告输出至：
#        experiments/detection/project2_2612/prunes/part2_step2_summary.{csv,md}
#
# 包含两大消融路线（可通过环境变量灵活拆分/组合）：
#   - 路线 A（Detect/cv2 轻量化，从头训练或 --fast 初筛）：boxhalf / boxdw / boxdwhalf
#   - 路线 B（基于已训好 Teacher 执行 Taylor1 校准 + 分层保护剪枝 + 微调恢复）：lite_p45 / compact_p45 / ultra_tiny / box_half
#   - 可选自动导出 TensorRT FP16 引擎并实测端到端延迟（EXPORT_AFTER=1）
#
# 常用用法（仓库根目录）：
#   # 默认：跑单测 + 路线 B 三个剪枝预设 (lite_p45 / compact_p45 / ultra_tiny) 各 50ep 微调
#   nohup bash experiments/detection/project2_2612/run_part2_step2_prune.sh > /dev/null 2>&1 &
#
#   # 快速 --fast 初筛全套（路线 A + 路线 B 约 4 个预设）
#   FAST=1 RUN_BOX_ABLATIONS=1 FINETUNE_EPOCHS=30 PRESETS="box_half lite_p45 compact_p45 ultra_tiny" \
#     nohup bash experiments/detection/project2_2612/run_part2_step2_prune.sh > /dev/null 2>&1 &
#
#   # 查看对应模型实时日志示例：
#   tail -f experiments/detection/project2_2612/prunes/YOLO11_official_p2_lite5_clsgain_nwd_ctx_ca_prune_lite_p45/latest.log

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
PRUNES_DIR="${PRUNES_DIR:-prunes}"
PRUNES_ROOT="$ROOT/$PROJ/$PRUNES_DIR"
[[ "$PRUNES_DIR" = /* ]] && PRUNES_ROOT="$PRUNES_DIR"
mkdir -p "$PRUNES_ROOT"
TS="$(date '+%Y%m%d_%H%M%S')"
ACTIVE_LOG=""

on_error() {
  local rc=$?
  local line=$1
  echo ""
  echo "============================================================"
  echo "[ERROR] Part II Step 2 在第 ${line} 行失败 (exit=${rc})"
  if [[ -n "$ACTIVE_LOG" ]]; then
    echo "模型日志文件: $ACTIVE_LOG"
  fi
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
RUN_BOX_ABLATIONS="${RUN_BOX_ABLATIONS:-0}"
BOX_MODELS="${BOX_MODELS:-yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_boxhalf_seed42 yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_boxdw_seed42 yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_boxdwhalf_seed42}"
BOX_EPOCHS="${BOX_EPOCHS:-}"

RUN_PRUNE="${RUN_PRUNE:-1}"
TEACHER_RUN="${TEACHER_RUN:-$PROJ/runs/YOLO11_official_p2_lite5_clsgain_nwd_ctx_ca/2026-12-17_001_YOLO11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed42_V1}"
ALSO_CV3W128="${ALSO_CV3W128:-0}"
CV3W128_RUN="${CV3W128_RUN:-$PROJ/runs/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128/2026-12-18_001_YOLO11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42_V1}"
PRESETS="${PRESETS:-lite_p45 compact_p45 ultra_tiny}"
CRITERION="${CRITERION:-taylor1}"
CALIB_BATCHES="${CALIB_BATCHES:-16}"
CALIB_BS="${CALIB_BS:-8}"
FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-50}"
FINETUNE_LR="${FINETUNE_LR:-0.002}"

EXPORT_AFTER="${EXPORT_AFTER:-0}"
EXPORT_ENGINES="${EXPORT_ENGINES:-fp16}"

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
echo "Part II Step 2 (cv2 减负 + 分层保护剪枝) 开始: $(date '+%F %T')"
echo "ROOT               : $ROOT"
echo "PRUNES_ROOT        : $PRUNES_ROOT"
echo "PYTHON_BIN         : $PYTHON_BIN"
echo "DATA_DIR           : $DATA_DIR"
echo "FAST               : $FAST"
echo "RUN_BOX_ABLATIONS  : $RUN_BOX_ABLATIONS ($BOX_MODELS)"
echo "RUN_PRUNE          : $RUN_PRUNE (presets=[$PRESETS], criterion=$CRITERION, ep=$FINETUNE_EPOCHS, lr=$FINETUNE_LR)"
echo "EXPORT_AFTER       : $EXPORT_AFTER (engines=$EXPORT_ENGINES)"
echo "$ENV_HEADER"
echo "============================================================"

if [[ "$RUN_TESTS" == "1" ]]; then
  if "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
    echo "== [Pre-check] 运行 Part II 剪枝与导出单元测试"
    "$PYTHON_BIN" -m pytest "$PROJ/tests/test_part2_step2_prune.py" "$PROJ/tests/test_part2_export.py" -v
  else
    echo "[warn] 当前环境未安装 pytest，跳过单元测试"
  fi
  echo ""
fi

init_model_log() {
  local model_group="$1"
  local model_dir="$PRUNES_ROOT/$model_group"
  mkdir -p "$model_dir"
  local mlog="$model_dir/run_${TS}.log"
  local latest="$model_dir/latest.log"
  ACTIVE_LOG="$mlog"
  {
    echo "============================================================"
    echo "Model  : $model_group"
    echo "Started: $(date '+%F %T')"
    echo "Data   : $DATA_DIR | FAST=$FAST"
    echo "$ENV_HEADER"
    echo "============================================================"
  } > "$mlog"
  ln -sfn "run_${TS}.log" "$latest" 2>/dev/null || cp "$mlog" "$latest"
  echo "$mlog"
}

sync_latest_log() {
  local model_group="$1"
  local mlog="$2"
  local latest="$PRUNES_ROOT/$model_group/latest.log"
  [[ ! -L "$latest" ]] && cp "$mlog" "$latest" 2>/dev/null || true
}

# ------------------------------------------------------------
# 路线 A：Detect/cv2 轻量化消融（boxhalf / boxdw / boxdwhalf）
# ------------------------------------------------------------
if [[ "$RUN_BOX_ABLATIONS" == "1" ]]; then
  read -r -a BOX_ARRAY <<< "$BOX_MODELS"
  for mname in "${BOX_ARRAY[@]}"; do
    MODEL_GROUP="$("$PYTHON_BIN" - "$mname" << 'PYEOF'
import sys
sys.path.insert(0, "experiments/detection/project2_2612")
from trainer.config import build_config
cfg = build_config(sys.argv[1])
print(str(cfg["model"].get("display_name") or cfg["model"]["arch"]))
PYEOF
)"
    MLOG="$(init_model_log "$MODEL_GROUP")"
    {
      echo ">>> [$(date '+%F %T')] 路线 A 训练: $mname -> $PRUNES_ROOT/$MODEL_GROUP"
      TRAIN_ARGS=(-m "$mname" --set "dataset.data_dir=$DATA_DIR" --set "experiments.runs_dir=$PRUNES_DIR")
      [[ "$FAST" == "1" ]] && TRAIN_ARGS+=(--fast)
      [[ -n "$BOX_EPOCHS" ]] && TRAIN_ARGS+=(--epochs "$BOX_EPOCHS")
      "$PYTHON_BIN" "$PROJ/train.py" "${TRAIN_ARGS[@]}"
      echo ">>> [$(date '+%F %T')] 完成: $MODEL_GROUP"
    } 2>&1 | tee -a "$MLOG"
    sync_latest_log "$MODEL_GROUP" "$MLOG"
  done
fi

# ------------------------------------------------------------
# 路线 B：分层保护式结构剪枝（Stage4/5 + c3k2_p4 + Detect/cv2）
# ------------------------------------------------------------
if [[ "$RUN_PRUNE" == "1" ]]; then
  TEACHERS=("$TEACHER_RUN")
  if [[ "$ALSO_CV3W128" == "1" ]]; then
    TEACHERS+=("$CV3W128_RUN")
  fi
  read -r -a PRESET_ARRAY <<< "$PRESETS"

  for t_run in "${TEACHERS[@]}"; do
    if [[ ! -d "$t_run" ]]; then
      echo "[ERROR] Teacher run 不存在: $t_run" >&2
      exit 2
    fi
    TEACHER_DISPLAY="$("$PYTHON_BIN" - "$t_run/config.yaml" << 'PYEOF'
import sys, yaml
from pathlib import Path
cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(str(cfg["model"].get("display_name") or cfg["model"]["arch"]))
PYEOF
)"
    for preset in "${PRESET_ARRAY[@]}"; do
      MODEL_GROUP="${TEACHER_DISPLAY}_prune_${preset}"
      MLOG="$(init_model_log "$MODEL_GROUP")"
      BEFORE_TS="$(date +%s)"
      {
        echo ">>> [$(date '+%F %T')] 路线 B 剪枝: teacher=$(basename "$t_run") preset=$preset criterion=$CRITERION"
        echo ">>> 输出目录: $PRUNES_ROOT/$MODEL_GROUP"
        PRUNE_ARGS=(
          "$t_run"
          --preset "$preset"
          --criterion "$CRITERION"
          --calib-batches "$CALIB_BATCHES"
          --calib-batch-size "$CALIB_BS"
          --finetune-epochs "$FINETUNE_EPOCHS"
          --lr "$FINETUNE_LR"
          --prunes-dir "$PRUNES_ROOT"
          --data-dir "$DATA_DIR"
        )
        [[ "$FAST" == "1" ]] && PRUNE_ARGS+=(--fast)
        "$PYTHON_BIN" "$PROJ/prune.py" "${PRUNE_ARGS[@]}"

        LATEST_PRUNED="$("$PYTHON_BIN" - "$PRUNES_ROOT/$MODEL_GROUP" "$BEFORE_TS" << 'PYEOF'
import sys
from pathlib import Path

model_dir = Path(sys.argv[1])
since_ts = float(sys.argv[2])
cands = [
    (p.stat().st_mtime, p.parent)
    for p in model_dir.glob("*/prune_report.json")
    if p.stat().st_mtime >= since_ts - 5
]
if cands:
    cands.sort(key=lambda x: x[0])
    print(str(cands[-1][1]))
PYEOF
)"
        if [[ -n "$LATEST_PRUNED" && "$EXPORT_AFTER" == "1" ]]; then
          echo ">>> 自动导出并压测 TensorRT ($EXPORT_ENGINES): $LATEST_PRUNED"
          "$PYTHON_BIN" "$PROJ/export.py" "$LATEST_PRUNED" --checkpoint best --engines "$EXPORT_ENGINES" --ort-python "$ORT_PYTHON"
          "$PYTHON_BIN" "$PROJ/analyze_export.py" "$LATEST_PRUNED" --checkpoint best --split test --data-dir "$DATA_DIR" --ort-python "$ORT_PYTHON"
        fi
        echo ">>> [$(date '+%F %T')] 完成: $MODEL_GROUP"
      } 2>&1 | tee -a "$MLOG"
      sync_latest_log "$MODEL_GROUP" "$MLOG"
    done
  done
fi

# ------------------------------------------------------------
# 汇总 Part II Step 2 剪枝与 box_mode 对比结果（输出写入 prunes/）
# ------------------------------------------------------------
echo ""
echo "== 汇总 Part II Step 2 实验总表 ($PRUNES_ROOT/part2_step2_summary.{csv,md})"
"$PYTHON_BIN" - "$PROJ/runs" "$PRUNES_ROOT" << 'EOF'
import csv, json, sys
from pathlib import Path

runs_root = Path(sys.argv[1])
prunes_root = Path(sys.argv[2])
rows = []

candidates = []
for baseline in (
    "YOLO11_official_p2_lite5_clsgain_nwd_ctx_ca",
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128",
):
    candidates.extend(sorted((runs_root / baseline).glob("*/summary.json")))
candidates.extend(sorted(prunes_root.glob("*/*/summary.json")))

for sum_p in candidates:
    run_dir = sum_p.parent
    group = run_dir.parent.name
    run_name = run_dir.name
    source_root = "runs" if run_dir.parents[1] == runs_root else "prunes"

    s = json.loads(sum_p.read_text(encoding="utf-8"))
    if s.get("status") != "completed":
        continue
    test_m = (s.get("eval") or s.get("test_eval") or {}).get("test") or {}

    cost_cands = sorted(run_dir.glob("module_cost/best_img*_b1/summary.json"))
    params_m = gflops = ms = "-"
    if cost_cands:
        cdata = json.loads(cost_cands[-1].read_text(encoding="utf-8"))
        for mod in cdata.get("modules", []):
            if mod.get("module") == "<root>":
                params_m = f"{mod['parameters_total'] / 1e6:.3f}"
                gflops = f"{mod['estimated_flops_per_forward'] / 1e9:.2f}"
                ms = f"{(mod.get('graph_latency_mean_ms') or mod.get('latency_mean_ms') or 0):.2f}"
                break

    tiny_rec = "-"
    head_p = run_dir / "head_analysis" / "test_best" / "head_summary.json"
    if head_p.is_file():
        hd = json.loads(head_p.read_text(encoding="utf-8"))
        for sb in hd.get("joint_attribution_by_scale", []):
            if "tiny" in str(sb.get("bucket", "")).lower() or "<16" in str(sb.get("bucket", "")):
                rec_val = sb.get("recall", sb.get("recall_at_conf", 0))
                tiny_rec = f"{rec_val * 100:.2f}%"
                break

    fn_cnt = "-"
    fn_p = run_dir / "fn_analysis" / "test_best" / "fn_summary.json"
    if fn_p.is_file():
        fd = json.loads(fn_p.read_text(encoding="utf-8"))
        fn_cnt = fd.get("total_fn", fd.get("fn_count", "-"))

    rows.append({
        "root": source_root,
        "model_group": group,
        "run_name": run_name,
        "params_m": params_m,
        "gflops": gflops,
        "torch_ms": ms,
        "map50_pct": f"{test_m.get('map50', 0) * 100:.2f}" if test_m else "-",
        "map50_95_pct": f"{test_m.get('map', 0) * 100:.2f}" if test_m else "-",
        "tiny_recall": tiny_rec,
        "fn_count": fn_cnt,
    })

if rows:
    csv_out = prunes_root / "part2_step2_summary.csv"
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        "# Part II Step 2 结构剪枝与 Detect/cv2 减负实验汇总",
        "",
        "| 目录 | 模型组 | Run | Params(M) | FLOPs(G) | Torch(ms) | mAP@0.5 | mAP@50:95 | `<16px` 召回 | FN |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['root']}` | `{r['model_group']}` | `{r['run_name']}` | {r['params_m']} | {r['gflops']} | {r['torch_ms']} | "
            f"{r['map50_pct']}% | {r['map50_95_pct']}% | {r['tiny_recall']} | {r['fn_count']} |"
        )
    md_out = prunes_root / "part2_step2_summary.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"已生成汇总:\n  {csv_out}\n  {md_out}")
EOF

echo "============================================================"
echo "Part II Step 2 全部完成: $(date '+%F %T')"
echo "各模型独立日志位于: $PRUNES_ROOT/<Model>/latest.log (及 run_<TS>.log)"
echo "============================================================"
