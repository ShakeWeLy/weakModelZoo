#!/usr/bin/env bash
# 跨范式对比基线一键队列脚本：
#   1. 同框架 YOLO 横向基线 (project2_2612): yolo11n_seed42 / yolov8s_seed42 / yolov8n_seed42 / yolov5s_seed42
#   2. torchvision 两阶段 & 单阶段基线: fasterrcnn_r50_fpn / ssd300_vgg16 / ssdlite320_mobilenet_v3
#   3. 官方 Ultralytics Transformer 基线: rtdetr_l (RT-DETR-L)
#   4. 自动汇总成 unified baselines/baselines_summary.{csv,md}（附带现有 YOLO11_official / cv3w128 / ultra_tiny_kd_V2 / nano_p45_kd 锚点）
#
# 用法（仓库根目录）:
#   # 默认全量（YOLO 100ep，FasterRCNN/SSD/RT-DETR 50ep）
#   nohup bash experiments/detection/project2_2612/run_baselines.sh > /dev/null 2>&1 &
#
#   # 先用 --fast 快速验证整条对比流水线
#   FAST=1 EPOCHS_EXT=15 nohup bash experiments/detection/project2_2612/run_baselines.sh > /dev/null 2>&1 &
#
#   # 仅跑其中一部分（例如跳过 YOLO，只跑 FasterRCNN + SSD + RT-DETR）
#   RUN_YOLO=0 RUN_TV=1 RUN_RTDETR=1 nohup bash experiments/detection/project2_2612/run_baselines.sh > /dev/null 2>&1 &

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
BASELINES_DIR="${BASELINES_DIR:-baselines}"
BASELINES_ROOT="$ROOT/$PROJ/$BASELINES_DIR"
[[ "$BASELINES_DIR" = /* ]] && BASELINES_ROOT="$BASELINES_DIR"

YOLO_RUNS_ROOT="$BASELINES_ROOT/yolo_runs"
EXT_ROOT="$BASELINES_ROOT/external"
LOG_DIR="$BASELINES_ROOT/logs"
mkdir -p "$YOLO_RUNS_ROOT" "$EXT_ROOT" "$LOG_DIR"

TS="$(date '+%Y%m%d_%H%M%S')"
QUEUE_LOG="$LOG_DIR/baselines_${TS}.log"
LATEST_LOG="$LOG_DIR/latest.log"

on_error() {
  local rc=$?
  local line=$1
  echo "[ERROR] run_baselines.sh 在第 ${line} 行失败 (exit=${rc})" | tee -a "$QUEUE_LOG"
  cp "$QUEUE_LOG" "$LATEST_LOG" 2>/dev/null || true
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

FAST="${FAST:-0}"
RUN_YOLO="${RUN_YOLO:-1}"
RUN_TV="${RUN_TV:-1}"
RUN_RTDETR="${RUN_RTDETR:-1}"

YOLO_MODELS="${YOLO_MODELS:-yolo11n_seed42 yolov8s_seed42 yolov8n_seed42 yolov5s_seed42}"
TV_MODELS="${TV_MODELS:-fasterrcnn_r50_fpn ssd300_vgg16 ssdlite320_mobilenet_v3}"
RTDETR_MODELS="${RTDETR_MODELS:-rtdetr_l}"

TV_INIT_MODE="${TV_INIT_MODE:-backbone}"       # FasterRCNN/SSD 默认使用 ImageNet backbone 预训练（无网可改为 scratch）
RTDETR_INIT_MODE="${RTDETR_INIT_MODE:-scratch}" # RT-DETR 可选 scratch (.yaml) 或 coco (.pt)
EPOCHS_EXT="${EPOCHS_EXT:-50}"
BATCH_SIZE="${BATCH_SIZE:-16}"
SEED="${SEED:-42}"

echo "============================================================" | tee -a "$QUEUE_LOG"
echo "跨范式对比基线队列开始: $(date '+%F %T')" | tee -a "$QUEUE_LOG"
echo "DATA_DIR=$DATA_DIR | FAST=$FAST | TV_INIT=$TV_INIT_MODE | RTDETR_INIT=$RTDETR_INIT_MODE | EXT_EP=$EPOCHS_EXT" | tee -a "$QUEUE_LOG"
echo "============================================================" | tee -a "$QUEUE_LOG"

# 1. 同框架 YOLO 横向基线 (YOLO11n / YOLOv8s / YOLOv8n / YOLOv5s)
if [[ "$RUN_YOLO" == "1" ]]; then
  read -r -a Y_ARR <<< "$YOLO_MODELS"
  for ym in "${Y_ARR[@]}"; do
    echo ">>> [$(date '+%F %T')] 启动同框架 YOLO 基线: $ym" | tee -a "$QUEUE_LOG"
    Y_ARGS=(
      -m "$ym"
      --set "dataset.data_dir=\"$DATA_DIR\""
      --set "experiments.runs_dir=\"$YOLO_RUNS_ROOT\""
    )
    [[ "$FAST" == "1" ]] && Y_ARGS+=(--fast)
    "$PYTHON_BIN" "$PROJ/train.py" "${Y_ARGS[@]}" 2>&1 | tee -a "$QUEUE_LOG"
  done
fi

# 2. torchvision 基线 (Faster R-CNN R50-FPN / SSD300 / SSDLite320)
if [[ "$RUN_TV" == "1" ]]; then
  read -r -a T_ARR <<< "$TV_MODELS"
  for tm in "${T_ARR[@]}"; do
    echo ">>> [$(date '+%F %T')] 启动 torchvision 基线: $tm (init=$TV_INIT_MODE)" | tee -a "$QUEUE_LOG"
    T_ARGS=(
      -m "$tm"
      --data-dir "$DATA_DIR"
      --out-root "$EXT_ROOT"
      --init-mode "$TV_INIT_MODE"
      --epochs "$EPOCHS_EXT"
      --batch-size "$BATCH_SIZE"
      --seed "$SEED"
    )
    [[ "$FAST" == "1" ]] && T_ARGS+=(--fast)
    "$PYTHON_BIN" "$PROJ/baselines/run_external_baselines.py" "${T_ARGS[@]}" 2>&1 | tee -a "$QUEUE_LOG"
  done
fi

# 3. 官方 Ultralytics RT-DETR 基线
if [[ "$RUN_RTDETR" == "1" ]]; then
  read -r -a R_ARR <<< "$RTDETR_MODELS"
  for rm in "${R_ARR[@]}"; do
    echo ">>> [$(date '+%F %T')] 启动 Ultralytics RT-DETR 基线: $rm (init=$RTDETR_INIT_MODE)" | tee -a "$QUEUE_LOG"
    R_ARGS=(
      -m "$rm"
      --data-dir "$DATA_DIR"
      --out-root "$EXT_ROOT"
      --init-mode "$RTDETR_INIT_MODE"
      --epochs "$EPOCHS_EXT"
      --batch-size "$BATCH_SIZE"
      --seed "$SEED"
    )
    [[ "$FAST" == "1" ]] && R_ARGS+=(--fast)
    "$PYTHON_BIN" "$PROJ/baselines/run_external_baselines.py" "${R_ARGS[@]}" 2>&1 | tee -a "$QUEUE_LOG"
  done
fi

# 4. 汇总全部对比基线 + 己方核心代表模型锚点
echo "" | tee -a "$QUEUE_LOG"
echo "== 汇总跨范式对比表 ($BASELINES_ROOT/baselines_summary.{csv,md})" | tee -a "$QUEUE_LOG"
"$PYTHON_BIN" - "$ROOT/$PROJ" "$BASELINES_ROOT" << 'EOF' | tee -a "$QUEUE_LOG"
import csv, json, sys
from pathlib import Path

proj = Path(sys.argv[1])
broot = Path(sys.argv[2])
rows = []

def add_internal_run(tag: str, rd: Path):
    sp = rd / "summary.json"
    if not sp.is_file():
        return
    s = json.loads(sp.read_text(encoding="utf-8"))
    if s.get("status") != "completed":
        return
    t = (s.get("eval") or {}).get("test") or {}
    pm = gf = lat = "-"
    cc = sorted(rd.glob("module_cost/best_img*_b1/summary.json"))
    if cc:
        for mod in json.loads(cc[-1].read_text(encoding="utf-8")).get("modules", []):
            if mod.get("module") == "<root>":
                pm = f"{mod['parameters_total'] / 1e6:.3f}"
                gf = f"{mod['estimated_flops_per_forward'] / 1e9:.2f}"
                lat = f"{(mod.get('graph_latency_mean_ms') or mod.get('latency_mean_ms') or 0):.2f}"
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
    pm_p = rd / "predictions" / "test" / "metrics.json"
    if pm_p.is_file():
        fp = json.loads(pm_p.read_text(encoding="utf-8")).get("fp_at_conf", fp)
    rows.append({
        "category": tag,
        "model": rd.parent.name,
        "run": rd.name,
        "params_m": pm,
        "gflops": gf,
        "torch_ms": lat,
        "map50_pct": f"{t.get('map50', 0) * 100:.2f}" if t else "-",
        "map50_95_pct": f"{t.get('map', 0) * 100:.2f}" if t else "-",
        "p_pct": f"{t.get('precision', 0) * 100:.2f}" if t else "-",
        "r_pct": f"{t.get('recall', 0) * 100:.2f}" if t else "-",
        "tiny_recall": tiny,
        "tp_fp_fn": f"{tp}/{fp}/{fn}",
    })

# 己方主要锚点
anchors = [
    ("Anchor", proj / "runs" / "YOLO11_official" / "2026-12-16_001_YOLO11s_official_seed42_V1"),
    ("Anchor", proj / "runs" / "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128" / "2026-12-18_001_YOLO11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42_V1"),
    ("Anchor", proj / "prunes" / "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_compact_p45" / "2026-12-21_001_YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_compact_p45_seed42_V1"),
    ("Anchor", proj / "distills" / "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny_kd" / "2026-12-22_001_YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny_kd_seed42_V2"),
    ("Anchor", proj / "distills" / "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd" / "2026-12-22_001_YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd_seed42_V1"),
]
for tag, p in anchors:
    if p.is_dir():
        add_internal_run(tag, p)

for sp in sorted((broot / "yolo_runs").glob("*/*/summary.json")):
    add_internal_run("YOLO-Baseline", sp.parent)

for sp in sorted((broot / "external").glob("*/*/summary.json")):
    d = json.loads(sp.read_text(encoding="utf-8"))
    if d.get("status") != "completed":
        continue
    t = (d.get("eval") or {}).get("test") or {}
    c = d.get("cost") or {}
    rows.append({
        "category": d.get("framework", "external"),
        "model": d.get("model", sp.parents[1].name),
        "run": sp.parent.name,
        "params_m": str(c.get("params_m", "-")),
        "gflops": str(c.get("gflops", "-")),
        "torch_ms": str(c.get("latency_mean_ms", "-")),
        "map50_pct": f"{t.get('map50', 0) * 100:.2f}" if t else "-",
        "map50_95_pct": f"{t.get('map', 0) * 100:.2f}" if t else "-",
        "p_pct": f"{t.get('precision', 0) * 100:.2f}" if t else "-",
        "r_pct": f"{t.get('recall', 0) * 100:.2f}" if t else "-",
        "tiny_recall": f"{t.get('tiny_recall', 0) * 100:.2f}%" if t else "-",
        "tp_fp_fn": f"{t.get('tp_at_conf', '-')}/{t.get('fp_at_conf', '-')}/{t.get('fn_at_conf', '-')}",
    })

if rows:
    csv_out = broot / "baselines_summary.csv"
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = [
        "# 跨范式目标检测基线统一对比总表",
        "",
        "| 类别 | 模型 | Run | Params(M) | FLOPs(G) | Torch(ms) | mAP@0.5 | mAP@50:95 | P / R | `<16px` | TP/FP/FN |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| `{r['category']}` | `{r['model']}` | `{r['run']}` | {r['params_m']} | {r['gflops']} | {r['torch_ms']} | "
            f"{r['map50_pct']}% | {r['map50_95_pct']}% | {r['p_pct']}% / {r['r_pct']}% | {r['tiny_recall']} | {r['tp_fp_fn']} |"
        )
    (broot / "baselines_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
EOF

cp "$QUEUE_LOG" "$LATEST_LOG" 2>/dev/null || true
echo "============================================================" | tee -a "$QUEUE_LOG"
echo "全部基线对比已完成: $(date '+%F %T')" | tee -a "$QUEUE_LOG"
echo "总表位置: $BASELINES_ROOT/baselines_summary.md" | tee -a "$QUEUE_LOG"
echo "============================================================" | tee -a "$QUEUE_LOG"
