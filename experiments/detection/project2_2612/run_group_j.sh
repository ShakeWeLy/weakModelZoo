#!/usr/bin/env bash
# 独立运行 Group J / J_rep: cv2/cv3 共用 W128 轻量 DW 主干 (dw_shared & dw_shared_rep)
#   J     : box_mode = "dw_shared"     (cv_share: [DW3+PW1]x2 -> cv2 1x1 / cv3 1x1)
#   J_rep : box_mode = "dw_shared_rep" (cv_share: [RepPDCDW+PW1]x2 -> cv2 1x1 / cv3 1x1，融合回与 J 相同节点图)
#
# 用法（仓库根目录）：
#   # 默认跑 J + J_rep 全量 100ep（RTX 4090 各约 2.0h，共约 4.0h）：
#   nohup bash experiments/detection/project2_2612/run_group_j.sh > /dev/null 2>&1 &
#   tail -f experiments/detection/project2_2612/runs/group_j_latest.log
#
#   # 仅跑 J_rep（或仅跑 J）：
#   RUN_J=0 nohup bash experiments/detection/project2_2612/run_group_j.sh > /dev/null 2>&1 &
#   RUN_J_REP=0 nohup bash experiments/detection/project2_2612/run_group_j.sh > /dev/null 2>&1 &
#
#   # 快速 20% 采样试水（各约 1h）：
#   FAST=1 nohup bash experiments/detection/project2_2612/run_group_j.sh > /dev/null 2>&1 &

set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
RUNS_ROOT="$ROOT/$PROJ/runs"
EXPORTS_ROOT="$ROOT/$PROJ/exports"
mkdir -p "$RUNS_ROOT" "$EXPORTS_ROOT"

TS="$(date '+%Y%m%d_%H%M%S')"
QUEUE_LOG="$RUNS_ROOT/group_j_${TS}.log"
LATEST_LOG="$RUNS_ROOT/group_j_latest.log"
ln -sfn "group_j_${TS}.log" "$LATEST_LOG" 2>/dev/null || cp /dev/null "$LATEST_LOG"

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
if [[ -z "${ORT_PYTHON:-}" ]]; then
  if [[ -x "$HOME/envs/ort_verify/bin/python" ]]; then
    ORT_PYTHON="$HOME/envs/ort_verify/bin/python"
  else
    ORT_PYTHON="$PYTHON_BIN"
  fi
fi

FAST="${FAST:-0}"
FORCE="${FORCE:-0}"
EXPORT_AFTER="${EXPORT_AFTER:-1}"
RUN_TESTS="${RUN_TESTS:-1}"
RUN_J="${RUN_J:-1}"
RUN_J_REP="${RUN_J_REP:-1}"

PASSED=()
SKIPPED=()
FAILED=()

log "============================================================"
log "Group J / J_rep (cv2/cv3 共用 W128 DW / RepPDCDW 主干) 启动 (PID=$$)"
log "FAST=$FAST | FORCE=$FORCE | EXPORT_AFTER=$EXPORT_AFTER | RUN_J=$RUN_J RUN_J_REP=$RUN_J_REP"
log "DATA_DIR=$DATA_DIR | PYTHON_BIN=$PYTHON_BIN | ORT_PYTHON=$ORT_PYTHON"
log "============================================================"

if [[ "$RUN_TESTS" == "1" ]] && "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
  log "[Pre-check] 运行 test_cv23_shared.py ..."
  if ! "$PYTHON_BIN" -m pytest "$PROJ/tests/test_cv23_shared.py" -v 2>&1 | tee -a "$QUEUE_LOG"; then
    log "[ERROR] 单元测试失败，终止"
    exit 1
  fi
fi

has_completed_run() {
  local grp="$1"
  [[ "$FORCE" == "1" ]] && return 1
  "$PYTHON_BIN" - "$RUNS_ROOT/$grp" "$FAST" << 'PYEOF'
import json, sys
from pathlib import Path

d = Path(sys.argv[1])
wf = sys.argv[2] == "1"
if not d.is_dir():
    sys.exit(1)
for sp in sorted(d.glob("*/summary.json")):
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
        if data.get("status") != "completed":
            continue
        if ("_fast_" in sp.parent.name) == wf and "_seed42_" in sp.parent.name:
            sys.exit(0)
    except Exception:
        continue
sys.exit(1)
PYEOF
}

run_variant() {
  local label="$1"
  local grp="$2"
  local cfg="$3"

  if has_completed_run "$grp"; then
    log "[SKIP] $label ($grp, seed=42, fast=$FAST) 已完成"
    SKIPPED+=("$label")
    return 0
  fi

  local out_dir="$RUNS_ROOT/$grp"
  mkdir -p "$out_dir"
  local mlog="$out_dir/run_${TS}.log"
  ln -sfn "run_${TS}.log" "$out_dir/latest.log" 2>/dev/null || true

  local before_ts
  before_ts="$(date +%s)"
  local t_args=(-m "$cfg" --set "dataset.data_dir=\"$DATA_DIR\"")
  [[ "$FAST" == "1" ]] && t_args+=(--fast)

  log ">>> [START] $label ($cfg, seed=42, fast=$FAST) -> $mlog"
  if "$PYTHON_BIN" "$PROJ/train.py" "${t_args[@]}" 2>&1 | tee -a "$mlog" >> "$QUEUE_LOG"; then
    local latest_run
    latest_run="$("$PYTHON_BIN" - "$out_dir" "$before_ts" << 'PYEOF'
import sys
from pathlib import Path
d = Path(sys.argv[1])
ts = float(sys.argv[2])
cands = [(p.stat().st_mtime, p.parent) for p in d.glob("*/summary.json") if p.stat().st_mtime >= ts - 5]
if cands:
    cands.sort(key=lambda x: x[0])
    print(str(cands[-1][1]))
PYEOF
)"
    if [[ -n "$latest_run" && "$EXPORT_AFTER" == "1" ]]; then
      log "    [Export] ONNX + TRT FP16 对齐: $latest_run"
      "$PYTHON_BIN" "$PROJ/export.py" "$latest_run" --checkpoint best --engines fp16 --ort-python "$ORT_PYTHON" 2>&1 | tee -a "$mlog" >> "$QUEUE_LOG" || log "    [WARN] export.py 失败（不影响训练结果）"
      "$PYTHON_BIN" "$PROJ/analyze_export.py" "$latest_run" --checkpoint best --split test --data-dir "$DATA_DIR" --ort-python "$ORT_PYTHON" 2>&1 | tee -a "$mlog" >> "$QUEUE_LOG" || log "    [WARN] analyze_export.py 失败"
    fi
    log "<<< [DONE]  $label"
    PASSED+=("$label")
  else
    local rc=$?
    log "<<< [FAIL]  $label (rc=${rc}) -- 继续执行下一项！"
    FAILED+=("${label}(rc=${rc})")
  fi
}

[[ "$RUN_J"     == "1" ]] && run_variant "J_CV23_SHARED"     "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_cv23_shared"     "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_cv23_shared_seed42"
[[ "$RUN_J_REP" == "1" ]] && run_variant "J_REP_CV23_SHARED" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_cv23_shared_rep" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_cv23_shared_rep_seed42"

log "================ 汇总 Group J / J_rep vs A / F / I ================"
"$PYTHON_BIN" - "$RUNS_ROOT" "$EXPORTS_ROOT" "$FAST" << 'PYEOF' 2>&1 | tee -a "$QUEUE_LOG"
import csv, json, sys
from pathlib import Path

runs_root, exports_root, want_fast = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "1"
suf = "fast" if want_fast else "full"
GRP_A = "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128"
specs = [
    ("A (W128 base)",           GRP_A),
    ("F (A + boxdw)",           GRP_A + "_boxdw"),
    ("I (A + boxdw_rep)",       GRP_A + "_boxdw_rep"),
    ("J (cv2/cv3 shared)",      GRP_A + "_cv23_shared"),
    ("J_rep (shared RepPDCDW)", GRP_A + "_cv23_shared_rep"),
]
rows = []
for lbl, grp in specs:
    gd = runs_root / grp
    if not gd.is_dir():
        continue
    cands = [
        sp.parent for sp in sorted(gd.glob("*/summary.json"))
        if ("_fast_" in sp.parent.name) == want_fast and "_seed42_" in sp.parent.name
    ]
    if not cands:
        continue
    rd = cands[-1]
    s = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
    if s.get("status") != "completed":
        continue
    v, t = (s.get("eval") or {}).get("val") or {}, (s.get("eval") or {}).get("test") or {}
    pm = gf = "-"
    cc = sorted(rd.glob("module_cost/best_img*_b1/summary.json"))
    if cc:
        for mod in json.loads(cc[-1].read_text(encoding="utf-8")).get("modules", []):
            if mod.get("module") == "<root>":
                pm = f"{mod['parameters_total']/1e6:.3f}"
                gf = f"{mod['estimated_flops_per_forward']/1e9:.2f}"
                break
    tiny = s16_32 = "-"
    hp = rd / "head_analysis/test_best/head_summary.json"
    if hp.is_file():
        for sb in json.loads(hp.read_text(encoding="utf-8")).get("joint_attribution_by_scale", []):
            if sb.get("bucket") == "tiny":
                tiny = f"{sb['recall']*100:.2f}%"
            elif sb.get("bucket") == "small_16_32":
                s16_32 = f"{sb['recall']*100:.2f}%"
    tp_n = fn_n = "-"
    bd = {}
    fn_p = rd / "fn_analysis/test_best/fn_summary.json"
    if fn_p.is_file():
        fd = json.loads(fn_p.read_text(encoding="utf-8"))
        bd = {r["cause"]: r["fn_count"] for r in fd.get("breakdown", [])}
        tp_n, fn_n = fd.get("total_tp", "-"), fd.get("total_fn", "-")
    nodes = trt_ms = trt_fps = trt_m50 = fp_at = "-"
    ep = exports_root / grp / rd.name / "analysis/test_best/summary.json"
    if ep.is_file():
        ed = json.loads(ep.read_text(encoding="utf-8"))
        nodes = ed.get("onnx_num_nodes", "-")
        for r in ed.get("latency_benchmark", []):
            if r.get("backend") == "trt_fp16":
                trt_ms = f"{r['pipe_ms']:.4f}"
                trt_fps = f"{r['fps_pipe']:.1f}"
        for r in ed.get("eval_parity", []):
            if r.get("backend") == "torch_fp32":
                fp_at = r.get("fp_at_conf", "-")
            elif r.get("backend") == "trt_fp16":
                trt_m50 = f"{r['map50']*100:.2f}%"
    rows.append({
        "variant": lbl, "run": rd.name, "params_m": pm, "gflops": gf,
        "val_m50": f"{v.get('map50',0)*100:.2f}%", "val_m95": f"{v.get('map',0)*100:.2f}%",
        "test_m50": f"{t.get('map50',0)*100:.2f}%", "test_m95": f"{t.get('map',0)*100:.2f}%",
        "p_r": f"{t.get('precision',0)*100:.2f}/{t.get('recall',0)*100:.2f}",
        "tiny_r": tiny, "s16_32_r": s16_32, "tp_fp_fn": f"{tp_n}/{fp_at}/{fn_n}",
        "cls_low": bd.get("cls_low", "-"), "box_off": bd.get("box_offset", "-"),
        "nms": bd.get("nms_conflict", "-"), "no_resp": bd.get("no_response", "-"),
        "nodes": nodes, "trt_ms": trt_ms, "trt_fps": trt_fps, "trt_m50": trt_m50,
    })

if rows:
    csv_out = runs_root / f"group_j_summary_{suf}.csv"
    md_out = runs_root / f"group_j_summary_{suf}.md"
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = [
        f"# Group J / J_rep (`cv2/cv3` 共用 W128 主干) 对比 ({suf}, seed=42)",
        "",
        "| 组别 | Params(M) | FLOPs(G) | val m50/m95 | test m50/m95 | P / R | `<16px` / `16~32` | TP/FP/FN | cls/box/nms/noR | 节点 | TRT FP16 (FPS) | TRT m50 |",
        "|---|---:|---:|---|---|---|---|---|---|---:|---|---:|",
    ]
    for r in rows:
        md.append(
            f"| **{r['variant']}** | {r['params_m']} | {r['gflops']} | {r['val_m50']}/{r['val_m95']} | "
            f"{r['test_m50']}/{r['test_m95']} | {r['p_r']} | {r['tiny_r']}/{r['s16_32_r']} | "
            f"{r['tp_fp_fn']} | {r['cls_low']}/{r['box_off']}/{r['nms']}/{r['no_resp']} | "
            f"{r['nodes']} | {r['trt_ms']} ms ({r['trt_fps']}) | {r['trt_m50']} |"
        )
    md_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
PYEOF

log "============================================================"
log "结束 | PASSED(${#PASSED[@]}): ${PASSED[*]:-none} | SKIPPED(${#SKIPPED[@]}): ${SKIPPED[*]:-none} | FAILED(${#FAILED[@]}): ${FAILED[*]:-none}"
log "总日志: $QUEUE_LOG"
log "============================================================"
