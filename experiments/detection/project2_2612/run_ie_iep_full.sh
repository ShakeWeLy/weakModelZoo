#!/usr/bin/env bash
# 零推理开销组合 FULL 100ep 验证队列：
#   默认执行（RTX 4090 实测约 4.3 小时，全部保持 372 导出节点 / ~1800-1837 FPS TRT FP16）：
#     1) I+E     : A + boxdw_rep + SET-HBS        (seed=42, FULL 100ep)
#     2) I+E+PDC : A + boxdw_rep + PDC + SET-HBS  (seed=42, FULL 100ep)
#
#   可选开关（默认 0，按需打开）：
#     RUN_ID=1  -> 追加 I+D (boxdw_rep + PDC + LCM, full s42, ~2.2h)
#     RUN_B=1   -> 追加 B   (A + PDC, full s42, ~2.1h)
#     RUN_E=1   -> 追加 E   (A + SET-HBS, full s42, ~2.1h)
#     FAST=1    -> 切换为 20% 采样 fast 模式（默认 0 即 FULL 全量）
#
# 用法（仓库根目录）：
#   nohup bash experiments/detection/project2_2612/run_ie_iep_full.sh > /dev/null 2>&1 &
#   tail -f experiments/detection/project2_2612/runs/ie_iep_full_latest.log
#
#   # 若想顺便带上 I+D full 核实协同效果：
#   RUN_ID=1 nohup bash experiments/detection/project2_2612/run_ie_iep_full.sh > /dev/null 2>&1 &

set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
RUNS_ROOT="$ROOT/$PROJ/runs"
EXPORTS_ROOT="$ROOT/$PROJ/exports"
mkdir -p "$RUNS_ROOT" "$EXPORTS_ROOT"

TS="$(date '+%Y%m%d_%H%M%S')"
QUEUE_LOG="$RUNS_ROOT/ie_iep_full_${TS}.log"
LATEST_LOG="$RUNS_ROOT/ie_iep_full_latest.log"
ln -sfn "ie_iep_full_${TS}.log" "$LATEST_LOG" 2>/dev/null || cp /dev/null "$LATEST_LOG"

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
RUN_IE="${RUN_IE:-1}"
RUN_IEP="${RUN_IEP:-1}"
RUN_ID="${RUN_ID:-0}"
RUN_B="${RUN_B:-0}"
RUN_E="${RUN_E:-0}"

PASSED=()
SKIPPED=()
FAILED=()

log "============================================================"
log "I+E & I+E+PDC (零开销) FULL 队列启动 (PID=$$)"
log "FAST=$FAST | FORCE=$FORCE | EXPORT_AFTER=$EXPORT_AFTER | RUN_TESTS=$RUN_TESTS"
log "RUN_IE=$RUN_IE RUN_IEP=$RUN_IEP | optional: RUN_ID=$RUN_ID RUN_B=$RUN_B RUN_E=$RUN_E"
log "DATA_DIR=$DATA_DIR | PYTHON_BIN=$PYTHON_BIN | ORT_PYTHON=$ORT_PYTHON"
log "============================================================"

if [[ "$RUN_TESTS" == "1" ]] && "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
  log "[Pre-check] 运行 test_boxdw_rep_suite.py ..."
  if ! "$PYTHON_BIN" -m pytest "$PROJ/tests/test_boxdw_rep_suite.py" -v 2>&1 | tee -a "$QUEUE_LOG"; then
    log "[ERROR] 单元测试失败，终止队列"
    exit 1
  fi
fi

has_completed_run() {
  local group="$1"
  local want_fast="$2"
  local seed="$3"
  [[ "$FORCE" == "1" ]] && return 1
  "$PYTHON_BIN" - "$RUNS_ROOT/$group" "$want_fast" "$seed" << 'PYEOF'
import json, sys
from pathlib import Path

d = Path(sys.argv[1])
wf = sys.argv[2] == "1"
seed_tag = f"_seed{sys.argv[3]}_"
if not d.is_dir():
    sys.exit(1)
for sp in sorted(d.glob("*/summary.json")):
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
        if data.get("status") != "completed":
            continue
        is_fast = "_fast_" in sp.parent.name
        if is_fast == wf and seed_tag in sp.parent.name:
            sys.exit(0)
    except Exception:
        continue
sys.exit(1)
PYEOF
}

run_variant() {
  local label="$1"
  local group="$2"
  local cfg="$3"
  local want_fast="$4"
  local seed="$5"

  if has_completed_run "$group" "$want_fast" "$seed"; then
    log "[SKIP] $label ($group, seed=$seed, fast=$want_fast) 已完成"
    SKIPPED+=("$label")
    return 0
  fi

  local out_dir="$RUNS_ROOT/$group"
  mkdir -p "$out_dir"
  local mlog="$out_dir/run_${TS}.log"
  ln -sfn "run_${TS}.log" "$out_dir/latest.log" 2>/dev/null || true

  local before_ts
  before_ts="$(date +%s)"
  local t_args=(-m "$cfg" --set "dataset.data_dir=\"$DATA_DIR\"")
  [[ "$want_fast" == "1" ]] && t_args+=(--fast)

  log ">>> [START] $label ($cfg, seed=$seed, fast=$want_fast) -> $mlog"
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

[[ "$RUN_IE"  == "1" ]] && run_variant "IE_BOXDW_REP_SET_HBS"      "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_set_hbs"     "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_set_hbs_seed42"     "$FAST" "42"
[[ "$RUN_IEP" == "1" ]] && run_variant "IEP_BOXDW_REP_PDC_SET_HBS" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_set_hbs" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_set_hbs_seed42" "$FAST" "42"
[[ "$RUN_ID"  == "1" ]] && run_variant "ID_BOXDW_REP_PDC_LCM"      "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_lcm"     "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_lcm_seed42"     "$FAST" "42"
[[ "$RUN_B"   == "1" ]] && run_variant "B_PDC"                     "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_pdc"                     "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_pdc_seed42"                     "$FAST" "42"
[[ "$RUN_E"   == "1" ]] && run_variant "E_SET_HBS"                 "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_set_hbs"                 "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_set_hbs_seed42"                 "$FAST" "42"

log "================ 汇总 I+E / I+E+PDC 对比表 ================"
"$PYTHON_BIN" - "$RUNS_ROOT" "$EXPORTS_ROOT" "$FAST" << 'PYEOF' 2>&1 | tee -a "$QUEUE_LOG"
import csv, json, statistics, sys
from pathlib import Path

runs_root, exports_root, want_fast = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "1"

def load_run(grp: str, wf: bool, seed: int):
    gd = runs_root / grp
    if not gd.is_dir():
        return None
    seed_tag = f"_seed{seed}_"
    cands = [
        sp.parent for sp in sorted(gd.glob("*/summary.json"))
        if ("_fast_" in sp.parent.name) == wf and seed_tag in sp.parent.name
    ]
    if not cands:
        return None
    rd = cands[-1]
    s = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
    if s.get("status") != "completed":
        return None
    v, t = (s.get("eval") or {}).get("val") or {}, (s.get("eval") or {}).get("test") or {}
    pm = gf = None
    cc = sorted(rd.glob("module_cost/best_img*_b1/summary.json"))
    if cc:
        for mod in json.loads(cc[-1].read_text(encoding="utf-8")).get("modules", []):
            if mod.get("module") == "<root>":
                pm = mod["parameters_total"] / 1e6
                gf = mod["estimated_flops_per_forward"] / 1e9
                break
    tiny = s16_32 = None
    hp = rd / "head_analysis/test_best/head_summary.json"
    if hp.is_file():
        for sb in json.loads(hp.read_text(encoding="utf-8")).get("joint_attribution_by_scale", []):
            if sb.get("bucket") == "tiny":
                tiny = sb["recall"] * 100.0
            elif sb.get("bucket") == "small_16_32":
                s16_32 = sb["recall"] * 100.0
    tp_n = fn_n = "-"
    bd = {}
    fn_path = rd / "fn_analysis/test_best/fn_summary.json"
    if fn_path.is_file():
        fd = json.loads(fn_path.read_text(encoding="utf-8"))
        bd = {r["cause"]: r["fn_count"] for r in fd.get("breakdown", [])}
        tp_n = fd.get("total_tp", "-")
        fn_n = fd.get("total_fn", "-")
    nodes = trt_ms = trt_fps = trt_m50 = trt_dm50 = fp_at = "-"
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
                if "delta_map50_pct" in r:
                    trt_dm50 = f"{r['delta_map50_pct']:+.2f}%"
    return {
        "run": rd.name,
        "seed": seed,
        "params_m": f"{pm:.3f}" if pm is not None else "-",
        "gflops": f"{gf:.2f}" if gf is not None else "-",
        "val_m50": v.get("map50", 0) * 100.0,
        "val_m95": v.get("map", 0) * 100.0,
        "test_m50": t.get("map50", 0) * 100.0,
        "test_m95": t.get("map", 0) * 100.0,
        "prec": t.get("precision", 0) * 100.0,
        "rec": t.get("recall", 0) * 100.0,
        "tiny_r": tiny,
        "s16_32_r": s16_32,
        "tp_fp_fn": f"{tp_n}/{fp_at}/{fn_n}",
        "cls_low": bd.get("cls_low", "-"),
        "box_off": bd.get("box_offset", "-"),
        "nms": bd.get("nms_conflict", "-"),
        "no_resp": bd.get("no_response", "-"),
        "nodes": nodes,
        "trt_ms": trt_ms,
        "trt_fps": trt_fps,
        "trt_m50": trt_m50,
        "trt_dm50": trt_dm50,
    }

def fmt_pct(val):
    return f"{val:.2f}%" if val is not None else "-"

def fmt_mean_std(vals):
    vals = [x for x in vals if x is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.2f}%"
    return f"{statistics.mean(vals):.2f}±{statistics.stdev(vals):.2f}%"

GRP_A = "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128"
suf = "fast" if want_fast else "full"
specs = [
    ("A (W128 base)",        GRP_A),
    ("B (A + PDC)",          GRP_A + "_pdc"),
    ("E (A + SET-HBS)",      GRP_A + "_set_hbs"),
    ("I (A + boxdw_rep)",    GRP_A + "_boxdw_rep"),
    ("I+B (+ PDC)",          GRP_A + "_boxdw_rep_pdc"),
    ("I+E (+ SET-HBS)",      GRP_A + "_boxdw_rep_set_hbs"),
    ("I+E+PDC (+PDC+SET)",   GRP_A + "_boxdw_rep_pdc_set_hbs"),
    ("I+D (+ PDC + LCM)",    GRP_A + "_boxdw_rep_pdc_lcm"),
]

csv_rows = []
md = [
    f"# I+E / I+E+PDC 零开销组合对比 ({suf})",
    "",
    "| 组别 | Seed | Params(M) | FLOPs(G) | val m50/m95 | test m50/m95 | P / R | `<16px` / `16~32` | TP/FP/FN | cls/box/nms/noR | 节点 | TRT FP16 (FPS) | TRT m50 (Δ) |",
    "|---|---|---:|---:|---|---|---|---|---|---|---:|---|---|",
]

for lbl, grp in specs:
    r = load_run(grp, want_fast, 42)
    if r:
        md.append(
            f"| **{lbl}** | 42 | {r['params_m']} | {r['gflops']} | "
            f"{r['val_m50']:.2f}%/{r['val_m95']:.2f}% | {r['test_m50']:.2f}%/{r['test_m95']:.2f}% | "
            f"{r['prec']:.2f}/{r['rec']:.2f} | {fmt_pct(r['tiny_r'])}/{fmt_pct(r['s16_32_r'])} | "
            f"{r['tp_fp_fn']} | {r['cls_low']}/{r['box_off']}/{r['nms']}/{r['no_resp']} | "
            f"{r['nodes']} | {r['trt_ms']} ms ({r['trt_fps']}) | {r['trt_m50']} ({r['trt_dm50']}) |"
        )
        csv_rows.append({"variant": lbl, **r})
    if not want_fast and grp == GRP_A:
        a_runs = [x for sd in (42, 43, 44) if (x := load_run(GRP_A, False, sd))]
        if len(a_runs) >= 2:
            md.append(
                f"| **A mean±std (n={len(a_runs)})** | 42..44 | {a_runs[0]['params_m']} | {a_runs[0]['gflops']} | "
                f"{fmt_mean_std([x['val_m50'] for x in a_runs])}/{fmt_mean_std([x['val_m95'] for x in a_runs])} | "
                f"{fmt_mean_std([x['test_m50'] for x in a_runs])}/{fmt_mean_std([x['test_m95'] for x in a_runs])} | "
                f"{fmt_mean_std([x['prec'] for x in a_runs])}/{fmt_mean_std([x['rec'] for x in a_runs])} | "
                f"{fmt_mean_std([x['tiny_r'] for x in a_runs])}/{fmt_mean_std([x['s16_32_r'] for x in a_runs])} | "
                f"- | - | 366 | - | - |"
            )

if csv_rows:
    csv_out = runs_root / f"ie_iep_summary_{suf}.csv"
    md_out = runs_root / f"ie_iep_summary_{suf}.md"
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    md_out.write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
PYEOF

log "============================================================"
log "结束 | PASSED(${#PASSED[@]}): ${PASSED[*]:-none} | SKIPPED(${#SKIPPED[@]}): ${SKIPPED[*]:-none} | FAILED(${#FAILED[@]}): ${FAILED[*]:-none}"
log "总日志: $QUEUE_LOG"
log "============================================================"
