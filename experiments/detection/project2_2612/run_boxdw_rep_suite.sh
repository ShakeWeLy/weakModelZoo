#!/usr/bin/env bash
# Group I (A + boxdw_rep) 补齐队列 + I+B/C/D/E 正交叠加消融脚本：
#   1) I_s43_fast  : A + boxdw_rep (seed=43, FAST=1)  [与已有 seed=42 fast 组成补种子确认]
#   2) I_s44_fast  : A + boxdw_rep (seed=44, FAST=1)  [3-seed 确认均值±方差]
#   3) I_s42_full  : A + boxdw_rep (seed=42, FULL)    [全量 100ep 对比 A full 3-seed]
#   4) IB_fast     : I + RepPDCDW (cv2+cv3 双 RepPDCDW, 折叠回 372 节点)
#   5) IC_fast     : I + DiffLCM  (cv2 RepPDCDW + cv3 DiffLCM)
#   6) ID_fast     : I + RepPDCDW + DiffLCM
#   7) IE_fast     : I + SET-HBS  (训练态 2D-FFT 背景高频抑制，零推理开销 / 372 节点)
#
# 特性：防 SSH 断开、单项失败不中断队列、精确按 (group, fast/full, seed) 幂等跳过已完成任务、
#       自动导出 ONNX + TRT FP16 对齐测试、末尾输出 3 张汇总表（3-seed fast / full / 叠加消融）。
#
# 用法（仓库根目录）：
#   # 默认一键跑完以上全部 7 项（RTX 4090 实测约 8.8 小时）：
#   nohup bash experiments/detection/project2_2612/run_boxdw_rep_suite.sh > /dev/null 2>&1 &
#   tail -f experiments/detection/project2_2612/runs/boxdw_rep_suite_latest.log
#
#   # 可选：跳过较慢的 LCM 组合（I+C / I+D，TRT 预计 ~0.79-0.87 ms），节省约 2.2 小时：
#   RUN_IC=0 RUN_ID=0 nohup bash experiments/detection/project2_2612/run_boxdw_rep_suite.sh > /dev/null 2>&1 &
#
#   # 可选：后续对叠加组合补全量 100ep：
#   RUN_I_SEEDS=0 RUN_I_FULL=0 COMBO_FAST=0 nohup bash experiments/detection/project2_2612/run_boxdw_rep_suite.sh > /dev/null 2>&1 &

set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
RUNS_ROOT="$ROOT/$PROJ/runs"
EXPORTS_ROOT="$ROOT/$PROJ/exports"
mkdir -p "$RUNS_ROOT" "$EXPORTS_ROOT"

TS="$(date '+%Y%m%d_%H%M%S')"
QUEUE_LOG="$RUNS_ROOT/boxdw_rep_suite_${TS}.log"
LATEST_LOG="$RUNS_ROOT/boxdw_rep_suite_latest.log"
ln -sfn "boxdw_rep_suite_${TS}.log" "$LATEST_LOG" 2>/dev/null || cp /dev/null "$LATEST_LOG"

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

FORCE="${FORCE:-0}"
EXPORT_AFTER="${EXPORT_AFTER:-1}"
RUN_TESTS="${RUN_TESTS:-1}"
RUN_I_SEEDS="${RUN_I_SEEDS:-1}"
RUN_I_FULL="${RUN_I_FULL:-1}"
RUN_IB="${RUN_IB:-1}"
RUN_IC="${RUN_IC:-1}"
RUN_ID="${RUN_ID:-1}"
RUN_IE="${RUN_IE:-1}"
COMBO_FAST="${COMBO_FAST:-1}"

PASSED=()
SKIPPED=()
FAILED=()

log "============================================================"
log "boxdw_rep 补种子/全量 + I+(B/C/D/E) 叠加消融队列启动 (PID=$$)"
log "FORCE=$FORCE | EXPORT_AFTER=$EXPORT_AFTER | RUN_TESTS=$RUN_TESTS | COMBO_FAST=$COMBO_FAST"
log "RUN_I_SEEDS=$RUN_I_SEEDS RUN_I_FULL=$RUN_I_FULL | IB=$RUN_IB IC=$RUN_IC ID=$RUN_ID IE=$RUN_IE"
log "DATA_DIR=$DATA_DIR | PYTHON_BIN=$PYTHON_BIN | ORT_PYTHON=$ORT_PYTHON"
log "============================================================"

if [[ "$RUN_TESTS" == "1" ]] && "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
  log "[Pre-check] 运行 test_boxdw_rep_suite.py + test_box_dw_attn.py + test_pdc_lcm.py + test_set_hbs.py ..."
  if ! "$PYTHON_BIN" -m pytest \
    "$PROJ/tests/test_boxdw_rep_suite.py" \
    "$PROJ/tests/test_box_dw_attn.py" \
    "$PROJ/tests/test_pdc_lcm.py" \
    "$PROJ/tests/test_set_hbs.py" \
    -v 2>&1 | tee -a "$QUEUE_LOG"; then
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

GRP_I="YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep"
if [[ "$RUN_I_SEEDS" == "1" ]]; then
  run_variant "I_BOXDW_REP_s42_fast" "$GRP_I" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_seed42" "1" "42"
  run_variant "I_BOXDW_REP_s43_fast" "$GRP_I" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_seed43" "1" "43"
  run_variant "I_BOXDW_REP_s44_fast" "$GRP_I" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_seed44" "1" "44"
fi
if [[ "$RUN_I_FULL" == "1" ]]; then
  run_variant "I_BOXDW_REP_s42_full" "$GRP_I" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_seed42" "0" "42"
fi

[[ "$RUN_IB" == "1" ]] && run_variant "IB_BOXDW_REP_PDC"     "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc"     "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_seed42"     "$COMBO_FAST" "42"
[[ "$RUN_IC" == "1" ]] && run_variant "IC_BOXDW_REP_LCM"     "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_lcm"     "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_lcm_seed42"     "$COMBO_FAST" "42"
[[ "$RUN_ID" == "1" ]] && run_variant "ID_BOXDW_REP_PDC_LCM" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_lcm" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_lcm_seed42" "$COMBO_FAST" "42"
[[ "$RUN_IE" == "1" ]] && run_variant "IE_BOXDW_REP_SET_HBS" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_set_hbs" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_set_hbs_seed42" "$COMBO_FAST" "42"

log "================ 汇总 boxdw_rep 补种子/全量 + I+(B/C/D/E) 消融表 ================"
"$PYTHON_BIN" - "$RUNS_ROOT" "$EXPORTS_ROOT" "$COMBO_FAST" << 'PYEOF' 2>&1 | tee -a "$QUEUE_LOG"
import csv, json, statistics, sys
from pathlib import Path

runs_root, exports_root, combo_fast = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "1"

def load_run(grp: str, want_fast: bool, seed: int):
    gd = runs_root / grp
    if not gd.is_dir():
        return None
    seed_tag = f"_seed{seed}_"
    cands = [
        sp.parent for sp in sorted(gd.glob("*/summary.json"))
        if ("_fast_" in sp.parent.name) == want_fast and seed_tag in sp.parent.name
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
    tiny = None
    hp = rd / "head_analysis/test_best/head_summary.json"
    if hp.is_file():
        for sb in json.loads(hp.read_text(encoding="utf-8")).get("joint_attribution_by_scale", []):
            if sb.get("bucket") == "tiny":
                tiny = sb["recall"] * 100.0
    tp_n = fn_n = "-"
    bd = {}
    fn_path = rd / "fn_analysis/test_best/fn_summary.json"
    if fn_path.is_file():
        fd = json.loads(fn_path.read_text(encoding="utf-8"))
        bd = {r["cause"]: r["fn_count"] for r in fd.get("breakdown", [])}
        tp_n = fd.get("total_tp", "-")
        fn_n = fd.get("total_fn", "-")
    nodes = trt_ms = trt_fps = trt_m50 = "-"
    ep = exports_root / grp / rd.name / "analysis/test_best/summary.json"
    if ep.is_file():
        ed = json.loads(ep.read_text(encoding="utf-8"))
        nodes = ed.get("onnx_num_nodes", "-")
        for r in ed.get("latency_benchmark", []):
            if r.get("backend") == "trt_fp16":
                trt_ms = f"{r['pipe_ms']:.4f}"
                trt_fps = f"{r['fps_pipe']:.1f}"
        for r in ed.get("eval_parity", []):
            if r.get("backend") == "trt_fp16":
                trt_m50 = f"{r['map50']*100:.2f}%"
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
        "tp_fn": f"{tp_n}/{fn_n}",
        "cls_low": bd.get("cls_low", "-"),
        "box_off": bd.get("box_offset", "-"),
        "nms": bd.get("nms_conflict", "-"),
        "no_resp": bd.get("no_response", "-"),
        "nodes": nodes,
        "trt_ms": trt_ms,
        "trt_fps": trt_fps,
        "trt_m50": trt_m50,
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
GRP_I = "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep"

csv_rows = []
md = ["# boxdw_rep 补种子/全量 + I+(B/C/D/E) 叠加消融汇总", ""]

# Table 1: I fast 3-seed confirmation vs A fast s42
md += [
    "## 1. Group I (`A + boxdw_rep`) FAST 3-seed 确认",
    "",
    "| 组别 | Seed | Params(M) | FLOPs(G) | val m50/m95 | test m50/m95 | P / R | `<16px` | cls/box/nms/noR | 节点 | TRT FP16 (FPS) |",
    "|---|---|---:|---:|---|---|---|---|---|---:|---|",
]
i_fast_runs = []
a_fast = load_run(GRP_A, True, 42)
if a_fast:
    md.append(
        f"| A (W128 base) | 42 | {a_fast['params_m']} | {a_fast['gflops']} | "
        f"{a_fast['val_m50']:.2f}%/{a_fast['val_m95']:.2f}% | {a_fast['test_m50']:.2f}%/{a_fast['test_m95']:.2f}% | "
        f"{a_fast['prec']:.2f}/{a_fast['rec']:.2f} | {fmt_pct(a_fast['tiny_r'])} | "
        f"{a_fast['cls_low']}/{a_fast['box_off']}/{a_fast['nms']}/{a_fast['no_resp']} | {a_fast['nodes']} | {a_fast['trt_ms']} ms ({a_fast['trt_fps']}) |"
    )
    csv_rows.append({"section": "I_fast_3seed", "variant": "A (W128 base)", **a_fast})
for sd in (42, 43, 44):
    r = load_run(GRP_I, True, sd)
    if not r:
        continue
    i_fast_runs.append(r)
    md.append(
        f"| I (A+boxdw_rep) | {sd} | {r['params_m']} | {r['gflops']} | "
        f"{r['val_m50']:.2f}%/{r['val_m95']:.2f}% | {r['test_m50']:.2f}%/{r['test_m95']:.2f}% | "
        f"{r['prec']:.2f}/{r['rec']:.2f} | {fmt_pct(r['tiny_r'])} | "
        f"{r['cls_low']}/{r['box_off']}/{r['nms']}/{r['no_resp']} | {r['nodes']} | {r['trt_ms']} ms ({r['trt_fps']}) |"
    )
    csv_rows.append({"section": "I_fast_3seed", "variant": f"I_s{sd}", **r})
if len(i_fast_runs) >= 2:
    md.append(
        f"| **I mean±std (n={len(i_fast_runs)})** | 42..44 | {i_fast_runs[0]['params_m']} | {i_fast_runs[0]['gflops']} | "
        f"{fmt_mean_std([x['val_m50'] for x in i_fast_runs])}/{fmt_mean_std([x['val_m95'] for x in i_fast_runs])} | "
        f"{fmt_mean_std([x['test_m50'] for x in i_fast_runs])}/{fmt_mean_std([x['test_m95'] for x in i_fast_runs])} | "
        f"{fmt_mean_std([x['prec'] for x in i_fast_runs])}/{fmt_mean_std([x['rec'] for x in i_fast_runs])} | "
        f"{fmt_mean_std([x['tiny_r'] for x in i_fast_runs])} | - | {i_fast_runs[0]['nodes']} | - |"
    )

# Table 2: Full 100-epoch comparison I vs A
md += [
    "",
    "## 2. 全量 100ep 对比 (`I` vs `A`)",
    "",
    "| 组别 | Seed | Params(M) | FLOPs(G) | val m50/m95 | test m50/m95 | P / R | `<16px` | cls/box/nms/noR | 节点 | TRT FP16 (FPS) | TRT m50 |",
    "|---|---|---:|---:|---|---|---|---|---|---:|---|---:|",
]
a_full_runs = []
for sd in (42, 43, 44):
    r = load_run(GRP_A, False, sd)
    if not r:
        continue
    a_full_runs.append(r)
    md.append(
        f"| A (W128 base) | {sd} | {r['params_m']} | {r['gflops']} | "
        f"{r['val_m50']:.2f}%/{r['val_m95']:.2f}% | {r['test_m50']:.2f}%/{r['test_m95']:.2f}% | "
        f"{r['prec']:.2f}/{r['rec']:.2f} | {fmt_pct(r['tiny_r'])} | "
        f"{r['cls_low']}/{r['box_off']}/{r['nms']}/{r['no_resp']} | {r['nodes']} | {r['trt_ms']} ms ({r['trt_fps']}) | {r['trt_m50']} |"
    )
    csv_rows.append({"section": "full_compare", "variant": f"A_full_s{sd}", **r})
if len(a_full_runs) >= 2:
    md.append(
        f"| **A mean±std (n={len(a_full_runs)})** | 42..44 | {a_full_runs[0]['params_m']} | {a_full_runs[0]['gflops']} | "
        f"{fmt_mean_std([x['val_m50'] for x in a_full_runs])}/{fmt_mean_std([x['val_m95'] for x in a_full_runs])} | "
        f"{fmt_mean_std([x['test_m50'] for x in a_full_runs])}/{fmt_mean_std([x['test_m95'] for x in a_full_runs])} | "
        f"{fmt_mean_std([x['prec'] for x in a_full_runs])}/{fmt_mean_std([x['rec'] for x in a_full_runs])} | "
        f"{fmt_mean_std([x['tiny_r'] for x in a_full_runs])} | - | - | - | - |"
    )
i_full = load_run(GRP_I, False, 42)
if i_full:
    md.append(
        f"| **I (A+boxdw_rep)** | 42 | {i_full['params_m']} | {i_full['gflops']} | "
        f"{i_full['val_m50']:.2f}%/{i_full['val_m95']:.2f}% | {i_full['test_m50']:.2f}%/{i_full['test_m95']:.2f}% | "
        f"{i_full['prec']:.2f}/{i_full['rec']:.2f} | {fmt_pct(i_full['tiny_r'])} | "
        f"{i_full['cls_low']}/{i_full['box_off']}/{i_full['nms']}/{i_full['no_resp']} | {i_full['nodes']} | {i_full['trt_ms']} ms ({i_full['trt_fps']}) | {i_full['trt_m50']} |"
    )
    csv_rows.append({"section": "full_compare", "variant": "I_full_s42", **i_full})

# Table 3: I / I+B / I+C / I+D / I+E orthogonal stacking
suf = "fast" if combo_fast else "full"
md += [
    "",
    f"## 3. 在 `I (boxdw_rep)` 上叠加 B/C/D/E 正交消融 ({suf}, seed=42)",
    "",
    "| 组别 | Params(M) | FLOPs(G) | val m50/m95 | test m50/m95 | P / R | `<16px` | cls/box/nms/noR | 节点 | TRT FP16 (FPS) | TRT m50 |",
    "|---|---:|---:|---|---|---|---|---|---:|---|---:|",
]
combo_specs = [
    ("A (W128 base)",       GRP_A),
    ("B (A + PDC)",         "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_pdc"),
    ("C (A + LCM)",         "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_lcm"),
    ("D (A + PDC + LCM)",   "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_pdc_lcm"),
    ("E (A + SET-HBS)",     "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_set_hbs"),
    ("I (A + boxdw_rep)",   GRP_I),
    ("I+B (+ PDC)",         "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc"),
    ("I+C (+ LCM)",         "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_lcm"),
    ("I+D (+ PDC + LCM)",   "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_lcm"),
    ("I+E (+ SET-HBS)",     "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_set_hbs"),
]
for lbl, grp in combo_specs:
    r = load_run(grp, combo_fast, 42)
    if not r:
        continue
    md.append(
        f"| **{lbl}** | {r['params_m']} | {r['gflops']} | "
        f"{r['val_m50']:.2f}%/{r['val_m95']:.2f}% | {r['test_m50']:.2f}%/{r['test_m95']:.2f}% | "
        f"{r['prec']:.2f}/{r['rec']:.2f} | {fmt_pct(r['tiny_r'])} | "
        f"{r['cls_low']}/{r['box_off']}/{r['nms']}/{r['no_resp']} | {r['nodes']} | {r['trt_ms']} ms ({r['trt_fps']}) | {r['trt_m50']} |"
    )
    csv_rows.append({"section": f"combo_{suf}", "variant": lbl, **r})

if csv_rows:
    csv_out = runs_root / "boxdw_rep_suite_summary.csv"
    md_out = runs_root / "boxdw_rep_suite_summary.md"
    fields = list(dict.fromkeys(k for row in csv_rows for k in row.keys()))
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(csv_rows)
    md_out.write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
PYEOF

log "============================================================"
log "结束 | PASSED(${#PASSED[@]}): ${PASSED[*]:-none} | SKIPPED(${#SKIPPED[@]}): ${SKIPPED[*]:-none} | FAILED(${#FAILED[@]}): ${FAILED[*]:-none}"
log "总日志: $QUEUE_LOG"
log "============================================================"
