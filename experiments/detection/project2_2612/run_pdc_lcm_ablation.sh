#!/usr/bin/env bash
# 2x2 正交消融队列脚本：
#   A: 原始 AELI-YOLO-Base (W128)   [已有 fast & full 结果，自动作为基准锚点]
#   B: A + RepPDCDW                 (PiDiNet ICCV'21 + CDCN CVPR'20，重参数化折叠回 3x3 DW / 366 节点)
#   C: A + DiffLCM                  (MPCM PR'16 + ALCNet TGRS'21，8 方向符号一致可微局部对比度先验)
#   D: A + RepPDCDW + DiffLCM       (检验两种机制是否正交互补)
#   E: A + SET-HBS                  (CVPR'25 适配：训练态 2D-FFT 背景高频抑制，零推理开销 / 366 节点)
#   F: A + boxdw                    (cv2 -> [DW3x3+PW1x1]x2，cv2 FLOPs -82.7%)
#   G: A + boxdw_ca                 (boxdw + CoordAtt 1D 行列条带注意力，对齐 DFL l/r/t/b 边界)
#   H: A + boxdw_sk                 (boxdw + SKNet DW3/DW5 通道 Softmax 多尺度自适应选择)
#   I: A + boxdw_rep                (boxdw + RepPDCDW，训练增强梯度，推理折叠回精确 0.688G)
#
# 特性：防 SSH 断开、单项失败不中断队列、已完成自动跳过、自动导出 ONNX + TRT FP16 对齐、末尾输出 A~I 汇总表。
#
# 用法（仓库根目录）：
#   # 今晚一键跑完 B~I 全部 8 组 FAST=1（约 7.4 小时，RTX 4090，21:30 启动约 05:00 完成）：
#   FAST=1 nohup bash experiments/detection/project2_2612/run_pdc_lcm_ablation.sh > /dev/null 2>&1 &
#   tail -f experiments/detection/project2_2612/runs/pdc_lcm_latest.log
#
#   # 仅跑 cv2 轻量化 4 组 F/G/H/I (FAST=1 约 3.7 小时)：
#   FAST=1 RUN_B=0 RUN_C=0 RUN_D=0 RUN_E=0 nohup bash experiments/detection/project2_2612/run_pdc_lcm_ablation.sh > /dev/null 2>&1 &

set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
RUNS_ROOT="$ROOT/$PROJ/runs"
EXPORTS_ROOT="$ROOT/$PROJ/exports"
mkdir -p "$RUNS_ROOT" "$EXPORTS_ROOT"

TS="$(date '+%Y%m%d_%H%M%S')"
QUEUE_LOG="$RUNS_ROOT/pdc_lcm_${TS}.log"
LATEST_LOG="$RUNS_ROOT/pdc_lcm_latest.log"
ln -sfn "pdc_lcm_${TS}.log" "$LATEST_LOG" 2>/dev/null || cp /dev/null "$LATEST_LOG"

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
RUN_B="${RUN_B:-1}"
RUN_C="${RUN_C:-1}"
RUN_D="${RUN_D:-1}"
RUN_E="${RUN_E:-1}"
RUN_F="${RUN_F:-1}"
RUN_G="${RUN_G:-1}"
RUN_H="${RUN_H:-1}"
RUN_I="${RUN_I:-1}"

PASSED=()
SKIPPED=()
FAILED=()

log "============================================================"
log "A~I (PDC / LCM / SET-HBS / cv2 boxdw+Attn) 消融队列启动 (PID=$$)"
log "FAST=$FAST | FORCE=$FORCE | EXPORT_AFTER=$EXPORT_AFTER | B=$RUN_B C=$RUN_C D=$RUN_D E=$RUN_E F=$RUN_F G=$RUN_G H=$RUN_H I=$RUN_I"
log "DATA_DIR=$DATA_DIR | PYTHON_BIN=$PYTHON_BIN | ORT_PYTHON=$ORT_PYTHON"
log "============================================================"

if [[ "$RUN_TESTS" == "1" ]] && "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
  log "[Pre-check] 运行 test_pdc_lcm.py + test_set_hbs.py + test_box_dw_attn.py ..."
  if ! "$PYTHON_BIN" -m pytest "$PROJ/tests/test_pdc_lcm.py" "$PROJ/tests/test_set_hbs.py" "$PROJ/tests/test_box_dw_attn.py" -v 2>&1 | tee -a "$QUEUE_LOG"; then
    log "[ERROR] 单元测试失败，终止队列"
    exit 1
  fi
fi

has_completed_run() {
  local group="$1"
  local want_fast="$2"
  [[ "$FORCE" == "1" ]] && return 1
  "$PYTHON_BIN" - "$RUNS_ROOT/$group" "$want_fast" << 'PYEOF'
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
        is_fast = "_fast_" in sp.parent.name
        if is_fast == wf and "_seed42_" in sp.parent.name:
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

  if has_completed_run "$group" "$FAST"; then
    log "[SKIP] $label ($group, fast=$FAST) 已完成"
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
  [[ "$FAST" == "1" ]] && t_args+=(--fast)

  log ">>> [START] $label ($cfg, fast=$FAST) -> $mlog"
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

[[ "$RUN_B" == "1" ]] && run_variant "B_PDC"     "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_pdc"     "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_pdc_seed42"
[[ "$RUN_C" == "1" ]] && run_variant "C_LCM"     "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_lcm"     "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_lcm_seed42"
[[ "$RUN_D" == "1" ]] && run_variant "D_PDC_LCM" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_pdc_lcm" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_pdc_lcm_seed42"
[[ "$RUN_E" == "1" ]] && run_variant "E_SET_HBS"   "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_set_hbs"   "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_set_hbs_seed42"
[[ "$RUN_F" == "1" ]] && run_variant "F_BOXDW"     "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw"     "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_seed42"
[[ "$RUN_G" == "1" ]] && run_variant "G_BOXDW_CA"  "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_ca"  "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_ca_seed42"
[[ "$RUN_H" == "1" ]] && run_variant "H_BOXDW_SK"  "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_sk"  "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_sk_seed42"
[[ "$RUN_I" == "1" ]] && run_variant "I_BOXDW_REP" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_seed42"

log "================ 汇总 A~I 消融表 ================"
"$PYTHON_BIN" - "$RUNS_ROOT" "$EXPORTS_ROOT" "$FAST" << 'PYEOF' 2>&1 | tee -a "$QUEUE_LOG"
import csv, json, sys
from pathlib import Path

runs_root, exports_root, want_fast = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "1"
specs = [
    ("A (Baseline W128)", "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128"),
    ("B (A + PDC)",       "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_pdc"),
    ("C (A + LCM)",       "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_lcm"),
    ("D (A + PDC + LCM)", "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_pdc_lcm"),
    ("E (A + SET-HBS)",   "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_set_hbs"),
    ("F (A + boxdw)",     "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw"),
    ("G (A + boxdw_ca)",  "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_ca"),
    ("H (A + boxdw_sk)",  "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_sk"),
    ("I (A + boxdw_rep)", "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep"),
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
    tiny = "-"
    hp = rd / "head_analysis/test_best/head_summary.json"
    if hp.is_file():
        for sb in json.loads(hp.read_text(encoding="utf-8")).get("joint_attribution_by_scale", []):
            if sb.get("bucket") == "tiny":
                tiny = f"{sb['recall']*100:.2f}%"
    fd = json.loads((rd / "fn_analysis/test_best/fn_summary.json").read_text(encoding="utf-8")) if (rd / "fn_analysis/test_best/fn_summary.json").is_file() else {}
    bd = {r["cause"]: r["fn_count"] for r in fd.get("breakdown", [])}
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
    rows.append({
        "variant": lbl, "run": rd.name, "params_m": pm, "gflops": gf,
        "val_m50": f"{v.get('map50',0)*100:.2f}%", "val_m95": f"{v.get('map',0)*100:.2f}%",
        "test_m50": f"{t.get('map50',0)*100:.2f}%", "test_m95": f"{t.get('map',0)*100:.2f}%",
        "p_r": f"{t.get('precision',0)*100:.2f}/{t.get('recall',0)*100:.2f}",
        "tiny_r": tiny, "cls_low": bd.get("cls_low", "-"), "box_off": bd.get("box_offset", "-"),
        "no_resp": bd.get("no_response", "-"), "nodes": nodes, "trt_ms": trt_ms, "trt_fps": trt_fps, "trt_m50": trt_m50,
    })

if rows:
    suf = "fast" if want_fast else "full"
    csv_out = runs_root / f"pdc_lcm_summary_{suf}.csv"
    md_out = runs_root / f"pdc_lcm_summary_{suf}.md"
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = [
        f"# A~I (PDC / LCM / SET-HBS / cv2 boxdw+Attn) 消融总表 ({suf})",
        "",
        "| 组别 | Params(M) | FLOPs(G) | val m50/m95 | test m50/m95 | P / R | `<16px` | cls_low / box / no_resp | 节点 | TRT FP16 (FPS) | TRT m50 |",
        "|---|---:|---:|---|---|---|---|---|---:|---|---:|",
    ]
    for r in rows:
        md.append(
            f"| **{r['variant']}** | {r['params_m']} | {r['gflops']} | {r['val_m50']}/{r['val_m95']} | "
            f"{r['test_m50']}/{r['test_m95']} | {r['p_r']} | {r['tiny_r']} | "
            f"{r['cls_low']} / {r['box_off']} / {r['no_resp']} | {r['nodes']} | {r['trt_ms']} ms ({r['trt_fps']}) | {r['trt_m50']} |"
        )
    md_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
PYEOF

log "============================================================"
log "结束 | PASSED(${#PASSED[@]}): ${PASSED[*]:-none} | SKIPPED(${#SKIPPED[@]}): ${SKIPPED[*]:-none} | FAILED(${#FAILED[@]}): ${FAILED[*]:-none}"
log "总日志: $QUEUE_LOG"
log "============================================================"
