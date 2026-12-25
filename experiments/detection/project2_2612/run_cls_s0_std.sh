#!/usr/bin/env bash
# 4 组严格单变量对照：仅修改 A (W128) 的 cv3_s0，检验 DW+PW 选择性幅值坍塌（cl8/tp8=0.580）的根因：
#   1) Baseline      : 原始 DW3x3+BN+SiLU -> PW1x1+BN+SiLU (已有 A_full s42/43/44，作为锚点)
#   2) Standard Conv : 普通 Conv3x3(64->128)+BN+SiLU       (cls_s0_mode="std")
#   3) DW Residual   : SiLU(x + BN(DW3x3(x))) -> PW1x1     (cls_s0_mode="dw_res", 0 额外参数/FLOPs)
#   4) DW Linear     : BN(DW3x3(x)) -> PW1x1+BN+SiLU       (cls_s0_mode="dw_lin", 去中间 SiLU, 0 额外参数/FLOPs)
#
# 末尾自动跑全量 test 诊断，并生成 4 组对比表 runs/cls_s0_ablation_summary_{full,fast}.{md,csv}：
#   表 1：mAP50 / mAP50:95 / P / R / <16px / FN / cls_low / no_response / FP / 节点 / TRT FP16
#   表 2：||P2|| / ||s0|| / ||s1|| 的 cl8/tp8 幅值保持率、cos(s1,w)、HN1>=0.25、HN1 p95
#
# 用法（仓库根目录）：
#   # 默认一键跑 2/3/4 全部 3 组 FULL 100ep（RTX 4090 约 6.4 小时）：
#   nohup bash experiments/detection/project2_2612/run_cls_s0_std.sh > /dev/null 2>&1 &
#   tail -f experiments/detection/project2_2612/runs/cls_s0_std_latest.log
#
#   # 可选开关：
#   FAST=1 nohup bash experiments/detection/project2_2612/run_cls_s0_std.sh > /dev/null 2>&1 &  # 约 3h
#   RUN_STD=0 nohup bash experiments/detection/project2_2612/run_cls_s0_std.sh > /dev/null 2>&1 &  # 只跑 3+4

set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
RUNS_ROOT="$ROOT/$PROJ/runs"
EXPORTS_ROOT="$ROOT/$PROJ/exports"
mkdir -p "$RUNS_ROOT" "$EXPORTS_ROOT"

TS="$(date '+%Y%m%d_%H%M%S')"
QUEUE_LOG="$RUNS_ROOT/cls_s0_std_${TS}.log"
LATEST_LOG="$RUNS_ROOT/cls_s0_std_latest.log"
ln -sfn "cls_s0_std_${TS}.log" "$LATEST_LOG" 2>/dev/null || cp /dev/null "$LATEST_LOG"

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
RUN_STD="${RUN_STD:-1}"
RUN_DW_RES="${RUN_DW_RES:-1}"
RUN_DW_LIN="${RUN_DW_LIN:-1}"

PASSED=()
SKIPPED=()
FAILED=()

log "============================================================"
log "cv3_s0 四组单变量消融启动 (PID=$$)"
log "FAST=$FAST | FORCE=$FORCE | EXPORT_AFTER=$EXPORT_AFTER | STD=$RUN_STD DW_RES=$RUN_DW_RES DW_LIN=$RUN_DW_LIN"
log "DATA_DIR=$DATA_DIR | PYTHON_BIN=$PYTHON_BIN | ORT_PYTHON=$ORT_PYTHON"
log "============================================================"

if [[ "$RUN_TESTS" == "1" ]] && "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
  log "[Pre-check] 运行 test_cls_s0_std.py ..."
  if ! "$PYTHON_BIN" -m pytest "$PROJ/tests/test_cls_s0_std.py" -v 2>&1 | tee -a "$QUEUE_LOG"; then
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
      "$PYTHON_BIN" "$PROJ/export.py" "$latest_run" --checkpoint best --engines fp16 --ort-python "$ORT_PYTHON" 2>&1 | tee -a "$mlog" >> "$QUEUE_LOG" || log "    [WARN] export.py 失败"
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

GRP_A="YOLO11_official_p2_lite5_clsgain_nwd_cv3w128"
[[ "$RUN_STD"    == "1" ]] && run_variant "S0_STD"    "${GRP_A}_s0std"   "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_s0std_seed42"
[[ "$RUN_DW_RES" == "1" ]] && run_variant "S0_DW_RES" "${GRP_A}_s0dwres" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_s0dwres_seed42"
[[ "$RUN_DW_LIN" == "1" ]] && run_variant "S0_DW_LIN" "${GRP_A}_s0dwlin" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_s0dwlin_seed42"

log "================ 汇总 cv3_s0 四组单变量消融 ================"
"$PYTHON_BIN" - "$ROOT" "$PROJ" "$DATA_DIR" "$FAST" << 'PYEOF' 2>&1 | tee -a "$QUEUE_LOG"
import csv, json, math, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, yaml
from torch.utils.data import DataLoader

root, proj = Path(sys.argv[1]), Path(sys.argv[1]) / sys.argv[2]
data_dir = Path(sys.argv[3])
want_fast = sys.argv[4] == "1"
suf = "fast" if want_fast else "full"
runs_root, exports_root = proj / "runs", proj / "exports"

for p in (str(proj), str(root)):
    if p not in sys.path:
        sys.path.insert(0, p)

from trainer import build_model
from trainer.data import YoloDetDataset, collate_fn, load_dataset_meta

def calc_iou(a, b):
    x1, y1 = torch.maximum(a[0], b[:, 0]), torch.maximum(a[1], b[:, 1])
    x2, y2 = torch.minimum(a[2], b[:, 2]), torch.minimum(a[3], b[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    aa = (a[2] - a[0]).clamp(min=0) * (a[3] - a[1]).clamp(min=0)
    ba = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    return inter / (aa + ba - inter + 1e-9)

def norm_diag(rd: Path):
    cfg = yaml.safe_load((rd / "config.yaml").read_text(encoding="utf-8"))
    ck = torch.load(rd / "checkpoints/best.pth", map_location="cpu", weights_only=False)
    nc, _ = load_dataset_meta(data_dir)
    m = build_model(cfg, nc)
    m.load_state_dict(ck["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m.to(dev).eval()
    img_size = int(ck.get("img_size", 640))
    w_cls = m.detect.cv3[0][2].weight.detach().float().view(-1).cpu()
    w_unit = w_cls / max(float(w_cls.norm().item()), 1e-9)
    caps = {}
    h0 = m.detect.cv3[0][0].register_forward_hook(lambda _m, _i, o: caps.__setitem__("s0", o.detach()))
    h1 = m.detect.cv3[0][1].register_forward_hook(lambda _m, _i, o: caps.__setitem__("s1", o.detach()))
    ds = YoloDetDataset(data_dir / "images/test", data_dir / "labels/test", img_size, train=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_fn)
    out = {g: {"p2": [], "s0": [], "s1": [], "cos_w": [], "logit": []} for g in ("tp8", "cl8", "hn1")}
    with torch.inference_mode():
        for imgs, targets in loader:
            preds, raw = m(imgs.to(dev).float() / 255.0)
            f_p2, f_s0, f_s1 = raw["feats"][0].float(), caps["s0"].float(), caps["s1"].float()
            logits = raw["scores"].squeeze(1).float()
            gh, gw = f_p2.shape[-2:]
            stride = img_size / gh
            pxy, pwh = preds[:, :, :2], preds[:, :, 2:4]
            pxyxy = torch.cat((pxy - pwh * 0.5, pxy + pwh * 0.5), dim=-1)
            pcls = preds[:, :, 5]
            for bi in range(imgs.shape[0]):
                tb = targets[targets[:, 0] == bi]
                if tb.numel() == 0:
                    continue
                l2d = logits[bi].view(gh, gw)
                bgm = torch.ones((gh, gw), dtype=torch.bool, device=dev)
                gts = []
                for row in tb:
                    cx, cy, w, h = (row[2:6].float() * img_size).tolist()
                    x1, y1, x2, y2 = cx - w/2, cy - h/2, cx + w/2, cy + h/2
                    gts.append((x1, y1, x2, y2, (w*h)**0.5))
                    bgm[max(0, int(math.floor(y1/stride))-2):min(gh, int(math.ceil(y2/stride))+2),
                        max(0, int(math.floor(x1/stride))-2):min(gw, int(math.ceil(x2/stride))+2)] = False
                idx = int(l2d.masked_fill(~bgm, -1e9).reshape(-1).argmax().item())
                by, bx = idx // gw, idx % gw
                vs1 = f_s1[bi, :, by, bx].cpu()
                out["hn1"]["p2"].append(float(f_p2[bi, :, by, bx].norm().item()))
                out["hn1"]["s0"].append(float(f_s0[bi, :, by, bx].norm().item()))
                out["hn1"]["s1"].append(float(vs1.norm().item()))
                out["hn1"]["cos_w"].append(float(F.cosine_similarity(vs1.unsqueeze(0), w_unit.unsqueeze(0)).item()))
                out["hn1"]["logit"].append(float(l2d[by, bx].item()))
                for x1, y1, x2, y2, eq_s in gts:
                    if eq_s > 8:
                        continue
                    ious = calc_iou(torch.tensor([x1, y1, x2, y2], device=dev), pxyxy[bi])
                    hi_hit = (ious[pcls[bi] >= 0.25].max().item() >= 0.5) if (pcls[bi] >= 0.25).any() else False
                    hit50 = ious >= 0.5
                    cl_hit = (not hi_hit) and hit50.any() and (pcls[bi][hit50].max().item() >= 0.001)
                    if not (hi_hit or cl_hit):
                        continue
                    gx1, gy1 = max(0, min(gw-1, int(math.floor(x1/stride)))), max(0, min(gh-1, int(math.floor(y1/stride))))
                    gx2, gy2 = max(gx1+1, min(gw, int(math.ceil(x2/stride)))), max(gy1+1, min(gh, int(math.ceil(y2/stride))))
                    fp = int(l2d[gy1:gy2, gx1:gx2].reshape(-1).argmax().item())
                    py, px = gy1 + fp // (gx2 - gx1), gx1 + fp % (gx2 - gx1)
                    g = "tp8" if hi_hit else "cl8"
                    vs1 = f_s1[bi, :, py, px].cpu()
                    out[g]["p2"].append(float(f_p2[bi, :, py, px].norm().item()))
                    out[g]["s0"].append(float(f_s0[bi, :, py, px].norm().item()))
                    out[g]["s1"].append(float(vs1.norm().item()))
                    out[g]["cos_w"].append(float(F.cosine_similarity(vs1.unsqueeze(0), w_unit.unsqueeze(0)).item()))
                    out[g]["logit"].append(float(l2d[py, px].item()))
    h0.remove(); h1.remove()
    hn_probs = [1.0 / (1.0 + math.exp(-x)) for x in out["hn1"]["logit"]]
    r_p2 = float(np.median(out["cl8"]["p2"]) / max(np.median(out["tp8"]["p2"]), 1e-6)) if out["cl8"]["p2"] else float("nan")
    r_s0 = float(np.median(out["cl8"]["s0"]) / max(np.median(out["tp8"]["s0"]), 1e-6)) if out["cl8"]["s0"] else float("nan")
    r_s1 = float(np.median(out["cl8"]["s1"]) / max(np.median(out["tp8"]["s1"]), 1e-6)) if out["cl8"]["s1"] else float("nan")
    return {
        "n_cl8": len(out["cl8"]["p2"]),
        "r_p2": r_p2, "r_s0": r_s0, "r_s1": r_s1,
        "cl8_s0": float(np.median(out["cl8"]["s0"])) if out["cl8"]["s0"] else float("nan"),
        "tp8_s0": float(np.median(out["tp8"]["s0"])) if out["tp8"]["s0"] else float("nan"),
        "cos_tp8": float(np.median(out["tp8"]["cos_w"])) if out["tp8"]["cos_w"] else float("nan"),
        "cos_cl8": float(np.median(out["cl8"]["cos_w"])) if out["cl8"]["cos_w"] else float("nan"),
        "cos_hn1": float(np.median(out["hn1"]["cos_w"])) if out["hn1"]["cos_w"] else float("nan"),
        "hn1_ge25": sum(p >= 0.25 for p in hn_probs),
        "hn1_p95": float(np.percentile(hn_probs, 95)),
    }

GRP_A = "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128"
specs = [
    ("1. Baseline (DW+PW)",     GRP_A),
    ("2. Standard Conv (3x3)",  GRP_A + "_s0std"),
    ("3. DW Residual",          GRP_A + "_s0dwres"),
    ("4. DW Linear (no SiLU)",  GRP_A + "_s0dwlin"),
]
rows = []
for lbl, grp in specs:
    gd = runs_root / grp
    if not gd.is_dir():
        continue
    cands = [sp.parent for sp in sorted(gd.glob("*/summary.json")) if ("_fast_" in sp.parent.name) == want_fast and "_seed42_" in sp.parent.name]
    if not cands:
        continue
    rd = cands[-1]
    s = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
    if s.get("status") != "completed":
        continue
    v, t = s["eval"]["val"], s["eval"]["test"]
    pm = gf = "-"
    cc = sorted(rd.glob("module_cost/best_img*_b1/summary.json"))
    if cc:
        for mod in json.loads(cc[-1].read_text(encoding="utf-8")).get("modules", []):
            if mod.get("module") == "<root>":
                pm = f"{mod['parameters_total']/1e6:.3f}"
                gf = f"{mod['estimated_flops_per_forward']/1e9:.2f}"
    tiny = "-"
    hp = rd / "head_analysis/test_best/head_summary.json"
    if hp.is_file():
        for sb in json.loads(hp.read_text(encoding="utf-8")).get("joint_attribution_by_scale", []):
            if sb.get("bucket") == "tiny":
                tiny = f"{sb['recall']*100:.2f}%"
    fd = json.loads((rd / "fn_analysis/test_best/fn_summary.json").read_text(encoding="utf-8")) if (rd / "fn_analysis/test_best/fn_summary.json").is_file() else {}
    bd = {r["cause"]: r["fn_count"] for r in fd.get("breakdown", [])}
    nodes = trt_ms = trt_fps = fp_at = "-"
    ep = exports_root / grp / rd.name / "analysis/test_best/summary.json"
    if ep.is_file():
        ed = json.loads(ep.read_text(encoding="utf-8"))
        nodes = ed.get("onnx_num_nodes", "-")
        for r in ed.get("latency_benchmark", []):
            if r.get("backend") == "trt_fp16":
                trt_ms, trt_fps = f"{r['pipe_ms']:.4f}", f"{r['fps_pipe']:.1f}"
        for r in ed.get("eval_parity", []):
            if r.get("backend") == "torch_fp32":
                fp_at = r.get("fp_at_conf", "-")
    diag = {}
    try:
        diag = norm_diag(rd)
    except Exception as exc:
        print(f"[WARN] norm_diag failed for {lbl}: {exc}")
    rows.append({
        "variant": lbl, "params_m": pm, "gflops": gf,
        "val_m50": f"{v['map50']*100:.2f}%", "val_m95": f"{v['map']*100:.2f}%",
        "test_m50": f"{t['map50']*100:.2f}%", "test_m95": f"{t['map']*100:.2f}%",
        "p_r": f"{t['precision']*100:.2f}/{t['recall']*100:.2f}",
        "tiny_r": tiny, "fn": fd.get("total_fn", "-"), "cls_low": bd.get("cls_low", "-"),
        "no_resp": bd.get("no_response", "-"), "fp_at": fp_at, "nodes": nodes,
        "trt_ms": trt_ms, "trt_fps": trt_fps,
        "n_cl8": diag.get("n_cl8", "-"),
        "r_p2": f"{diag['r_p2']:.3f}" if diag else "-",
        "r_s0": f"{diag['r_s0']:.3f}" if diag else "-",
        "r_s1": f"{diag['r_s1']:.3f}" if diag else "-",
        "cos_w": f"{diag['cos_tp8']:+.3f}/{diag['cos_cl8']:+.3f}/{diag['cos_hn1']:+.3f}" if diag else "-",
        "hn1_ge25": diag.get("hn1_ge25", "-"),
        "hn1_p95": f"{diag['hn1_p95']:.3f}" if diag else "-",
    })

if rows:
    md = [
        f"# cv3_s0 四组单变量消融汇总 ({suf}, seed=42)",
        "",
        "## 1. 检测指标与速度",
        "| 组别 | Params(M) | FLOPs(G) | val m50/m95 | test m50/m95 | P / R | `<16px` | FN / `cls_low` / noR | FP | 节点 | TRT FP16 (FPS) |",
        "|---|---:|---:|---|---|---|---|---|---:|---:|---|",
    ]
    for r in rows:
        md.append(
            f"| **{r['variant']}** | {r['params_m']} | {r['gflops']} | {r['val_m50']}/{r['val_m95']} | "
            f"{r['test_m50']}/{r['test_m95']} | {r['p_r']} | {r['tiny_r']} | {r['fn']} / {r['cls_low']} / {r['no_resp']} | "
            f"{r['fp_at']} | {r['nodes']} | {r['trt_ms']} ms ({r['trt_fps']}) |"
        )
    md += [
        "",
        "## 2. `<=8px` 幅值保持率 (`cl8 / tp8`)、方向对齐与 `HN1` 误检监控",
        "| 组别 | `cl8` 数 | `r_P2` | **`r_s0`** | **`r_s1`** | `cos(s1,w)` (`tp8/cl8/hn1`) | `HN1 ≥ 0.25` | `HN1 p95` |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| **{r['variant']}** | {r['n_cl8']} | {r['r_p2']} | **{r['r_s0']}** | **{r['r_s1']}** | "
            f"{r['cos_w']} | {r['hn1_ge25']} | {r['hn1_p95']} |"
        )
    (runs_root / f"cls_s0_ablation_summary_{suf}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with (runs_root / f"cls_s0_ablation_summary_{suf}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(md))
PYEOF

log "============================================================"
log "结束 | PASSED(${#PASSED[@]}): ${PASSED[*]:-none} | SKIPPED(${#SKIPPED[@]}): ${SKIPPED[*]:-none} | FAILED(${#FAILED[@]}): ${FAILED[*]:-none}"
log "总日志: $QUEUE_LOG"
log "============================================================"
