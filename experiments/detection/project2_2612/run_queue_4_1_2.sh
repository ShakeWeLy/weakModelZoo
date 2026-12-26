#!/usr/bin/env bash
# 一键按顺序执行优先级队列: #4 -> #1 -> #2 (全量 Det_Fly, seed=42)
#
#   Stage 1 (#4): ultra_tiny (0.777M~0.842M) cv3_s0 四组单变量消融中的 3 个新变体 (100ep scratch)
#       - ultra_tiny_s0std    (Conv3x3(64->128)+BN+SiLU, 0.842M)
#       - ultra_tiny_s0dwres  (SiLU(x + BN(DW3(x)))->PW1, 0.777M, 0 额外参数/FLOPs)
#       - ultra_tiny_s0dwlin  (BN(DW3(x))->PW1, 0.777M, 0 额外参数/FLOPs)
#   Stage 2 (#1): ultra_tiny 同构 0.777M 纯随机初始化重头训练 (dw 基线，既是 #4 的第 4 臂，也是 #1 对照)
#       - ultra_tiny_scratch  (100ep)
#       - ultra_tiny_scratch_ep150 (150ep, 等价 100+50 剪枝总算力预算, 可设 ALSO_150EP=0 关闭)
#   Stage 3 (#2): Ultralytics yolo11n_p2 公平强对照 (FP32, 100ep, seed=42, TRT FP16)
#       - yolo11n_p2_nwd      (2.659M, 0.5*CIoU + 0.5*NWD C=12.0, cls=0.5)
#       - yolo11n_p2_cap256   (~0.72M, 四头 P2~P5, [32,64,64,64], cls=0.5, CIoU)
#       - (可选) RUN_CAP256_NWD=1 额外跑 yolo11n_p2_cap256_nwd
#
# 末尾自动生成统一汇总表: experiments/detection/project2_2612/runs/queue_4_1_2_summary.{md,csv}
#   含现有锚点 ultra_tiny_ft (s42/s43) 与 yolo11n_p2 (s42)，及 #4/#1 的 norm_diag() 幅值/HN1 诊断。
#
# 用法（仓库根目录）：
#   # 默认全量通宵运行（RTX 4090 约 7.5~8.5h）：
#   nohup bash experiments/detection/project2_2612/run_queue_4_1_2.sh > /dev/null 2>&1 &
#   tail -f experiments/detection/project2_2612/runs/queue_4_1_2_latest.log
#
#   # 20% 采样冒烟验证：
#   FAST=1 ALSO_150EP=0 EPOCHS_YOLO=20 nohup bash experiments/detection/project2_2612/run_queue_4_1_2.sh > /dev/null 2>&1 &
#
#   # 常用开关：RUN_STAGE4=1 RUN_STAGE1=1 RUN_STAGE2=1 ALSO_150EP=1 RUN_CAP256_NWD=0 EXPORT_AFTER=1 FORCE=0

set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
RUNS_ROOT="$ROOT/$PROJ/runs"
PRUNES_ROOT="$ROOT/$PROJ/prunes"
EXPORTS_ROOT="$ROOT/$PROJ/exports"
EXT_ROOT="$ROOT/$PROJ/baselines/external"
mkdir -p "$RUNS_ROOT" "$PRUNES_ROOT" "$EXPORTS_ROOT" "$EXT_ROOT"

TS="$(date '+%Y%m%d_%H%M%S')"
QUEUE_LOG="$RUNS_ROOT/queue_4_1_2_${TS}.log"
LATEST_LOG="$RUNS_ROOT/queue_4_1_2_latest.log"
ln -sfn "queue_4_1_2_${TS}.log" "$LATEST_LOG" 2>/dev/null || cp /dev/null "$LATEST_LOG"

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

RUN_STAGE4="${RUN_STAGE4:-1}"
RUN_S0_STD="${RUN_S0_STD:-1}"
RUN_S0_DW_RES="${RUN_S0_DW_RES:-1}"
RUN_S0_DW_LIN="${RUN_S0_DW_LIN:-1}"

RUN_STAGE1="${RUN_STAGE1:-1}"
ALSO_150EP="${ALSO_150EP:-1}"

RUN_STAGE2="${RUN_STAGE2:-1}"
RUN_NWD="${RUN_NWD:-1}"
RUN_CAP256="${RUN_CAP256:-1}"
RUN_CAP256_NWD="${RUN_CAP256_NWD:-0}"

EPOCHS_UT="${EPOCHS_UT:-100}"
EPOCHS_UT_LONG="${EPOCHS_UT_LONG:-150}"
EPOCHS_YOLO="${EPOCHS_YOLO:-100}"
BATCH_YOLO="${BATCH_YOLO:-16}"
SEED="${SEED:-42}"

PASSED=()
SKIPPED=()
FAILED=()

log "============================================================"
log "Queue #4 -> #1 -> #2 启动 (PID=$$)"
log "FAST=$FAST FORCE=$FORCE EXPORT_AFTER=$EXPORT_AFTER"
log "STAGE4(#4)=$RUN_STAGE4 (std=$RUN_S0_STD dw_res=$RUN_S0_DW_RES dw_lin=$RUN_S0_DW_LIN)"
log "STAGE1(#1)=$RUN_STAGE1 (also_150ep=$ALSO_150EP)"
log "STAGE2(#2)=$RUN_STAGE2 (nwd=$RUN_NWD cap256=$RUN_CAP256 cap256_nwd=$RUN_CAP256_NWD)"
log "DATA_DIR=$DATA_DIR | PYTHON_BIN=$PYTHON_BIN | ORT_PYTHON=$ORT_PYTHON"
log "============================================================"

if [[ "$RUN_TESTS" == "1" ]]; then
  log "[Preflight] Running pytest test_queue_4_1_2.py & test_cls_s0_std.py ..."
  if "$PYTHON_BIN" -m pytest -q "$PROJ/tests/test_queue_4_1_2.py" "$PROJ/tests/test_cls_s0_std.py" >> "$QUEUE_LOG" 2>&1; then
    log "[Preflight] pytest PASSED"
  else
    log "[Preflight] pytest FAILED (aborting before spending GPU hours)"
    exit 1
  fi
fi

has_completed_internal() {
  local group="$1"
  local want_fast="$2"
  local name_substr="$3"
  "$PYTHON_BIN" - "$PRUNES_ROOT" "$group" "$want_fast" "$name_substr" << 'PYEOF'
import json, sys
from pathlib import Path
root, group, want_fast, substr = Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", sys.argv[4]
gd = root / group
if not gd.is_dir():
    raise SystemExit(1)
for sp in sorted(gd.glob("*/summary.json")):
    rn = sp.parent.name
    if ("_fast_" in rn) != want_fast:
        continue
    if substr and substr not in rn:
        continue
    if substr == "_seed42_V1" and "_ep150_" in rn:
        continue
    try:
        if json.loads(sp.read_text(encoding="utf-8")).get("status") == "completed":
            print(str(sp.parent))
            raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        pass
raise SystemExit(1)
PYEOF
}

export_internal_trt() {
  local run_dir="$1"
  local label="$2"
  [[ "$EXPORT_AFTER" != "1" ]] && return 0
  if "$PYTHON_BIN" "$PROJ/export.py" "$run_dir" --checkpoint best --engines fp16 --ort-python "$ORT_PYTHON" >> "$QUEUE_LOG" 2>&1 \
     && "$PYTHON_BIN" "$PROJ/analyze_export.py" "$run_dir" --checkpoint best --split test --data-dir "$DATA_DIR" --ort-python "$ORT_PYTHON" >> "$QUEUE_LOG" 2>&1; then
    log "  [EXPORT] $label OK"
  else
    log "  [EXPORT] $label WARN (TRT export/analyze failed; training result preserved)"
  fi
}

run_internal_job() {
  local label="$1"
  local cfg="$2"
  local group="$3"
  local epochs="$4"
  local name_substr="$5"
  local explicit_name="$6"

  local done_dir
  if [[ "$FORCE" != "1" ]] && done_dir="$(has_completed_internal "$group" "$FAST" "$name_substr")"; then
    log "[SKIP] $label (completed: $(basename "$done_dir"))"
    SKIPPED+=("$label")
    return 0
  fi

  local args=(-m "$cfg" --epochs "$epochs" --set "dataset.data_dir=$DATA_DIR" --set "experiments.runs_dir=$PRUNES_ROOT")
  [[ "$FAST" == "1" ]] && args+=(--fast)
  if [[ -n "$explicit_name" ]]; then
    args+=(-n "$explicit_name")
  fi

  local t0
  t0="$(date +%s)"
  log "[START] $label (cfg=$cfg, ep=$epochs, fast=$FAST)"
  if "$PYTHON_BIN" "$PROJ/train.py" "${args[@]}" >> "$QUEUE_LOG" 2>&1; then
    local dt=$(( $(date +%s) - t0 ))
    log "[DONE] $label in ${dt}s"
    if done_dir="$(has_completed_internal "$group" "$FAST" "$name_substr")"; then
      export_internal_trt "$done_dir" "$label"
    fi
    PASSED+=("$label")
  else
    log "[FAIL] $label (continuing queue; see $QUEUE_LOG)"
    FAILED+=("$label")
  fi
}

has_completed_ext() {
  local model_name="$1"
  local want_fast="$2"
  "$PYTHON_BIN" - "$EXT_ROOT" "$model_name" "$want_fast" << 'PYEOF'
import json, sys
from pathlib import Path
root, model, want_fast = Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1"
gd = root / model
if not gd.is_dir():
    raise SystemExit(1)
for sp in sorted(gd.glob("*/summary.json")):
    if ("_fast_" in sp.parent.name) != want_fast:
        continue
    try:
        if json.loads(sp.read_text(encoding="utf-8")).get("status") == "completed":
            print(str(sp.parent))
            raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        pass
raise SystemExit(1)
PYEOF
}

run_ext_job() {
  local label="$1"
  local model_name="$2"
  local spec="$3"
  local use_nwd="$4"

  local done_dir
  if [[ "$FORCE" != "1" ]] && done_dir="$(has_completed_ext "$model_name" "$FAST")"; then
    log "[SKIP] $label (completed: $(basename "$done_dir"))"
    SKIPPED+=("$label")
    return 0
  fi

  local nwd_w="0.0"
  [[ "$use_nwd" == "1" ]] && nwd_w="0.5"
  local cmd=("$PYTHON_BIN" "$PROJ/baselines/run_yolo11n_p2_nwd.py"
       --model "$model_name" --ultralytics-spec "$spec"
       --data-dir "$DATA_DIR" --out-root "$EXT_ROOT"
       --epochs "$EPOCHS_YOLO" --batch-size "$BATCH_YOLO" --seed "$SEED"
       --nwd-weight "$nwd_w" --nwd-c 12.0)
  [[ "$FAST" == "1" ]] && cmd+=(--fast)
  [[ "$EXPORT_AFTER" == "1" ]] && cmd+=(--export-trt)

  local t0
  t0="$(date +%s)"
  log "[START] $label (model=$model_name, spec=$spec, nwd=$use_nwd, ep=$EPOCHS_YOLO, fast=$FAST)"
  if "${cmd[@]}" >> "$QUEUE_LOG" 2>&1; then
    local dt=$(( $(date +%s) - t0 ))
    log "[DONE] $label in ${dt}s"
    PASSED+=("$label")
  else
    log "[FAIL] $label (continuing queue; see $QUEUE_LOG)"
    FAILED+=("$label")
  fi
}

TODAY="$(date '+%Y-%m-%d')"
FAST_SUF=""
[[ "$FAST" == "1" ]] && FAST_SUF="_fast"

# ============================================================
# Stage 1 (#4): ultra_tiny cv3_s0 single-variable ablation (std / dw_res / dw_lin)
# ============================================================
if [[ "$RUN_STAGE4" == "1" ]]; then
  log "--- Stage 1 (#4): ultra_tiny cv3_s0 ablation ---"
  [[ "$RUN_S0_STD" == "1" ]]    && run_internal_job "#4_s0std"   "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_s0std_seed42"   "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_s0std"   "$EPOCHS_UT" "_seed42" ""
  [[ "$RUN_S0_DW_RES" == "1" ]] && run_internal_job "#4_s0dwres" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_s0dwres_seed42" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_s0dwres" "$EPOCHS_UT" "_seed42" ""
  [[ "$RUN_S0_DW_LIN" == "1" ]] && run_internal_job "#4_s0dwlin" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_s0dwlin_seed42" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_s0dwlin" "$EPOCHS_UT" "_seed42" ""
fi

# ============================================================
# Stage 2 (#1): ultra_tiny matched-channel 0.777M scratch (dw baseline, 100ep + optional 150ep)
# ============================================================
if [[ "$RUN_STAGE1" == "1" ]]; then
  log "--- Stage 2 (#1): ultra_tiny 0.777M scratch ---"
  run_internal_job "#1_ut_scratch_100ep" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch_seed42" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch" "$EPOCHS_UT" "_seed42${FAST_SUF}_V1" ""
  if [[ "$ALSO_150EP" == "1" ]]; then
    run_internal_job "#1_ut_scratch_150ep" "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch_seed42" "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch" "$EPOCHS_UT_LONG" "_ep150_" "${TODAY}_001_YOLO11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch_seed42_ep150${FAST_SUF}_V1"
  fi
fi

# ============================================================
# Stage 3 (#2): Ultralytics yolo11n_p2 fair strong baselines
# ============================================================
if [[ "$RUN_STAGE2" == "1" ]]; then
  log "--- Stage 3 (#2): Ultralytics yolo11n_p2 fair baselines ---"
  P2_SPEC="$ROOT/$PROJ/baselines/specs/yolo11n-p2.yaml"
  CAP_SPEC="$ROOT/$PROJ/baselines/specs/yolo11n-p2-cap256.yaml"
  [[ "$RUN_NWD" == "1" ]]        && run_ext_job "#2a_yolo11n_p2_nwd"        "yolo11n_p2_nwd"        "$P2_SPEC"  "1"
  [[ "$RUN_CAP256" == "1" ]]     && run_ext_job "#2b_yolo11n_p2_cap256"     "yolo11n_p2_cap256"     "$CAP_SPEC" "0"
  [[ "$RUN_CAP256_NWD" == "1" ]] && run_ext_job "#2c_yolo11n_p2_cap256_nwd" "yolo11n_p2_cap256_nwd" "$CAP_SPEC" "1"
fi

# ============================================================
# Auto Summary + norm_diag (#4 & #1)
# ============================================================
log "--- Generating unified summary table + norm_diag ---"
"$PYTHON_BIN" - "$ROOT" "$PROJ" "$DATA_DIR" "$FAST" << 'PYEOF' | tee -a "$QUEUE_LOG"
import csv, json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

root, proj, data_dir_s, want_fast = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] == "1"
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / proj))
data_dir = (root / data_dir_s).resolve()
runs_root = root / proj / "runs"
prunes_root = root / proj / "prunes"
exports_root = root / proj / "exports"
ext_root = root / proj / "baselines" / "external"
suf = "fast" if want_fast else "full"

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
    r = lambda k: float(np.median(out["cl8"][k]) / max(np.median(out["tp8"][k]), 1e-6)) if out["cl8"][k] else float("nan")
    return {
        "n_cl8": len(out["cl8"]["p2"]), "r_p2": r("p2"), "r_s0": r("s0"), "r_s1": r("s1"),
        "cos_w": f"{np.median(out['tp8']['cos_w']):+.3f}/{np.median(out['cl8']['cos_w']):+.3f}/{np.median(out['hn1']['cos_w']):+.3f}" if out["cl8"]["cos_w"] else "-",
        "hn1_ge25": sum(p >= 0.25 for p in hn_probs),
        "hn1_p95": float(np.percentile(hn_probs, 95)),
    }

def read_internal(label, grp, substr, fast_flag):
    gd = prunes_root / grp
    if not gd.is_dir():
        return None
    cands = []
    for sp in sorted(gd.glob("*/summary.json")):
        rn = sp.parent.name
        if ("_fast_" in rn) != fast_flag:
            continue
        if substr and substr not in rn:
            continue
        if substr == "_seed42" and "_ep150_" in rn:
            continue
        cands.append(sp.parent)
    if not cands:
        return None
    rd = cands[-1]
    s = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
    if s.get("status") != "completed":
        return None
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
        print(f"[WARN] norm_diag failed for {label}: {exc}")
    return {
        "group": label, "params_m": pm, "gflops": gf,
        "val": f"{v['map50']*100:.2f}/{v['map']*100:.2f}",
        "test": f"{t['map50']*100:.2f}/{t['map']*100:.2f}",
        "p_r": f"{t['precision']*100:.2f}/{t['recall']*100:.2f}",
        "tiny": tiny, "fp_fn": f"{fp_at}/{fd.get('total_fn', '-')}",
        "cls_noR": f"{bd.get('cls_low', '-')}/{bd.get('no_response', '-')}",
        "nodes": nodes, "trt": f"{trt_ms} ({trt_fps})",
        "r_s0": f"{diag['r_s0']:.3f}" if diag else "-",
        "r_s1": f"{diag['r_s1']:.3f}" if diag else "-",
        "cos_w": diag.get("cos_w", "-"),
        "hn1": f"{diag['hn1_ge25']} (p95={diag['hn1_p95']:.3f})" if diag else "-",
    }

def read_ext(label, model_name, fast_flag):
    gd = ext_root / model_name
    if not gd.is_dir():
        return None
    cands = [sp.parent for sp in sorted(gd.glob("*/summary.json")) if ("_fast_" in sp.parent.name) == fast_flag]
    if not cands:
        return None
    s = json.loads((cands[-1] / "summary.json").read_text(encoding="utf-8"))
    if s.get("status") != "completed":
        return None
    v, t = s["eval"]["val"], s["eval"]["test"]
    c, ex = s.get("cost", {}), s.get("export", {})
    return {
        "group": label, "params_m": f"{c.get('params_m', '-')}", "gflops": f"{c.get('gflops', '-')}",
        "val": f"{v['map50']*100:.2f}/{v['map']*100:.2f}",
        "test": f"{t['map50']*100:.2f}/{t['map']*100:.2f}",
        "p_r": f"{t['precision']*100:.2f}/{t['recall']*100:.2f}",
        "tiny": f"{t['tiny_recall']*100:.2f}%*",
        "fp_fn": f"{t['fp_at_conf']}/{t['fn_at_conf']}",
        "cls_noR": "-", "nodes": "-",
        "trt": f"{ex.get('trt_fp16_mean_ms', '-')} ({ex.get('trt_fp16_fps', '-')})",
        "r_s0": "-", "r_s1": "-", "cos_w": "-", "hn1": "-",
    }

rows = []
for args in [
    ("Anchor: ultra_tiny_ft (prune 100+50)", "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny", "_seed42", False),
    ("#4: s0std (0.842M, 100ep)",            "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_s0std",   "_seed42", want_fast),
    ("#4: s0dwres (0.777M, 100ep)",          "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_s0dwres", "_seed42", want_fast),
    ("#4: s0dwlin (0.777M, 100ep)",          "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_s0dwlin", "_seed42", want_fast),
    ("#1: ut_scratch 100ep (dw)",            "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch", "_seed42", want_fast),
    ("#1: ut_scratch 150ep (dw)",            "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch", "_ep150_", want_fast),
]:
    r = read_internal(*args)
    if r: rows.append(r)

for lbl, mn, ff in [
    ("Anchor: yolo11n_p2 (CIoU, s42)",       "yolo11n_p2",            False),
    ("#2a: yolo11n_p2_nwd (w=0.5,C=12)",     "yolo11n_p2_nwd",        want_fast),
    ("#2b: yolo11n_p2_cap256 (~0.72M)",      "yolo11n_p2_cap256",     want_fast),
    ("#2c: yolo11n_p2_cap256_nwd",           "yolo11n_p2_cap256_nwd", want_fast),
]:
    r = read_ext(lbl, mn, ff)
    if r: rows.append(r)

if rows:
    md = [
        f"# Queue #4 -> #1 -> #2 汇总表 ({suf}, seed=42)",
        "",
        "| 组别 | Params(M) | FLOPs(G) | val m50/m95 | test m50/m95 | P/R | `<16px` | FP/FN | `cls_low/noR` | 节点 | TRT FP16 (FPS) |",
        "|---|---:|---:|---|---|---|---|---|---|---:|---|",
    ]
    for r in rows:
        md.append(f"| **{r['group']}** | {r['params_m']} | {r['gflops']} | {r['val']} | {r['test']} | {r['p_r']} | {r['tiny']} | {r['fp_fn']} | {r['cls_noR']} | {r['nodes']} | {r['trt']} |")
    md += [
        "",
        "## `#4` & `#1` `<=8px` 幅值保持率 (`cl8/tp8`) 与 `HN1` 监控",
        "| 组别 | **`r_s0`** | **`r_s1`** | `cos(s1,w)` (`tp8/cl8/hn1`) | `HN1 ≥ 0.25 (p95)` |",
        "|---|---:|---:|---|---|",
    ]
    for r in rows:
        if r["r_s0"] != "-":
            md.append(f"| **{r['group']}** | **{r['r_s0']}** | **{r['r_s1']}** | {r['cos_w']} | {r['hn1']} |")
    md.append("")
    md.append("> *外部 Ultralytics 基线 `<16px` 按 `max(w,h)<16` (`tiny_gt=859`) 统计；内部模型为仓库 `1,180` GT 口径。")
    (runs_root / f"queue_4_1_2_summary_{suf}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with (runs_root / f"queue_4_1_2_summary_{suf}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(md))
PYEOF

log "============================================================"
log "结束 | PASSED(${#PASSED[@]}): ${PASSED[*]:-none} | SKIPPED(${#SKIPPED[@]}): ${SKIPPED[*]:-none} | FAILED(${#FAILED[@]}): ${FAILED[*]:-none}"
log "总日志: $QUEUE_LOG"
log "============================================================"
