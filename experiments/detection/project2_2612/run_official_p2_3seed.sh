#!/usr/bin/env bash
# 关键主线消融 3-seed (seed=42, 43, 44) 完整补充训练与 mean±std 聚合脚本 (--fast, TRT FP16)
# 自动按 (model, seed, fast) 跳过已完成项（seed=42 已有结果直接 [SKIP]，只补跑 seed=43, 44）。
#
# 默认覆盖论文核心单变量递进链（共 6 组 × 2 个新 seed = 12 次 --fast）：
#   B1  yolo11n_true                      (官方 3 头基线)
#   #1  yolo11n_p2                        (官方 4 头 P2~P5 基线)
#   #8  yolo11n_p2_lite5                  (Step 1: +Lite5)
#   #9  yolo11n_p23_lite5                 (Step 2: 裁为 P2+P3 浅层双头)
#   #11 yolo11n_p23_lite5_clsstd          (Step 3: 分类头 DW+PW -> Std Conv3x3x2)
#   #13 yolo11n_p23_lite5_clsstd_nwd025   (Step 4: +真同步 TAL+Box NWD w=0.25)
#
# 可选追加胜出候选（设为 1 即可一起补 3-seed）：
#   RUN_14=1 / RUN_15=1 / RUN_16=1 / RUN_17=1 / RUN_17A=1 / RUN_17B=1 / RUN_17C=1 / RUN_17D=1
#
# 用法（仓库根目录）：
#   FAST=1 EXPORT_AFTER=1 nohup bash experiments/detection/project2_2612/run_official_p2_3seed.sh > /dev/null 2>&1 &
#   tail -f experiments/detection/project2_2612/baselines/external/official_p2_3seed_latest.log

set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
DATA_DIR="${DATA_DIR:-data/Det_Fly}"
EXT_ROOT="$ROOT/$PROJ/baselines/external"
SPECS_DIR="$ROOT/$PROJ/baselines/specs"
mkdir -p "$EXT_ROOT"

TS="$(date '+%Y%m%d_%H%M%S')"
QUEUE_LOG="$EXT_ROOT/official_p2_3seed_${TS}.log"
LATEST_LOG="$EXT_ROOT/official_p2_3seed_latest.log"
ln -sfn "official_p2_3seed_${TS}.log" "$LATEST_LOG" 2>/dev/null || cp /dev/null "$LATEST_LOG"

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

FAST="${FAST:-1}"
FORCE="${FORCE:-0}"
EXPORT_AFTER="${EXPORT_AFTER:-1}"
EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-16}"
WORKERS="${WORKERS:-8}"
AMP="${AMP:-0}"
SEEDS="${SEEDS:-42 43 44}"
RUN_TESTS="${RUN_TESTS:-1}"

# 核心单变量主线（默认开启）
RUN_B1="${RUN_B1:-1}"
RUN_1="${RUN_1:-1}"
RUN_8="${RUN_8:-1}"
RUN_9="${RUN_9:-1}"
RUN_11="${RUN_11:-1}"
RUN_13="${RUN_13:-1}"
# 探索候选（确认胜出后可置 1 一并补齐 3-seed）
RUN_14="${RUN_14:-0}"
RUN_15="${RUN_15:-0}"
RUN_16="${RUN_16:-0}"
RUN_17="${RUN_17:-0}"
RUN_17A="${RUN_17A:-0}"
RUN_17B="${RUN_17B:-0}"
RUN_17C="${RUN_17C:-0}"
RUN_17D="${RUN_17D:-0}"
RUN_17_NONWD="${RUN_17_NONWD:-0}"
RUN_17A_NONWD="${RUN_17A_NONWD:-0}"
RUN_18A="${RUN_18A:-0}"
RUN_18B="${RUN_18B:-0}"
RUN_18C="${RUN_18C:-0}"

PASSED=()
SKIPPED=()
FAILED=()

log "============================================================"
log "Official YOLO11n-P2 关键主线 3-seed 补充训练队列启动 (PID=$$)"
log "FAST=$FAST | SEEDS=($SEEDS) | EPOCHS=$EPOCHS | BATCH=$BATCH | EXPORT_AFTER=$EXPORT_AFTER | FORCE=$FORCE"
log "CORE: B1=$RUN_B1 #1=$RUN_1 #8=$RUN_8 #9=$RUN_9 #11=$RUN_11 #13=$RUN_13 | EXTRA: #14=$RUN_14 #15=$RUN_15 #16=$RUN_16 #17=$RUN_17 #17a=$RUN_17A #17b=$RUN_17B #17c=$RUN_17C #17d=$RUN_17D"
log "============================================================"

if [[ "$RUN_TESTS" == "1" ]]; then
  if "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
    if "$PYTHON_BIN" -m pytest -q "$PROJ/tests/test_queue_4_1_2.py" >> "$QUEUE_LOG" 2>&1; then
      log "[Preflight] pytest PASSED"
    else
      log "[Preflight] pytest FAILED (aborting)"
      exit 1
    fi
  fi
fi

has_completed_seed() {
  local model_name="$1"
  local seed="$2"
  local want_fast="$3"
  "$PYTHON_BIN" - "$EXT_ROOT" "$model_name" "$seed" "$want_fast" << 'PYEOF'
import json, sys
from pathlib import Path
root, model, seed, want_fast = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] == "1"
gd = root / model
if not gd.is_dir():
    raise SystemExit(1)
tok = f"_seed{seed}_"
for sp in sorted(gd.glob("*/summary.json")):
    if ("_fast_" in sp.parent.name) != want_fast or tok not in sp.parent.name:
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

run_one_seed() {
  local tag="$1"
  local model_name="$2"
  local spec="$3"
  local nwd_w="$4"
  local extra_flags="$5"
  local seed="$6"
  local label="${tag}_s${seed}"

  local done_dir
  if [[ "$FORCE" != "1" ]] && done_dir="$(has_completed_seed "$model_name" "$seed" "$FAST")"; then
    log "[SKIP] $label (completed: $(basename "$done_dir"))"
    SKIPPED+=("$label")
    return 0
  fi

  local cmd=("$PYTHON_BIN" "$PROJ/baselines/run_yolo11n_p2_nwd.py"
       --model "$model_name" --ultralytics-spec "$spec"
       --data-dir "$DATA_DIR" --out-root "$EXT_ROOT"
       --epochs "$EPOCHS" --batch-size "$BATCH" --num-workers "$WORKERS" --seed "$seed"
       --nwd-weight "$nwd_w" --nwd-c 12.0)
  if [[ -n "$extra_flags" ]]; then
    # shellcheck disable=SC2206
    local extra_arr=($extra_flags)
    cmd+=("${extra_arr[@]}")
  fi
  [[ "$AMP" == "1" ]] && cmd+=(--amp)
  [[ "$FAST" == "1" ]] && cmd+=(--fast)
  [[ "$EXPORT_AFTER" == "1" ]] && cmd+=(--export-trt)

  local t0
  t0="$(date +%s)"
  log "[START] $label (model=$model_name, seed=$seed, nwd=$nwd_w, extra='$extra_flags')"
  if "${cmd[@]}" >> "$QUEUE_LOG" 2>&1; then
    local dt=$(( $(date +%s) - t0 ))
    log "[DONE] $label in ${dt}s"
    PASSED+=("$label")
  else
    log "[FAIL] $label (continuing; see $QUEUE_LOG)"
    FAILED+=("$label")
  fi
}

run_seeds() {
  local tag="$1"
  local model_name="$2"
  local spec="$3"
  local nwd_w="$4"
  local extra_flags="$5"
  for sd in $SEEDS; do
    run_one_seed "$tag" "$model_name" "$spec" "$nwd_w" "$extra_flags" "$sd"
  done
}

[[ "$RUN_B1" == "1" ]]  && run_seeds "B1_yolo11n_true"       "yolo11n_true"                              "yolo11n.yaml"                        "0.0"  ""
[[ "$RUN_1" == "1" ]]   && run_seeds "#1_yolo11n_p2"         "yolo11n_p2"                                "$SPECS_DIR/yolo11n-p2.yaml"          "0.0"  ""
[[ "$RUN_8" == "1" ]]   && run_seeds "#8_p2_lite5"           "yolo11n_p2_lite5"                          "$SPECS_DIR/yolo11n-p2-lite5.yaml"    "0.0"  ""
[[ "$RUN_9" == "1" ]]   && run_seeds "#9_p23_lite5"          "yolo11n_p23_lite5"                         "$SPECS_DIR/yolo11n-p23-lite5.yaml"   "0.0"  ""
[[ "$RUN_11" == "1" ]]  && run_seeds "#11_p23_clsstd"        "yolo11n_p23_lite5_clsstd"                  "$SPECS_DIR/yolo11n-p23-lite5.yaml"   "0.0"  "--cls-std"
[[ "$RUN_13" == "1" ]]  && run_seeds "#13_p23_clsstd_nwd025" "yolo11n_p23_lite5_clsstd_nwd025"           "$SPECS_DIR/yolo11n-p23-lite5.yaml"   "0.25" "--cls-std"
[[ "$RUN_14" == "1" ]]  && run_seeds "#14_p23_clsstd_nwd050" "yolo11n_p23_lite5_clsstd_nwd050"           "$SPECS_DIR/yolo11n-p23-lite5.yaml"   "0.5"  "--cls-std"
[[ "$RUN_15" == "1" ]]  && run_seeds "#15_p23_shared_std"    "yolo11n_p23_lite5_shared_std_nwd025"       "$SPECS_DIR/yolo11n-p23-lite5.yaml"   "0.25" "--cls-std --shared-head"
[[ "$RUN_16" == "1" ]]  && run_seeds "#16_p23_asymhead"      "yolo11n_p23_lite5_asymhead_nwd025"         "$SPECS_DIR/yolo11n-p23-lite5.yaml"   "0.25" "--cls-std --box-c2 32"
[[ "$RUN_17" == "1" ]]  && run_seeds "#17_dualshared"        "yolo11n_p23_lite5_dualshared_nwd025"       "$SPECS_DIR/yolo11n-p23-lite5.yaml"   "0.25" "--dual-shared-head"
[[ "$RUN_17A" == "1" ]] && run_seeds "#17a_dualshared_gate"  "yolo11n_p23_lite5_dualshared_gate_nwd025"  "$SPECS_DIR/yolo11n-p23-lite5.yaml"   "0.25" "--dual-shared-head --task-gate"
[[ "$RUN_17B" == "1" ]] && run_seeds "#17b_dualshared_scale" "yolo11n_p23_lite5_dualshared_scale_nwd025" "$SPECS_DIR/yolo11n-p23-lite5.yaml"   "0.25" "--dual-shared-head --head-scale"
[[ "$RUN_17C" == "1" ]] && run_seeds "#17c_dualshared_rep"   "yolo11n_p23_lite5_dualshared_rep_nwd025"   "$SPECS_DIR/yolo11n-p23-lite5.yaml"   "0.25" "--dual-shared-head --head-repconv"
[[ "$RUN_17D" == "1" ]]       && run_seeds "#17d_dualshared_sem"       "yolo11n_p23_lite5_dualshared_sem_nwd025"   "$SPECS_DIR/yolo11n-p23-lite5.yaml"          "0.25" "--dual-shared-head --p2-sem-gate"
[[ "$RUN_17_NONWD" == "1" ]]  && run_seeds "#17_dualshared_noNWD"      "yolo11n_p23_lite5_dualshared"              "$SPECS_DIR/yolo11n-p23-lite5.yaml"          "0.0"  "--dual-shared-head"
[[ "$RUN_17A_NONWD" == "1" ]] && run_seeds "#17a_dualshared_gate_noNWD" "yolo11n_p23_lite5_dualshared_gate"        "$SPECS_DIR/yolo11n-p23-lite5.yaml"          "0.0"  "--dual-shared-head --task-gate"
[[ "$RUN_18A" == "1" ]]       && run_seeds "#18a_trunc5_17a"           "yolo11n_p23_trunc5_17a"                    "$SPECS_DIR/yolo11n-p23-trunc5.yaml"         "0.25" "--dual-shared-head --task-gate"
[[ "$RUN_18B" == "1" ]]       && run_seeds "#18b_adown_s596_17a"       "yolo11n_p23_adown_s596_17a"                "$SPECS_DIR/yolo11n-p23-adown-s596.yaml"     "0.25" "--dual-shared-head --task-gate"
[[ "$RUN_18C" == "1" ]]       && run_seeds "#18c_scdown_noc2psa_17a"   "yolo11n_p23_scdown_noc2psa_17a"            "$SPECS_DIR/yolo11n-p23-scdown-noc2psa.yaml" "0.25" "--dual-shared-head --task-gate"

log "--- Generating 3-Seed Mean±Std Summary ---"
"$PYTHON_BIN" - "$EXT_ROOT" "$FAST" "$SEEDS" << 'PYEOF' | tee -a "$QUEUE_LOG"
import csv, json, math, statistics, sys
from pathlib import Path

ext_root = Path(sys.argv[1])
want_fast = sys.argv[2] == "1"
seeds = [s.strip() for s in sys.argv[3].split() if s.strip()]
suf = "fast" if want_fast else "full"

items = [
    ("B1 yolo11n_true (3-head)",          "yolo11n_true"),
    ("#1 yolo11n_p2 (4-head)",            "yolo11n_p2"),
    ("#8 yolo11n_p2_lite5 (4-head)",      "yolo11n_p2_lite5"),
    ("#9 yolo11n_p23_lite5 (2-head)",     "yolo11n_p23_lite5"),
    ("#11 #9 + cls Std Conv3x3x2",        "yolo11n_p23_lite5_clsstd"),
    ("#13 #11 + true NWD (w=0.25)",       "yolo11n_p23_lite5_clsstd_nwd025"),
    ("#14 #11 + true NWD (w=0.50)",       "yolo11n_p23_lite5_clsstd_nwd050"),
    ("#15 #13 + shared P2/P3 Std",        "yolo11n_p23_lite5_shared_std_nwd025"),
    ("#16 #13 + slim cv2=32 (AsymHead)",  "yolo11n_p23_lite5_asymhead_nwd025"),
    ("#17 DualShared Head (32ch)",        "yolo11n_p23_lite5_dualshared_nwd025"),
    ("#17a #17 + Task-Adaptive Gate",     "yolo11n_p23_lite5_dualshared_gate_nwd025"),
    ("#17_noNWD DualShared (w=0)",        "yolo11n_p23_lite5_dualshared"),
    ("#17a_noNWD DualShared+Gate (w=0)",  "yolo11n_p23_lite5_dualshared_gate"),
    ("#18a #17a + Trunc5 (4-Stage)",      "yolo11n_p23_trunc5_17a"),
    ("#18b #17a + ADown + S5=96ch",       "yolo11n_p23_adown_s596_17a"),
    ("#18c #17a + SCDown - C2PSA",        "yolo11n_p23_scdown_noc2psa_17a"),
    ("#17b #17 + FCOS Scale_i",           "yolo11n_p23_lite5_dualshared_scale_nwd025"),
    ("#17c #17 + RepConv",                "yolo11n_p23_lite5_dualshared_rep_nwd025"),
    ("#17d #17 + P3->P2 Semantic Gate",   "yolo11n_p23_lite5_dualshared_sem_nwd025"),
]

def fmt_ms(vals, scale=1.0, digits=2):
    arr = [v * scale for v in vals]
    if not arr:
        return "-"
    mu = statistics.mean(arr)
    sd = statistics.stdev(arr) if len(arr) >= 2 else 0.0
    return f"{mu:.{digits}f}±{sd:.{digits}f}" if len(arr) >= 2 else f"{mu:.{digits}f}"

rows = []
for lbl, mn in items:
    gd = ext_root / mn
    if not gd.is_dir():
        continue
    picked = []
    for sd in seeds:
        tok = f"_seed{sd}_"
        cands = [
            sp.parent for sp in sorted(gd.glob("*/summary.json"))
            if ("_fast_" in sp.parent.name) == want_fast and tok in sp.parent.name
        ]
        if not cands:
            continue
        s = json.loads((cands[-1] / "summary.json").read_text(encoding="utf-8"))
        if s.get("status") == "completed":
            picked.append((sd, s))
    if not picked:
        continue
    vals_v50 = [s["eval"]["val"]["map50"] for _, s in picked]
    vals_v95 = [s["eval"]["val"]["map"] for _, s in picked]
    vals_t50 = [s["eval"]["test"]["map50"] for _, s in picked]
    vals_t95 = [s["eval"]["test"]["map"] for _, s in picked]
    vals_tiny = [s["eval"]["test"]["tiny_recall"] for _, s in picked]
    vals_fp = [s["eval"]["test"]["fp_at_conf"] for _, s in picked]
    vals_fn = [s["eval"]["test"]["fn_at_conf"] for _, s in picked]
    trts = [s.get("export", {}).get("trt_fp16_mean_ms") for _, s in picked if s.get("export", {}).get("trt_fp16_mean_ms") is not None]
    c0 = picked[0][1].get("cost", {})
    rows.append({
        "model": lbl,
        "seeds": f"{len(picked)} ({','.join(sd for sd, _ in picked)})",
        "params_m": c0.get("params_m", "-"),
        "gflops": c0.get("gflops", "-"),
        "trt_ms": fmt_ms(trts, 1.0, 4) if trts else "-",
        "val_m50": fmt_ms(vals_v50, 100.0, 2),
        "val_m95": fmt_ms(vals_v95, 100.0, 2),
        "test_m50": fmt_ms(vals_t50, 100.0, 2),
        "test_m95": fmt_ms(vals_t95, 100.0, 2),
        "tiny_lt16": fmt_ms(vals_tiny, 100.0, 2),
        "fp_mean": fmt_ms(vals_fp, 1.0, 1),
        "fn_mean": fmt_ms(vals_fn, 1.0, 1),
    })

if rows:
    md = [
        f"# Official YOLO11n-P2 3-Seed Mean±Std 汇总 ({suf})",
        "",
        "| 组别 | Seeds | Params(M) | FLOPs(G) | TRT(ms) | val m50 | val m95 | test m50 | test m95 | `<16px` | FP (`@0.25`) | FN (`@0.25`) |",
        "|---|---|---:|---:|---:|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| **{r['model']}** | {r['seeds']} | {r['params_m']} | {r['gflops']} | {r['trt_ms']} | "
            f"{r['val_m50']} | {r['val_m95']} | {r['test_m50']} | {r['test_m95']} | {r['tiny_lt16']} | {r['fp_mean']} | {r['fn_mean']} |"
        )
    (ext_root / f"official_p2_summary_3seed_{suf}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with (ext_root / f"official_p2_summary_3seed_{suf}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(md))
PYEOF

log "============================================================"
log "结束 | PASSED(${#PASSED[@]}): ${PASSED[*]:-none} | SKIPPED(${#SKIPPED[@]}): ${SKIPPED[*]:-none} | FAILED(${#FAILED[@]}): ${FAILED[*]:-none}"
log "总日志: $QUEUE_LOG"
log "============================================================"
