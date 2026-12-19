#!/usr/bin/env bash
# Part II 第一小节（ONNX 导出 + TensorRT FP32/FP16 构建 + 全量对齐评估与压测）服务器一键执行脚本。
#
# 特性：
# 1. 所有导出产物统一写入 exports/<Model>/<Run>/（与 runs/ 路径结构完全镜像）；
# 2. 自动运行单元测试 + 完整导出 + 全量测试集精度/极小目标/FN 对齐分析；
# 3. 完整终端日志自动保存至：
#      experiments/detection/project2_2612/exports/logs/part2_step1_<时间戳>.log
#    并同步更新 latest_part2_step1.log，若任何步骤报错直接发回该日志文件即可定位。
#
# 用法（仓库根目录）：
#   nohup bash experiments/detection/project2_2612/run_part2_step1_export.sh > /dev/null 2>&1 &
#   tail -f experiments/detection/project2_2612/exports/logs/latest_part2_step1.log
#
# 常用环境变量覆盖：
#   PYTHON_BIN=~/envs/train_/bin/python     # 主环境 python（默认自动探测）
#   ORT_PYTHON=~/envs/ort_verify/bin/python # onnxruntime 校验 python
#   DATA_DIR=data/Det_Fly                   # 数据集路径
#   INCLUDE_OFFICIAL=1                      # 顺便导出并评估 YOLO11_official_seed42 作基线对比
#   MAX_IMAGES=64                           # 先小批量冒烟（默认 0=全量 test 1501 张）
#   SKIP_ENGINE=1                           # 只测 ONNX 不构建 TRT 引擎
#   REUSE_ENGINE=1                          # 若 exports 下已有 .engine 则直接复用

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="experiments/detection/project2_2612"
LOG_DIR="$PROJ/exports/logs"
mkdir -p "$LOG_DIR"
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="$LOG_DIR/part2_step1_${TS}.log"
LATEST_LOG="$LOG_DIR/latest_part2_step1.log"

exec > >(tee -a "$LOG_FILE") 2>&1
ln -sfn "part2_step1_${TS}.log" "$LATEST_LOG" 2>/dev/null || cp "$LOG_FILE" "$LATEST_LOG"

on_error() {
  local rc=$?
  local line=$1
  echo ""
  echo "============================================================"
  echo "[ERROR] Part II Step 1 在第 ${line} 行失败 (exit=${rc})"
  echo "完整日志文件: $ROOT/$LOG_FILE"
  echo "============================================================"
  cp "$LOG_FILE" "$LATEST_LOG" 2>/dev/null || true
  exit "$rc"
}
trap 'on_error $LINENO' ERR

# 自动探测环境 python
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
CHECKPOINT="${CHECKPOINT:-best}"
SPLIT="${SPLIT:-test}"
ENGINES="${ENGINES:-fp16,fp32}"
SKIP_ENGINE="${SKIP_ENGINE:-0}"
REUSE_ONNX="${REUSE_ONNX:-0}"
REUSE_ENGINE="${REUSE_ENGINE:-0}"
MAX_IMAGES="${MAX_IMAGES:-0}"
INCLUDE_ORT="${INCLUDE_ORT:-0}"
INCLUDE_OFFICIAL="${INCLUDE_OFFICIAL:-0}"
RUN_TESTS="${RUN_TESTS:-1}"

echo "============================================================"
echo "Part II Step 1 导出与深度验证开始: $(date '+%F %T')"
echo "ROOT        : $ROOT"
echo "LOG_FILE    : $ROOT/$LOG_FILE"
echo "PYTHON_BIN  : $PYTHON_BIN"
echo "ORT_PYTHON  : $ORT_PYTHON"
echo "DATA_DIR    : $DATA_DIR"
echo "ENGINES     : $ENGINES (SKIP_ENGINE=$SKIP_ENGINE, REUSE_ENGINE=$REUSE_ENGINE)"
echo "MAX_IMAGES  : $MAX_IMAGES (0=全量)"
echo "============================================================"

echo ""
echo "--- [Env Diagnostics] ---"
uname -a
git rev-parse --short HEAD 2>/dev/null || true
"$PYTHON_BIN" - << 'EOF'
import sys
print("Python:", sys.version.replace("\n", " "))
for pkg in ("torch", "numpy", "onnx", "tensorrt", "cv2"):
    try:
        m = __import__(pkg)
        extra = ""
        if pkg == "torch":
            extra = f" | cuda_avail={m.cuda.is_available()} | device={m.cuda.get_device_name(0) if m.cuda.is_available() else 'cpu'}"
        print(f"  {pkg}: {getattr(m, '__version__', 'ok')}{extra}")
    except Exception as e:
        print(f"  {pkg}: UNAVAILABLE ({e})")
EOF
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader || true
fi
if [[ -x "$ORT_PYTHON" ]]; then
  "$ORT_PYTHON" -c "import onnxruntime as ort, numpy as np; print(f'  ort_verify: ort={ort.__version__}, numpy={np.__version__}')" || true
fi
echo "-------------------------"
echo ""

if [[ "$RUN_TESTS" == "1" ]]; then
  if "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
    echo "== [Pre-check] 运行 Part II 单元测试"
    "$PYTHON_BIN" -m pytest "$PROJ/tests/test_part2_export.py" -v
  else
    echo "[warn] 当前环境未安装 pytest，跳过单元测试（可 pip install pytest 启用）"
  fi
  echo ""
fi

DEFAULT_RUNS=(
  "$PROJ/runs/YOLO11_official_p2_lite5_clsgain_nwd_ctx_ca/2026-12-17_001_YOLO11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed42_V1"
  "$PROJ/runs/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128/2026-12-18_001_YOLO11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42_V1"
)
if [[ "$INCLUDE_OFFICIAL" == "1" ]]; then
  DEFAULT_RUNS+=(
    "$PROJ/runs/YOLO11_official/2026-12-16_001_YOLO11s_official_seed42_V1"
  )
fi

if [[ $# -gt 0 ]]; then
  TARGET_RUNS=("$@")
elif [[ -n "${RUN_DIRS:-}" ]]; then
  read -r -a TARGET_RUNS <<< "$RUN_DIRS"
else
  TARGET_RUNS=("${DEFAULT_RUNS[@]}")
fi

EXPORT_FLAGS=(--checkpoint "$CHECKPOINT" --engines "$ENGINES" --ort-python "$ORT_PYTHON")
[[ "$SKIP_ENGINE" == "1" ]] && EXPORT_FLAGS+=(--skip-engine)
[[ "$REUSE_ONNX" == "1" ]] && EXPORT_FLAGS+=(--reuse-onnx)
[[ "$REUSE_ENGINE" == "1" ]] && EXPORT_FLAGS+=(--reuse-engine)

ANALYZE_FLAGS=(
  --checkpoint "$CHECKPOINT"
  --split "$SPLIT"
  --data-dir "$DATA_DIR"
  --max-images "$MAX_IMAGES"
  --ort-python "$ORT_PYTHON"
)
[[ "$INCLUDE_ORT" == "1" ]] && ANALYZE_FLAGS+=(--include-ort)

for run_dir in "${TARGET_RUNS[@]}"; do
  echo "============================================================"
  echo "[$(date '+%F %T')] Processing run: $run_dir"
  echo "============================================================"
  if [[ ! -d "$run_dir" ]]; then
    echo "[ERROR] run_dir 不存在: $run_dir" >&2
    exit 2
  fi

  echo ">>> Step A: export.py"
  "$PYTHON_BIN" "$PROJ/export.py" "$run_dir" "${EXPORT_FLAGS[@]}"

  echo ""
  echo ">>> Step B: analyze_export.py"
  "$PYTHON_BIN" "$PROJ/analyze_export.py" "$run_dir" "${ANALYZE_FLAGS[@]}"
  echo "[$(date '+%F %T')] Completed: $run_dir"
  echo ""
done

echo "== 汇总 exports/ 下全部 Part II Step 1 对比结果"
"$PYTHON_BIN" - << 'EOF'
import csv, json
from pathlib import Path

exports_root = Path("experiments/detection/project2_2612/exports")
summary_rows = []
for sp in sorted(exports_root.glob("*/*/analysis/*/summary.json")):
    data = json.loads(sp.read_text(encoding="utf-8"))
    model_group = sp.parents[3].name
    run_name = sp.parents[2].name
    report_p = sp.parents[2] / "report.json"
    rep = json.loads(report_p.read_text(encoding="utf-8")) if report_p.is_file() else {}
    lat_map = {r["backend"]: r for r in data.get("latency_benchmark", [])}
    eval_map = {r["backend"]: r for r in data.get("eval_parity", [])}
    trt_rep = rep.get("trt") if isinstance(rep.get("trt"), dict) else {}

    for bname, ev in eval_map.items():
        lat = lat_map.get(bname, {})
        prec = bname.replace("trt_", "")
        size_mb = (
            trt_rep.get(prec, {}).get("size_mb")
            if bname.startswith("trt_") and isinstance(trt_rep.get(prec), dict)
            else rep.get("onnx", {}).get("size_mb") if "onnx" in bname else "-"
        )
        summary_rows.append({
            "model_group": model_group,
            "run_name": run_name,
            "backend": bname,
            "params_m": rep.get("params_m", "-"),
            "artifact_mb": size_mb,
            "pipe_ms": lat.get("pipe_ms", "-"),
            "median_ms": lat.get("median_ms", "-"),
            "speedup": lat.get("speedup_vs_torch_fp32", "-"),
            "map50": round(ev["map50"] * 100, 2),
            "map50_95": round(ev["map"] * 100, 2),
            "tiny_recall_pct": round(ev["tiny_recall"] * 100, 2),
            "tp": ev["tp_at_conf"],
            "fp": ev["fp_at_conf"],
            "fn": ev["fn_at_conf"],
            "delta_map50_pct": ev["delta_map50_pct"],
            "delta_tiny_pct": ev["delta_tiny_pct"],
            "delta_fn": ev["delta_fn"],
        })

if summary_rows:
    csv_out = exports_root / "part2_step1_summary.csv"
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md_lines = [
        "# Part II Step 1 跨模型导出与部署对齐总表",
        "",
        "| 模型组 | 后端 | Params(M) | Size(MB) | Pipe(ms) | 加速比 | mAP@0.5 | mAP@50:95 | `<16px` | TP/FP/FN | ΔmAP50 | ΔFN |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| `{r['model_group']}` | `{r['backend']}` | {r['params_m']} | {r['artifact_mb']} | "
            f"{r['pipe_ms']} | {r['speedup']}x | {r['map50']:.2f}% | {r['map50_95']:.2f}% | {r['tiny_recall_pct']:.2f}% | "
            f"{r['tp']}/{r['fp']}/{r['fn']} | {r['delta_map50_pct']:+.2f} | {r['delta_fn']:+d} |"
        )
    md_out = exports_root / "part2_step1_summary.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"汇总表已生成:\n  {csv_out}\n  {md_out}")
EOF

cp "$LOG_FILE" "$LATEST_LOG" 2>/dev/null || true
echo "============================================================"
echo "Part II Step 1 全部完成: $(date '+%F %T')"
echo "完整日志: $ROOT/$LOG_FILE"
echo "============================================================"
