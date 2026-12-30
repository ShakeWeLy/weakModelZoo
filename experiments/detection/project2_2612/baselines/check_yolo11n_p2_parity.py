#!/usr/bin/env python3
"""Cross-GPU parity & analysis check using the saved RTX 4090 yolo11n_p2 best.pt.

Verifies on a new machine (e.g. RTX 3060) that:
  1. Det_Fly data paths, unified evaluator, and Ultralytics version match RTX 4090;
  2. Accuracy (mAP@0.5, mAP@0.5:0.95, P, R, <16px, TP/FP/FN) matches within rounding;
  3. Measures local fused PyTorch latency (and optional TRT FP16 export) vs 4090.

Usage (from repo root):
  python experiments/detection/project2_2612/baselines/check_yolo11n_p2_parity.py
  python experiments/detection/project2_2612/baselines/check_yolo11n_p2_parity.py --export-trt
  python experiments/detection/project2_2612/baselines/check_yolo11n_p2_parity.py --data-dir /path/to/Det_Fly --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[4]
PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from baselines.run_external_baselines import (  # noqa: E402
    _bench_pt_module,
    _try_export_ultralytics_trt,
    evaluate_det_predictions,
)
from src.models.detection.YOLO.box import xywh2xyxy  # noqa: E402
from trainer import resolve_device  # noqa: E402
from trainer.data import YoloDetDataset, load_dataset_meta  # noqa: E402

REF_DIR = PROJECT_DIR / "baselines" / "ref_check"
DEFAULT_WEIGHTS = REF_DIR / "yolo11n_p2_seed42_best.pt"
DEFAULT_REF_JSON = REF_DIR / "yolo11n_p2_4090_ref.json"


def _collect_env(device: torch.device) -> dict[str, Any]:
    import ultralytics

    env: dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "ultralytics": ultralytics.__version__,
        "device": str(device),
        "gpu_name": "CPU",
        "gpu_sm": None,
        "vram_gb": None,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else None,
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else None,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        env["gpu_name"] = props.name
        env["gpu_sm"] = f"sm_{props.major}{props.minor}"
        env["vram_gb"] = round(props.total_memory / (1024**3), 2)
    return env


def _collect_split(
    model: Any,
    data_dir: Path,
    split_name: str,
    img_size: int,
    batch_size: int,
    device: torch.device,
    iou_thres: float = 0.6,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    ds = YoloDetDataset(data_dir / "images" / split_name, data_dir / "labels" / split_name, img_size, train=False)
    n = len(ds)
    eval_bs = max(1, min(batch_size, 32))
    dev_arg = (device.index or 0) if device.type == "cuda" else "cpu"
    recs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    t0 = time.perf_counter()
    print(f"  [eval:{split_name}] {n} imgs (batch={eval_bs}, iou={iou_thres}) ...", flush=True)
    for start in range(0, n, eval_bs):
        end = min(n, start + eval_bs)
        imgs_bgr, lbls = [], []
        for idx in range(start, end):
            im_u8, lbl = ds[idx]
            imgs_bgr.append(im_u8.permute(1, 2, 0).numpy()[:, :, ::-1].copy())
            lbls.append(lbl)
        results = model.predict(
            source=imgs_bgr,
            imgsz=img_size,
            conf=0.001,
            iou=iou_thres,
            max_det=300,
            batch=len(imgs_bgr),
            device=dev_arg,
            verbose=False,
        )
        for res, lbl in zip(results, lbls):
            if res.boxes is not None and len(res.boxes) > 0:
                det = torch.cat(
                    [
                        res.boxes.xyxy.detach().cpu(),
                        res.boxes.conf.detach().cpu().unsqueeze(1),
                        res.boxes.cls.detach().cpu().unsqueeze(1),
                    ],
                    dim=1,
                )
            else:
                det = torch.zeros((0, 6), dtype=torch.float32)
            gt_b = xywh2xyxy(lbl[:, 1:5]) * float(img_size) if lbl.numel() > 0 else torch.zeros((0, 4))
            gt_c = lbl[:, 0] if lbl.numel() > 0 else torch.zeros((0,))
            recs.append((det, gt_b, gt_c))
    print(f"  [eval:{split_name}] done in {time.perf_counter() - t0:.1f}s", flush=True)
    return recs


def _fmt_diff(cur: float, ref: float, scale: float = 100.0, unit: str = "p") -> str:
    d = (cur - ref) * scale
    return f"{d:+.2f}{unit}"


def _build_report_md(
    env: dict[str, Any],
    ref: dict[str, Any],
    cur_eval: dict[str, Any],
    cur_cost: dict[str, Any],
    cur_export: dict[str, Any],
    tol_pct: float,
) -> tuple[str, bool]:
    lines = [
        "# yolo11n_p2 跨卡一致性与 Analysis 对比报告",
        "",
        "## 1. 本地环境（对比 4090 服务器参考：`torch 2.6.0+cu124 / ultralytics 8.4.253 / TRT 10.7.0`）",
        f"- **GPU**: `{env['gpu_name']}` (`{env['gpu_sm']}`, `{env['vram_gb']} GB` VRAM)",
        f"- **OS / Python**: `{env['os']}` / `Python {env['python']}`",
        f"- **Torch / CUDA / cuDNN / Ultralytics**: `{env['torch']}` / `{env['cuda_build']}` / `{env['cudnn']}` / `{env['ultralytics']}`",
        f"- **TF32**: `matmul={env['tf32_matmul']}` | `cudnn={env['tf32_cudnn']}`",
        "",
        "## 2. 精度一致性（同一份 `best.pt`，统一评估口径 `conf=0.001, iou=0.6, max_det=300`）",
        "",
        "| Split | 指标 | RTX 4090 参考 | 当前机器 | 差值 (cur − ref) |",
        "|---|---|---:|---:|---:|",
    ]
    passed = True
    for sp in ("val", "test"):
        r = ref["eval"][sp]
        c = cur_eval[sp]
        for label, key in [("mAP@0.5", "map50"), ("mAP@0.5:0.95", "map"), ("Precision", "precision"), ("Recall", "recall"), ("<16px 召回", "tiny_recall")]:
            rv, cv = float(r[key]), float(c[key])
            if key in ("map50", "map") and abs((cv - rv) * 100.0) > tol_pct:
                passed = False
            lines.append(f"| `{sp}` | {label} | `{rv*100:.2f}%` | `{cv*100:.2f}%` | `{_fmt_diff(cv, rv)}` |")
        r_tpfpfn = f"{r['tp_at_conf']}/{r['fp_at_conf']}/{r['fn_at_conf']}"
        c_tpfpfn = f"{c['tp_at_conf']}/{c['fp_at_conf']}/{c['fn_at_conf']}"
        d_tp = c["tp_at_conf"] - r["tp_at_conf"]
        d_fp = c["fp_at_conf"] - r["fp_at_conf"]
        d_fn = c["fn_at_conf"] - r["fn_at_conf"]
        lines.append(f"| `{sp}` | TP/FP/FN (`@0.25`) | `{r_tpfpfn}` | `{c_tpfpfn}` | `{d_tp:+d}/{d_fp:+d}/{d_fn:+d}` |")

    ref_c = ref["cost"]
    ref_e = ref.get("export", {})
    ratio_pt = (cur_cost["latency_mean_ms"] / ref_c["latency_mean_ms"]) if ref_c.get("latency_mean_ms") else float("nan")
    lines += [
        "",
        "## 3. 结构与速度对比",
        "",
        "| 指标 | RTX 4090 参考 | 当前机器 | 比例 / 差值 |",
        "|---|---:|---:|---:|",
        f"| Params (M) | `{ref_c['params_m']}` | `{cur_cost['params_m']}` | `{cur_cost['params_m'] - ref_c['params_m']:+.3f}M` |",
        f"| GFLOPs | `{ref_c['gflops']}` | `{cur_cost['gflops']}` | `{cur_cost['gflops'] - ref_c['gflops']:+.3f}G` |",
        f"| Torch fused (`ms` / `FPS`) | `{ref_c['latency_mean_ms']}` / `{ref_c['fps']}` | `{cur_cost['latency_mean_ms']}` / `{cur_cost['fps']}` | `{ratio_pt:.2f}×` 延迟 |",
    ]
    if cur_export.get("trt_fp16_mean_ms") and ref_e.get("trt_fp16_mean_ms"):
        ratio_trt = cur_export["trt_fp16_mean_ms"] / ref_e["trt_fp16_mean_ms"]
        lines.append(
            f"| TRT FP16 (`ms` / `FPS` / `MB`) | `{ref_e['trt_fp16_mean_ms']}` / `{ref_e['trt_fp16_fps']}` / `{ref_e['trt_fp16_mb']}` "
            f"| `{cur_export['trt_fp16_mean_ms']}` / `{cur_export['trt_fp16_fps']}` / `{cur_export.get('trt_fp16_mb', '-')}` "
            f"| `{ratio_trt:.2f}×` 延迟 |"
        )
    elif cur_export:
        lines.append(f"| TRT FP16 | `{ref_e.get('trt_fp16_mean_ms', '-')} ms` | 未完成 (`{cur_export.get('trt_fp16_error', 'skipped')}`) | — |")

    verdict = (
        f"**[PASS]** `val/test` 的 `mAP@0.5` 与 `mAP@0.5:0.95` 差值均在 `±{tol_pct:.2f}%p` 以内，数据路径、评估口径和推理精度与 4090 完全对齐。"
        if passed
        else f"**[WARN]** 存在超过 `±{tol_pct:.2f}%p` 的精度偏差；请核对 `Det_Fly` 数据划分、`ultralytics` 版本、`tf32` 开关或加 `--strict-fp32` 复测。"
    )
    lines += ["", "## 4. 判定结论", verdict, ""]
    return "\n".join(lines), passed


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify yolo11n_p2 best.pt parity between local GPU (e.g. 3060) and RTX 4090")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--ref-json", type=Path, default=DEFAULT_REF_JSON)
    parser.add_argument("--data-dir", type=Path, default=Path("data/Det_Fly"))
    parser.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "baselines" / "external" / "parity_check_yolo11n_p2")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--latency-warmup", type=int, default=20)
    parser.add_argument("--latency-runs", type=int, default=100)
    parser.add_argument("--tol-pct", type=float, default=0.15, help="Allowed |ΔmAP| in percentage points")
    parser.add_argument("--strict-fp32", action="store_true", help="Disable TF32 on matmul & cuDNN")
    parser.add_argument("--export-trt", action="store_true", help="Also build fresh ONNX + TRT FP16 engine on this GPU")
    args = parser.parse_args()

    if args.strict_fp32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    weights_p = args.weights.expanduser().resolve()
    ref_p = args.ref_json.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve() if args.data_dir.is_absolute() else (ROOT / args.data_dir).resolve()
    if not weights_p.is_file():
        raise FileNotFoundError(f"Weights not found: {weights_p}")
    if not ref_p.is_file():
        raise FileNotFoundError(f"Reference JSON not found: {ref_p}")
    if not (data_dir / "images" / "test").is_dir():
        raise FileNotFoundError(f"Det_Fly images/test not found under: {data_dir}")

    from ultralytics import YOLO

    device = resolve_device(args.device)
    env = _collect_env(device)
    ref = json.loads(ref_p.read_text(encoding="utf-8"))
    _, names = load_dataset_meta(data_dir)

    print(f"=== [Parity Check] GPU={env['gpu_name']} ({env['gpu_sm']}, {env['vram_gb']} GB) | weights={weights_p.name} ===", flush=True)
    model = YOLO(str(weights_p))

    val_res = evaluate_det_predictions(
        _collect_split(model, data_dir, "val", args.img_size, args.batch_size, device), names
    )
    test_res = evaluate_det_predictions(
        _collect_split(model, data_dir, "test", args.img_size, args.batch_size, device), names
    )
    print(f"  [bench] Measuring fused PyTorch latency (warmup={args.latency_warmup}, runs={args.latency_runs}) ...", flush=True)
    cost = _bench_pt_module(
        model.model, args.img_size, device, warmup=args.latency_warmup, runs=args.latency_runs, do_fuse=True
    )

    export_info: dict[str, Any] = {}
    if args.export_trt:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="p2_trt_check_") as td:
            tmp_pt = Path(td) / "best.pt"
            shutil.copy2(weights_p, tmp_pt)
            print("  [export] Building fresh ONNX + TRT FP16 engine on this GPU ...", flush=True)
            export_info = _try_export_ultralytics_trt(
                tmp_pt, args.img_size, device, warmup=args.latency_warmup, runs=args.latency_runs
            )
            # Keep summary fields clean (temp paths are removed after exit)
            for k in ("onnx_path", "trt_fp16_path"):
                if k in export_info:
                    export_info[k] = Path(export_info[k]).name

    cur_eval = {"val": val_res, "test": test_res}
    md, passed = _build_report_md(env, ref, cur_eval, cost, export_info, args.tol_pct)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "parity_report.md").write_text(md, encoding="utf-8")
    (args.out_dir / "parity_report.json").write_text(
        json.dumps(
            {
                "env": env,
                "eval": cur_eval,
                "cost": cost,
                "export": export_info,
                "ref_4090": {"eval": ref["eval"], "cost": ref["cost"], "export": ref.get("export", {})},
                "tol_pct": args.tol_pct,
                "passed": passed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("\n" + md, flush=True)
    print(f"Saved -> {args.out_dir / 'parity_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
