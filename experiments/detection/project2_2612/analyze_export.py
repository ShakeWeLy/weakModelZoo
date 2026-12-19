"""Part II Step 1 导出深度测试与对齐分析套件（输出写入 ``exports/.../analysis/``）。

对标 ``runs/`` 下的 ``analyze_cost.py`` / ``analyze_heads.py`` / ``analyze_fn.py``，对已完成导出的模型做四维度审计：
1. **ONNX 图与敏感算子审计**：统计节点/算子频次、卷积分组与潜在量化敏感算子；
2. **真实样本数值与检测一致性（Real-Sample Parity）**：抽样真实数据集图片，在 PyTorch FP32/FP16、ONNXRuntime、TRT FP32/FP16 间对比原始张量误差与 NMS 后检出框 IoU/置信度偏移；
3. **多轮时延压测矩阵（Latency Benchmark）**：CUDA Event 同步与流式吞吐对比，计算加速比与 FPS；
4. **全量数据集精度与小目标/FN 对齐评估（Eval Parity）**：直接在 ``Det_Fly``（如 ``test`` 1,501 张图）上用 ``trt_fp16`` / ``trt_fp32`` / ``torch_fp16`` 对标 ``torch_fp32`` 的 ``mAP@0.5``、``mAP@0.5:0.95``、``<16px`` 召回、``TP/FP/FN`` 与五类漏检漂移，并生成可视化对比图。

用法（仓库根目录执行）::

    python experiments/detection/project2_2612/analyze_export.py \
        experiments/detection/project2_2612/runs/YOLO11_official_p2_lite5_clsgain_nwd_ctx_ca/2026-12-17_001_YOLO11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed42_V1
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.ops import box_iou

PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parents[2]
for _p in (str(PROJECT_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_fn import CAUSE_KEYS, _classify_fn_gt  # noqa: E402
from analyze_heads import _equiv_sides, _load_config, _resolve_data_dir  # noqa: E402
from export import (  # noqa: E402
    TRTRunner,
    _default_ort_python,
    load_run,
    pipe_ms,
    resolve_export_dir,
    summarize_onnx_graph,
    sync_stats,
    tensor_parity,
)
from src.models.detection.YOLO.box import xywh2xyxy  # noqa: E402
from src.models.detection.YOLO.metrics import process_batch  # noqa: E402
from src.models.detection.YOLO.postprocess import non_max_suppression  # noqa: E402
from trainer import resolve_device  # noqa: E402
from trainer.data import YoloDetDataset, collate_fn, load_dataset_meta  # noqa: E402
from trainer.evaluator import summarize_stats  # noqa: E402
from trainer.visualize import render_detections  # noqa: E402

# 独立 ORT 批量推理脚本（在 --ort-python 中运行，不依赖 torch，规避 numpy 2 ABI 问题）
_ORT_BATCH_WORKER = r"""
import json, sys, time
import numpy as np
import onnxruntime as ort

onnx_path, inp_npy, out_npy, meta_json, warm, iters = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
)
x_all = np.load(inp_npy)
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name

outs = []
for i in range(x_all.shape[0]):
    outs.append(sess.run(None, {inp_name: x_all[i : i + 1]})[0][0])
out_arr = np.stack(outs, axis=0)
np.save(out_npy, out_arr)

sample = x_all[:1]
for _ in range(warm):
    sess.run(None, {inp_name: sample})
ts = []
for _ in range(iters):
    t0 = time.perf_counter()
    sess.run(None, {inp_name: sample})
    ts.append((time.perf_counter() - t0) * 1000.0)
arr = np.asarray(ts, dtype=np.float64)
meta = {
    "status": "ok",
    "ort_version": ort.__version__,
    "providers": sess.get_providers(),
    "mean_ms": float(arr.mean()),
    "std_ms": float(arr.std()),
    "median_ms": float(np.median(arr)),
    "p95_ms": float(np.percentile(arr, 95)),
}
with open(meta_json, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
"""


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _run_ort_batch(
    onnx_path: Path,
    inputs_nchw: np.ndarray,
    ort_python: Path,
    *,
    warm: int = 10,
    iters: int = 30,
) -> tuple[np.ndarray, dict[str, Any]]:
    """通过独立子进程用 ONNXRuntime 批量推理 ``(B,3,H,W)``。"""
    if not ort_python.exists():
        raise FileNotFoundError(f"未找到 ort_python: {ort_python}")
    with tempfile.TemporaryDirectory(prefix="ort_batch_") as tmp:
        td = Path(tmp)
        inp_npy = td / "inputs.npy"
        out_npy = td / "outputs.npy"
        meta_json = td / "meta.json"
        np.save(inp_npy, inputs_nchw.astype(np.float32))
        proc = subprocess.run(
            [str(ort_python), "-c", _ORT_BATCH_WORKER, str(onnx_path), str(inp_npy), str(out_npy), str(meta_json), str(warm), str(iters)],
            capture_output=True,
            text=True,
            timeout=900,
        )
        if proc.returncode != 0 or not out_npy.is_file():
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-6:]
            raise RuntimeError("ORT 批量推理失败: " + " | ".join(tail))
        return np.load(out_npy), json.loads(meta_json.read_text(encoding="utf-8"))


def _det_parity_metrics(ref_pred: torch.Tensor, got_pred: torch.Tensor, conf_thres: float = 0.25, iou_thres: float = 0.6) -> dict[str, float]:
    """比较单个样本原始输出经 NMS 后的框数、最高置信度差与匹配 IoU（兼容 2D/3D 输入）。"""
    ref_b = ref_pred.float().cpu()
    if ref_b.ndim == 2:
        ref_b = ref_b.unsqueeze(0)
    got_b = got_pred.float().cpu()
    if got_b.ndim == 2:
        got_b = got_b.unsqueeze(0)
    det_ref = non_max_suppression(ref_b, conf_thres, iou_thres, 300)[0]
    det_got = non_max_suppression(got_b, conf_thres, iou_thres, 300)[0]
    n_ref = int(det_ref.shape[0])
    n_got = int(det_got.shape[0])
    top_conf_ref = float(det_ref[0, 4].item()) if n_ref > 0 else 0.0
    top_conf_got = float(det_got[0, 4].item()) if n_got > 0 else 0.0
    if n_ref == 0 and n_got == 0:
        iou_mean = 1.0
        match_rate = 1.0
    elif n_ref == 0 or n_got == 0:
        iou_mean = 0.0
        match_rate = 0.0
    else:
        ious = box_iou(det_ref[:, :4], det_got[:, :4])
        best_ious = ious.max(dim=1).values
        iou_mean = float(best_ious.mean().item())
        match_rate = float((best_ious >= 0.5).float().mean().item())
    return {
        "det_count_ref": n_ref,
        "det_count_got": n_got,
        "top_conf_abs_diff": abs(top_conf_ref - top_conf_got),
        "matched_iou_mean": iou_mean,
        "matched_rate_05": match_rate,
    }


class _StreamingBackendEvaluator:
    """流式后端评估器：逐张图像在线更新 mAP / 小目标召回 / 五类 FN，仅占常量级内存。"""

    def __init__(
        self,
        *,
        img_size: int,
        names: Sequence[str],
        eval_conf: float = 0.001,
        conf_thres: float = 0.25,
        iou_thres: float = 0.6,
        match_iou: float = 0.5,
        near_iou: float = 0.1,
        max_det: int = 300,
        tiny_thres: float = 16.0,
        small_thres: float = 32.0,
    ) -> None:
        self.img_size = int(img_size)
        self.names = list(names)
        self.eval_conf = float(eval_conf)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.match_iou = float(match_iou)
        self.near_iou = float(near_iou)
        self.max_det = int(max_det)
        self.tiny_thres = float(tiny_thres)
        self.small_thres = float(small_thres)
        self.iouv_cpu = torch.linspace(0.5, 0.95, 10)
        self.stats: list[tuple[np.ndarray, ...]] = []
        self.fn_counts = {k: 0 for k in CAUSE_KEYS}
        self.num_images = 0
        self.tp_total = 0
        self.fp_total = 0
        self.gt_total = 0
        self.tiny_gt = 0
        self.tiny_tp = 0
        self.small_gt = 0
        self.small_tp = 0

    def update(self, pred_raw: torch.Tensor, labels: torch.Tensor) -> None:
        pred_b = pred_raw.float()
        if pred_b.ndim == 2:
            pred_b = pred_b.unsqueeze(0)
        self.num_images += 1

        if labels.numel():
            gt_cls = labels[:, 0].cpu()
            gt_xyxy = xywh2xyxy(labels[:, 1:5].cpu()) * self.img_size
        else:
            gt_cls = torch.zeros(0, dtype=torch.float32)
            gt_xyxy = torch.zeros((0, 4), dtype=torch.float32)
        gt_sides = _equiv_sides(gt_xyxy) if gt_xyxy.numel() else torch.zeros(0)

        # 在 pred_b 所在设备（如 CUDA）上直接做 NMS，再将极少量获胜框拷回 CPU
        det_eval = non_max_suppression(pred_b, self.eval_conf, self.iou_thres, self.max_det)[0].cpu()
        correct = process_batch(det_eval, gt_xyxy, gt_cls, self.iouv_cpu)
        self.stats.append((
            correct.numpy(),
            det_eval[:, 4].numpy(),
            det_eval[:, 5].numpy(),
            gt_cls.numpy(),
        ))

        det_high = det_eval[det_eval[:, 4] > self.conf_thres]
        det_low = det_eval

        gt_n = int(gt_xyxy.shape[0])
        self.gt_total += gt_n
        if gt_n == 0:
            self.fp_total += int(det_high.shape[0])
            return

        det_matches = process_batch(det_high, gt_xyxy, gt_cls, torch.tensor([self.match_iou]))[:, 0]
        tp_img = int(det_matches.sum().item())
        self.tp_total += tp_img
        self.fp_total += int(det_high.shape[0]) - tp_img

        gt_matched = torch.zeros(gt_n, dtype=torch.bool)
        if det_high.shape[0] > 0:
            order = det_high[:, 4].argsort(descending=True)
            ious = box_iou(det_high[order, :4], gt_xyxy)
            for di_ord in range(order.shape[0]):
                di_cls = int(det_high[order[di_ord], 5].item())
                best_g = -1
                best_iou = self.match_iou
                for gi in range(gt_n):
                    if gt_matched[gi] or int(gt_cls[gi].item()) != di_cls:
                        continue
                    v = float(ious[di_ord, gi].item())
                    if v >= best_iou:
                        best_iou = v
                        best_g = gi
                if best_g >= 0:
                    gt_matched[best_g] = True

        for gi in range(gt_n):
            side = float(gt_sides[gi].item())
            if side < self.tiny_thres:
                self.tiny_gt += 1
                if gt_matched[gi]:
                    self.tiny_tp += 1
            if side < self.small_thres:
                self.small_gt += 1
                if gt_matched[gi]:
                    self.small_tp += 1

        if not gt_matched.all():
            pred_cpu = pred_b[0].cpu()
            raw_xyxy = xywh2xyxy(pred_cpu[:, :4])
            raw_scores = pred_cpu[:, 4:5] * pred_cpu[:, 5:]
            for gi in range(gt_n):
                if gt_matched[gi]:
                    continue
                info = _classify_fn_gt(
                    gt_xyxy[gi],
                    int(gt_cls[gi].item()),
                    det_high,
                    det_low,
                    raw_xyxy,
                    raw_scores,
                    conf_thres=self.conf_thres,
                    match_iou=self.match_iou,
                    near_iou=self.near_iou,
                )
                self.fn_counts[info["cause"]] += 1

    def finalize(self) -> dict[str, Any]:
        ap_summary = summarize_stats(self.stats, self.names, with_curves=False)
        total_fn = int(self.gt_total - self.tp_total)
        return {
            "num_images": self.num_images,
            "total_gt": self.gt_total,
            "map50": float(ap_summary["map50"]),
            "map": float(ap_summary["map"]),
            "precision": float(ap_summary["precision"]),
            "recall": float(ap_summary["recall"]),
            "tp_at_conf": self.tp_total,
            "fp_at_conf": self.fp_total,
            "fn_at_conf": total_fn,
            "precision_at_conf": float(self.tp_total / max(self.tp_total + self.fp_total, 1)),
            "recall_at_conf": float(self.tp_total / max(self.gt_total, 1)),
            "tiny_gt": self.tiny_gt,
            "tiny_tp": self.tiny_tp,
            "tiny_recall": float(self.tiny_tp / max(self.tiny_gt, 1)),
            "small_gt": self.small_gt,
            "small_tp": self.small_tp,
            "small_recall": float(self.small_tp / max(self.small_gt, 1)),
            "fn_breakdown": dict(self.fn_counts),
        }


def compute_eval_parity_metrics(
    preds_by_image: Sequence[torch.Tensor],
    dataset: YoloDetDataset,
    *,
    img_size: int,
    names: Sequence[str],
    eval_conf: float = 0.001,
    conf_thres: float = 0.25,
    iou_thres: float = 0.6,
    match_iou: float = 0.5,
    near_iou: float = 0.1,
    max_det: int = 300,
    tiny_thres: float = 16.0,
    small_thres: float = 32.0,
) -> dict[str, Any]:
    """基于任意后端预测张量序列 ``[(N,5+nc), ...]`` 计算完整 mAP、极小目标召回与五类 FN 归因。"""
    acc = _StreamingBackendEvaluator(
        img_size=img_size,
        names=names,
        eval_conf=eval_conf,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        match_iou=match_iou,
        near_iou=near_iou,
        max_det=max_det,
        tiny_thres=tiny_thres,
        small_thres=small_thres,
    )
    for pred_1, (_img_t, labels) in zip(preds_by_image, dataset):
        acc.update(pred_1, labels)
    return acc.finalize()


def _plot_export_comparison(
    out_png: Path,
    latency_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]],
    onnx_meta: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)

    # Panel (a): Latency comparison
    ax = axes[0]
    cuda_rows = [r for r in latency_rows if "cpu" not in str(r["backend"]).lower()]
    plot_rows = cuda_rows if cuda_rows else list(latency_rows)
    names = [str(r["backend"]) for r in plot_rows]
    meds = [float(r.get("pipe_ms") or r["median_ms"]) for r in plot_rows]
    colors = ["#475569" if "torch" in n else ("#2563eb" if "fp32" in n else "#059669") for n in names]
    bars = ax.bar(np.arange(len(names)), meds, color=colors, width=0.55, alpha=0.92)
    for bar, r in zip(bars, plot_rows):
        h = bar.get_height()
        sp = float(r.get("speedup_vs_torch_fp32") or 1.0)
        ax.text(bar.get_x() + bar.get_width() / 2, h + max(meds) * 0.02, f"{h:.2f}ms\n({sp:.1f}x)", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=15, fontsize=8.5)
    ax.set_ylim(0, max(meds) * 1.25 if meds else 10)
    ax.set_ylabel("Latency (ms / frame)", fontsize=9.5)
    ax.set_title("(a) Inference Latency & Speedup", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): Accuracy parity
    ax = axes[1]
    if eval_rows:
        enames = [str(r["backend"]) for r in eval_rows]
        x = np.arange(len(enames))
        w = 0.26
        m50 = [float(r["map50"]) * 100 for r in eval_rows]
        tiny = [float(r["tiny_recall"]) * 100 for r in eval_rows]
        m95 = [float(r["map"]) * 100 for r in eval_rows]
        for off, vals, lbl, col in [
            (-w, m50, "mAP@0.5", "#2563eb"),
            (0.0, tiny, "<16px Recall", "#059669"),
            (w, m95, "mAP@0.5:0.95", "#d97706"),
        ]:
            bs = ax.bar(x + off, vals, width=w, label=lbl, color=col, alpha=0.9)
            for b in bs:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(x)
        ax.set_xticklabels(enames, rotation=15, fontsize=8.5)
        lo = max(0.0, min(m95) - 8.0)
        hi = min(102.0, max(max(m50), max(tiny)) + 6.0)
        ax.set_ylim(lo, hi)
        ax.legend(loc="lower right", fontsize=8)
    ax.set_ylabel("Percentage (%)", fontsize=9.5)
    ax.set_title("(b) Dataset Accuracy & Tiny-Recall Parity", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (c): Top ONNX ops
    ax = axes[2]
    top_ops = list((onnx_meta.get("op_counts") or {}).items())[:8]
    if top_ops:
        op_names = [k for k, _ in reversed(top_ops)]
        op_vals = [v for _, v in reversed(top_ops)]
        ax.barh(np.arange(len(op_names)), op_vals, color="#0284c7", alpha=0.88)
        for idx, val in enumerate(op_vals):
            ax.text(val + max(op_vals) * 0.02, idx, str(val), va="center", fontsize=8)
        ax.set_yticks(np.arange(len(op_names)))
        ax.set_yticklabels(op_names, fontsize=8.5)
        ax.set_xlim(0, max(op_vals) * 1.18)
    ax.set_xlabel("Node Count", fontsize=9.5)
    ax.set_title(f"(c) ONNX Graph Ops (total={onnx_meta.get('num_nodes', 0)})", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close()


def _save_comparison_vis(
    vis_dir: Path,
    dataset: YoloDetDataset,
    sample_indices: Sequence[int],
    preds_ref: Any,
    preds_cmp: Any,
    *,
    cmp_label: str,
    img_size: int,
    names: Sequence[str],
    conf_thres: float = 0.25,
    iou_thres: float = 0.6,
) -> int:
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for idx in sample_indices:
        img_t, labels = dataset[idx]
        gt = xywh2xyxy(labels[:, 1:5]).numpy() * img_size if labels.numel() else np.zeros((0, 4), dtype=np.float32)
        bgr = cv2.cvtColor(np.ascontiguousarray(img_t.permute(1, 2, 0).numpy()), cv2.COLOR_RGB2BGR)
        p_ref = preds_ref[idx].float().cpu()
        p_cmp = preds_cmp[idx].float().cpu()
        if p_ref.ndim == 2:
            p_ref = p_ref.unsqueeze(0)
        if p_cmp.ndim == 2:
            p_cmp = p_cmp.unsqueeze(0)
        det_ref = non_max_suppression(p_ref, conf_thres, iou_thres, 300)[0].numpy()
        det_cmp = non_max_suppression(p_cmp, conf_thres, iou_thres, 300)[0].numpy()
        left = render_detections(bgr.copy(), gt, det_ref, names, conf_thres)
        right = render_detections(bgr.copy(), gt, det_cmp, names, conf_thres)
        cv2.putText(left, "PyTorch FP32", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(right, cmp_label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        canvas = np.concatenate([left, right], axis=1)
        cv2.imwrite(str(vis_dir / f"{dataset.paths[idx].stem}_compare.png"), canvas)
        saved += 1
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="训练 run 目录，需包含 config.yaml 与 checkpoints/")
    parser.add_argument("--export-dir", type=Path, default=None, help="导出产物目录（默认镜像 runs -> exports）")
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--data-dir", type=Path, default=None, help="覆盖 config.yaml 的 dataset.data_dir")
    parser.add_argument("--max-images", type=int, default=0, help="eval_parity 最多评估图片数（0=全量）")
    parser.add_argument("--parity-samples", type=int, default=16, help="逐样本数值/NMS 一致性审计采样数")
    parser.add_argument("--vis-num", type=int, default=8, help="保存 PyTorch vs TRT 对比可视化图数量")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--eval-conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--runs", type=int, default=3, help="多轮测速独立轮数")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--include-ort", action="store_true", help="在 eval_parity 中也执行 ORT CPU 全量推理（较慢）")
    parser.add_argument("--device", default=None)
    parser.add_argument("--ort-python", type=Path, default=_default_ort_python())
    return parser.parse_args()


def analyze_export(args: argparse.Namespace) -> Path:
    run_dir = args.run_dir.expanduser().resolve()
    export_dir = resolve_export_dir(run_dir, args.export_dir)
    if not export_dir.is_dir():
        raise FileNotFoundError(f"未找到导出目录: {export_dir}（请先运行 export.py）")

    analysis_dir = export_dir / "analysis" / f"{args.split}_{args.checkpoint}"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    cfg, model, ckpt, _ = load_run(run_dir, args.checkpoint, fuse=True)
    names = list(ckpt["names"])
    img_size = int(ckpt["img_size"])
    data_dir = _resolve_data_dir(cfg, args.data_dir)
    load_dataset_meta(data_dir)

    onnx_path = export_dir / f"{args.checkpoint}.onnx"
    if not onnx_path.is_file():
        raise FileNotFoundError(f"未找到 ONNX 文件: {onnx_path}")

    # 1. ONNX 图与算子分析
    print(f"== [1/4] ONNX 图分析: {onnx_path.name}", flush=True)
    onnx_meta = summarize_onnx_graph(onnx_path)
    (analysis_dir / "onnx_graph_analysis.json").write_text(
        json.dumps(onnx_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_csv(
        analysis_dir / "onnx_op_counts.csv",
        ("op_type", "count"),
        [{"op_type": k, "count": v} for k, v in onnx_meta["op_counts"].items()],
    )

    # 加载数据集
    img_dir = data_dir / "images" / args.split
    label_dir = data_dir / "labels" / args.split
    full_ds = YoloDetDataset(img_dir, label_dir, img_size, train=False)
    if args.max_images > 0 and args.max_images < len(full_ds):
        ds: YoloDetDataset | Subset = Subset(full_ds, list(range(args.max_images)))
    else:
        ds = full_ds
    n_imgs = len(ds)
    rng = random.Random(args.seed)
    parity_indices = sorted(rng.sample(range(n_imgs), min(args.parity_samples, n_imgs))) if n_imgs else []

    # 准备后端 runners（保留原设备输出以加速 GPU NMS，同时支持样本核对时拷贝到 CPU）
    model = model.to(device).eval()
    backends: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}

    @torch.no_grad()
    def _run_torch_fp32_dev(x: torch.Tensor) -> torch.Tensor:
        out, _ = model(x)
        return out.float()

    backends["torch_fp32"] = _run_torch_fp32_dev

    if device.type == "cuda":
        @torch.no_grad()
        def _run_torch_fp16_dev(x: torch.Tensor) -> torch.Tensor:
            with torch.autocast("cuda", dtype=torch.float16):
                out, _ = model(x)
            return out.float()

        backends["torch_fp16"] = _run_torch_fp16_dev

    trt_runners: dict[str, TRTRunner] = {}
    if device.type == "cuda":
        for prec in ("fp32", "fp16"):
            plan_path = export_dir / f"{args.checkpoint}_{prec}.engine"
            if plan_path.is_file():
                runner = TRTRunner(plan_path.read_bytes())
                trt_runners[prec] = runner
                backends[f"trt_{prec}"] = lambda x, r=runner: r.infer_gpu(x)

    # 2. 真实样本数值与检测一致性审计
    print(f"== [2/4] 真实样本一致性审计 (samples={len(parity_indices)})", flush=True)
    sample_tensors = [ds[i][0].float() / 255.0 for i in parity_indices]
    sample_batch_np = np.stack([t.numpy() for t in sample_tensors], axis=0) if sample_tensors else np.zeros((0, 3, img_size, img_size), dtype=np.float32)

    ref_sample_preds = [_run_torch_fp32_dev(t.unsqueeze(0).to(device))[0].cpu() for t in sample_tensors]
    parity_rows: list[dict[str, Any]] = []
    parity_summary: dict[str, Any] = {}

    for bname, fn in backends.items():
        if bname == "torch_fp32":
            continue
        b_preds = [fn(t.unsqueeze(0).to(device))[0].cpu() for t in sample_tensors]
        _collect_parity_rows(bname, parity_indices, ref_sample_preds, b_preds, full_ds, parity_rows, parity_summary, args)

    ort_lat_meta: dict[str, Any] | None = None
    if sample_tensors and args.ort_python.exists():
        try:
            ort_outs, ort_lat_meta = _run_ort_batch(
                onnx_path, sample_batch_np, args.ort_python, warm=min(10, args.warmup), iters=min(30, args.iterations)
            )
            ort_preds = [torch.from_numpy(ort_outs[k]) for k in range(len(parity_indices))]
            _collect_parity_rows("onnxruntime_cpu", parity_indices, ref_sample_preds, ort_preds, full_ds, parity_rows, parity_summary, args)
        except Exception as exc:
            parity_summary["onnxruntime_cpu"] = {"status": "error", "reason": str(exc)}

    (analysis_dir / "real_sample_parity.json").write_text(
        json.dumps(parity_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if parity_rows:
        _write_csv(analysis_dir / "real_sample_parity.csv", list(parity_rows[0].keys()), parity_rows)

    # 3. 多轮时延压测
    print(f"== [3/4] 时延压测矩阵 (runs={args.runs}, warmup={args.warmup}, iters={args.iterations})", flush=True)
    x_bench = (sample_tensors[0].unsqueeze(0) if sample_tensors else torch.rand(1, 3, img_size, img_size)).to(device)
    latency_rows: list[dict[str, Any]] = []
    torch_base_ms = None

    if device.type == "cuda":
        bench_targets: list[tuple[str, Callable[[], Any]]] = [
            ("torch_fp32", lambda: model(x_bench)),
        ]
        if "torch_fp16" in backends:
            def _torch_fp16_call():
                with torch.autocast("cuda", dtype=torch.float16):
                    return model(x_bench)
            bench_targets.append(("torch_fp16", _torch_fp16_call))
        for prec, r in trt_runners.items():
            r.set_input(x_bench)
            bench_targets.append((f"trt_{prec}", r.run))

        for bname, call in bench_targets:
            run_medians: list[float] = []
            run_means: list[float] = []
            run_p95s: list[float] = []
            run_pipes: list[float] = []
            for _ in range(args.runs):
                for _ in range(args.warmup):
                    with torch.no_grad():
                        call()
                torch.cuda.synchronize()
                with torch.no_grad():
                    st = sync_stats(call, n=args.iterations)
                    pm = pipe_ms(call, n=args.iterations)
                run_medians.append(st["median_ms"])
                run_means.append(st["mean_ms"])
                run_p95s.append(st["p95_ms"])
                run_pipes.append(pm)
            med = float(np.mean(run_medians))
            pipe_mean = float(np.mean(run_pipes))
            if bname == "torch_fp32":
                torch_base_ms = pipe_mean
            row = {
                "backend": bname,
                "mean_ms": round(float(np.mean(run_means)), 4),
                "std_ms": round(float(np.std(run_means)), 4),
                "median_ms": round(med, 4),
                "p95_ms": round(float(np.mean(run_p95s)), 4),
                "pipe_ms": round(pipe_mean, 4),
                "fps_pipe": round(1000.0 / max(pipe_mean, 1e-6), 1),
                "speedup_vs_torch_fp32": round((torch_base_ms or pipe_mean) / max(pipe_mean, 1e-6), 2),
            }
            latency_rows.append(row)
    else:
        ts = []
        for _ in range(5):
            _run_torch_fp32_dev(x_bench)
        for _ in range(20):
            t0 = time.perf_counter()
            _run_torch_fp32_dev(x_bench)
            ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(ts, dtype=np.float64)
        torch_base_ms = float(arr.mean())
        latency_rows.append({
            "backend": "torch_fp32_cpu",
            "mean_ms": round(torch_base_ms, 4),
            "std_ms": round(float(arr.std()), 4),
            "median_ms": round(float(np.median(arr)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "pipe_ms": round(torch_base_ms, 4),
            "fps_pipe": round(1000.0 / max(torch_base_ms, 1e-6), 1),
            "speedup_vs_torch_fp32": 1.0,
        })

    if ort_lat_meta and ort_lat_meta.get("status") == "ok":
        latency_rows.append({
            "backend": "onnxruntime_cpu",
            "mean_ms": round(ort_lat_meta["mean_ms"], 4),
            "std_ms": round(ort_lat_meta["std_ms"], 4),
            "median_ms": round(ort_lat_meta["median_ms"], 4),
            "p95_ms": round(ort_lat_meta["p95_ms"], 4),
            "pipe_ms": round(ort_lat_meta["mean_ms"], 4),
            "fps_pipe": round(1000.0 / max(ort_lat_meta["mean_ms"], 1e-6), 1),
            "speedup_vs_torch_fp32": round((torch_base_ms or ort_lat_meta["mean_ms"]) / max(ort_lat_meta["mean_ms"], 1e-6), 2),
        })

    (analysis_dir / "latency_benchmark.json").write_text(
        json.dumps(latency_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if latency_rows:
        _write_csv(analysis_dir / "latency_comparison.csv", list(latency_rows[0].keys()), latency_rows)

    # 4. 流式全量数据集端到端精度与极小目标/FN 对齐评估（常量内存，GPU NMS 加速）
    print(f"== [4/4] 数据集精度对齐评估 ({args.split}, images={n_imgs})", flush=True)
    vis_indices = [i for i in parity_indices[: args.vis_num]] if args.vis_num > 0 else []
    vis_index_set = set(vis_indices)
    evaluators: dict[str, _StreamingBackendEvaluator] = {
        b: _StreamingBackendEvaluator(
            img_size=img_size,
            names=names,
            eval_conf=args.eval_conf,
            conf_thres=args.conf,
            iou_thres=args.iou,
        )
        for b in backends
    }
    vis_preds_cache: dict[str, dict[int, torch.Tensor]] = {b: {} for b in backends}
    all_imgs_np: list[np.ndarray] = []

    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
    t_eval0 = time.time()
    with torch.no_grad():
        for img_idx, (imgs, targets) in enumerate(loader):
            x_norm = imgs.to(device).float() / 255.0
            labels_1 = targets[:, 1:] if targets.numel() else torch.zeros((0, 5), dtype=torch.float32)
            if args.include_ort:
                all_imgs_np.append((imgs.float() / 255.0).numpy()[0])
            for bname, fn in backends.items():
                pred_raw = fn(x_norm)[0]
                evaluators[bname].update(pred_raw, labels_1)
                if img_idx in vis_index_set:
                    vis_preds_cache[bname][img_idx] = pred_raw.cpu()
            if n_imgs >= 300 and (img_idx + 1) % 300 == 0:
                print(
                    f"   eval progress: {img_idx + 1}/{n_imgs} ({time.time() - t_eval0:.1f}s)",
                    flush=True,
                )

    if args.include_ort and all_imgs_np and args.ort_python.exists():
        ort_all, _ = _run_ort_batch(onnx_path, np.stack(all_imgs_np, axis=0), args.ort_python, warm=5, iters=10)
        ort_eval = _StreamingBackendEvaluator(
            img_size=img_size,
            names=names,
            eval_conf=args.eval_conf,
            conf_thres=args.conf,
            iou_thres=args.iou,
        )
        vis_preds_cache["onnxruntime_cpu"] = {}
        for img_idx, (_imgs, targets) in enumerate(loader):
            labels_1 = targets[:, 1:] if targets.numel() else torch.zeros((0, 5), dtype=torch.float32)
            pred_t = torch.from_numpy(ort_all[img_idx])
            ort_eval.update(pred_t, labels_1)
            if img_idx in vis_index_set:
                vis_preds_cache["onnxruntime_cpu"][img_idx] = pred_t
        evaluators["onnxruntime_cpu"] = ort_eval

    eval_rows: list[dict[str, Any]] = []
    eval_detail: dict[str, Any] = {}
    ref_eval: dict[str, Any] | None = None

    for bname, acc in evaluators.items():
        m = acc.finalize()
        if bname == "torch_fp32":
            ref_eval = m
        eval_detail[bname] = m
        bd = m["fn_breakdown"]
        eval_rows.append({
            "backend": bname,
            "num_images": m["num_images"],
            "map50": round(m["map50"], 6),
            "map": round(m["map"], 6),
            "precision": round(m["precision"], 6),
            "recall": round(m["recall"], 6),
            "tiny_recall": round(m["tiny_recall"], 6),
            "small_recall": round(m["small_recall"], 6),
            "tp_at_conf": m["tp_at_conf"],
            "fp_at_conf": m["fp_at_conf"],
            "fn_at_conf": m["fn_at_conf"],
            "cls_low": bd["cls_low"],
            "no_response": bd["no_response"],
            "weak_both": bd["weak_both"],
            "box_offset": bd["box_offset"],
            "nms_conflict": bd["nms_conflict"],
            "delta_map50_pct": round((m["map50"] - ref_eval["map50"]) * 100.0, 4) if ref_eval else 0.0,
            "delta_tiny_pct": round((m["tiny_recall"] - ref_eval["tiny_recall"]) * 100.0, 4) if ref_eval else 0.0,
            "delta_fn": int(m["fn_at_conf"] - ref_eval["fn_at_conf"]) if ref_eval else 0,
        })
        print(
            f"   [{bname:15s}] mAP50={m['map50']*100:.2f}% m={m['map']*100:.2f}% "
            f"<16px={m['tiny_recall']*100:.2f}% TP={m['tp_at_conf']} FP={m['fp_at_conf']} FN={m['fn_at_conf']} "
            f"(Δm50={(m['map50'] - ref_eval['map50'])*100:+.2f}%p, ΔFN={m['fn_at_conf'] - ref_eval['fn_at_conf']:+d})",
            flush=True,
        )

    (analysis_dir / "eval_parity_summary.json").write_text(
        json.dumps(eval_detail, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if eval_rows:
        _write_csv(analysis_dir / "eval_parity_table.csv", list(eval_rows[0].keys()), eval_rows)

    _plot_export_comparison(analysis_dir / "export_backend_comparison.png", latency_rows, eval_rows, onnx_meta)

    cmp_key = "trt_fp16" if "trt_fp16" in evaluators else ("trt_fp32" if "trt_fp32" in evaluators else ("onnxruntime_cpu" if "onnxruntime_cpu" in evaluators else "torch_fp32"))
    saved_vis = 0
    if vis_indices:
        saved_vis = _save_comparison_vis(
            analysis_dir / "visualizations",
            full_ds,
            vis_indices,
            vis_preds_cache["torch_fp32"],
            vis_preds_cache[cmp_key],
            cmp_label=cmp_key.upper(),
            img_size=img_size,
            names=names,
            conf_thres=args.conf,
            iou_thres=args.iou,
        )

    summary_payload = {
        "run_dir": str(run_dir),
        "export_dir": str(export_dir),
        "analysis_dir": str(analysis_dir),
        "split": args.split,
        "checkpoint": args.checkpoint,
        "num_images": n_imgs,
        "onnx_num_nodes": onnx_meta["num_nodes"],
        "onnx_sensitive_ops": onnx_meta["sensitive_ops"],
        "real_sample_parity": parity_summary,
        "latency_benchmark": latency_rows,
        "eval_parity": eval_rows,
        "visualizations_saved": saved_vis,
    }
    (analysis_dir / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_analysis_md(analysis_dir / "summary.md", summary_payload)
    print(f"== 导出分析完成 → {analysis_dir}", flush=True)

    for r in trt_runners.values():
        del r
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return analysis_dir


def _collect_parity_rows(
    bname: str,
    indices: Sequence[int],
    ref_preds: Sequence[torch.Tensor],
    got_preds: Sequence[torch.Tensor],
    full_ds: YoloDetDataset,
    rows_out: list[dict[str, Any]],
    summary_out: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    max_errs, rel_errs, cos_sims, rclose, iou_means, match_rates, conf_diffs = [], [], [], [], [], [], []
    for k, idx in enumerate(indices):
        tp = tensor_parity(ref_preds[k], got_preds[k])
        dp = _det_parity_metrics(ref_preds[k], got_preds[k], conf_thres=args.conf, iou_thres=args.iou)
        rows_out.append({
            "backend": bname,
            "image": full_ds.paths[idx].name,
            **{kk: round(vv, 7) for kk, vv in tp.items()},
            **{kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in dp.items()},
        })
        max_errs.append(tp["max_abs_err"])
        rel_errs.append(tp["rel"])
        cos_sims.append(tp["cos_sim"])
        rclose.append(tp["row_close_frac"])
        iou_means.append(dp["matched_iou_mean"])
        match_rates.append(dp["matched_rate_05"])
        conf_diffs.append(dp["top_conf_abs_diff"])

    summary_out[bname] = {
        "status": "ok",
        "num_samples": len(indices),
        "worst_max_abs_err": float(max(max_errs)),
        "mean_max_abs_err": float(np.mean(max_errs)),
        "worst_rel_err": float(max(rel_errs)),
        "min_cos_sim": float(min(cos_sims)),
        "min_row_close_frac": float(min(rclose)),
        "mean_matched_iou": float(np.mean(iou_means)),
        "mean_matched_rate_05": float(np.mean(match_rates)),
        "worst_top_conf_diff": float(max(conf_diffs)),
    }


def _write_analysis_md(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        f"# 导出精度与耗时对齐分析：{Path(payload['run_dir']).name}",
        "",
        f"- 评估集：`{payload['split']}`（`{payload['num_images']}` 张图） | ONNX 节点数：`{payload['onnx_num_nodes']}` | 敏感算子：`{payload['onnx_sensitive_ops']}`",
        "",
        "## 1. 时延压测对照",
        "| 后端 | Mean±Std (ms) | Median (ms) | P95 (ms) | Pipe (ms) | FPS | 加速比 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["latency_benchmark"]:
        lines.append(
            f"| {r['backend']} | {r['mean_ms']:.3f}±{r['std_ms']:.3f} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} | {r['pipe_ms']:.3f} | {r['fps_pipe']} | {r['speedup_vs_torch_fp32']:.2f}x |"
        )
    lines.extend([
        "",
        "## 2. 数据集精度与 `<16px` / FN 对齐评估",
        "| 后端 | mAP@0.5 | mAP@0.5:0.95 | P / R | `<16px` 召回 | TP / FP / FN | ΔmAP50 (%p) | Δ`<16px` (%p) | ΔFN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in payload["eval_parity"]:
        lines.append(
            f"| {r['backend']} | {r['map50']*100:.2f}% | {r['map']*100:.2f}% | {r['precision']*100:.2f} / {r['recall']*100:.2f} | "
            f"{r['tiny_recall']*100:.2f}% | {r['tp_at_conf']} / {r['fp_at_conf']} / {r['fn_at_conf']} | "
            f"{r['delta_map50_pct']:+.2f} | {r['delta_tiny_pct']:+.2f} | {r['delta_fn']:+d} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    analyze_export(parse_args())


if __name__ == "__main__":
    main()
