"""检测头归因分析：统计识别目标与不同尺度目标来自哪一层检测头（P3 / P4 / P5）。

支持对已训练好的 checkpoint 直接在 val / test 集上运行，无需重新训练：
1. 联合 NMS 获胜框来源统计：按目标等效边长 sqrt(w*h) 分桶，统计每个头（P3/P4/P5）贡献的 TP / FP 与召回率；
2. 单头独立评估与留一去头（如去掉 P5 只留 P3+P4）推理消融：输出 mAP@0.5、mAP@0.5:0.95 与小目标召回率；
3. 可视化输出：按检测头分色标注框（[P3]/[P4]/[P5]）与归因柱状汇总图。

用法（在仓库根目录执行）：
    python experiments/detection/project2_2612/analyze_heads.py \\
        experiments/detection/project2_2612/runs/YOLO11_official/<run-name> --split test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Sequence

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.models.detection.YOLO.box import xywh2xyxy  # noqa: E402
from src.models.detection.YOLO.metrics import process_batch  # noqa: E402
from src.models.detection.YOLO.postprocess import non_max_suppression_with_indices  # noqa: E402
from src.models.detection.YOLO.yolo11_common import PSABlockLegacy  # noqa: E402
from trainer import build_model, resolve_device  # noqa: E402
from trainer.config import ROOT as REPO_ROOT  # noqa: E402
from trainer.data import YoloDetDataset, collate_fn, load_dataset_meta  # noqa: E402
from trainer.evaluator import summarize_stats  # noqa: E402

HEAD_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (0, 0, 255),      # P3: red
    (255, 160, 0),    # P4: blue-cyan
    (220, 0, 220),    # P5: magenta
    (0, 180, 255),    # extra head: orange-yellow
)
GT_COLOR_BGR = (0, 200, 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="训练 run 目录，需包含 config.yaml 与 checkpoints/")
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--data-dir", type=Path, default=None, help="覆盖 config.yaml 中的 dataset.data_dir")
    parser.add_argument("--conf", type=float, default=0.25, help="实际检出归因与小目标召回统计置信度阈值")
    parser.add_argument("--eval-conf", type=float, default=0.001, help="计算 mAP 指标的 NMS 置信度阈值")
    parser.add_argument("--iou", type=float, default=0.6, help="NMS IoU 阈值")
    parser.add_argument("--match-iou", type=float, default=0.5, help="归因统计中判定 TP 命中的 GT-Pred IoU 阈值")
    parser.add_argument("--max-det", type=int, default=300, help="单张图最大保留检测数")
    parser.add_argument("--tiny-thres", type=float, default=16.0, help="极小目标等效边长阈值 sqrt(w*h) < tiny")
    parser.add_argument("--small-thres", type=float, default=32.0, help="小目标等效边长阈值 sqrt(w*h) < small")
    parser.add_argument("--medium-thres", type=float, default=96.0, help="中目标等效边长上限阈值 sqrt(w*h) < medium")
    parser.add_argument("--max-images", type=int, default=0, help="最多分析多少张图（0 表示分析全部 split 图片）")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None, help="默认沿用配置；CUDA 不可用时回退 CPU")
    parser.add_argument("--visualize-num", type=int, default=20, help="保存多少张按检测头分色可视化图（0 关闭）")
    parser.add_argument("--vis-seed", type=int, default=42, help="可视化图片抽样随机种子")
    parser.add_argument("--fuse", action="store_true", help="若模型含 RepConv，推理前先融合为单分支")
    parser.add_argument("--output-dir", type=Path, default=None, help="默认写入 run_dir/head_analysis/<split>_<checkpoint>")
    return parser.parse_args()


def _load_config(path: Path) -> dict[str, Any]:
    import yaml

    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"配置格式错误: {path}")
    return cfg


def _resolve_data_dir(cfg: dict[str, Any], override: Path | None) -> Path:
    raw = override if override is not None else Path(cfg["dataset"]["data_dir"])
    return raw.expanduser().resolve() if raw.is_absolute() else (REPO_ROOT / raw).resolve()


def _maybe_adapt_legacy_c2psa(model: torch.nn.Module, state_dict: dict[str, Any]) -> bool:
    is_legacy = any(".psa1.attention." in k or ".psa2.attention." in k for k in state_dict)
    if not is_legacy:
        return False
    c2psa = getattr(getattr(model, "backbone", None), "stage5", [None] * 4)[3]
    if c2psa is not None and hasattr(c2psa, "psa1") and hasattr(c2psa, "psa2"):
        c1 = c2psa.cv1.block[0].in_channels
        c2psa.psa1 = PSABlockLegacy(c1 // 2)
        c2psa.psa2 = PSABlockLegacy(c1 // 2)
    return True


def _head_name_from_stride(idx: int, stride: float) -> str:
    s_int = int(round(stride))
    if s_int > 0:
        level = int(round(math.log2(s_int)))
        if (1 << level) == s_int:
            return f"P{level}"
    return f"H{idx}_s{s_int}"


def _extract_head_layout(
    model: torch.nn.Module,
    raw: Any,
    device: torch.device,
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    """根据 forward 返回的 raw 特征图与 Detect.stride 解析每个检测头在 pred 中的切片区间。"""
    if isinstance(raw, dict) and "feats" in raw:
        counts = [int(f.shape[2] * f.shape[3]) for f in raw["feats"]]
    elif isinstance(raw, (list, tuple)):
        counts = [int(y.shape[1] * y.shape[2] * y.shape[3]) for y in raw]
    else:
        raise TypeError(f"无法从模型输出解析检测头布局: {type(raw)}")

    stride_buf = getattr(getattr(model, "detect", None), "stride", None)
    strides = (
        [float(s) for s in stride_buf.tolist()]
        if stride_buf is not None and len(stride_buf) == len(counts)
        else [float(8 * (2**i)) for i in range(len(counts))]
    )

    heads: list[dict[str, Any]] = []
    head_id_chunks: list[torch.Tensor] = []
    offset = 0
    for idx, (count, stride) in enumerate(zip(counts, strides)):
        name = _head_name_from_stride(idx, stride)
        heads.append({
            "index": idx,
            "name": name,
            "stride": int(round(stride)),
            "start": offset,
            "end": offset + count,
            "num_preds": count,
        })
        head_id_chunks.append(torch.full((count,), idx, device=device, dtype=torch.long))
        offset += count
    return heads, torch.cat(head_id_chunks, dim=0)


def _match_detections_to_gt(
    det_xyxy: torch.Tensor,
    det_cls: torch.Tensor,
    gt_xyxy: torch.Tensor,
    gt_cls: torch.Tensor,
    iou_thres: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """单 IoU 阈值下的一对一贪心匹配，返回 (matched_gt_of_det, matched_det_of_gt)。"""
    n_det = int(det_xyxy.shape[0])
    n_gt = int(gt_xyxy.shape[0])
    matched_gt = np.full(n_det, -1, dtype=np.int64)
    matched_det = np.full(n_gt, -1, dtype=np.int64)
    if n_det == 0 or n_gt == 0:
        return matched_gt, matched_det

    iou = box_iou(gt_xyxy, det_xyxy)
    cls_ok = gt_cls[:, None] == det_cls[None]
    hits = torch.where((iou >= iou_thres) & cls_ok)
    if hits[0].shape[0] == 0:
        return matched_gt, matched_det

    ious = iou[hits[0], hits[1]].cpu().numpy()
    order = ious.argsort()[::-1]
    gi_arr = hits[0].cpu().numpy()[order]
    di_arr = hits[1].cpu().numpy()[order]
    for gi, di in zip(gi_arr.tolist(), di_arr.tolist()):
        if matched_det[gi] == -1 and matched_gt[di] == -1:
            matched_det[gi] = di
            matched_gt[di] = gi
    return matched_gt, matched_det


def _equiv_sides(boxes_xyxy: torch.Tensor) -> torch.Tensor:
    if boxes_xyxy.shape[0] == 0:
        return boxes_xyxy.new_zeros((0,))
    wh = (boxes_xyxy[:, 2:4] - boxes_xyxy[:, 0:2]).clamp(min=0)
    return (wh[:, 0] * wh[:, 1]).sqrt()


def _bucket_definitions(
    tiny_thres: float,
    small_thres: float,
    medium_thres: float,
) -> tuple[tuple[str, str], ...]:
    return (
        ("all", "all"),
        ("tiny", f"tiny (<{tiny_thres:g}px)"),
        ("small_16_32", f"small_mid ({tiny_thres:g}-{small_thres:g}px)"),
        ("small", f"small (<{small_thres:g}px)"),
        ("medium", f"medium ({small_thres:g}-{medium_thres:g}px)"),
        ("large", f"large (>={medium_thres:g}px)"),
    )


def _bucket_masks(
    boxes_xyxy: torch.Tensor,
    tiny_thres: float,
    small_thres: float,
    medium_thres: float,
) -> dict[str, np.ndarray]:
    sides = _equiv_sides(boxes_xyxy).cpu().numpy()
    return {
        "all": np.ones(sides.shape[0], dtype=bool),
        "tiny": sides < tiny_thres,
        "small_16_32": (sides >= tiny_thres) & (sides < small_thres),
        "small": sides < small_thres,
        "medium": (sides >= small_thres) & (sides < medium_thres),
        "large": sides >= medium_thres,
    }


def _build_subsets(heads: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    all_idx = [h["index"] for h in heads]
    all_label = "+".join(h["name"] for h in heads)
    subsets: list[dict[str, Any]] = [
        {"key": "all", "label": f"All ({all_label})", "head_indices": all_idx}
    ]
    for h in heads:
        subsets.append({
            "key": f"only_{h['name']}",
            "label": f"Only {h['name']}",
            "head_indices": [h["index"]],
        })
    if len(heads) >= 2:
        for h in heads:
            kept = [other for other in heads if other["index"] != h["index"]]
            kept_label = "+".join(other["name"] for other in kept)
            subsets.append({
                "key": f"drop_{h['name']}",
                "label": f"Drop {h['name']} ({kept_label})",
                "head_indices": [other["index"] for other in kept],
            })
    return subsets


def _subset_slices(
    pred: torch.Tensor,
    heads: Sequence[dict[str, Any]],
    head_indices: Sequence[int],
) -> torch.Tensor:
    if len(head_indices) == len(heads):
        return pred
    chunks = [pred[:, heads[idx]["start"]: heads[idx]["end"], :] for idx in head_indices]
    return torch.cat(chunks, dim=1)


def _render_head_image(
    image_bgr: np.ndarray,
    gt_xyxy: np.ndarray,
    det_xyxy: np.ndarray,
    det_conf: np.ndarray,
    det_cls: np.ndarray,
    det_head_idx: np.ndarray,
    names: Sequence[str],
    head_names: Sequence[str],
) -> np.ndarray:
    canvas = image_bgr.copy()
    for x1, y1, x2, y2 in gt_xyxy:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), GT_COLOR_BGR, 2)

    counts = {name: 0 for name in head_names}
    for (x1, y1, x2, y2), conf, cls_id, h_idx in zip(det_xyxy, det_conf, det_cls, det_head_idx):
        h_name = head_names[int(h_idx)]
        counts[h_name] += 1
        color = HEAD_COLORS_BGR[int(h_idx) % len(HEAD_COLORS_BGR)]
        cls_name = names[int(cls_id)] if int(cls_id) < len(names) else str(int(cls_id))
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(
            canvas,
            f"[{h_name}] {cls_name} {conf:.2f}",
            (int(x1), max(int(y1) - 4, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    legend_parts = [f"GT:{len(gt_xyxy)}"] + [f"{name}:{counts[name]}" for name in head_names]
    cv2.rectangle(canvas, (4, 4), (4 + 280, 28), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        " | ".join(legend_parts),
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _plot_head_summary(
    scale_rows: Sequence[dict[str, Any]],
    subset_rows: Sequence[dict[str, Any]],
    head_names: Sequence[str],
    save_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)

    # 左图：各 GT 尺度分桶下的检测头归因堆叠柱状图
    ax_left = axes[0]
    plot_buckets = [r for r in scale_rows if r["bucket"] != "all" and r["gt_count"] > 0] or list(scale_rows)
    x = np.arange(len(plot_buckets))
    labels = [r["bucket_label"] for r in plot_buckets]
    bottom = np.zeros(len(plot_buckets), dtype=np.float64)
    head_plot_colors = ["#d62728", "#1f77b4", "#9467bd", "#ff7f0e"]
    for idx, h_name in enumerate(head_names):
        vals = np.array([r[f"tp_{h_name}"] for r in plot_buckets], dtype=np.float64)
        ax_left.bar(x, vals, bottom=bottom, label=f"{h_name} TP", color=head_plot_colors[idx % len(head_plot_colors)])
        bottom += vals
    fn_vals = np.array([r["fn_count"] for r in plot_buckets], dtype=np.float64)
    ax_left.bar(x, fn_vals, bottom=bottom, label="Missed (FN)", color="#b0b0b0")
    ax_left.set_xticks(x)
    ax_left.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax_left.set_ylabel("GT Count")
    ax_left.set_title("GT Outcomes by Head & Object Scale")
    ax_left.legend(fontsize=8)
    ax_left.grid(axis="y", alpha=0.3)

    # 右图：各检测头组合的 mAP@0.5 与小目标召回率
    ax_right = axes[1]
    sx = np.arange(len(subset_rows))
    width = 0.36
    map50_vals = [r["map50"] for r in subset_rows]
    small_rec_vals = [r["small_recall_at_conf"] for r in subset_rows]
    ax_right.bar(sx - width / 2, map50_vals, width, label="mAP@0.5", color="#2ca02c")
    ax_right.bar(sx + width / 2, small_rec_vals, width, label="Small Recall @conf", color="#ff7f0e")
    ax_right.set_xticks(sx)
    ax_right.set_xticklabels([r["label"] for r in subset_rows], rotation=22, ha="right", fontsize=8)
    ax_right.set_ylim(0, 1.05)
    ax_right.set_ylabel("Score")
    ax_right.set_title("Single-Head & Drop-One Ablation (No Retrain)")
    ax_right.legend(fontsize=8)
    ax_right.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def _print_summary_tables(
    head_names: Sequence[str],
    scale_rows: Sequence[dict[str, Any]],
    subset_rows: Sequence[dict[str, Any]],
    conf_thres: float,
) -> None:
    print(f"\n[1] 联合 NMS 检出来源统计 (conf>={conf_thres:g}):")
    head_cols = " | ".join(f"{name:>12s}" for name in head_names)
    print(f"{'尺度分桶':24s} | {'GT':>5s} | {'TP':>5s} | {'Recall':>7s} | {head_cols} | {'FN':>5s}")
    print("-" * (58 + 15 * len(head_names)))
    for row in scale_rows:
        tp_cells = " | ".join(
            f"{row[f'tp_{name}']:4d}({row[f'tp_share_{name}']*100:4.1f}%)"
            for name in head_names
        )
        print(
            f"{row['bucket_label']:24s} | {row['gt_count']:5d} | {row['tp_total']:5d} | "
            f"{row['recall']*100:6.2f}% | {tp_cells} | {row['fn_count']:5d}"
        )

    print("\n[2] 单头独立推理 & 去头消融（不重训直接推理）:")
    print(f"{'头组合':24s} | {'mAP@0.5':>8s} | {'mAP@0.5:0.95':>12s} | {'Recall@conf':>11s} | {'SmallRec@conf':>13s} | {'TinyRec@conf':>12s}")
    print("-" * 94)
    for row in subset_rows:
        print(
            f"{row['label']:24s} | {row['map50']:8.4f} | {row['map']:12.4f} | "
            f"{row['recall_at_conf']*100:10.2f}% | {row['small_recall_at_conf']*100:12.2f}% | "
            f"{row['tiny_recall_at_conf']*100:11.2f}%"
        )


def analyze(args: argparse.Namespace) -> Path:
    run_dir = args.run_dir.expanduser().resolve()
    config_path = run_dir / "config.yaml"
    ckpt_path = run_dir / "checkpoints" / f"{args.checkpoint}.pth"
    if not config_path.is_file():
        raise FileNotFoundError(f"run 配置不存在: {config_path}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")

    cfg = _load_config(config_path)
    requested_device = args.device or cfg.get("test", {}).get("device") or cfg.get("train", {}).get("device")
    device = resolve_device(requested_device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    nc = int(ckpt.get("nc", cfg.get("dataset", {}).get("nc", 1)))
    names = list(ckpt.get("names", ["object"]))
    img_size = int(ckpt.get("img_size", cfg["dataset"]["image_size"]))

    model = build_model(cfg, nc)
    _maybe_adapt_legacy_c2psa(model, ckpt["model"])
    model.load_state_dict(ckpt["model"])
    if args.fuse:
        from src.models.detection.YOLO.yolo11_common import fuse_repconv

        fuse_repconv(model)
    model.to(device).eval()

    data_dir = _resolve_data_dir(cfg, args.data_dir)
    load_dataset_meta(data_dir)
    img_dir = data_dir / "images" / args.split
    label_dir = data_dir / "labels" / args.split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"split={args.split} 图片目录不存在: {img_dir}")

    full_ds = YoloDetDataset(img_dir, label_dir, img_size, train=False)
    total_available = len(full_ds)
    if args.max_images > 0 and args.max_images < total_available:
        indices = sorted(random.Random(int(args.vis_seed)).sample(range(total_available), args.max_images))
        ds: Any = Subset(full_ds, indices)
    else:
        indices = list(range(total_available))
        ds = full_ds

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )

    vis_count = min(max(0, args.visualize_num), len(indices))
    vis_sample_positions = set(random.Random(int(args.vis_seed)).sample(range(len(indices)), vis_count)) if vis_count > 0 else set()

    out_dir = args.output_dir or (run_dir / "head_analysis" / f"{args.split}_{args.checkpoint}")
    out_dir = out_dir.expanduser().resolve()
    vis_dir = out_dir / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    if vis_count > 0:
        vis_dir.mkdir(parents=True, exist_ok=True)
        for stale in vis_dir.glob("*.png"):
            stale.unlink()

    bucket_defs = _bucket_definitions(args.tiny_thres, args.small_thres, args.medium_thres)
    bucket_keys = [k for k, _ in bucket_defs]
    bucket_labels = dict(bucket_defs)

    heads: list[dict[str, Any]] | None = None
    head_id_map: torch.Tensor | None = None
    head_names: list[str] = []
    subsets: list[dict[str, Any]] = []

    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    subset_eval_stats: dict[str, list[tuple[np.ndarray, ...]]] = {}
    subset_conf_counters: dict[str, dict[str, int]] = {}
    scale_counters: dict[str, dict[str, Any]] = {}
    fp_by_head: dict[str, int] = {}

    sample_pos_cursor = 0
    with torch.inference_mode():
        for imgs, targets in loader:
            imgs_dev = imgs.to(device, non_blocking=True).float() / 255.0
            targets_dev = targets.to(device)
            pred, raw = model(imgs_dev)
            pred_f = pred.float()

            if heads is None:
                heads, head_id_map = _extract_head_layout(model, raw, device)
                head_names = [h["name"] for h in heads]
                subsets = _build_subsets(heads)
                subset_eval_stats = {sub["key"]: [] for sub in subsets}
                subset_conf_counters = {
                    sub["key"]: {
                        "gt_all": 0, "tp_all": 0, "fp_all": 0,
                        "gt_small": 0, "tp_small": 0,
                        "gt_tiny": 0, "tp_tiny": 0,
                    }
                    for sub in subsets
                }
                scale_counters = {
                    bk: {
                        "gt_count": 0,
                        "tp_total": 0,
                        "fn_count": 0,
                        "fp_total": 0,
                        "tp_by_head": {hn: 0 for hn in head_names},
                        "fp_by_head": {hn: 0 for hn in head_names},
                    }
                    for bk in bucket_keys
                }
                fp_by_head = {hn: 0 for hn in head_names}

            assert head_id_map is not None
            joint_dets = non_max_suppression_with_indices(
                pred_f, conf_thres=args.conf, iou_thres=args.iou, max_det=args.max_det
            )

            # 1) 联合 NMS 下，逐图逐目标归因到具体检测头 + 分头着色可视化
            for bi, (det, orig_idx) in enumerate(joint_dets):
                det_heads = head_id_map[orig_idx]
                labels = targets_dev[targets_dev[:, 0] == bi]
                gt_cls = labels[:, 1]
                gt_xyxy = xywh2xyxy(labels[:, 2:6]) * img_size
                matched_gt, matched_det = _match_detections_to_gt(
                    det[:, :4], det[:, 5], gt_xyxy, gt_cls, iou_thres=args.match_iou
                )

                gt_masks = _bucket_masks(gt_xyxy, args.tiny_thres, args.small_thres, args.medium_thres)
                det_masks = _bucket_masks(det[:, :4], args.tiny_thres, args.small_thres, args.medium_thres)
                det_heads_np = det_heads.cpu().numpy()

                for bk in bucket_keys:
                    g_mask = gt_masks[bk]
                    scale_counters[bk]["gt_count"] += int(g_mask.sum())
                    for gi in np.where(g_mask)[0].tolist():
                        di = int(matched_det[gi])
                        if di >= 0:
                            scale_counters[bk]["tp_total"] += 1
                            h_name = head_names[int(det_heads_np[di])]
                            scale_counters[bk]["tp_by_head"][h_name] += 1
                        else:
                            scale_counters[bk]["fn_count"] += 1

                    d_mask = det_masks[bk]
                    for di in np.where(d_mask & (matched_gt == -1))[0].tolist():
                        h_name = head_names[int(det_heads_np[di])]
                        scale_counters[bk]["fp_total"] += 1
                        scale_counters[bk]["fp_by_head"][h_name] += 1

                for di in np.where(matched_gt == -1)[0].tolist():
                    fp_by_head[head_names[int(det_heads_np[di])]] += 1

                if sample_pos_cursor in vis_sample_positions:
                    orig_ds_idx = indices[sample_pos_cursor]
                    img_rgb = imgs[bi].permute(1, 2, 0).numpy()
                    img_bgr = cv2.cvtColor(np.ascontiguousarray(img_rgb), cv2.COLOR_RGB2BGR)
                    canvas = _render_head_image(
                        img_bgr,
                        gt_xyxy.cpu().numpy(),
                        det[:, :4].cpu().numpy(),
                        det[:, 4].cpu().numpy(),
                        det[:, 5].cpu().numpy(),
                        det_heads_np,
                        names,
                        head_names,
                    )
                    cv2.imwrite(str(vis_dir / f"{full_ds.paths[orig_ds_idx].stem}.png"), canvas)

                sample_pos_cursor += 1

            # 2) 各头组合子集：eval_conf 算 mAP，conf 算实际召回率
            for sub in subsets:
                sub_pred = _subset_slices(pred_f, heads, sub["head_indices"])
                sub_eval_dets = non_max_suppression_with_indices(
                    sub_pred, conf_thres=args.eval_conf, iou_thres=args.iou, max_det=args.max_det
                )
                sub_conf_dets = (
                    joint_dets
                    if sub["key"] == "all"
                    else non_max_suppression_with_indices(
                        sub_pred, conf_thres=args.conf, iou_thres=args.iou, max_det=args.max_det
                    )
                )
                for bi in range(imgs.shape[0]):
                    labels = targets_dev[targets_dev[:, 0] == bi]
                    gt_cls = labels[:, 1]
                    gt_xyxy = xywh2xyxy(labels[:, 2:6]) * img_size

                    det_eval, _ = sub_eval_dets[bi]
                    correct = process_batch(det_eval, gt_xyxy, gt_cls, iouv)
                    subset_eval_stats[sub["key"]].append((
                        correct.cpu().numpy(),
                        det_eval[:, 4].cpu().numpy(),
                        det_eval[:, 5].cpu().numpy(),
                        gt_cls.cpu().numpy(),
                    ))

                    det_conf, _ = sub_conf_dets[bi]
                    m_gt, m_det = _match_detections_to_gt(
                        det_conf[:, :4], det_conf[:, 5], gt_xyxy, gt_cls, iou_thres=args.match_iou
                    )
                    g_masks = _bucket_masks(gt_xyxy, args.tiny_thres, args.small_thres, args.medium_thres)
                    c = subset_conf_counters[sub["key"]]
                    c["gt_all"] += int(g_masks["all"].sum())
                    c["tp_all"] += int((m_det >= 0).sum())
                    c["fp_all"] += int((m_gt == -1).sum())
                    c["gt_small"] += int(g_masks["small"].sum())
                    c["tp_small"] += int((m_det[g_masks["small"]] >= 0).sum())
                    c["gt_tiny"] += int(g_masks["tiny"].sum())
                    c["tp_tiny"] += int((m_det[g_masks["tiny"]] >= 0).sum())

    assert heads is not None
    scale_rows: list[dict[str, Any]] = []
    for bk in bucket_keys:
        sc = scale_counters[bk]
        gt_n = sc["gt_count"]
        tp_n = sc["tp_total"]
        row: dict[str, Any] = {
            "bucket": bk,
            "bucket_label": bucket_labels[bk],
            "gt_count": gt_n,
            "tp_total": tp_n,
            "fn_count": sc["fn_count"],
            "fp_total": sc["fp_total"],
            "recall": (tp_n / gt_n) if gt_n > 0 else 0.0,
        }
        for hn in head_names:
            tp_h = sc["tp_by_head"][hn]
            fp_h = sc["fp_by_head"][hn]
            row[f"tp_{hn}"] = tp_h
            row[f"tp_share_{hn}"] = (tp_h / tp_n) if tp_n > 0 else 0.0
            row[f"gt_recall_from_{hn}"] = (tp_h / gt_n) if gt_n > 0 else 0.0
            row[f"fp_{hn}"] = fp_h
        scale_rows.append(row)

    subset_rows: list[dict[str, Any]] = []
    for sub in subsets:
        key = sub["key"]
        m = summarize_stats(subset_eval_stats[key], names, with_curves=False)
        c = subset_conf_counters[key]
        subset_rows.append({
            "subset": key,
            "label": sub["label"],
            "heads": [head_names[i] for i in sub["head_indices"]],
            "map50": m["map50"],
            "map": m["map"],
            "precision_eval": m["precision"],
            "recall_eval": m["recall"],
            "tp_at_conf": c["tp_all"],
            "fp_at_conf": c["fp_all"],
            "precision_at_conf": (c["tp_all"] / (c["tp_all"] + c["fp_all"])) if (c["tp_all"] + c["fp_all"]) > 0 else 0.0,
            "recall_at_conf": (c["tp_all"] / c["gt_all"]) if c["gt_all"] > 0 else 0.0,
            "small_gt_count": c["gt_small"],
            "small_tp_at_conf": c["tp_small"],
            "small_recall_at_conf": (c["tp_small"] / c["gt_small"]) if c["gt_small"] > 0 else 0.0,
            "tiny_gt_count": c["gt_tiny"],
            "tiny_tp_at_conf": c["tp_tiny"],
            "tiny_recall_at_conf": (c["tp_tiny"] / c["gt_tiny"]) if c["gt_tiny"] > 0 else 0.0,
        })

    # 写出 CSV 与 JSON 报告
    scale_csv_fields = ["bucket", "bucket_label", "gt_count", "tp_total", "fn_count", "fp_total", "recall"]
    for hn in head_names:
        scale_csv_fields.extend([f"tp_{hn}", f"tp_share_{hn}", f"gt_recall_from_{hn}", f"fp_{hn}"])
    with (out_dir / "joint_head_by_scale.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=scale_csv_fields)
        writer.writeheader()
        writer.writerows(scale_rows)

    subset_csv_fields = [
        "subset", "label", "map50", "map", "precision_eval", "recall_eval",
        "tp_at_conf", "fp_at_conf", "precision_at_conf", "recall_at_conf",
        "small_gt_count", "small_tp_at_conf", "small_recall_at_conf",
        "tiny_gt_count", "tiny_tp_at_conf", "tiny_recall_at_conf",
    ]
    with (out_dir / "head_subset_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=subset_csv_fields)
        writer.writeheader()
        for row in subset_rows:
            writer.writerow({k: row[k] for k in subset_csv_fields})

    plot_path = _plot_head_summary(scale_rows, subset_rows, head_names, out_dir / "head_attribution_summary.png")
    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt_path),
        "model": cfg.get("model", {}).get("display_name"),
        "split": args.split,
        "num_images": len(indices),
        "image_size": img_size,
        "conf_thres": args.conf,
        "eval_conf_thres": args.eval_conf,
        "nms_iou_thres": args.iou,
        "match_iou_thres": args.match_iou,
        "scale_thresholds_px": {
            "tiny": args.tiny_thres,
            "small": args.small_thres,
            "medium": args.medium_thres,
        },
        "heads": heads,
        "fp_by_head_at_conf": fp_by_head,
        "joint_attribution_by_scale": scale_rows,
        "subset_ablation": subset_rows,
        "summary_plot": str(plot_path),
        "visualizations_dir": str(vis_dir) if vis_count > 0 else None,
    }
    (out_dir / "head_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    _print_summary_tables(head_names, scale_rows, subset_rows, args.conf)
    print(f"\n检测头归因报告: {out_dir}")
    return out_dir


def analyze_run(
    run_dir: Path,
    *,
    device: torch.device | str | None = None,
    checkpoint: str = "best",
    split: str = "test",
    data_dir: Path | None = None,
    conf: float = 0.25,
    eval_conf: float = 0.001,
    iou: float = 0.6,
    match_iou: float = 0.5,
    max_det: int = 300,
    tiny_thres: float = 16.0,
    small_thres: float = 32.0,
    medium_thres: float = 96.0,
    max_images: int = 0,
    batch_size: int = 8,
    num_workers: int = 0,
    visualize_num: int = 20,
    vis_seed: int = 42,
    fuse: bool = True,
) -> Path:
    """Convenience entry point used by ``train.py``."""
    return analyze(argparse.Namespace(
        run_dir=Path(run_dir),
        checkpoint=checkpoint,
        split=split,
        data_dir=data_dir,
        conf=conf,
        eval_conf=eval_conf,
        iou=iou,
        match_iou=match_iou,
        max_det=max_det,
        tiny_thres=tiny_thres,
        small_thres=small_thres,
        medium_thres=medium_thres,
        max_images=max_images,
        batch_size=batch_size,
        num_workers=num_workers,
        device=str(device) if device is not None else None,
        visualize_num=visualize_num,
        vis_seed=vis_seed,
        fuse=fuse,
        output_dir=None,
    ))


def main() -> None:
    analyze(parse_args())


if __name__ == "__main__":
    main()
