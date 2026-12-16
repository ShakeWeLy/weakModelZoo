"""漏检 (FN) 精细归因与样例图导出：定位漏检源于 cls 分数偏低、框定位偏移还是完全无响应。

用法（在仓库根目录执行）：
    python experiments/detection/project2_2612/analyze_fn.py \
        experiments/detection/project2_2612/runs/YOLO11_official_p2_lite5/<run-name> --split test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from analyze_heads import (  # noqa: E402
    _bucket_definitions,
    _equiv_sides,
    _load_config,
    _match_detections_to_gt,
    _maybe_adapt_legacy_c2psa,
    _resolve_data_dir,
)
from src.analysis.features import spatial_statistics  # noqa: E402
from src.models.detection.YOLO.box import xywh2xyxy  # noqa: E402
from src.models.detection.YOLO.postprocess import non_max_suppression  # noqa: E402
from src.models.detection.YOLO.yolo11_common import fuse_repconv  # noqa: E402
from trainer import build_model, resolve_device  # noqa: E402
from trainer.data import YoloDetDataset, collate_fn, load_dataset_meta  # noqa: E402

CAUSES: tuple[tuple[str, str], ...] = (
    ("nms_conflict", "NMS/match lost (raw>=conf & IoU>=0.5)"),
    ("cls_low", "cls low (IoU>=0.5 at low conf)"),
    ("box_offset", "box offset (conf>=thres, 0.1<=IoU<0.5)"),
    ("weak_both", "weak cls & box (low conf, 0.1<=IoU<0.5)"),
    ("no_response", "no response (max IoU<0.1)"),
)
CAUSE_KEYS = tuple(k for k, _ in CAUSES)
CAUSE_LABELS = dict(CAUSES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="训练 run 目录，需包含 config.yaml 与 checkpoints/")
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--data-dir", type=Path, default=None, help="覆盖 config.yaml 中的 dataset.data_dir")
    parser.add_argument("--conf", type=float, default=0.25, help="工作置信度阈值（低于该阈值未匹配即为 FN）")
    parser.add_argument("--low-conf", type=float, default=0.001, help="低置信度探测阈值")
    parser.add_argument("--iou", type=float, default=0.6, help="NMS IoU 阈值")
    parser.add_argument("--match-iou", type=float, default=0.5, help="判定命中的 GT-Pred IoU 阈值")
    parser.add_argument("--near-iou", type=float, default=0.1, help="判定存在定位偏移候选的最低 IoU 阈值")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--tiny-thres", type=float, default=16.0)
    parser.add_argument("--small-thres", type=float, default=32.0)
    parser.add_argument("--medium-thres", type=float, default=96.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--crop-size", type=int, default=128, help="拼图每个 FN 样例裁剪窗口边长（像素）")
    parser.add_argument("--max-gallery-per-cause", type=int, default=16, help="每种死因最多导出多少张样例到拼图（0 关闭）")
    parser.add_argument("--no-heatmaps", action="store_true", help="跳过 FN 样本局部 P2 特征能量与分类响应三联热图导出")
    parser.add_argument("--fuse", action="store_true", help="若模型含 RepConv，推理前先融合为单分支")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def _seq_prefix(stem: str) -> str:
    m = re.match(r"^(\d{2})\d+$", stem)
    if m:
        return f"seq_{m.group(1)}"
    parts = stem.split("_")
    return parts[0] if len(parts) > 1 else "other"


def _scale_bucket(side: float, tiny_t: float, small_t: float, med_t: float) -> str:
    if side < tiny_t:
        return "tiny"
    if side < small_t:
        return "small_16_32"
    if side < med_t:
        return "medium"
    return "large"


def _classify_fn_gt(
    gt_box: torch.Tensor,
    gt_cls_id: int,
    det_high: torch.Tensor,
    det_low: torch.Tensor,
    raw_xyxy: torch.Tensor,
    raw_scores: torch.Tensor,
    *,
    conf_thres: float,
    match_iou: float,
    near_iou: float,
) -> dict[str, Any]:
    gt_2d = gt_box.unsqueeze(0)

    # 1) pre-NMS raw anchor stats for this GT's class
    cls_scores = raw_scores[:, gt_cls_id]
    raw_ious = box_iou(gt_2d, raw_xyxy).squeeze(0)
    raw_max_iou = float(raw_ious.max().item()) if raw_ious.numel() else 0.0
    raw_best_idx = int(raw_ious.argmax().item()) if raw_ious.numel() else -1
    raw_best_iou_conf = float(cls_scores[raw_best_idx].item()) if raw_best_idx >= 0 else 0.0
    high_raw_mask = cls_scores >= conf_thres
    raw_max_iou_at_conf = float(raw_ious[high_raw_mask].max().item()) if high_raw_mask.any() else 0.0
    raw_hit_mask = raw_ious >= match_iou
    raw_best_hit_conf = float(cls_scores[raw_hit_mask].max().item()) if raw_hit_mask.any() else 0.0

    # 2) post-NMS @ conf_thres stats
    high_same = det_high[det_high[:, 5].long() == gt_cls_id]
    high_max_iou = 0.0
    high_best_conf = 0.0
    high_best_box: list[float] | None = None
    if high_same.shape[0] > 0:
        h_ious = box_iou(gt_2d, high_same[:, :4]).squeeze(0)
        h_idx = int(h_ious.argmax().item())
        high_max_iou = float(h_ious[h_idx].item())
        high_best_conf = float(high_same[h_idx, 4].item())
        high_best_box = [float(v) for v in high_same[h_idx, :4].tolist()]

    # 3) post-NMS @ low_conf stats
    low_same = det_low[det_low[:, 5].long() == gt_cls_id]
    low_max_iou = 0.0
    low_best_iou_conf = 0.0
    low_best_hit_conf = 0.0
    low_best_hit_iou = 0.0
    low_best_box: list[float] | None = None
    if low_same.shape[0] > 0:
        l_ious = box_iou(gt_2d, low_same[:, :4]).squeeze(0)
        l_idx = int(l_ious.argmax().item())
        low_max_iou = float(l_ious[l_idx].item())
        low_best_iou_conf = float(low_same[l_idx, 4].item())
        low_best_box = [float(v) for v in low_same[l_idx, :4].tolist()]
        l_hits = torch.where(l_ious >= match_iou)[0]
        if l_hits.numel() > 0:
            best_hit_sub = int(low_same[l_hits, 4].argmax().item())
            hit_i = int(l_hits[best_hit_sub].item())
            low_best_hit_conf = float(low_same[hit_i, 4].item())
            low_best_hit_iou = float(l_ious[hit_i].item())
            low_best_box = [float(v) for v in low_same[hit_i, :4].tolist()]

    # 4) mutually exclusive root cause
    if raw_max_iou_at_conf >= match_iou:
        cause = "nms_conflict"
    elif low_max_iou >= match_iou:
        cause = "cls_low"
    elif high_max_iou >= near_iou:
        cause = "box_offset"
    elif low_max_iou >= near_iou:
        cause = "weak_both"
    else:
        cause = "no_response"

    cand_box = high_best_box if cause == "box_offset" and high_best_box is not None else low_best_box
    cand_conf = high_best_conf if cause == "box_offset" else (low_best_hit_conf if low_best_hit_conf > 0 else low_best_iou_conf)
    cand_iou = high_max_iou if cause == "box_offset" else (low_best_hit_iou if low_best_hit_iou > 0 else low_max_iou)

    return {
        "cause": cause,
        "cand_box": cand_box,
        "cand_conf": cand_conf,
        "cand_iou": cand_iou,
        "high_max_iou": high_max_iou,
        "high_best_conf": high_best_conf,
        "low_max_iou": low_max_iou,
        "low_best_iou_conf": low_best_iou_conf,
        "low_best_hit_conf": low_best_hit_conf,
        "raw_max_iou": raw_max_iou,
        "raw_best_iou_conf": raw_best_iou_conf,
        "raw_max_iou_at_conf": raw_max_iou_at_conf,
        "raw_best_hit_conf": raw_best_hit_conf,
    }


def _extract_fn_patch(
    img_bgr: np.ndarray,
    gt_xyxy: Sequence[float],
    crop_size: int,
) -> tuple[np.ndarray, int, int]:
    h_img, w_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = gt_xyxy
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    half = crop_size // 2
    px1 = max(0, min(w_img - crop_size, int(round(cx)) - half))
    py1 = max(0, min(h_img - crop_size, int(round(cy)) - half))
    px2 = min(w_img, px1 + crop_size)
    py2 = min(h_img, py1 + crop_size)
    patch = img_bgr[py1:py2, px1:px2]
    if patch.shape[0] != crop_size or patch.shape[1] != crop_size:
        patch = cv2.copyMakeBorder(
            patch, 0, max(0, crop_size - patch.shape[0]), 0, max(0, crop_size - patch.shape[1]),
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
    return patch.copy(), px1, py1


def _extract_scalar_patch(
    full_map: np.ndarray,
    px1: int,
    py1: int,
    crop_size: int,
) -> np.ndarray:
    """Slice a scalar feature/score heatmap at exact pixel patch coords."""
    h_img, w_img = full_map.shape[:2]
    patch = full_map[py1:min(h_img, py1 + crop_size), px1:min(w_img, px1 + crop_size)]
    if patch.shape[0] != crop_size or patch.shape[1] != crop_size:
        patch = cv2.copyMakeBorder(
            patch,
            0,
            max(0, crop_size - patch.shape[0]),
            0,
            max(0, crop_size - patch.shape[1]),
            cv2.BORDER_CONSTANT,
            value=0.0,
        )
    return patch.copy()


def _build_fn_spatial_maps(
    raw: dict[str, Any],
    batch_indices: Sequence[int],
    img_size: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Compute highest-res feature RMS energy map & multi-head max cls prob map for FN images."""
    feats: list[torch.Tensor] | None = raw.get("feats")
    scores: torch.Tensor | None = raw.get("scores")
    if not feats or scores is None or not batch_indices:
        return {}

    idx_t = torch.tensor(list(batch_indices), device=scores.device, dtype=torch.long)
    fine_feat = feats[0][idx_t].float()
    h0, w0 = fine_feat.shape[-2:]
    feat_energy = spatial_statistics(fine_feat)["energy_map"]  # (K, H0, W0)

    head_sizes = [f.shape[-2] * f.shape[-1] for f in feats]
    probs_max_cls = scores[idx_t].float().sigmoid().amax(dim=1)  # (K, sum(H*W))
    prob_splits = torch.split(probs_max_cls, head_sizes, dim=-1)
    cls_map = None
    for feat_tensor, flat_prob in zip(feats, prob_splits):
        hk, wk = feat_tensor.shape[-2:]
        grid = flat_prob.view(-1, 1, hk, wk)
        if (hk, wk) != (h0, w0):
            grid = F.interpolate(grid, size=(h0, w0), mode="bilinear", align_corners=False)
        grid = grid.squeeze(1)
        cls_map = grid if cls_map is None else torch.maximum(cls_map, grid)

    assert cls_map is not None
    feat_np = feat_energy.detach().cpu().numpy()
    cls_np = cls_map.detach().cpu().numpy()
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for pos, bi in enumerate(batch_indices):
        f_full = cv2.resize(feat_np[pos], (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        c_full = cv2.resize(cls_np[pos], (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        out[bi] = (f_full, c_full)
    return out


def _gt_local_stats(
    feat_patch: np.ndarray,
    cls_patch: np.ndarray,
    gt_xyxy: Sequence[float],
    px1: int,
    py1: int,
    crop_size: int,
) -> tuple[float, float]:
    """Return GT-box P2 energy ratio over patch median and GT-box peak cls probability."""
    gx1 = max(0, min(crop_size - 1, int(math.floor(gt_xyxy[0] - px1)) - 1))
    gy1 = max(0, min(crop_size - 1, int(math.floor(gt_xyxy[1] - py1)) - 1))
    gx2 = max(gx1 + 1, min(crop_size, int(math.ceil(gt_xyxy[2] - px1)) + 1))
    gy2 = max(gy1 + 1, min(crop_size, int(math.ceil(gt_xyxy[3] - py1)) + 1))
    gt_feat_peak = float(feat_patch[gy1:gy2, gx1:gx2].max())
    bg_med = float(np.median(feat_patch))
    feat_ratio = gt_feat_peak / max(bg_med, 1e-6)
    cls_gt_peak = float(cls_patch[gy1:gy2, gx1:gx2].max())
    return feat_ratio, cls_gt_peak


def _render_heatmap_panel(
    rgb_zoom: np.ndarray,
    scalar_patch: np.ndarray,
    *,
    tile_size: int,
    lo: float | None = None,
    hi: float | None = None,
    tag: str,
    gt_rect: tuple[int, int, int, int],
) -> np.ndarray:
    heat = np.asarray(scalar_patch, dtype=np.float32)
    v_lo = float(np.percentile(heat, 1.0)) if lo is None else float(lo)
    v_hi = float(np.percentile(heat, 99.5)) if hi is None else float(hi)
    if v_hi - v_lo > 1e-8:
        norm = np.clip((heat - v_lo) / (v_hi - v_lo), 0.0, 1.0)
    else:
        norm = np.zeros_like(heat)
    heat_u8 = (norm * 255.0).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heat_bgr = cv2.resize(heat_bgr, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)
    overlay = cv2.addWeighted(rgb_zoom, 0.45, heat_bgr, 0.55, 0.0)
    gx1, gy1, gx2, gy2 = gt_rect
    cv2.rectangle(overlay, (gx1, gy1), (gx2, gy2), (245, 245, 245), 1)
    cv2.putText(overlay, tag, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return overlay


def _render_fn_tile(
    rec: dict[str, Any],
    *,
    crop_size: int,
    tile_size: int = 256,
) -> np.ndarray:
    patch, px1, py1 = rec["patch"], rec["patch_x1"], rec["patch_y1"]
    x1, y1, x2, y2 = rec["gt_xyxy"]
    zoom = cv2.resize(patch, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)
    scale_x = tile_size / crop_size
    scale_y = tile_size / crop_size

    # Draw GT (green)
    gx1 = int(round((x1 - px1) * scale_x))
    gy1 = int(round((y1 - py1) * scale_y))
    gx2 = int(round((x2 - px1) * scale_x))
    gy2 = int(round((y2 - py1) * scale_y))
    cv2.rectangle(zoom, (gx1, gy1), (gx2, gy2), (0, 220, 0), 2)

    # Draw best candidate box (cyan/orange) if IoU >= 0.05
    if rec["cand_box"] is not None and rec["cand_iou"] >= 0.05:
        cx1, cy1, cx2, cy2 = rec["cand_box"]
        bx1 = int(round((cx1 - px1) * scale_x))
        by1 = int(round((cy1 - py1) * scale_y))
        bx2 = int(round((cx2 - px1) * scale_x))
        by2 = int(round((cy2 - py1) * scale_y))
        cv2.rectangle(zoom, (bx1, by1), (bx2, by2), (255, 200, 0), 1)

    header = np.full((34, tile_size, 3), 24, dtype=np.uint8)
    line1 = f"{rec['stem']} | {rec['gt_w']:.0f}x{rec['gt_h']:.0f}px"
    line2 = f"{rec['cause']} c={rec['cand_conf']:.3f} iou={rec['cand_iou']:.2f}"
    cv2.putText(header, line1, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(header, line2, (4, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 220, 255), 1, cv2.LINE_AA)
    return np.vstack((header, zoom))


def _render_fn_heatmap_tile(
    rec: dict[str, Any],
    *,
    crop_size: int,
    conf_thres: float,
    panel_size: int = 192,
) -> np.ndarray | None:
    if rec.get("patch") is None or rec.get("feat_patch") is None or rec.get("cls_patch") is None:
        return None
    patch, px1, py1 = rec["patch"], rec["patch_x1"], rec["patch_y1"]
    x1, y1, x2, y2 = rec["gt_xyxy"]
    scale_x = panel_size / crop_size
    scale_y = panel_size / crop_size
    gx1 = int(round((x1 - px1) * scale_x))
    gy1 = int(round((y1 - py1) * scale_y))
    gx2 = int(round((x2 - px1) * scale_x))
    gy2 = int(round((y2 - py1) * scale_y))

    bg_zoom = cv2.resize(patch, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST)
    orig_panel = bg_zoom.copy()
    cv2.rectangle(orig_panel, (gx1, gy1), (gx2, gy2), (0, 220, 0), 2)
    if rec["cand_box"] is not None and rec["cand_iou"] >= 0.05:
        cx1, cy1, cx2, cy2 = rec["cand_box"]
        cv2.rectangle(
            orig_panel,
            (int(round((cx1 - px1) * scale_x)), int(round((cy1 - py1) * scale_y))),
            (int(round((cx2 - px1) * scale_x)), int(round((cy2 - py1) * scale_y))),
            (255, 200, 0),
            1,
        )
    cv2.putText(orig_panel, "Orig + GT/Pred", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    feat_patch = rec["feat_patch"]
    cls_patch = rec["cls_patch"]
    feat_panel = _render_heatmap_panel(
        bg_zoom,
        feat_patch,
        tile_size=panel_size,
        tag=f"P2 Feat r={rec['feat_gt_ratio']:.2f}x",
        gt_rect=(gx1, gy1, gx2, gy2),
    )
    cls_panel = _render_heatmap_panel(
        bg_zoom,
        cls_patch,
        tile_size=panel_size,
        lo=0.0,
        hi=max(float(conf_thres), 1e-4),
        tag=f"Cls [0,{conf_thres:.2f}] gt={rec['cls_gt_peak']:.3f}",
        gt_rect=(gx1, gy1, gx2, gy2),
    )

    sep = np.full((panel_size, 2, 3), 48, dtype=np.uint8)
    body = np.hstack((orig_panel, sep, feat_panel, sep, cls_panel))
    header = np.full((34, body.shape[1], 3), 24, dtype=np.uint8)
    line1 = f"{rec['stem']} | {rec['gt_w']:.0f}x{rec['gt_h']:.0f}px | {rec['cause']} (c={rec['cand_conf']:.3f}, iou={rec['cand_iou']:.2f})"
    line2 = (
        f"feat gt_ratio={rec['feat_gt_ratio']:.2f}x (patch_max={feat_patch.max():.2f}) | "
        f"cls gt_peak={rec['cls_gt_peak']:.3f} (patch_max={cls_patch.max():.3f})"
    )
    cv2.putText(header, line1, (6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(header, line2, (6, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 220, 255), 1, cv2.LINE_AA)
    return np.vstack((header, body))


def _save_heatmap_gallery(
    records: Sequence[dict[str, Any]],
    save_path: Path,
    *,
    crop_size: int,
    conf_thres: float,
    cols: int = 2,
) -> Path | None:
    tiles = [
        t
        for rec in records
        if (t := _render_fn_heatmap_tile(rec, crop_size=crop_size, conf_thres=conf_thres)) is not None
    ]
    if not tiles:
        return None
    th, tw = tiles[0].shape[:2]
    rows = math.ceil(len(tiles) / cols)
    grid = np.full((rows * th, cols * tw + (cols - 1) * 4, 3), 36, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = c * (tw + 4)
        grid[r * th:(r + 1) * th, x0:x0 + tw] = tile
    cv2.imwrite(str(save_path), grid)
    return save_path


def _save_gallery(
    records: Sequence[dict[str, Any]],
    save_path: Path,
    *,
    crop_size: int,
    cols: int = 4,
) -> Path | None:
    tiles = [_render_fn_tile(rec, crop_size=crop_size) for rec in records if rec.get("patch") is not None]
    if not tiles:
        return None
    th, tw = tiles[0].shape[:2]
    rows = math.ceil(len(tiles) / cols)
    grid = np.full((rows * th, cols * tw, 3), 32, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        grid[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
    cv2.imwrite(str(save_path), grid)
    return save_path


def _plot_fn_summary(
    cause_counts: dict[str, int],
    scale_cause_counts: dict[str, dict[str, int]],
    cls_low_confs: Sequence[float],
    save_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=180)
    ax0 = axes[0]
    scales = ("tiny", "small_16_32", "medium")
    x = np.arange(len(CAUSE_KEYS))
    bottom = np.zeros(len(CAUSE_KEYS), dtype=np.float64)
    colors = {"tiny": "#d62728", "small_16_32": "#ff7f0e", "medium": "#1f77b4"}
    for sc in scales:
        vals = np.array([scale_cause_counts[sc][ck] for ck in CAUSE_KEYS], dtype=np.float64)
        ax0.bar(x, vals, bottom=bottom, label=sc, color=colors[sc])
        bottom += vals
    for xi, total in enumerate(bottom):
        ax0.text(xi, total + max(bottom.max() * 0.015, 0.5), f"{int(total)}", ha="center", va="bottom", fontsize=9)
    ax0.set_xticks(x)
    ax0.set_xticklabels(CAUSE_KEYS, rotation=18, ha="right", fontsize=9)
    ax0.set_ylabel("Missed GT Count (FN)")
    ax0.set_title("FN Breakdown by Root Cause & Scale")
    ax0.legend(fontsize=8)
    ax0.grid(axis="y", alpha=0.3)

    ax1 = axes[1]
    if cls_low_confs:
        bins = [0.001, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]
        ax1.hist(cls_low_confs, bins=bins, color="#2ca02c", edgecolor="black", alpha=0.85)
        ax1.set_title(f"cls_low FN Confidence Distribution (n={len(cls_low_confs)})")
        ax1.set_xlabel("Best Hit Confidence (< conf_thres)")
        ax1.set_ylabel("Count")
        ax1.grid(axis="y", alpha=0.3)
    else:
        total_fn = sum(cause_counts.values())
        ax1.text(0.5, 0.5, f"Total FN={total_fn}\ncls_low=0", ha="center", va="center", fontsize=12)
        ax1.axis("off")

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def analyze(args: argparse.Namespace) -> Path:
    run_dir = args.run_dir.expanduser().resolve()
    cfg = _load_config(run_dir / "config.yaml")
    data_dir = _resolve_data_dir(cfg, args.data_dir)
    ckpt_path = run_dir / "checkpoints" / f"{args.checkpoint}.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint: {ckpt_path}")

    device = resolve_device(args.device or cfg.get("test", {}).get("device") or cfg.get("train", {}).get("device", "cuda"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    img_size = int(ckpt.get("img_size", cfg["dataset"].get("image_size", 640)))
    nc, _ = load_dataset_meta(data_dir)
    state_dict = ckpt["model"]
    model = build_model(cfg, nc)
    _maybe_adapt_legacy_c2psa(model, state_dict)
    model.load_state_dict(state_dict)
    if args.fuse:
        fuse_repconv(model)
    model.to(device).eval()

    img_dir = data_dir / "images" / args.split
    label_dir = data_dir / "labels" / args.split
    ds = YoloDetDataset(img_dir, label_dir, img_size, train=False)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )

    out_dir = (args.output_dir or (run_dir / "fn_analysis" / f"{args.split}_{args.checkpoint}")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bucket_defs = _bucket_definitions(args.tiny_thres, args.small_thres, args.medium_thres)
    scale_keys = [k for k, _ in bucket_defs]
    cause_counts: dict[str, int] = {ck: 0 for ck in CAUSE_KEYS}
    scale_cause_counts: dict[str, dict[str, int]] = {sk: {ck: 0 for ck in CAUSE_KEYS} for sk in scale_keys}
    seq_total_gt: Counter[str] = Counter()
    seq_fn_gt: Counter[str] = Counter()
    fn_records: list[dict[str, Any]] = []
    total_gt = 0
    total_tp = 0
    low_eval_max_det = max(args.max_det, 1000)

    want_heatmaps = (not bool(getattr(args, "no_heatmaps", False))) and args.max_gallery_per_cause > 0
    cursor = 0
    with torch.inference_mode():
        for imgs, targets in loader:
            imgs_dev = imgs.to(device, non_blocking=True).float() / 255.0
            targets_dev = targets.to(device)
            pred, raw = model(imgs_dev)
            pred_f = pred.float()

            high_dets = non_max_suppression(pred_f, conf_thres=args.conf, iou_thres=args.iou, max_det=args.max_det)
            low_dets = non_max_suppression(pred_f, conf_thres=args.low_conf, iou_thres=args.iou, max_det=low_eval_max_det)

            batch_fn_entries: list[tuple[int, Path, str, str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]] = []
            for bi in range(imgs.shape[0]):
                ds_idx = cursor
                cursor += 1
                img_path = ds.paths[ds_idx]
                stem = img_path.stem
                seq = _seq_prefix(stem)
                labels = targets_dev[targets_dev[:, 0] == bi]
                gt_cls = labels[:, 1]
                gt_xyxy = xywh2xyxy(labels[:, 2:6]) * img_size
                total_gt += int(gt_xyxy.shape[0])
                seq_total_gt[seq] += int(gt_xyxy.shape[0])

                det_h = high_dets[bi]
                det_l = low_dets[bi]
                _, m_det = _match_detections_to_gt(det_h[:, :4], det_h[:, 5], gt_xyxy, gt_cls, iou_thres=args.match_iou)
                total_tp += int((m_det >= 0).sum())

                fn_indices = np.where(m_det == -1)[0].tolist()
                if fn_indices:
                    batch_fn_entries.append((bi, img_path, stem, seq, gt_cls, gt_xyxy, det_h, det_l, fn_indices))

            if not batch_fn_entries:
                continue

            spatial_maps = (
                _build_fn_spatial_maps(raw, [e[0] for e in batch_fn_entries], img_size)
                if want_heatmaps
                else {}
            )

            for bi, img_path, stem, seq, gt_cls, gt_xyxy, det_h, det_l, fn_indices in batch_fn_entries:
                raw_xyxy = xywh2xyxy(pred_f[bi, :, :4])
                raw_scores = pred_f[bi, :, 5:] * pred_f[bi, :, 4:5]
                sides = _equiv_sides(gt_xyxy).cpu().numpy()

                # Reconstruct letterboxed uint8 BGR image matching gt_xyxy coordinates
                bgr_letterbox = None
                if args.max_gallery_per_cause > 0:
                    rgb = imgs[bi].permute(1, 2, 0).numpy()
                    bgr_letterbox = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
                feat_full, cls_full = spatial_maps.get(bi, (None, None))

                for gi in fn_indices:
                    g_box = gt_xyxy[gi]
                    g_cls = int(gt_cls[gi].item())
                    gw = float((g_box[2] - g_box[0]).item())
                    gh = float((g_box[3] - g_box[1]).item())
                    side = float(sides[gi])
                    sb = _scale_bucket(side, args.tiny_thres, args.small_thres, args.medium_thres)
                    gt_list = [float(v) for v in g_box.tolist()]
                    patch, px1, py1 = (
                        _extract_fn_patch(bgr_letterbox, gt_list, args.crop_size)
                        if bgr_letterbox is not None
                        else (None, 0, 0)
                    )
                    feat_patch = (
                        _extract_scalar_patch(feat_full, px1, py1, args.crop_size)
                        if feat_full is not None
                        else None
                    )
                    cls_patch = (
                        _extract_scalar_patch(cls_full, px1, py1, args.crop_size)
                        if cls_full is not None
                        else None
                    )
                    feat_gt_ratio, cls_gt_peak = (
                        _gt_local_stats(feat_patch, cls_patch, gt_list, px1, py1, args.crop_size)
                        if feat_patch is not None and cls_patch is not None
                        else (None, None)
                    )

                    diag = _classify_fn_gt(
                        g_box, g_cls, det_h, det_l, raw_xyxy, raw_scores,
                        conf_thres=args.conf, match_iou=args.match_iou, near_iou=args.near_iou,
                    )
                    ck = diag["cause"]
                    cause_counts[ck] += 1
                    scale_cause_counts["all"][ck] += 1
                    scale_cause_counts[sb][ck] += 1
                    if side < args.small_thres:
                        scale_cause_counts["small"][ck] += 1
                    seq_fn_gt[seq] += 1

                    fn_records.append({
                        "image": img_path.name,
                        "stem": stem,
                        "seq": seq,
                        "patch": patch,
                        "patch_x1": px1,
                        "patch_y1": py1,
                        "feat_patch": feat_patch,
                        "cls_patch": cls_patch,
                        "feat_gt_ratio": feat_gt_ratio,
                        "cls_gt_peak": cls_gt_peak,
                        "gt_xyxy": gt_list,
                        "gt_w": gw,
                        "gt_h": gh,
                        "equiv_side": side,
                        "scale_bucket": sb,
                        **diag,
                    })

    total_fn = len(fn_records)
    cls_low_confs = [r["cand_conf"] for r in fn_records if r["cause"] == "cls_low"]
    cls_low_bins = {
        "[0.15, conf)": sum(1 for c in cls_low_confs if 0.15 <= c < args.conf),
        "[0.05, 0.15)": sum(1 for c in cls_low_confs if 0.05 <= c < 0.15),
        "[low, 0.05)": sum(1 for c in cls_low_confs if c < 0.05),
    }

    # Export CSV breakdown + per-case CSV
    breakdown_rows = []
    for ck, desc in CAUSES:
        cnt = cause_counts[ck]
        breakdown_rows.append({
            "cause": ck,
            "description": desc,
            "fn_count": cnt,
            "fn_share": (cnt / total_fn) if total_fn > 0 else 0.0,
            "tiny": scale_cause_counts["tiny"][ck],
            "small_16_32": scale_cause_counts["small_16_32"][ck],
            "small": scale_cause_counts["small"][ck],
            "medium": scale_cause_counts["medium"][ck],
            "large": scale_cause_counts["large"][ck],
        })

    with (out_dir / "fn_breakdown.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(breakdown_rows[0].keys()))
        writer.writeheader()
        writer.writerows(breakdown_rows)

    case_fields = [
        "image", "seq", "scale_bucket", "gt_w", "gt_h", "equiv_side", "cause",
        "cand_conf", "cand_iou", "feat_gt_ratio", "cls_gt_peak", "high_max_iou", "high_best_conf",
        "low_max_iou", "low_best_hit_conf", "raw_max_iou", "raw_best_iou_conf", "raw_max_iou_at_conf",
    ]
    with (out_dir / "fn_cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=case_fields)
        writer.writeheader()
        for r in fn_records:
            writer.writerow({k: r[k] for k in case_fields})

    _plot_fn_summary(cause_counts, scale_cause_counts, cls_low_confs, out_dir / "fn_cause_chart.png")

    galleries: dict[str, str] = {}
    heatmap_galleries: dict[str, str] = {}
    if args.max_gallery_per_cause > 0:
        for ck in CAUSE_KEYS:
            subset = [r for r in fn_records if r["cause"] == ck]
            # Sort to show highest-conf / largest or most informative examples first
            subset.sort(key=lambda r: (r["cand_conf"], r["cand_iou"]), reverse=True)
            chosen = subset[: args.max_gallery_per_cause]
            saved = _save_gallery(chosen, out_dir / f"fn_gallery_{ck}.png", crop_size=args.crop_size)
            if saved is not None:
                galleries[ck] = str(saved)
            if want_heatmaps:
                saved_hm = _save_heatmap_gallery(
                    chosen,
                    out_dir / f"fn_heatmap_{ck}.png",
                    crop_size=args.crop_size,
                    conf_thres=args.conf,
                )
                if saved_hm is not None:
                    heatmap_galleries[ck] = str(saved_hm)

        # Combined overview gallery: proportional sample across non-empty causes
        combined: list[dict[str, Any]] = []
        for ck in CAUSE_KEYS:
            sub = sorted((r for r in fn_records if r["cause"] == ck), key=lambda r: (r["cand_conf"], r["cand_iou"]), reverse=True)
            combined.extend(sub[: max(2, min(len(sub), 6))])
        saved_all = _save_gallery(combined[:24], out_dir / "fn_gallery_overview.png", crop_size=args.crop_size)
        if saved_all is not None:
            galleries["overview"] = str(saved_all)
        if want_heatmaps:
            saved_hm_all = _save_heatmap_gallery(
                combined[:16],
                out_dir / "fn_heatmap_overview.png",
                crop_size=args.crop_size,
                conf_thres=args.conf,
            )
            if saved_hm_all is not None:
                heatmap_galleries["overview"] = str(saved_hm_all)

    seq_rows = [
        {
            "seq": s,
            "gt_count": seq_total_gt[s],
            "fn_count": seq_fn_gt[s],
            "fn_rate": (seq_fn_gt[s] / seq_total_gt[s]) if seq_total_gt[s] > 0 else 0.0,
        }
        for s in sorted(seq_total_gt)
    ]

    summary = {
        "run_dir": str(run_dir),
        "split": args.split,
        "checkpoint": args.checkpoint,
        "conf_thres": args.conf,
        "low_conf_thres": args.low_conf,
        "match_iou_thres": args.match_iou,
        "near_iou_thres": args.near_iou,
        "total_images": len(ds),
        "total_gt": total_gt,
        "total_tp": total_tp,
        "total_fn": total_fn,
        "recall_at_conf": (total_tp / total_gt) if total_gt > 0 else 0.0,
        "breakdown": breakdown_rows,
        "cls_low_conf_bins": cls_low_bins,
        "seq_fn_summary": seq_rows,
        "galleries": galleries,
        "heatmap_galleries": heatmap_galleries,
    }
    with (out_dir / "fn_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[FN 漏检归因] split={args.split} | GT={total_gt} TP={total_tp} FN={total_fn} (Recall={summary['recall_at_conf']*100:.2f}%)")
    print(f"{'死因':16s} | {'FN数':>6s} | {'占比':>7s} | {'tiny(<16)':>9s} | {'16-32':>7s} | {'32-96':>7s}")
    print("-" * 68)
    for row in breakdown_rows:
        print(
            f"{row['cause']:16s} | {row['fn_count']:6d} | {row['fn_share']*100:6.2f}% | "
            f"{row['tiny']:9d} | {row['small_16_32']:7d} | {row['medium']:7d}"
        )
    if cls_low_confs:
        print(f"cls_low 置信度分布: {cls_low_bins}")
    print("输出目录:", out_dir)
    return out_dir


def analyze_run(
    run_dir: Path | str,
    *,
    device: str | torch.device | None = None,
    checkpoint: str = "best",
    split: str = "test",
    data_dir: Path | None = None,
    conf: float = 0.25,
    low_conf: float = 0.001,
    iou: float = 0.6,
    match_iou: float = 0.5,
    near_iou: float = 0.1,
    max_det: int = 300,
    batch_size: int = 8,
    num_workers: int = 0,
    crop_size: int = 128,
    max_gallery_per_cause: int = 16,
    heatmaps: bool = True,
    fuse: bool = True,
) -> Path:
    """Convenience entry point used by ``train.py``."""
    return analyze(argparse.Namespace(
        run_dir=Path(run_dir),
        checkpoint=checkpoint,
        split=split,
        data_dir=data_dir,
        conf=conf,
        low_conf=low_conf,
        iou=iou,
        match_iou=match_iou,
        near_iou=near_iou,
        max_det=max_det,
        tiny_thres=16.0,
        small_thres=32.0,
        medium_thres=96.0,
        batch_size=batch_size,
        num_workers=num_workers,
        device=str(device) if device is not None else None,
        crop_size=crop_size,
        max_gallery_per_cause=max_gallery_per_cause,
        no_heatmaps=not heatmaps,
        fuse=fuse,
        output_dir=None,
    ))


def main() -> None:
    analyze(parse_args())


if __name__ == "__main__":
    main()
