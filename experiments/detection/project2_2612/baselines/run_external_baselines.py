#!/usr/bin/env python3
"""Cross-paradigm external detection baselines evaluated under the exact project2_2612 protocol.

Supports:
  - torchvision two-stage & anchor-based one-stage baselines:
      * ``fasterrcnn_r50_fpn`` (Faster R-CNN ResNet50-FPN-v2)
      * ``ssd300_vgg16`` (SSD300 VGG16)
      * ``ssdlite320_mobilenet_v3`` (SSDLite320 MobileNetV3-Large)
  - Official Ultralytics Transformer & YOLO baselines:
      * ``rtdetr_l`` (RT-DETR-L, scratch ``rtdetr-l.yaml`` or pretrained ``rtdetr-l.pt``)
      * ``rtdetr_x`` (RT-DETR-X)
      * ``rtdetr_custom`` (pass ``--ultralytics-spec <path_or_name>``)
      * ``yolo11s_true``, ``yolo11n_true``, ``yolov10n_true``, ``yolov10s_true``,
        ``yolov8n_true``, ``yolov8s_true``, ``yolov5n_true``, ``yolov5s_true``,
        ``yolo11n_p2``, ``yolov8n_p2``, ``yolo_custom``

Every model is evaluated on the exact ``640x640`` letterboxed canvas using ``process_batch`` and
``summarize_stats`` from ``src/models/detection/YOLO/metrics.py`` so ``mAP@0.5``, ``mAP@50:95``,
``<16px`` recall, ``TP/FP/FN @ 0.25``, and batch=1 latency are 100% apples-to-apples with YOLO11.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT = PROJECT_DIR.parents[2]
for _p in (str(PROJECT_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from torchvision.ops import box_iou  # noqa: E402

from src.models.detection.YOLO.box import xywh2xyxy  # noqa: E402
from src.models.detection.YOLO.metrics import process_batch  # noqa: E402
from trainer import RunRecorder, resolve_device, unique_run_name  # noqa: E402
from trainer.data import YoloDetDataset, collate_fn, load_dataset_meta  # noqa: E402
from trainer.evaluator import summarize_stats  # noqa: E402

TV_MODELS = ("fasterrcnn_r50_fpn", "ssd300_vgg16", "ssdlite320_mobilenet_v3")
ULTRALYTICS_RTDETR_MODELS = ("rtdetr_l", "rtdetr_x", "rtdetr_custom")
ULTRALYTICS_YOLO_SPECS: dict[str, tuple[str, ...]] = {
    "yolo11s_true": ("yolo11s.yaml",),
    "yolo11n_true": ("yolo11n.yaml",),
    "yolov10n_true": ("yolov10n.yaml",),
    "yolov10s_true": ("yolov10s.yaml",),
    "yolov8n_true": ("yolov8n.yaml",),
    "yolov8s_true": ("yolov8s.yaml",),
    "yolov5n_true": ("yolov5n.yaml",),
    "yolov5s_true": ("yolov5s.yaml",),
    "yolo11n_p2": ("yolo11n-p2.yaml", "yolo11-p2.yaml"),
    "yolov8n_p2": ("yolov8n-p2.yaml", "yolov8-p2.yaml"),
}
ULTRALYTICS_YOLO_MODELS = tuple(ULTRALYTICS_YOLO_SPECS.keys()) + ("yolo_custom",)
ULTRALYTICS_MODELS = ULTRALYTICS_RTDETR_MODELS + ULTRALYTICS_YOLO_MODELS
ALL_MODELS = TV_MODELS + ULTRALYTICS_MODELS


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _yolo_targets_to_tv_list(
    targets: torch.Tensor, batch_size: int, img_size: int, device: torch.device
) -> list[dict[str, torch.Tensor]]:
    """Convert collated YOLO targets (img_idx, cls, xc, yc, w, h) -> torchvision target dicts."""
    out: list[dict[str, torch.Tensor]] = []
    for bi in range(batch_size):
        rows = targets[targets[:, 0] == bi]
        if rows.numel() == 0:
            out.append(
                {
                    "boxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
                    "labels": torch.zeros((0,), dtype=torch.int64, device=device),
                }
            )
            continue
        boxes = xywh2xyxy(rows[:, 2:6]) * float(img_size)
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0.0, float(img_size))
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0.0, float(img_size))
        valid = (boxes[:, 2] - boxes[:, 0] > 0.5) & (boxes[:, 3] - boxes[:, 1] > 0.5)
        boxes = boxes[valid].to(device=device, dtype=torch.float32)
        labels = (rows[valid, 1].long() + 1).to(device=device)  # 0 is reserved for background
        out.append({"boxes": boxes, "labels": labels})
    return out


def build_torchvision_detector(
    model_name: str,
    nc: int,
    img_size: int,
    init_mode: str = "scratch",
) -> torch.nn.Module:
    """Build Faster R-CNN / SSD / SSDLite with unified eval thresholds & class head."""
    import torchvision
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        SSD300_VGG16_Weights,
        SSDLite320_MobileNet_V3_Large_Weights,
        fasterrcnn_resnet50_fpn_v2,
        ssd300_vgg16,
        ssdlite320_mobilenet_v3_large,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.ssd import SSDClassificationHead

    num_classes = nc + 1
    if init_mode not in ("scratch", "backbone", "coco"):
        raise ValueError(f"Unsupported init_mode: {init_mode}")

    if model_name == "fasterrcnn_r50_fpn":
        if init_mode == "coco":
            m = fasterrcnn_resnet50_fpn_v2(
                weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                min_size=img_size,
                max_size=img_size,
                box_score_thresh=0.001,
                box_detections_per_img=300,
            )
            in_feat = m.roi_heads.box_predictor.cls_score.in_features
            m.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes)
            return m
        wb = torchvision.models.ResNet50_Weights.DEFAULT if init_mode == "backbone" else None
        return fasterrcnn_resnet50_fpn_v2(
            weights=None,
            weights_backbone=wb,
            num_classes=num_classes,
            min_size=img_size,
            max_size=img_size,
            box_score_thresh=0.001,
            box_detections_per_img=300,
        )

    if model_name == "ssd300_vgg16":
        if init_mode == "coco":
            m = ssd300_vgg16(
                weights=SSD300_VGG16_Weights.DEFAULT,
                score_thresh=0.001,
                detections_per_img=300,
            )
            in_channels = [b.in_channels for b in m.head.classification_head.module_list]
            num_anchors = m.anchor_generator.num_anchors_per_location()
            m.head.classification_head = SSDClassificationHead(in_channels, num_anchors, num_classes)
            return m
        wb = torchvision.models.VGG16_Weights.DEFAULT if init_mode == "backbone" else None
        return ssd300_vgg16(
            weights=None,
            weights_backbone=wb,
            num_classes=num_classes,
            score_thresh=0.001,
            detections_per_img=300,
        )

    if model_name == "ssdlite320_mobilenet_v3":
        if init_mode == "coco":
            m = ssdlite320_mobilenet_v3_large(
                weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT,
                score_thresh=0.001,
                detections_per_img=300,
            )
            # Replace classification head for nc + 1 classes
            from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
            from functools import partial

            in_channels = [672, 480, 512, 256, 256, 128]
            num_anchors = m.anchor_generator.num_anchors_per_location()
            norm_layer = partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03)
            m.head.classification_head = SSDLiteClassificationHead(
                in_channels, num_anchors, num_classes, norm_layer=norm_layer
            )
            return m
        wb = torchvision.models.MobileNet_V3_Large_Weights.DEFAULT if init_mode == "backbone" else None
        return ssdlite320_mobilenet_v3_large(
            weights=None,
            weights_backbone=wb,
            num_classes=num_classes,
            score_thresh=0.001,
            detections_per_img=300,
        )

    raise ValueError(f"Unknown torchvision model: {model_name}")


def evaluate_det_predictions(
    det_records: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    names: list[str],
    *,
    eval_conf_thres: float = 0.25,
    match_iou_thres: float = 0.5,
    tiny_thres: float = 16.0,
) -> dict[str, Any]:
    """Compute unified mAP50, mAP50-95, P, R, <16px recall, and TP/FP/FN @ conf=0.25."""
    iouv = torch.linspace(0.5, 0.95, 10)
    stats: list[tuple[np.ndarray, ...]] = []

    tiny_gt = tiny_hit = 0
    small_gt = small_hit = 0
    tp_at_conf = fp_at_conf = fn_at_conf = 0

    for det_xyxy_conf_cls, gt_xyxy, gt_cls in det_records:
        det = det_xyxy_conf_cls.detach().cpu().float()
        gt_b = gt_xyxy.detach().cpu().float()
        gt_c = gt_cls.detach().cpu().float()

        correct = process_batch(det, gt_b, gt_c, iouv)
        if det.numel() > 0:
            stats.append((correct, det[:, 4].numpy(), det[:, 5].numpy(), gt_c.numpy()))
        else:
            stats.append((correct, np.zeros(0), np.zeros(0), gt_c.numpy()))

        # Scale & TP/FP/FN breakdown at working confidence threshold
        det_h = det[det[:, 4] >= eval_conf_thres] if det.numel() > 0 else det
        n_gt = gt_b.shape[0]
        n_det = det_h.shape[0]
        gt_matched = [False] * n_gt
        if n_gt > 0 and n_det > 0:
            iou_mat = box_iou(gt_b, det_h[:, :4])
            same_cls = gt_c.view(-1, 1) == det_h[:, 5].view(1, -1)
            iou_mat = iou_mat * same_cls.float()
            # Greedy 1-to-1 matching by IoU descending (same as analyze_heads/fn)
            pairs = []
            for gi in range(n_gt):
                for di in range(n_det):
                    v = float(iou_mat[gi, di])
                    if v >= match_iou_thres:
                        pairs.append((v, gi, di))
            pairs.sort(key=lambda x: x[0], reverse=True)
            det_used = set()
            for _, gi, di in pairs:
                if not gt_matched[gi] and di not in det_used:
                    gt_matched[gi] = True
                    det_used.add(di)
            tp = len(det_used)
            fp_at_conf += n_det - tp
            tp_at_conf += tp
            fn_at_conf += n_gt - tp
        else:
            fp_at_conf += n_det
            fn_at_conf += n_gt

        for gi in range(n_gt):
            side = float(max(gt_b[gi, 2] - gt_b[gi, 0], gt_b[gi, 3] - gt_b[gi, 1]))
            if side < tiny_thres:
                tiny_gt += 1
                if gt_matched[gi]:
                    tiny_hit += 1
            elif side < 32.0:
                small_gt += 1
                if gt_matched[gi]:
                    small_hit += 1

    res = summarize_stats(stats, names, with_curves=False)
    res["num_images"] = len(det_records)
    res["tiny_gt"] = tiny_gt
    res["tiny_recall"] = (tiny_hit / tiny_gt) if tiny_gt > 0 else 0.0
    res["small_16_32_recall"] = (small_hit / small_gt) if small_gt > 0 else 0.0
    res["tp_at_conf"] = tp_at_conf
    res["fp_at_conf"] = fp_at_conf
    res["fn_at_conf"] = fn_at_conf
    return res


def _estimate_tv_flops_and_latency(
    model: torch.nn.Module,
    img_size: int,
    device: torch.device,
    *,
    warmup: int = 10,
    runs: int = 50,
) -> dict[str, Any]:
    """Measure trainable/total params, FLOPs (G), and batch=1 forward latency (ms)."""
    model.eval()
    params_total = sum(p.numel() for p in model.parameters())
    x = [torch.rand(3, img_size, img_size, device=device)]
    gflops: float | None = None
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = model(x)
        gflops = round(fc.get_total_flops() / 1e9, 3)
    except Exception:
        gflops = None

    times_ms: list[float] = []
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
        for _ in range(runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = statistics.mean(times_ms)
    return {
        "params_total": int(params_total),
        "params_m": round(params_total / 1e6, 3),
        "gflops": gflops,
        "latency_mean_ms": round(mean_ms, 3),
        "latency_median_ms": round(statistics.median(times_ms), 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 1),
    }


@torch.no_grad()
def _collect_tv_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    img_size: int,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    model.eval()
    records: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for imgs, targets in loader:
        img_list = [im.to(device, non_blocking=True).float() / 255.0 for im in imgs]
        preds = model(img_list)
        for bi, out in enumerate(preds):
            rows = targets[targets[:, 0] == bi]
            gt_b = xywh2xyxy(rows[:, 2:6]) * float(img_size) if rows.numel() > 0 else torch.zeros((0, 4))
            gt_c = rows[:, 1] if rows.numel() > 0 else torch.zeros((0,))
            boxes = out["boxes"].detach().cpu()
            scores = out["scores"].detach().cpu()
            labels = out["labels"].detach().cpu()
            keep = labels > 0
            if keep.any():
                det = torch.cat(
                    [boxes[keep], scores[keep].unsqueeze(1), (labels[keep] - 1).float().unsqueeze(1)],
                    dim=1,
                )
            else:
                det = torch.zeros((0, 6), dtype=torch.float32)
            records.append((det, gt_b.cpu(), gt_c.cpu()))
    return records


def run_torchvision_baseline(args: argparse.Namespace, data_dir: Path, run_dir: Path) -> dict[str, Any]:
    """Train and evaluate Faster R-CNN / SSD300 / SSDLite320 on Det_Fly protocol."""
    device = resolve_device(args.device)
    nc, names = load_dataset_meta(data_dir)
    img_size = int(args.img_size)
    epochs = int(args.epochs)
    batch_size = int(args.batch_size)
    num_workers = int(args.num_workers)

    train_ds = YoloDetDataset(
        data_dir / "images" / "train",
        data_dir / "labels" / "train",
        img_size,
        train=True,
        mosaic_prob=0.0 if args.no_augment else args.mosaic_prob,
        fliplr=0.0 if args.no_augment else 0.5,
    )
    val_ds = YoloDetDataset(data_dir / "images" / "val", data_dir / "labels" / "val", img_size, train=False)
    test_ds = YoloDetDataset(data_dir / "images" / "test", data_dir / "labels" / "test", img_size, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn
    )

    model = build_torchvision_detector(args.model, nc=nc, img_size=img_size, init_mode=args.init_mode).to(device)
    default_lr = 0.005 if "ssd" in args.model else 0.01
    lr = float(args.lr if args.lr is not None else default_lr)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)

    total_batches = len(train_loader)
    max_batches = max(1, math.ceil(total_batches * 0.2)) if args.fast else total_batches
    total_steps = max(1, epochs * max_batches)
    warmup_steps = min(max_batches, max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(0.05, (step + 1) / warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pth"
    last_path = ckpt_dir / "last.pth"

    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    log(
        f"Baseline {args.model} | init={args.init_mode} | data={data_dir} | "
        f"ep={epochs} bs={batch_size} lr={lr} fast={args.fast} device={device}"
    )

    best_map = -1.0
    best_epoch = 0
    val_interval = 5 if epochs >= 10 else 1

    for ep in range(1, epochs + 1):
        model.train()
        if ep > max(1, epochs - 10):
            train_ds.mosaic_prob = 0.0
        t0 = time.perf_counter()
        loss_acc = 0.0
        steps_ep = 0
        for bi, (imgs, targets) in enumerate(train_loader):
            if bi >= max_batches:
                break
            img_list = [im.to(device, non_blocking=True).float() / 255.0 for im in imgs]
            tv_targets = _yolo_targets_to_tv_list(targets, len(img_list), img_size, device)
            loss_dict = model(img_list, tv_targets)
            losses = sum(loss_dict.values())
            if not torch.isfinite(losses):
                log(f"[warn] non-finite loss at ep={ep} step={bi}: {loss_dict}")
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            losses.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            optimizer.step()
            scheduler.step()
            loss_acc += float(losses.detach())
            steps_ep += 1

        avg_loss = loss_acc / max(1, steps_ep)
        dt = time.perf_counter() - t0
        log(f"[E{ep:03d}/{epochs}] train loss={avg_loss:.4f} lr={optimizer.param_groups[0]['lr']:.2e} ({dt:.1f}s)")

        should_val = (ep % val_interval == 0) or (ep > epochs - 10) or (ep == epochs)
        if should_val:
            val_recs = _collect_tv_predictions(model, val_loader, device, img_size)
            vm = evaluate_det_predictions(val_recs, names)
            log(
                f"  [val] mAP50={vm['map50']*100:.2f}% mAP50-95={vm['map']*100:.2f}% "
                f"P={vm['precision']*100:.2f}% R={vm['recall']*100:.2f}% <16px={vm['tiny_recall']*100:.2f}%"
            )
            if vm["map"] >= best_map:
                best_map = float(vm["map"])
                best_epoch = ep
                torch.save({"model": model.state_dict(), "epoch": ep, "nc": nc, "names": names}, best_path)

    torch.save({"model": model.state_dict(), "epoch": epochs, "nc": nc, "names": names}, last_path)
    if best_path.is_file():
        ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    val_res = evaluate_det_predictions(_collect_tv_predictions(model, val_loader, device, img_size), names)
    test_res = evaluate_det_predictions(_collect_tv_predictions(model, test_loader, device, img_size), names)
    cost = _estimate_tv_flops_and_latency(
        model, img_size, device, warmup=args.latency_warmup, runs=args.latency_runs
    )

    log(
        f"[FINAL best@E{best_epoch}] test mAP50={test_res['map50']*100:.2f}% "
        f"mAP50-95={test_res['map']*100:.2f}% P={test_res['precision']*100:.2f}% R={test_res['recall']*100:.2f}% "
        f"<16px={test_res['tiny_recall']*100:.2f}% TP/FP/FN={test_res['tp_at_conf']}/{test_res['fp_at_conf']}/{test_res['fn_at_conf']} | "
        f"params={cost['params_m']}M FLOPs={cost['gflops']}G lat={cost['latency_mean_ms']}ms ({cost['fps']} FPS)"
    )
    (run_dir / "train.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    return {
        "framework": "torchvision",
        "model": args.model,
        "init_mode": args.init_mode,
        "run_name": run_dir.name,
        "data_dir": str(data_dir),
        "img_size": img_size,
        "epochs": epochs,
        "fast": bool(args.fast),
        "best_epoch": best_epoch,
        "cost": cost,
        "eval": {"val": val_res, "test": test_res},
        "status": "completed",
    }


def _resolve_ultralytics_yolo_spec(args: argparse.Namespace) -> str:
    if args.ultralytics_spec:
        return str(args.ultralytics_spec)
    candidates = ULTRALYTICS_YOLO_SPECS.get(args.model)
    if not candidates:
        raise ValueError(f"{args.model} requires --ultralytics-spec")
    if args.init_mode == "coco":
        stem = candidates[0].replace(".yaml", ".pt")
        return stem
    # Prefer the first yaml resolvable by installed ultralytics
    try:
        from ultralytics import YOLO

        for cand in candidates:
            try:
                _ = YOLO(cand)
                return cand
            except Exception:
                continue
    except ImportError:
        pass
    return candidates[0]


def _bench_pt_module(
    pt_mod: torch.nn.Module,
    img_size: int,
    device: torch.device,
    *,
    warmup: int,
    runs: int,
    do_fuse: bool = False,
) -> dict[str, Any]:
    mod = copy.deepcopy(pt_mod).to(device).eval()
    fused_ok = False
    if do_fuse and hasattr(mod, "fuse"):
        try:
            mod.fuse()
            fused_ok = True
        except Exception:
            fused_ok = False
    params_total = sum(p.numel() for p in mod.parameters())
    x_bench = torch.rand(1, 3, img_size, img_size, device=device)
    gflops: float | None = None
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = mod(x_bench)
        gflops = round(fc.get_total_flops() / 1e9, 3)
    except Exception:
        gflops = None

    times_ms: list[float] = []
    with torch.no_grad():
        for _ in range(warmup):
            _ = mod(x_bench)
            if device.type == "cuda":
                torch.cuda.synchronize()
        for _ in range(runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = mod(x_bench)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = statistics.mean(times_ms)
    return {
        "params_total": int(params_total),
        "params_m": round(params_total / 1e6, 3),
        "gflops": gflops,
        "fused": fused_ok,
        "latency_mean_ms": round(mean_ms, 3),
        "latency_median_ms": round(statistics.median(times_ms), 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 1),
    }


def _try_export_ultralytics_trt(
    best_pt: Path,
    img_size: int,
    device: torch.device,
    *,
    warmup: int = 20,
    runs: int = 100,
    timeout_sec: int = 300,
) -> dict[str, Any]:
    """Best-effort single-pass ONNX + TensorRT FP16 export & latency check in a guarded subprocess.

    Running in a subprocess with ``timeout_sec`` guarantees a hung C++ TensorRT builder cannot stall
    an unattended overnight training queue.
    """
    import importlib.util
    import subprocess

    out: dict[str, Any] = {}
    if device.type != "cuda":
        return {"skipped": "non-cuda device"}
    if not best_pt.is_file():
        return {"skipped": f"missing weights: {best_pt}"}

    has_slim = importlib.util.find_spec("onnxslim") is not None
    print(
        f"  [export] Building ONNX + TRT FP16 in subprocess (simplify={has_slim}, timeout={timeout_sec}s) ...",
        flush=True,
    )
    t0 = time.perf_counter()
    worker = r"""
import json, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO

best_pt, img_size, warmup, runs, has_slim = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] == "1"
res = {}
m = YOLO(str(best_pt))
# Single-pass export: format='engine' generates best.onnx automatically first, then compiles best.engine.
try:
    eng_p = Path(str(m.export(format="engine", imgsz=img_size, half=True, device=0, simplify=has_slim, opset=17)))
    onnx_p = best_pt.with_suffix(".onnx")
    if onnx_p.is_file():
        res["onnx_path"] = str(onnx_p)
        res["onnx_mb"] = round(onnx_p.stat().st_size / 1e6, 2)
    if eng_p.is_file():
        res["trt_fp16_path"] = str(eng_p)
        res["trt_fp16_mb"] = round(eng_p.stat().st_size / 1e6, 2)
        eng_model = YOLO(str(eng_p))
        eng_model.predict(source=np.zeros((img_size, img_size, 3), dtype=np.uint8), imgsz=img_size, device=0, verbose=False)
        backend = eng_model.predictor.model
        use_fp16 = bool(getattr(backend, "fp16", False))
        x = torch.rand(1, 3, img_size, img_size, device="cuda:0", dtype=torch.half if use_fp16 else torch.float32)
        with torch.no_grad():
            for _ in range(warmup):
                _ = backend(x)
                torch.cuda.synchronize()
            ts = []
            for _ in range(runs):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = backend(x)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = statistics.mean(ts)
        res["trt_fp16_mean_ms"] = round(mean_ms, 4)
        res["trt_fp16_median_ms"] = round(statistics.median(ts), 4)
        res["trt_fp16_fps"] = round(1000.0 / max(mean_ms, 1e-6), 1)
except Exception as exc:
    res["trt_fp16_error"] = f"{type(exc).__name__}: {exc}"
    onnx_p = best_pt.with_suffix(".onnx")
    if onnx_p.is_file():
        res["onnx_path"] = str(onnx_p)
        res["onnx_mb"] = round(onnx_p.stat().st_size / 1e6, 2)
    else:
        try:
            op = Path(str(m.export(format="onnx", imgsz=img_size, opset=17, simplify=has_slim, dynamic=False)))
            if op.is_file():
                res["onnx_path"] = str(op)
                res["onnx_mb"] = round(op.stat().st_size / 1e6, 2)
        except Exception as exc2:
            res["onnx_error"] = f"{type(exc2).__name__}: {exc2}"
print("__EXPORT_JSON__:" + json.dumps(res), flush=True)
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(best_pt), str(img_size), str(warmup), str(runs), "1" if has_slim else "0"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        for line in (proc.stdout or "").splitlines():
            if line.startswith("__EXPORT_JSON__:"):
                out = json.loads(line.split("__EXPORT_JSON__:", 1)[1])
        if not out:
            out["trt_fp16_error"] = f"subprocess rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}"
        print(f"  [export] finished in {time.perf_counter() - t0:.1f}s -> {out}", flush=True)
    except subprocess.TimeoutExpired:
        out["trt_fp16_error"] = f"TimeoutExpired (>{timeout_sec}s)"
        onnx_p = best_pt.with_suffix(".onnx")
        if onnx_p.is_file():
            out["onnx_path"] = str(onnx_p)
            out["onnx_mb"] = round(onnx_p.stat().st_size / 1e6, 2)
        print(f"  [export] TIMEOUT after {timeout_sec}s (skipped TRT, continuing queue cleanly!)", flush=True)
    except Exception as exc:
        out["trt_fp16_error"] = f"{type(exc).__name__}: {exc}"
        print(f"  [export] ERROR: {out['trt_fp16_error']}", flush=True)
    return out


def _write_ultralytics_data_yaml(run_dir: Path, data_dir: Path, nc: int, names: list[str]) -> Path:
    data_yaml_p = run_dir / "ultralytics_data.yaml"
    data_yaml_p.write_text(
        "\n".join(
            [
                f"path: {data_dir.resolve()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                f"nc: {nc}",
                f"names: {names}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return data_yaml_p


def run_ultralytics_yolo(args: argparse.Namespace, data_dir: Path, run_dir: Path) -> dict[str, Any]:
    """Train and evaluate official Ultralytics YOLO under the exact Det_Fly project2_2612 protocol."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "未安装 ultralytics，无法运行真官方 YOLO 基线。请先运行 `pip install ultralytics>=8.3.0`。"
        ) from exc

    device = resolve_device(args.device)
    nc, names = load_dataset_meta(data_dir)
    img_size = int(args.img_size)
    epochs = int(args.epochs)
    batch_size = int(args.batch_size)
    spec = _resolve_ultralytics_yolo_spec(args)
    data_yaml_p = _write_ultralytics_data_yaml(run_dir, data_dir, nc, names)

    model = YOLO(spec)
    init_params = sum(p.numel() for p in model.model.parameters())
    print(
        f"=== [Ultralytics YOLO] model={args.model} spec={spec} init_params={init_params:,} "
        f"({init_params/1e6:.3f}M) cls={args.cls_gain if args.cls_gain is not None else 'default'} "
        f"ep={epochs} amp={bool(args.amp)} fast={bool(args.fast)} ===",
        flush=True,
    )

    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml_p),
        "epochs": epochs,
        "imgsz": img_size,
        "batch": batch_size,
        "seed": args.seed,
        "workers": args.num_workers,
        "device": 0 if device.type == "cuda" else "cpu",
        "optimizer": "SGD",
        "lr0": float(args.lr if args.lr is not None else 0.01),
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": float(args.warmup_epochs),
        "mosaic": 0.0 if args.no_augment else float(args.mosaic_prob if args.mosaic_prob > 0 else 1.0),
        "close_mosaic": int(args.close_mosaic),
        "fliplr": 0.0 if args.no_augment else 0.5,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "project": str(run_dir),
        "name": "ultralytics_train",
        "exist_ok": True,
        "fraction": 0.2 if args.fast else 1.0,
        "amp": bool(args.amp),
        "verbose": True,
    }
    if args.cls_gain is not None:
        train_kwargs["cls"] = float(args.cls_gain)
    if args.box_gain is not None:
        train_kwargs["box"] = float(args.box_gain)
    if args.dfl_gain is not None:
        train_kwargs["dfl"] = float(args.dfl_gain)

    model.train(**train_kwargs)

    best_pt = run_dir / "ultralytics_train" / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = run_dir / "ultralytics_train" / "weights" / "last.pt"
    eval_model = YOLO(str(best_pt))

    def _collect_ultralytics_split(
        split_name: str, *, iou_thres: float
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        ds = YoloDetDataset(data_dir / "images" / split_name, data_dir / "labels" / split_name, img_size, train=False)
        n = len(ds)
        eval_bs = max(1, min(batch_size, 32))
        print(f"  [eval:{split_name}] {n} imgs (batch={eval_bs}, iou={iou_thres}) ...", flush=True)
        recs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        dev_arg = 0 if device.type == "cuda" else "cpu"
        t0 = time.perf_counter()
        for start in range(0, n, eval_bs):
            end = min(n, start + eval_bs)
            imgs_bgr = []
            lbls = []
            for idx in range(start, end):
                im_u8, lbl = ds[idx]
                imgs_bgr.append(im_u8.permute(1, 2, 0).numpy()[:, :, ::-1].copy())
                lbls.append(lbl)
            results = eval_model.predict(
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

    val_res = evaluate_det_predictions(_collect_ultralytics_split("val", iou_thres=0.6), names)
    test_res = evaluate_det_predictions(_collect_ultralytics_split("test", iou_thres=0.6), names)
    print(f"  [bench] Measuring fused PyTorch latency (warmup={args.latency_warmup}, runs={args.latency_runs}) ...", flush=True)
    cost = _bench_pt_module(
        eval_model.model,
        img_size,
        device,
        warmup=args.latency_warmup,
        runs=args.latency_runs,
        do_fuse=True,
    )
    export_info = (
        _try_export_ultralytics_trt(best_pt, img_size, device, warmup=args.latency_warmup, runs=args.latency_runs)
        if args.export_trt
        else {}
    )

    print(
        f"[FINAL {args.model}] test mAP50={test_res['map50']*100:.2f}% mAP50-95={test_res['map']*100:.2f}% "
        f"P={test_res['precision']*100:.2f}% R={test_res['recall']*100:.2f}% <16px={test_res['tiny_recall']*100:.2f}% "
        f"TP/FP/FN={test_res['tp_at_conf']}/{test_res['fp_at_conf']}/{test_res['fn_at_conf']} | "
        f"params={cost['params_m']}M FLOPs={cost['gflops']}G torch_fused={cost['latency_mean_ms']}ms ({cost['fps']} FPS) "
        f"| export={export_info}",
        flush=True,
    )
    return {
        "framework": "ultralytics_yolo",
        "model": args.model,
        "tag": args.tag or "",
        "spec": spec,
        "init_mode": args.init_mode,
        "cls_gain": args.cls_gain,
        "run_name": run_dir.name,
        "data_dir": str(data_dir),
        "img_size": img_size,
        "epochs": epochs,
        "amp": bool(args.amp),
        "fast": bool(args.fast),
        "best_pt": str(best_pt),
        "cost": cost,
        "export": export_info,
        "eval": {"val": val_res, "test": test_res},
        "status": "completed",
    }


def run_ultralytics_rtdetr(args: argparse.Namespace, data_dir: Path, run_dir: Path) -> dict[str, Any]:
    """Train and evaluate official Ultralytics RT-DETR under exact Det_Fly 640x640 protocol."""
    try:
        from ultralytics import RTDETR
    except ImportError as exc:
        raise ImportError(
            "未安装 ultralytics，无法运行 RT-DETR。请先运行 `pip install -r requirements.txt` 安装。"
        ) from exc

    device = resolve_device(args.device)
    nc, names = load_dataset_meta(data_dir)
    img_size = int(args.img_size)
    epochs = int(args.epochs)
    batch_size = int(args.batch_size)

    if args.ultralytics_spec:
        spec = args.ultralytics_spec
    elif args.model == "rtdetr_l":
        spec = "rtdetr-l.pt" if args.init_mode == "coco" else "rtdetr-l.yaml"
    elif args.model == "rtdetr_x":
        spec = "rtdetr-x.pt" if args.init_mode == "coco" else "rtdetr-x.yaml"
    else:
        raise ValueError("rtdetr_custom requires --ultralytics-spec")

    data_yaml_p = _write_ultralytics_data_yaml(run_dir, data_dir, nc, names)

    model = RTDETR(spec)
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml_p),
        "epochs": epochs,
        "imgsz": img_size,
        "batch": batch_size,
        "seed": args.seed,
        "workers": args.num_workers,
        "device": 0 if device.type == "cuda" else "cpu",
        "project": str(run_dir),
        "name": "ultralytics_train",
        "exist_ok": True,
        "fraction": 0.2 if args.fast else 1.0,
        "amp": bool(args.amp),
        "verbose": True,
    }
    model.train(**train_kwargs)

    best_pt = run_dir / "ultralytics_train" / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = run_dir / "ultralytics_train" / "weights" / "last.pt"
    eval_model = RTDETR(str(best_pt))

    def collect_rtdetr(split_name: str) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        ds = YoloDetDataset(data_dir / "images" / split_name, data_dir / "labels" / split_name, img_size, train=False)
        n = len(ds)
        eval_bs = max(1, min(batch_size, 32))
        print(f"  [eval:{split_name}] {n} imgs (batch={eval_bs}) ...", flush=True)
        recs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        dev_arg = 0 if device.type == "cuda" else "cpu"
        t0 = time.perf_counter()
        for start in range(0, n, eval_bs):
            end = min(n, start + eval_bs)
            imgs_bgr = []
            lbls = []
            for idx in range(start, end):
                im_u8, lbl = ds[idx]
                imgs_bgr.append(im_u8.permute(1, 2, 0).numpy()[:, :, ::-1].copy())
                lbls.append(lbl)
            results = eval_model.predict(
                source=imgs_bgr,
                imgsz=img_size,
                conf=0.001,
                iou=0.7,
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

    val_res = evaluate_det_predictions(collect_rtdetr("val"), names)
    test_res = evaluate_det_predictions(collect_rtdetr("test"), names)

    pt_mod = eval_model.model.to(device).eval()
    params_total = sum(p.numel() for p in pt_mod.parameters())
    x_bench = torch.rand(1, 3, img_size, img_size, device=device)
    gflops: float | None = None
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = pt_mod(x_bench)
        gflops = round(fc.get_total_flops() / 1e9, 3)
    except Exception:
        gflops = None

    times_ms: list[float] = []
    with torch.no_grad():
        for _ in range(args.latency_warmup):
            _ = pt_mod(x_bench)
            if device.type == "cuda":
                torch.cuda.synchronize()
        for _ in range(args.latency_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = pt_mod(x_bench)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = statistics.mean(times_ms)
    cost = {
        "params_total": int(params_total),
        "params_m": round(params_total / 1e6, 3),
        "gflops": gflops,
        "latency_mean_ms": round(mean_ms, 3),
        "latency_median_ms": round(statistics.median(times_ms), 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 1),
    }

    return {
        "framework": "ultralytics",
        "model": args.model,
        "spec": spec,
        "init_mode": args.init_mode,
        "run_name": run_dir.name,
        "data_dir": str(data_dir),
        "img_size": img_size,
        "epochs": epochs,
        "fast": bool(args.fast),
        "cost": cost,
        "eval": {"val": val_res, "test": test_res},
        "status": "completed",
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-m", "--model", choices=ALL_MODELS, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data/Det_Fly"))
    p.add_argument("--out-root", type=Path, default=PROJECT_DIR / "baselines" / "external")
    p.add_argument("--init-mode", choices=("scratch", "backbone", "coco"), default="scratch")
    p.add_argument("--ultralytics-spec", default="", help="Override Ultralytics model spec (.yaml or .pt)")
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mosaic-prob", type=float, default=0.0)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--warmup-epochs", type=float, default=3.0)
    p.add_argument("--cls-gain", type=float, default=None, help="Override Ultralytics cls loss weight (e.g. 0.025)")
    p.add_argument("--box-gain", type=float, default=None, help="Override Ultralytics box loss weight")
    p.add_argument("--dfl-gain", type=float, default=None, help="Override Ultralytics dfl loss weight")
    p.add_argument("--tag", default="", help="Optional suffix for run directory naming (e.g. cls0025)")
    p.add_argument("--export-trt", action="store_true", help="Best-effort ONNX + TRT FP16 export & latency check")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--latency-warmup", type=int, default=10)
    p.add_argument("--latency-runs", type=int, default=50)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    data_dir = args.data_dir.expanduser()
    if not data_dir.is_absolute():
        data_dir = (ROOT / data_dir).resolve()
    out_root = args.out_root.expanduser()
    if not out_root.is_absolute():
        out_root = (ROOT / out_root).resolve()

    today = datetime.now().strftime("%Y-%m-%d")
    model_dir = out_root / (f"{args.model}_{args.tag}" if args.tag else args.model)
    tag_part = f"_{args.tag}" if args.tag else ""
    base_name = f"{today}_001_{args.model}_{args.init_mode}{tag_part}_seed{args.seed}{'_fast' if args.fast else ''}_V1"
    run_name = unique_run_name(model_dir, base_name)
    run_dir = model_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.model in TV_MODELS:
        summary = run_torchvision_baseline(args, data_dir, run_dir)
    elif args.model in ULTRALYTICS_YOLO_MODELS:
        summary = run_ultralytics_yolo(args, data_dir, run_dir)
    else:
        summary = run_ultralytics_rtdetr(args, data_dir, run_dir)

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved baseline summary -> {run_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
