#!/usr/bin/env python3
"""Train Ultralytics YOLO11n-P2 with exact (1 - w)*CIoU + w*NWD loss parity.

Matches src/models/detection/YOLO/box.py (bbox_nwd), tal.py, and yolov8_loss.py:
- TAL assigner metric: (1 - w) * CIoU + w * NWD(pixel_xyxy, constant=C)
- BboxLoss regression similarity: (1 - w) * CIoU + w * NWD(pixel_xyxy, constant=C)
- Keeps Ultralytics default cls=0.5, box=7.5, dfl=1.5 unless explicitly overridden.
- Runs a mandatory preflight self-test on the live criterion before epoch 1 so any
  Ultralytics API mismatch fails loudly in ~2s rather than silently running pure CIoU.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import types
from collections import Counter
from datetime import datetime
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
    _write_ultralytics_data_yaml,
    evaluate_det_predictions,
)
from trainer import resolve_device  # noqa: E402
from trainer.data import YoloDetDataset, load_dataset_meta  # noqa: E402
from src.models.detection.YOLO.box import xywh2xyxy  # noqa: E402


def bbox_nwd_xyxy(
    box1: torch.Tensor,
    box2: torch.Tensor,
    *,
    constant: float = 12.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Normalized Wasserstein Distance in pixel xyxy space -> (..., 1) in (0, 1]."""
    if constant <= 0:
        raise ValueError(f"NWD constant must be > 0, got {constant}")
    b1 = box1.float()
    b2 = box2.float()
    b1_x1, b1_y1, b1_x2, b1_y2 = b1.chunk(4, -1)
    b2_x1, b2_y1, b2_x2, b2_y2 = b2.chunk(4, -1)
    cx1, cy1 = (b1_x1 + b1_x2) * 0.5, (b1_y1 + b1_y2) * 0.5
    w1, h1 = (b1_x2 - b1_x1).clamp(min=0), (b1_y2 - b1_y1).clamp(min=0)
    cx2, cy2 = (b2_x1 + b2_x2) * 0.5, (b2_y1 + b2_y2) * 0.5
    w2, h2 = (b2_x2 - b2_x1).clamp(min=0), (b2_y2 - b2_y1).clamp(min=0)
    w2_sq = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2 + ((w1 - w2) ** 2 + (h1 - h2) ** 2) * 0.25
    return torch.exp(-torch.sqrt(w2_sq + eps) / float(constant))


def patch_v8_detection_loss_nwd(
    criterion: Any,
    *,
    loss_mod: Any,
    tal_mod: Any,
    nwd_weight: float = 0.5,
    nwd_c: float = 12.0,
) -> dict[str, int]:
    """Patch a live v8DetectionLoss instance with scoped CIoU+NWD blending.

    Returns a mutable stats dict counting TAL and box NWD invocations so preflight
    and training logs can verify both paths are genuinely active.
    """
    if not (0.0 <= nwd_weight <= 1.0):
        raise ValueError(f"nwd_weight must be in [0, 1], got {nwd_weight}")
    if getattr(criterion, "_nwd_patched", False):
        return criterion._nwd_stats

    if not hasattr(loss_mod, "make_anchors"):
        raise RuntimeError(f"loss module {loss_mod!r} missing make_anchors")
    if not hasattr(loss_mod, "bbox_iou"):
        raise RuntimeError(f"loss module {loss_mod!r} missing bbox_iou")
    if not hasattr(criterion, "assigner") or not hasattr(criterion, "bbox_loss"):
        raise RuntimeError(f"criterion {type(criterion).__name__} missing assigner or bbox_loss")

    w = float(nwd_weight)
    c = float(nwd_c)
    stats: dict[str, int] = {"tal_calls": 0, "box_calls": 0, "scale_checked": 0}
    state: dict[str, Any] = {"stride_tensor": None, "by_anchors": {}}

    # --- 1) Patch TAL assigner similarity (pixel xyxy) ---
    assigner = criterion.assigner
    if hasattr(assigner, "iou_calculation"):
        orig_iou_calc = assigner.iou_calculation

        def _nwd_iou_calc(gt_bboxes: torch.Tensor, pd_bboxes: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
            orig = orig_iou_calc(gt_bboxes, pd_bboxes, *a, **kw)
            if w <= 0.0 or gt_bboxes.numel() == 0:
                return orig
            if not stats["scale_checked"] and gt_bboxes.numel() > 0:
                gt_max = float(gt_bboxes.detach().max().item())
                if gt_max <= 1.5:
                    raise RuntimeError(
                        f"TAL gt_bboxes max={gt_max:.4f} looks normalized rather than pixel coordinates!"
                    )
                stats["scale_checked"] = 1
            nwd = bbox_nwd_xyxy(gt_bboxes, pd_bboxes, constant=c)
            if nwd.shape != orig.shape:
                nwd = nwd.view_as(orig)
            stats["tal_calls"] += 1
            return ((1.0 - w) * orig.float() + w * nwd.clamp(min=0.0)).to(orig.dtype)

        assigner.iou_calculation = _nwd_iou_calc
    else:
        if not hasattr(tal_mod, "bbox_iou"):
            raise RuntimeError(f"tal module {tal_mod!r} missing bbox_iou and assigner lacks iou_calculation")
        orig_get_box_metrics = assigner.get_box_metrics

        def _nwd_get_box_metrics(self_a: Any, *a: Any, **kw: Any) -> Any:
            saved_iou = tal_mod.bbox_iou

            def _wrapped_tal_iou(b1: torch.Tensor, b2: torch.Tensor, *ia: Any, **ikw: Any) -> torch.Tensor:
                orig = saved_iou(b1, b2, *ia, **ikw)
                if w <= 0.0 or b1.numel() == 0:
                    return orig
                nwd = bbox_nwd_xyxy(b1, b2, constant=c)
                if nwd.shape != orig.shape:
                    nwd = nwd.view_as(orig)
                stats["tal_calls"] += 1
                return ((1.0 - w) * orig.float() + w * nwd.clamp(min=0.0)).to(orig.dtype)

            tal_mod.bbox_iou = _wrapped_tal_iou
            try:
                return orig_get_box_metrics(*a, **kw)
            finally:
                tal_mod.bbox_iou = saved_iou

        assigner.get_box_metrics = types.MethodType(_nwd_get_box_metrics, assigner)

    # --- 2) Patch BboxLoss similarity using captured stride_tensor (grid -> pixel xyxy) ---
    orig_bbox_forward = criterion.bbox_loss.forward

    def _nwd_bbox_forward(
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        *a: Any,
        **kw: Any,
    ) -> Any:
        if w <= 0.0 or not bool(fg_mask.any().item()):
            return orig_bbox_forward(
                pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, *a, **kw
            )
        n_anchors = pred_bboxes.shape[1]
        # Ultralytics 8.4.x passes stride_tensor directly as arg #9 (a[1]) or kw["stride"];
        # older versions pass 7 args and rely on criterion.stride_tensor or make_anchors cache.
        st = kw.get("stride") if "stride" in kw else (a[1] if len(a) >= 2 and torch.is_tensor(a[1]) else None)
        if not torch.is_tensor(st) or st.shape[0] != n_anchors:
            st = getattr(criterion, "stride_tensor", None)
        if not torch.is_tensor(st) or st.shape[0] != n_anchors:
            st = state["by_anchors"].get(n_anchors, state["stride_tensor"])
        if st is None or not torch.is_tensor(st) or st.shape[0] != n_anchors:
            raise RuntimeError(
                f"NWD BboxLoss failed to resolve matching stride_tensor for {n_anchors} anchors "
                f"(criterion.stride_tensor={type(getattr(criterion, 'stride_tensor', None)).__name__}, "
                f"cached_shapes={sorted(state['by_anchors'].keys())})"
            )
        st_fg = st.unsqueeze(0).expand(pred_bboxes.shape[0], -1, -1)[fg_mask].to(pred_bboxes.device).float()
        saved_box_iou = loss_mod.bbox_iou

        def _wrapped_box_iou(b1: torch.Tensor, b2: torch.Tensor, *ia: Any, **ikw: Any) -> torch.Tensor:
            orig = saved_box_iou(b1, b2, *ia, **ikw)
            if b1.shape[0] != st_fg.shape[0] or b1.shape[-1] != 4:
                raise RuntimeError(
                    f"Unexpected bbox_iou shape in BboxLoss: b1={tuple(b1.shape)}, st_fg={tuple(st_fg.shape)}"
                )
            nwd = bbox_nwd_xyxy(b1.float() * st_fg, b2.float() * st_fg, constant=c)
            if nwd.shape != orig.shape:
                nwd = nwd.view_as(orig)
            stats["box_calls"] += 1
            return ((1.0 - w) * orig.float() + w * nwd).to(orig.dtype)

        loss_mod.bbox_iou = _wrapped_box_iou
        try:
            return orig_bbox_forward(
                pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, *a, **kw
            )
        finally:
            loss_mod.bbox_iou = saved_box_iou

    base_cls = type(criterion)

    class _NWDPatchedCriterion(base_cls):  # type: ignore[misc,valid-type]
        def __call__(self, preds: Any, batch: Any) -> Any:
            saved_ma = loss_mod.make_anchors

            def _capturing_ma(*ma_a: Any, **ma_kw: Any) -> Any:
                ap, st = saved_ma(*ma_a, **ma_kw)
                st_det = st.detach()
                state["stride_tensor"] = st_det
                state["by_anchors"][int(st_det.shape[0])] = st_det
                return ap, st

            loss_mod.make_anchors = _capturing_ma
            try:
                return super().__call__(preds, batch)
            finally:
                loss_mod.make_anchors = saved_ma

    criterion.bbox_loss.forward = _nwd_bbox_forward
    criterion.__class__ = _NWDPatchedCriterion
    criterion._nwd_patched = True
    criterion._nwd_stats = stats
    return stats


def fix_single_head_assigner_stride(criterion: Any) -> bool:
    """Guard Ultralytics 8.4.x TaskAlignedAssigner reading stride[1] on single-head P2 models.

    Only pads assigner.stride in place ([s] -> [s, s]); leaves criterion.stride and
    Detect.stride untouched so box decoding and ONNX/TRT export remain single-head.
    """
    assigner = getattr(criterion, "assigner", None)
    if assigner is None or not hasattr(assigner, "stride"):
        return False
    st = assigner.stride
    if isinstance(st, list) and len(st) == 1:
        assigner.stride = [st[0], st[0]]
    elif isinstance(st, tuple) and len(st) == 1:
        assigner.stride = (st[0], st[0])
    elif torch.is_tensor(st) and st.ndim == 1 and st.numel() == 1:
        assigner.stride = torch.cat([st, st], dim=0)
    else:
        return False
    print(f"[single-head guard] padded assigner.stride -> {assigner.stride}", flush=True)
    return True


def strip_model_runtime_attrs(model: Any, attrs: tuple[str, ...]) -> dict[str, Any]:
    """Temporarily pop unpicklable closures/criterion objects from model.__dict__ before torch.save."""
    saved: dict[str, Any] = {}
    if model is None or not hasattr(model, "__dict__"):
        return saved
    for key in attrs:
        if key in model.__dict__:
            saved[key] = model.__dict__.pop(key)
    return saved


def restore_model_runtime_attrs(model: Any, saved: dict[str, Any]) -> None:
    if model is not None and saved and hasattr(model, "__dict__"):
        model.__dict__.update(saved)


def _loss_items_to_dict(items: Any) -> dict[str, torch.Tensor]:
    """Normalize Ultralytics loss_items (Tensor in older versions, dict in 8.4.253+) to a float dict."""
    if isinstance(items, dict):
        return {
            str(k): (v.detach().float() if torch.is_tensor(v) else torch.tensor(float(v)))
            for k, v in items.items()
        }
    if torch.is_tensor(items):
        flat = items.detach().float().reshape(-1)
        names = ("box", "cls", "dfl")
        return {names[i] if i < len(names) else f"item_{i}": flat[i] for i in range(flat.numel())}
    raise TypeError(f"Unsupported loss_items type: {type(items).__name__}")


def _loss_items_max_abs_diff(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    if set(a.keys()) != set(b.keys()):
        raise RuntimeError(f"loss_items keys mismatch: {sorted(a.keys())} vs {sorted(b.keys())}")
    return max(float((a[k] - b[k]).abs().max().item()) for k in a)


def preflight_verify_nwd(model: torch.nn.Module, loss_cls: Any, loss_mod: Any, tal_mod: Any, nwd_weight: float, nwd_c: float) -> None:
    """Verify patched NWD loss on a tiny synthetic batch before starting training."""
    dev = next(model.parameters()).device
    was_training = model.training
    has_args = hasattr(model, "args")
    orig_args = getattr(model, "args", None)
    if isinstance(orig_args, dict):
        merged = {"box": 7.5, "cls": 0.5, "dfl": 1.5, **orig_args}
        model.args = types.SimpleNamespace(**merged)
    model.train()
    try:
        gen = torch.Generator().manual_seed(0)
        x = torch.randn((2, 3, 128, 128), generator=gen).to(device=dev, dtype=torch.float32)
        # 20~24px targets cover >=9 anchors even on 3-head stride=8 models (preventing zero-overlap box_loss=0)
        batch = {
            "img": x,
            "batch_idx": torch.tensor([0, 1], device=dev, dtype=torch.float32),
            "cls": torch.tensor([[0.0], [0.0]], device=dev, dtype=torch.float32),
            "bboxes": torch.tensor(
                [[64.0 / 128.0, 64.0 / 128.0, 24.0 / 128.0, 24.0 / 128.0], [36.0 / 128.0, 76.0 / 128.0, 20.0 / 128.0, 20.0 / 128.0]],
                device=dev,
                dtype=torch.float32,
            ),
        }
        preds = model(x)
        crit_ref = loss_cls(model)
        fix_single_head_assigner_stride(crit_ref)
        l_ref, items_ref = crit_ref(preds, batch)
        ref_d = _loss_items_to_dict(items_ref)

        crit_zero = loss_cls(model)
        fix_single_head_assigner_stride(crit_zero)
        patch_v8_detection_loss_nwd(crit_zero, loss_mod=loss_mod, tal_mod=tal_mod, nwd_weight=0.0, nwd_c=nwd_c)
        l_zero, items_zero = crit_zero(preds, batch)
        zero_d = _loss_items_to_dict(items_zero)
        diff_zero = _loss_items_max_abs_diff(ref_d, zero_d)
        if diff_zero > 1e-5:
            raise RuntimeError(f"NWD preflight failed: w=0.0 differs from vanilla by {diff_zero:.3e}")

        crit_nwd = loss_cls(model)
        fix_single_head_assigner_stride(crit_nwd)
        stats = patch_v8_detection_loss_nwd(
            crit_nwd, loss_mod=loss_mod, tal_mod=tal_mod, nwd_weight=nwd_weight, nwd_c=nwd_c
        )
        l_nwd, items_nwd = crit_nwd(preds, batch)
        nwd_d = _loss_items_to_dict(items_nwd)
        # Second call with identical shape verifies cached stride_tensor path (Ultralytics caches make_anchors after call 1)
        with torch.no_grad():
            preds_cached = model(x)
            _, items_nwd_cached = crit_nwd(preds_cached, batch)
        nwd_cached_d = _loss_items_to_dict(items_nwd_cached)
        loss_scalar = sum(v.sum() for v in l_nwd.values()) if isinstance(l_nwd, dict) else l_nwd.sum()
        if not torch.isfinite(loss_scalar):
            raise RuntimeError(f"NWD preflight produced non-finite loss: {items_nwd}")
        if stats["tal_calls"] < 2 or stats["box_calls"] < 2:
            raise RuntimeError(f"NWD preflight hooks failed on cached second batch: stats={stats}")
        box_key = "box" if "box" in ref_d else ("box_loss" if "box_loss" in ref_d else next(iter(ref_d.keys())))
        box_ref = float(ref_d[box_key].item())
        box_nwd = float(nwd_d[box_key].item())
        box_nwd_cached = float(nwd_cached_d[box_key].item())
        box_diff = abs(box_nwd - box_ref)
        if nwd_weight > 0.0 and (box_diff <= 1e-6 or abs(box_nwd_cached - box_nwd) > 1e-5):
            raise RuntimeError(
                f"NWD preflight failed: box loss mismatch (ref={box_ref:.5f}, nwd={box_nwd:.5f}, cached={box_nwd_cached:.5f})"
            )
        loss_scalar.backward()
        model.zero_grad(set_to_none=True)
        print(
            f"[NWD preflight OK] w={nwd_weight} C={nwd_c} | tal_calls={stats['tal_calls']} box_calls={stats['box_calls']} "
            f"| w=0 diff={diff_zero:.2e} | {box_key} CIoU={box_ref:.4f} -> CIoU+NWD={box_nwd:.4f}",
            flush=True,
        )
    finally:
        if has_args:
            model.args = orig_args
        model.train(was_training)


def _first_and_last_conv2d(mod: torch.nn.Module) -> tuple[torch.nn.Conv2d, torch.nn.Conv2d]:
    convs = [m for m in mod.modules() if isinstance(m, torch.nn.Conv2d)]
    if not convs:
        raise RuntimeError(f"No Conv2d found inside {type(mod).__name__}")
    return convs[0], convs[-1]


def replace_detect_cv3_with_std_conv(model: torch.nn.Module, conv_cls: Any) -> dict[str, Any]:
    """Replace Detect.cv3 DW+PW stages (s0, s1) with standard 3x3 Conv(groups=1).

    Preserves the final 1x1 logit layer (and its Ultralytics bias_init) untouched.
    """
    detect = model.model[-1] if hasattr(model, "model") else model
    if not hasattr(detect, "cv3"):
        raise RuntimeError(f"Expected Detect head with cv3, got {type(detect).__name__}")

    before = sum(p.numel() for p in detect.cv3.parameters())
    replaced = 0
    for idx, seq in enumerate(detect.cv3):
        if len(seq) != 3 or not isinstance(seq[2], torch.nn.Conv2d):
            raise RuntimeError(f"Unexpected detect.cv3[{idx}] layout: {seq}")
        s0_first, s0_last = _first_and_last_conv2d(seq[0])
        s1_first, s1_last = _first_and_last_conv2d(seq[1])
        new_s0 = conv_cls(s0_first.in_channels, s0_last.out_channels, 3, 1)
        new_s1 = conv_cls(s1_first.in_channels, s1_last.out_channels, 3, 1)
        for nm, blk in (("s0", new_s0), ("s1", new_s1)):
            c0, _ = _first_and_last_conv2d(blk)
            if c0.groups != 1 or c0.kernel_size != (3, 3):
                raise RuntimeError(f"cv3[{idx}].{nm} replacement failed: groups={c0.groups}, k={c0.kernel_size}")
            # Match Ultralytics DetectionModel initialize_weights() BatchNorm2d hyperparameters (eps=1e-3, momentum=0.03)
            for sub in blk.modules():
                if isinstance(sub, torch.nn.BatchNorm2d):
                    sub.eps = 1e-3
                    sub.momentum = 0.03
        seq[0] = new_s0
        seq[1] = new_s1
        replaced += 1

    after = sum(p.numel() for p in detect.cv3.parameters())
    if after <= before:
        raise RuntimeError(f"Expected cv3 params to grow after replacing DW with std Conv3x3: {before} -> {after}")
    info = {"heads_replaced": replaced, "cv3_params_before": before, "cv3_params_after": after, "delta": after - before}
    print(f"[cls_std OK] replaced {replaced} head(s) cv3 DW+PW -> Std Conv3x3x2 | params {before:,} -> {after:,} (+{after-before:,})", flush=True)
    return info


def slim_detect_cv2_channels(model: torch.nn.Module, conv_cls: Any, box_c2: int) -> dict[str, Any]:
    """Slim Detect.cv2 regression branch intermediate width (e.g. 64 -> 32) while keeping reg_max intact.

    Pairs with --cls-std to form an Asymmetric Task-Head (slim 32ch box regression + dense 32ch cls).
    """
    if box_c2 <= 0:
        raise ValueError(f"box_c2 must be positive, got {box_c2}")
    detect = model.model[-1] if hasattr(model, "model") else model
    if not hasattr(detect, "cv2"):
        raise RuntimeError(f"Expected Detect head with cv2, got {type(detect).__name__}")

    before = sum(p.numel() for p in detect.cv2.parameters())
    slimmed = 0
    for idx, seq in enumerate(detect.cv2):
        if len(seq) != 3 or not isinstance(seq[2], torch.nn.Conv2d):
            raise RuntimeError(f"Unexpected detect.cv2[{idx}] layout: {seq}")
        s0_first, _ = _first_and_last_conv2d(seq[0])
        c_in = s0_first.in_channels
        c_out = seq[2].out_channels
        new_s0 = conv_cls(c_in, box_c2, 3, 1)
        new_s1 = conv_cls(box_c2, box_c2, 3, 1)
        for blk in (new_s0, new_s1):
            for sub in blk.modules():
                if isinstance(sub, torch.nn.BatchNorm2d):
                    sub.eps = 1e-3
                    sub.momentum = 0.03
        new_pred = torch.nn.Conv2d(box_c2, c_out, 1)
        # Preserve Ultralytics Detect.bias_init() on cv2 output (constant 1.0)
        if seq[2].bias is not None and new_pred.bias is not None:
            with torch.no_grad():
                new_pred.bias.copy_(seq[2].bias)
        seq[0] = new_s0
        seq[1] = new_s1
        seq[2] = new_pred
        slimmed += 1

    after = sum(p.numel() for p in detect.cv2.parameters())
    info = {
        "heads_slimmed": slimmed,
        "box_c2": int(box_c2),
        "cv2_params_before": before,
        "cv2_params_after": after,
        "delta": after - before,
    }
    print(
        f"[box_c2 OK] slimmed {slimmed} head(s) cv2 -> {box_c2}ch | params {before:,} -> {after:,} ({after-before:+,})",
        flush=True,
    )
    return info


def share_detect_head_convs(model: torch.nn.Module, conv_cls: Any) -> dict[str, Any]:
    """Share Conv3x3 (s0, s1) and 1x1 pred weights across Detect heads while keeping per-scale BN.

    When head[i] has a different input width than head[0] (e.g. P3=64 vs P2=32), inserts a 1x1
    channel alignment Conv(c_in -> ref_c_in, k=1) before the shared s0 Conv3x3. Must be called
    after replace_detect_cv3_with_std_conv() when --cls-std is enabled.
    """
    detect = model.model[-1] if hasattr(model, "model") else model
    if not (hasattr(detect, "cv2") and hasattr(detect, "cv3")):
        raise RuntimeError(f"Expected Detect head with cv2/cv3, got {type(detect).__name__}")
    n_heads = len(detect.cv2)
    if n_heads < 2:
        raise RuntimeError(f"--shared-head requires >=2 Detect heads, got {n_heads}")

    before = sum(p.numel() for p in detect.parameters())
    model_before = sum(p.numel() for p in model.parameters())

    for branch_name in ("cv2", "cv3"):
        branch = getattr(detect, branch_name)
        ref_seq = branch[0]
        ref_s0_first, ref_s0_last = _first_and_last_conv2d(ref_seq[0])
        ref_s1_first, ref_s1_last = _first_and_last_conv2d(ref_seq[1])
        if ref_s0_first is not ref_s0_last or ref_s1_first is not ref_s1_last:
            raise RuntimeError(
                f"--shared-head expects standard single-Conv stages in {branch_name}[0] (enable --cls-std for cv3)"
            )
        ref_c_in = ref_s0_first.in_channels
        ref_c_s0_out = ref_s0_first.out_channels
        ref_c_s1_out = ref_s1_first.out_channels

        for idx in range(1, n_heads):
            seq = branch[idx]
            s0_first, _ = _first_and_last_conv2d(seq[0])
            c_in = s0_first.in_channels
            s0_shared = conv_cls(ref_c_in, ref_c_s0_out, 3, 1)
            s0_shared.conv.weight = ref_s0_first.weight
            s1_shared = conv_cls(ref_c_s0_out, ref_c_s1_out, 3, 1)
            s1_shared.conv.weight = ref_s1_first.weight
            for blk in (s0_shared, s1_shared):
                for sub in blk.modules():
                    if isinstance(sub, torch.nn.BatchNorm2d):
                        sub.eps = 1e-3
                        sub.momentum = 0.03
            if c_in != ref_c_in:
                align = conv_cls(c_in, ref_c_in, 1, 1)
                for sub in align.modules():
                    if isinstance(sub, torch.nn.BatchNorm2d):
                        sub.eps = 1e-3
                        sub.momentum = 0.03
                seq[0] = torch.nn.Sequential(align, s0_shared)
            else:
                seq[0] = s0_shared
            seq[1] = s1_shared
            seq[2].weight = ref_seq[2].weight
            if ref_seq[2].bias is not None and seq[2].bias is not None:
                seq[2].bias = ref_seq[2].bias

    after = sum(p.numel() for p in detect.parameters())
    model_after = sum(p.numel() for p in model.parameters())
    if after >= before:
        raise RuntimeError(f"Expected shared Detect params to decrease: {before} -> {after}")
    info = {
        "heads_shared": n_heads,
        "detect_params_before": before,
        "detect_params_after": after,
        "delta": after - before,
        "model_unique_params_pre_fuse": model_after,
    }
    print(
        f"[shared_head OK] tied {n_heads} heads (cv2+cv3 Conv3x3+1x1, per-scale BN) | "
        f"detect {before:,} -> {after:,} ({after-before:+,}) | model unique {model_before:,} -> {model_after:,}",
        flush=True,
    )
    return info


_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def write_random_fast_train_list(
    data_dir: Path,
    run_dir: Path,
    *,
    fraction: float = 0.2,
    seed: int = 42,
    img_size: int = 640,
) -> tuple[Path, dict[str, Any]]:
    """Build a deterministic random subset txt list so Ultralytics does NOT take a biased prefix slice."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    img_dir = (data_dir / "images" / "train").resolve()
    lbl_dir = (data_dir / "labels" / "train").resolve()
    if "images" not in img_dir.parts:
        raise RuntimeError(f"Expected 'images' directory component for Ultralytics label lookup: {img_dir}")
    all_imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMG_EXTS)
    if not all_imgs:
        raise RuntimeError(f"No training images found under {img_dir}")
    k = max(1, min(len(all_imgs), int(round(len(all_imgs) * float(fraction)))))
    rng = random.Random(int(seed))
    picked = sorted(rng.sample(all_imgs, k))
    pct = int(round(fraction * 100))
    txt_path = (run_dir / f"train_fast{pct}.txt").resolve()
    txt_path.write_text("\n".join(str(p) for p in picked) + "\n", encoding="utf-8")

    # Quick sanity stats: sequence prefix coverage & <16px share (max(w, h) in img_size px)
    prefixes = Counter(p.stem[:2] for p in picked)
    n_boxes = n_tiny = 0
    for p in picked:
        lp = lbl_dir / f"{p.stem}.txt"
        if not lp.is_file():
            continue
        for line in lp.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            w_px = float(parts[3]) * float(img_size)
            h_px = float(parts[4]) * float(img_size)
            n_boxes += 1
            if max(w_px, h_px) < 16.0:
                n_tiny += 1
    tiny_pct = (100.0 * n_tiny / n_boxes) if n_boxes else 0.0
    stats = {
        "total_images": len(all_imgs),
        "picked_images": len(picked),
        "fraction": float(fraction),
        "seed": int(seed),
        "prefix_counts": dict(sorted(prefixes.items())),
        "boxes": n_boxes,
        "tiny_max_lt16_pct": round(tiny_pct, 2),
        "txt_path": str(txt_path),
    }
    print(
        f"[fast random subset] {len(picked)}/{len(all_imgs)} imgs (frac={fraction}, seed={seed}) -> {txt_path.name} "
        f"| prefixes={dict(sorted(prefixes.items()))} | boxes={n_boxes} | max(w,h)<16px={tiny_pct:.2f}%",
        flush=True,
    )
    return txt_path, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Ultralytics YOLO11n-P2 with optional CIoU+NWD and std Conv3x3 cv3")
    parser.add_argument("--model", required=True, help="Output folder name under baselines/external/")
    parser.add_argument("--ultralytics-spec", required=True, help="Path to yolo11n-p2 YAML spec")
    parser.add_argument("--data-dir", default="data/Det_Fly")
    parser.add_argument("--out-root", default=str(PROJECT_DIR / "baselines" / "external"))
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--nwd-weight", type=float, default=0.5)
    parser.add_argument("--nwd-c", type=float, default=12.0)
    parser.add_argument("--cls-std", action="store_true", help="Replace Detect.cv3 DW+PW with standard Conv3x3x2")
    parser.add_argument("--box-c2", type=int, default=0, help="Slim Detect.cv2 intermediate channels (e.g. 32); 0 keeps default")
    parser.add_argument("--shared-head", action="store_true", help="Share Detect cv2+cv3 conv weights across heads with per-scale BN")
    parser.add_argument("--dual-shared-head", action="store_true", help="Install #17 Cross-Scale Semi-Decoupled DualSharedDetect head")
    parser.add_argument("--task-gate", action="store_true", help="#17a: add TaskAdaptiveGate inside DualSharedDetect")
    parser.add_argument("--head-scale", action="store_true", help="#17b: add FCOS learnable per-level Box Scale_i inside DualSharedDetect")
    parser.add_argument("--head-repconv", action="store_true", help="#17c: use training-time RepConv inside DualSharedDetect")
    parser.add_argument("--p2-sem-gate", action="store_true", help="#17d: replace FPN P2 entry layer 18 Concat with P3->P2 SemanticGuidedConcat")
    parser.add_argument("--cls-gain", type=float, default=None)
    parser.add_argument("--box-gain", type=float, default=None)
    parser.add_argument("--dfl-gain", type=float, default=None)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--fast-fraction", type=float, default=0.2, help="Random subset fraction when --fast is set")
    parser.add_argument("--export-trt", action="store_true")
    parser.add_argument("--latency-warmup", type=int, default=20)
    parser.add_argument("--latency-runs", type=int, default=100)
    parser.add_argument("--device", default=None)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.modules.conv import Conv as ULConv
    import ultralytics.utils.loss as ul_loss
    import ultralytics.utils.tal as ul_tal

    data_dir = (ROOT / args.data_dir).resolve() if not Path(args.data_dir).is_absolute() else Path(args.data_dir).resolve()
    nc, names = load_dataset_meta(data_dir)
    device = resolve_device(args.device)
    out_group = Path(args.out_root).resolve() / args.model
    out_group.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    fast_tag = "_fast" if args.fast else ""
    run_name = args.name or f"{today}_001_{args.model}_scratch_seed{args.seed}{fast_tag}_V1"
    run_dir = out_group / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    data_yaml_p = _write_ultralytics_data_yaml(run_dir, data_dir, nc, names)
    fast_stats: dict[str, Any] = {}
    if args.fast:
        fast_txt, fast_stats = write_random_fast_train_list(
            data_dir, run_dir, fraction=float(args.fast_fraction), seed=int(args.seed), img_size=int(args.img_size)
        )
        data_yaml_p.write_text(
            "\n".join(
                [
                    f"path: {data_dir.resolve()}",
                    f"train: {fast_txt}",
                    "val: images/val",
                    "test: images/test",
                    f"nc: {nc}",
                    f"names: {names}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    nwd_weight = float(args.nwd_weight)
    nwd_c = float(args.nwd_c)
    cls_std = bool(args.cls_std)
    box_c2 = int(args.box_c2)
    shared_head = bool(args.shared_head)
    dual_shared_head = bool(args.dual_shared_head)
    task_gate = bool(args.task_gate)
    head_scale = bool(args.head_scale)
    head_repconv = bool(args.head_repconv)
    p2_sem_gate = bool(args.p2_sem_gate)
    if (task_gate or head_scale or head_repconv) and not dual_shared_head:
        raise ValueError("--task-gate / --head-scale / --head-repconv require --dual-shared-head")
    if dual_shared_head and (cls_std or box_c2 > 0 or shared_head):
        raise ValueError("--dual-shared-head already replaces Detect; do not combine with --cls-std/--box-c2/--shared-head")

    cls_std_info: dict[str, Any] = {}
    box_c2_info: dict[str, Any] = {}
    shared_head_info: dict[str, Any] = {}
    dual_shared_info: dict[str, Any] = {}
    p2_sem_gate_info: dict[str, Any] = {}

    if dual_shared_head or p2_sem_gate:
        from src.models.detection.YOLO.ultralytics_heads import (
            install_dual_shared_detect,
            install_p2_semantic_gate,
        )

    def _apply_arch_mods(m: torch.nn.Module) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {
            "cls_std": {},
            "box_c2": {},
            "shared_head": {},
            "dual_shared": {},
            "p2_sem_gate": {},
        }
        if p2_sem_gate:
            out["p2_sem_gate"] = install_p2_semantic_gate(m)
        if dual_shared_head:
            out["dual_shared"] = install_dual_shared_detect(
                m,
                c_mid=32,
                use_task_gate=task_gate,
                use_scale=head_scale,
                use_repconv=head_repconv,
            )
        else:
            if cls_std:
                out["cls_std"] = replace_detect_cv3_with_std_conv(m, ULConv)
            if box_c2 > 0:
                out["box_c2"] = slim_detect_cv2_channels(m, ULConv, box_c2)
            if shared_head:
                out["shared_head"] = share_detect_head_convs(m, ULConv)
        return out

    _RUNTIME_ATTRS = ("init_criterion", "criterion", "_nwd_live_stats", "_cls_std_info")

    class CustomDetectionTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            m = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            infos = _apply_arch_mods(m)
            self._saved_cls_std_info = infos["cls_std"]
            self._saved_box_c2_info = infos["box_c2"]
            self._saved_shared_head_info = infos["shared_head"]
            self._saved_dual_shared_info = infos["dual_shared"]
            self._saved_p2_sem_gate_info = infos["p2_sem_gate"]
            orig_init_crit = m.init_criterion
            live_stats: list[dict[str, int]] = []
            self._saved_nwd_stats = live_stats

            def _init_custom_criterion():
                crit = orig_init_crit()
                fix_single_head_assigner_stride(crit)
                if nwd_weight > 0.0:
                    st = patch_v8_detection_loss_nwd(
                        crit, loss_mod=ul_loss, tal_mod=ul_tal, nwd_weight=nwd_weight, nwd_c=nwd_c
                    )
                    live_stats.append(st)
                    print(
                        f"[NWD hook attached] w={nwd_weight} C={nwd_c} criterion={type(crit).__name__}",
                        flush=True,
                    )
                return crit

            m.init_criterion = _init_custom_criterion
            return m

        def save_model(self):
            # Strip unpicklable closure/criterion objects from model & EMA before torch.save.
            ema_model = getattr(getattr(self, "ema", None), "ema", None)
            saved_m = strip_model_runtime_attrs(self.model, _RUNTIME_ATTRS)
            saved_e = strip_model_runtime_attrs(ema_model, _RUNTIME_ATTRS)
            try:
                return super().save_model()
            finally:
                restore_model_runtime_attrs(self.model, saved_m)
                restore_model_runtime_attrs(ema_model, saved_e)

    raw_spec = Path(args.ultralytics_spec)
    spec = str(raw_spec.resolve()) if raw_spec.exists() else str(args.ultralytics_spec)
    probe = YOLO(spec)
    _apply_arch_mods(probe.model)
    init_params = sum(p.numel() for p in probe.model.parameters())
    tags = "".join(
        [
            "+NWD" if nwd_weight > 0 else "",
            "+clsStd" if cls_std else "",
            f"+boxC{box_c2}" if box_c2 > 0 else "",
            "+sharedHead" if shared_head else "",
            "+dualShared" if dual_shared_head else "",
            "+taskGate" if task_gate else "",
            "+scale" if head_scale else "",
            "+rep" if head_repconv else "",
            "+p2SemGate" if p2_sem_gate else "",
        ]
    )
    print(
        f"=== [Ultralytics YOLO{tags}] "
        f"model={args.model} spec={spec} init_params={init_params:,} ({init_params/1e6:.3f}M) "
        f"nwd_w={nwd_weight} nwd_c={nwd_c} cls_std={cls_std} box_c2={box_c2} shared_head={shared_head} "
        f"dual_shared={dual_shared_head} gate={task_gate} scale={head_scale} rep={head_repconv} p2_sem={p2_sem_gate} "
        f"ep={args.epochs} fast={args.fast} ===",
        flush=True,
    )
    if nwd_weight > 0.0:
        preflight_verify_nwd(
            probe.model.to(device), ul_loss.v8DetectionLoss, ul_loss, ul_tal, nwd_weight=nwd_weight, nwd_c=nwd_c
        )
    del probe

    train_kwargs: dict[str, Any] = {
        "model": spec,
        "data": str(data_yaml_p),
        "epochs": int(args.epochs),
        "imgsz": int(args.img_size),
        "batch": int(args.batch_size),
        "seed": int(args.seed),
        "workers": int(args.num_workers),
        "device": 0 if device.type == "cuda" else "cpu",
        "optimizer": "SGD",
        "lr0": float(args.lr),
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "mosaic": 1.0,
        "close_mosaic": int(args.close_mosaic),
        "fliplr": 0.5,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "project": str(run_dir),
        "name": "ultralytics_train",
        "exist_ok": True,
        # Random subset is handled via train_fast*.txt when --fast is set; keep fraction=1.0
        # so Ultralytics never truncates to a biased sequential prefix slice.
        "fraction": 1.0,
        "amp": bool(args.amp),
        "verbose": True,
    }
    if args.cls_gain is not None:
        train_kwargs["cls"] = float(args.cls_gain)
    if args.box_gain is not None:
        train_kwargs["box"] = float(args.box_gain)
    if args.dfl_gain is not None:
        train_kwargs["dfl"] = float(args.dfl_gain)

    total_tal = total_box = 0
    trainer = CustomDetectionTrainer(overrides=train_kwargs)
    trainer.train()
    cls_std_info = getattr(trainer, "_saved_cls_std_info", {})
    box_c2_info = getattr(trainer, "_saved_box_c2_info", {})
    shared_head_info = getattr(trainer, "_saved_shared_head_info", {})
    dual_shared_info = getattr(trainer, "_saved_dual_shared_info", {})
    p2_sem_gate_info = getattr(trainer, "_saved_p2_sem_gate_info", {})
    if nwd_weight > 0.0:
        live_stats = getattr(trainer, "_saved_nwd_stats", [])
        total_tal = sum(s.get("tal_calls", 0) for s in live_stats)
        total_box = sum(s.get("box_calls", 0) for s in live_stats)
        print(f"[NWD train verified] total_tal_calls={total_tal:,} total_box_calls={total_box:,}", flush=True)
        if total_tal == 0 or total_box < max(1, total_tal // 2):
            raise RuntimeError(f"NWD hooks under-triggered during training! tal={total_tal} box={total_box}")

    best_pt = run_dir / "ultralytics_train" / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = run_dir / "ultralytics_train" / "weights" / "last.pt"
    eval_model = YOLO(str(best_pt))

    def _collect_split(split_name: str, iou_thres: float = 0.6):
        ds = YoloDetDataset(data_dir / "images" / split_name, data_dir / "labels" / split_name, int(args.img_size), train=False)
        n = len(ds)
        eval_bs = max(1, min(int(args.batch_size), 32))
        recs = []
        dev_arg = 0 if device.type == "cuda" else "cpu"
        t0 = time.perf_counter()
        for start in range(0, n, eval_bs):
            end = min(n, start + eval_bs)
            imgs_bgr, lbls = [], []
            for idx in range(start, end):
                im_u8, lbl = ds[idx]
                imgs_bgr.append(im_u8.permute(1, 2, 0).numpy()[:, :, ::-1].copy())
                lbls.append(lbl)
            results = eval_model.predict(
                source=imgs_bgr, imgsz=int(args.img_size), conf=0.001, iou=iou_thres,
                max_det=300, batch=len(imgs_bgr), device=dev_arg, verbose=False,
            )
            for res, lbl in zip(results, lbls):
                if res.boxes is not None and len(res.boxes) > 0:
                    det = torch.cat(
                        [res.boxes.xyxy.detach().cpu(), res.boxes.conf.detach().cpu().unsqueeze(1), res.boxes.cls.detach().cpu().unsqueeze(1)],
                        dim=1,
                    )
                else:
                    det = torch.zeros((0, 6), dtype=torch.float32)
                gt_b = xywh2xyxy(lbl[:, 1:5]) * float(args.img_size) if lbl.numel() > 0 else torch.zeros((0, 4))
                gt_c = lbl[:, 0] if lbl.numel() > 0 else torch.zeros((0,))
                recs.append((det, gt_b, gt_c))
        print(f"  [eval:{split_name}] {n} imgs done in {time.perf_counter()-t0:.1f}s", flush=True)
        return recs

    val_res = evaluate_det_predictions(_collect_split("val"), names)
    test_res = evaluate_det_predictions(_collect_split("test"), names)
    cost = _bench_pt_module(
        eval_model.model, int(args.img_size), device, warmup=args.latency_warmup, runs=args.latency_runs, do_fuse=True
    )
    export_info = (
        _try_export_ultralytics_trt(best_pt, int(args.img_size), device, warmup=args.latency_warmup, runs=args.latency_runs)
        if args.export_trt
        else {}
    )
    summary = {
        "framework": "ultralytics_yolo_nwd" if nwd_weight > 0.0 else "ultralytics_yolo",
        "model": args.model,
        "spec": spec,
        "init_mode": "scratch",
        "nwd_weight": nwd_weight,
        "nwd_c": nwd_c,
        "nwd_calls": {"tal": total_tal, "box": total_box},
        "cls_std": cls_std,
        "cls_std_info": cls_std_info,
        "box_c2": box_c2,
        "box_c2_info": box_c2_info,
        "shared_head": shared_head,
        "shared_head_info": shared_head_info,
        "dual_shared_head": dual_shared_head,
        "dual_shared_info": dual_shared_info,
        "p2_sem_gate": p2_sem_gate,
        "p2_sem_gate_info": p2_sem_gate_info,
        "cls_gain": args.cls_gain,
        "run_name": run_dir.name,
        "data_dir": str(data_dir),
        "img_size": int(args.img_size),
        "epochs": int(args.epochs),
        "amp": bool(args.amp),
        "fast": bool(args.fast),
        "fast_mode": "random_subset" if args.fast else "full",
        "fast_subset": fast_stats,
        "best_pt": str(best_pt),
        "cost": cost,
        "export": export_info,
        "eval": {"val": val_res, "test": test_res},
        "status": "completed",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[FINAL {args.model}] test mAP50={test_res['map50']*100:.2f}% mAP50-95={test_res['map']*100:.2f}% "
        f"P={test_res['precision']*100:.2f}% R={test_res['recall']*100:.2f}% <16px={test_res['tiny_recall']*100:.2f}% "
        f"TP/FP/FN={test_res['tp_at_conf']}/{test_res['fp_at_conf']}/{test_res['fn_at_conf']} | "
        f"params={cost['params_m']}M FLOPs={cost['gflops']}G trt={export_info.get('trt_fp16_mean_ms', '-')}ms",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
