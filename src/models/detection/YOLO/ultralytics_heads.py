"""Importable Ultralytics-compatible modules for #17 / #17a / #17b / #17c / #17d ablations.

Keeping these nn.Module subclasses in a top-level importable module under `src/` guarantees
that `torch.save` / `YOLO(best.pt)` / `ModelEMA` / `model.fuse()` / ONNX / TensorRT FP16
export all serialize and deserialize cleanly without `__main__` pickle issues.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv as ULConv
from ultralytics.nn.modules.conv import RepConv as ULRepConv
from ultralytics.nn.modules.head import Detect as ULDetect


def _set_ultralytics_bn_hparams(mod: nn.Module) -> None:
    """Match Ultralytics DetectionModel initialize_weights() BatchNorm2d defaults."""
    for sub in mod.modules():
        if isinstance(sub, nn.BatchNorm2d):
            sub.eps = 1e-3
            sub.momentum = 0.03


def _make_conv3x3(c1: int, c2: int, use_repconv: bool) -> nn.Module:
    if use_repconv:
        blk: nn.Module = ULRepConv(c1, c2, k=3, s=1, p=1, act=True, bn=(c1 == c2))
    else:
        blk = ULConv(c1, c2, 3, 1)
    _set_ultralytics_bn_hparams(blk)
    return blk


def _tie_conv3x3_weights(src: nn.Module, dst: nn.Module) -> None:
    """Tie convolution kernel parameters from `src` to `dst` while keeping per-scale BN independent."""
    if isinstance(src, ULRepConv) and isinstance(dst, ULRepConv):
        dst.conv1.conv.weight = src.conv1.conv.weight
        dst.conv2.conv.weight = src.conv2.conv.weight
    elif isinstance(src, ULConv) and isinstance(dst, ULConv):
        dst.conv.weight = src.conv.weight
    else:
        raise TypeError(f"Cannot tie mismatched conv block types: {type(src).__name__} vs {type(dst).__name__}")


class TaskAdaptiveGate(nn.Module):
    """Lightweight GAP-based dual-task channel reweighting for semi-decoupled shared features (#17a).

    Starts at exact identity (2 * sigmoid(0) == 1.0) via zero-init on final 1x1 projections,
    allowing Box and Cls branches to dynamically select task-specific channels in (0, 2).
    """

    def __init__(self, channels: int = 32, reduction: int = 2) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc_box = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=True),
        )
        self.fc_cls = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=True),
        )
        for branch in (self.fc_box, self.fc_cls):
            nn.init.zeros_(branch[2].weight)
            nn.init.zeros_(branch[2].bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.pool(x)
        w_box = 2.0 * torch.sigmoid(self.fc_box(s))
        w_cls = 2.0 * torch.sigmoid(self.fc_cls(s))
        return x * w_box, x * w_cls


class SemanticGuidedConcat(nn.Module):
    """P3 -> P2 Semantic-Guided Gate + Concat drop-in replacement for FPN P2 entry layer 18 (#17d).

    Expects `x = [x_sem (upsampled FPN P3), x_det (Backbone P2)]` and outputs `cat([x_sem, x_det_gated], 1)`.
    Uses zero-init residual-safe gating `2 * sigmoid(0) == 1.0` for both channel and spatial gates
    so high-frequency background clutter on Backbone P2 can be suppressed without dropping weak tiny drones.
    """

    def __init__(self, c_sem: int, c_det: int, dimension: int = 1) -> None:
        super().__init__()
        self.d = int(dimension)
        mid_ch = max(8, c_sem // 4)
        mid_sp = max(8, c_sem // 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.ch_gate = nn.Sequential(
            nn.Conv2d(c_sem, mid_ch, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, c_det, 1, bias=True),
        )
        self.sp_reduce = ULConv(c_sem, mid_sp, 1, 1)
        _set_ultralytics_bn_hparams(self.sp_reduce)
        self.sp_conv = nn.Conv2d(mid_sp, 1, 3, padding=1, bias=True)
        nn.init.zeros_(self.ch_gate[2].weight)
        nn.init.zeros_(self.ch_gate[2].bias)
        nn.init.zeros_(self.sp_conv.weight)
        nn.init.zeros_(self.sp_conv.bias)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        x_sem, x_det = x[0], x[1]
        g_ch = 2.0 * torch.sigmoid(self.ch_gate(self.pool(x_sem)))
        g_sp = 2.0 * torch.sigmoid(self.sp_conv(self.sp_reduce(x_sem)))
        x_det_gated = x_det * g_ch * g_sp
        return torch.cat((x_sem, x_det_gated), self.d)


class DualSharedDetect(ULDetect):
    """Cross-scale (P2/P3) + Semi-decoupled (Box/Cls shared s0) Detect head (#17 / #17a / #17b / #17c).

    Architecture per scale i in [0..nl-1]:
        x[i] -> align[i] (Identity if c==c_mid else Conv1x1)
             -> shared_stem[i] (Conv3x3 or RepConv, weights tied across scales, per-scale BN)
             -> [optional TaskAdaptiveGate (#17a)] -> (f_box, f_cls)
                ├─> cv2[i]: box_s1 (tied Conv3x3/RepConv, per-scale BN) -> box_pred (tied 1x1) [* scale_i (#17b)]
                └─> cv3[i]: cls_s1 (tied Conv3x3/RepConv, per-scale BN) -> cls_pred (tied 1x1)
    """

    def __init__(
        self,
        nc: int = 80,
        ch: tuple[int, ...] = (),
        *,
        c_mid: int = 32,
        reg_max: int = 16,
        use_task_gate: bool = False,
        use_scale: bool = False,
        use_repconv: bool = False,
    ) -> None:
        super().__init__(nc=nc, ch=ch)
        self.reg_max = int(reg_max)
        self.no = self.nc + self.reg_max * 4
        self.c_mid = int(c_mid)
        self.use_task_gate = bool(use_task_gate)
        self.use_scale = bool(use_scale)
        self.use_repconv = bool(use_repconv)

        # Remove unused end2end one2one branches if parent created them (keep pure one2many YOLO11)
        for attr in ("one2one_cv2", "one2one_cv3"):
            if hasattr(self, attr):
                delattr(self, attr)

        # Per-scale channel alignment to c_mid
        align_list = []
        for c_in in ch:
            if int(c_in) == self.c_mid:
                align_list.append(nn.Identity())
            else:
                al = ULConv(int(c_in), self.c_mid, 1, 1)
                _set_ultralytics_bn_hparams(al)
                align_list.append(al)
        self.align = nn.ModuleList(align_list)

        # Cross-scale tied s0 stem (independent per-scale BN)
        stem_list = [_make_conv3x3(self.c_mid, self.c_mid, use_repconv=self.use_repconv) for _ in range(self.nl)]
        for i in range(1, self.nl):
            _tie_conv3x3_weights(stem_list[0], stem_list[i])
        self.shared_stem = nn.ModuleList(stem_list)

        # Optional #17a Task-Adaptive Gate
        self.task_gate: TaskAdaptiveGate | None = TaskAdaptiveGate(self.c_mid) if self.use_task_gate else None

        # Cross-scale tied Box s1 + 1x1 pred (independent per-scale BN)
        box_s1_list = [_make_conv3x3(self.c_mid, self.c_mid, use_repconv=self.use_repconv) for _ in range(self.nl)]
        box_pred_list = [nn.Conv2d(self.c_mid, 4 * self.reg_max, 1) for _ in range(self.nl)]
        for i in range(1, self.nl):
            _tie_conv3x3_weights(box_s1_list[0], box_s1_list[i])
            box_pred_list[i].weight = box_pred_list[0].weight
            box_pred_list[i].bias = box_pred_list[0].bias
        self.cv2 = nn.ModuleList(nn.Sequential(box_s1_list[i], box_pred_list[i]) for i in range(self.nl))

        # Cross-scale tied Cls s1 + 1x1 pred (independent per-scale BN)
        cls_s1_list = [_make_conv3x3(self.c_mid, self.c_mid, use_repconv=self.use_repconv) for _ in range(self.nl)]
        cls_pred_list = [nn.Conv2d(self.c_mid, self.nc, 1) for _ in range(self.nl)]
        for i in range(1, self.nl):
            _tie_conv3x3_weights(cls_s1_list[0], cls_s1_list[i])
            cls_pred_list[i].weight = cls_pred_list[0].weight
            cls_pred_list[i].bias = cls_pred_list[0].bias
        self.cv3 = nn.ModuleList(nn.Sequential(cls_s1_list[i], cls_pred_list[i]) for i in range(self.nl))

        # Optional #17b FCOS learnable per-level box scale factors
        self.box_scales: nn.ParameterList | None = (
            nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(self.nl)]) if self.use_scale else None
        )

    def forward_head(
        self,
        x: list[torch.Tensor],
        box_head: nn.Module | None = None,
        cls_head: nn.Module | None = None,
    ) -> dict[str, torch.Tensor]:
        if box_head is None or cls_head is None:
            return {}
        bs = x[0].shape[0]
        box_outs = []
        cls_outs = []
        for i in range(self.nl):
            f = self.shared_stem[i](self.align[i](x[i]))
            if self.task_gate is not None:
                f_box, f_cls = self.task_gate(f)
            else:
                f_box = f_cls = f
            b = box_head[i](f_box)
            if self.box_scales is not None:
                b = b * self.box_scales[i]
            c = cls_head[i](f_cls)
            box_outs.append(b.view(bs, 4 * self.reg_max, -1))
            cls_outs.append(c.view(bs, self.nc, -1))
        return {"boxes": torch.cat(box_outs, dim=-1), "scores": torch.cat(cls_outs, dim=-1), "feats": x}


def install_dual_shared_detect(
    model: nn.Module,
    *,
    c_mid: int = 32,
    use_task_gate: bool = False,
    use_scale: bool = False,
    use_repconv: bool = False,
) -> dict[str, Any]:
    """Replace model.model[-1] (Ultralytics Detect) with DualSharedDetect preserving metadata and bias_init."""
    old_det = model.model[-1]
    if not isinstance(old_det, ULDetect):
        raise RuntimeError(f"Expected Ultralytics Detect at model.model[-1], got {type(old_det).__name__}")
    in_chs = tuple(seq[0].conv.in_channels if hasattr(seq[0], "conv") else next(m.in_channels for m in seq[0].modules() if isinstance(m, nn.Conv2d)) for seq in old_det.cv2)
    if len(in_chs) < 2:
        raise RuntimeError(f"DualSharedDetect requires >=2 heads, got {in_chs}")

    before_det = sum(p.numel() for p in old_det.parameters())
    before_model = sum(p.numel() for p in model.parameters())

    new_det = DualSharedDetect(
        nc=int(old_det.nc),
        ch=in_chs,
        c_mid=c_mid,
        reg_max=int(old_det.reg_max),
        use_task_gate=use_task_gate,
        use_scale=use_scale,
        use_repconv=use_repconv,
    )
    new_det.stride = old_det.stride.clone()
    new_det.dfl = copy.deepcopy(old_det.dfl)
    new_det.end2end = bool(getattr(old_det, "end2end", False))
    for attr in ("i", "f", "type"):
        if hasattr(old_det, attr):
            setattr(new_det, attr, getattr(old_det, attr))

    # Preserve Ultralytics bias_init on shared 1x1 box & cls outputs
    with torch.no_grad():
        if old_det.cv2[0][-1].bias is not None and new_det.cv2[0][-1].bias is not None:
            new_det.cv2[0][-1].bias.copy_(old_det.cv2[0][-1].bias)
        if old_det.cv3[0][-1].bias is not None and new_det.cv3[0][-1].bias is not None:
            new_det.cv3[0][-1].bias.copy_(old_det.cv3[0][-1].bias)

    new_det.np = sum(x.numel() for x in new_det.parameters())
    model.model[-1] = new_det

    after_det = sum(p.numel() for p in new_det.parameters())
    after_model = sum(p.numel() for p in model.parameters())
    info = {
        "in_chs": list(in_chs),
        "c_mid": int(c_mid),
        "use_task_gate": bool(use_task_gate),
        "use_scale": bool(use_scale),
        "use_repconv": bool(use_repconv),
        "detect_params_before": before_det,
        "detect_params_after": after_det,
        "model_unique_params_pre_fuse": after_model,
        "delta": after_model - before_model,
    }
    print(
        f"[dual_shared_head OK] ch={list(in_chs)} c_mid={c_mid} gate={use_task_gate} scale={use_scale} rep={use_repconv} | "
        f"detect {before_det:,} -> {after_det:,} | model unique {before_model:,} -> {after_model:,} ({after_model-before_model:+,})",
        flush=True,
    )
    return info


def install_p2_semantic_gate(model: nn.Module, layer_idx: int = 18) -> dict[str, Any]:
    """Replace FPN P2 entry Concat (layer 18: cat [up(P3), backbone P2]) with SemanticGuidedConcat (#17d)."""
    mod = model.model[layer_idx]
    f = getattr(mod, "f", None)
    if f != [-1, 2]:
        raise RuntimeError(f"Expected FPN P2 entry Concat with f=[-1, 2] at layer {layer_idx}, got {type(mod).__name__} f={f}")

    # Infer exact runtime (c_sem, c_det) entering layer_idx via a tiny 64x64 forward hook
    captured: list[tuple[int, int]] = []

    def _hook(_m: nn.Module, inp: tuple[Any, ...]) -> None:
        xs = inp[0]
        captured.append((int(xs[0].shape[1]), int(xs[1].shape[1])))

    was_training = model.training
    dev = next(model.parameters()).device
    handle = mod.register_forward_pre_hook(_hook)
    try:
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 3, 64, 64, device=dev))
    finally:
        handle.remove()
        model.train(was_training)
    if not captured:
        raise RuntimeError(f"Failed to capture input channels at layer {layer_idx}")
    c_sem, c_det = captured[0]

    before_model = sum(p.numel() for p in model.parameters())
    gate = SemanticGuidedConcat(c_sem=c_sem, c_det=c_det, dimension=int(getattr(mod, "d", 1)))
    for attr in ("i", "f", "type"):
        if hasattr(mod, attr):
            setattr(gate, attr, getattr(mod, attr))
    gate.np = sum(x.numel() for x in gate.parameters())
    model.model[layer_idx] = gate
    after_model = sum(p.numel() for p in model.parameters())
    info = {
        "layer_idx": int(layer_idx),
        "c_sem": c_sem,
        "c_det": c_det,
        "gate_params": after_model - before_model,
        "model_unique_params_pre_fuse": after_model,
    }
    print(
        f"[p2_sem_gate OK] replaced layer {layer_idx} Concat([-1, 2]) with SemanticGuidedConcat(c_sem={c_sem}, c_det={c_det}) | "
        f"+{after_model - before_model:,} params -> model unique {after_model:,}",
        flush=True,
    )
    return info
