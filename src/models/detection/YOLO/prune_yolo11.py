"""YOLO11 分层保护式结构化通道剪枝（专为 ``P2 + Lite5 + ctx_ca / cv3w128`` 弱小目标架构设计）。

核心策略（基于 ``module_cost`` 与 ``fn_analysis`` 定量规律）：
1. **重剪深层参数大户（82.0% 参数）**：``Backbone/stage5``、``Backbone/stage4``、``Neck/c3k2_p4`` 及 ``reduce5/reduce4``；
2. **可选算力减负 ``Detect/cv2``（21.6% FLOPs）**：对 ``cv2`` 两条高分辨率 ``160x160`` 定位卷积做通道剪枝或 ``box_mode`` 轻量化；
3. **严格保护浅层与分类头**：默认完全保护 ``stem``、``Backbone/stage2``、``Neck/reduce3``、``Neck/c3k2_p2`` 与 ``Detect/cv3``（含 ``MSContextDW + CoordAtt``），避免损伤 ``<16px`` 极小目标边缘响应与分类校准。

结构化剪枝会真实缩减 ``Conv2d`` / ``BatchNorm2d`` 张量维度，并输出可序列化的 ``prune_spec``，使得 ``build_model(cfg, nc)`` 可在 ``eval.py``、``analyze_*.py``、``export.py`` 与微调 ``Trainer`` 中直接重建剪枝后拓扑并加载权重。
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from src.module.conv.base import BaseConv

# 预置分层剪枝档位：(stage5_prune, stage4_prune, stage3_prune, cv2_prune, desc)
PRUNE_PRESETS: dict[str, dict[str, Any]] = {
    "box_half": {
        "stage5_prune": 0.0,
        "stage4_prune": 0.0,
        "stage3_prune": 0.0,
        "cv2_prune": 0.50,
        "desc": "仅将 Detect/cv2 定位分支通道剪半 (64->32)，零动骨干/Neck，直减 ~2.9G FLOPs",
    },
    "lite_p45": {
        "stage5_prune": 0.50,
        "stage4_prune": 0.50,
        "stage3_prune": 0.0,
        "cv2_prune": 0.50,
        "desc": "稳健剪枝：Stage4/5+c3k2_p4 剪 50% + cv2 剪 50%，完全保护 Stage2/3/P2/cv3",
    },
    "compact_p45": {
        "stage5_prune": 0.625,
        "stage4_prune": 0.50,
        "stage3_prune": 0.25,
        "cv2_prune": 0.50,
        "desc": "均衡压缩：Stage5 剪 62.5%、Stage4/c3k2_p4 剪 50%、Stage3/p3 轻剪 25% + cv2 剪 50%",
    },
    "ultra_tiny": {
        "stage5_prune": 0.75,
        "stage4_prune": 0.625,
        "stage3_prune": 0.375,
        "cv2_prune": 0.50,
        "desc": "极限压缩：Stage5 剪 75%、Stage4 剪 62.5%、Stage3 剪 37.5% + cv2 剪 50%，仍保护 Stage2/P2/cv3",
    },
    "nano_p45": {
        "stage5_prune": 0.875,
        "stage4_prune": 0.75,
        "stage3_prune": 0.50,
        "cv2_prune": 0.75,
        "desc": "超微极简：Stage5 剪 87.5%(32ch)、Stage4 剪 75%(64ch)、Stage3 剪 50% + cv2 剪 75%(16ch)，仅约 0.52M 参数，保留 Stage2/P2/cv3 供蒸馏恢复",
    },
}


def _round_keep(orig: int, prune_ratio: float, round_to: int = 8, min_ch: int = 16) -> int:
    if prune_ratio <= 0.0:
        return orig
    if not (0.0 <= prune_ratio < 0.95):
        raise ValueError(f"prune_ratio 须在 [0.0, 0.95) 之间，收到 {prune_ratio}")
    raw = max(min_ch, int(round(orig * (1.0 - prune_ratio))))
    aligned = int(math.ceil(raw / round_to) * round_to)
    return min(orig, max(min_ch, aligned))


def _conv_bn_parts(mod: nn.Module) -> tuple[nn.Conv2d, nn.BatchNorm2d | None]:
    if isinstance(mod, nn.Conv2d):
        return mod, None
    if isinstance(mod, BaseConv):
        conv = mod.block[0]
        bn = mod.block[1] if len(mod.block) > 1 and isinstance(mod.block[1], nn.BatchNorm2d) else None
        assert isinstance(conv, nn.Conv2d)
        return conv, bn
    if isinstance(mod, nn.Sequential) and len(mod) > 0 and isinstance(mod[0], nn.Conv2d):
        bn = mod[1] if len(mod) > 1 and isinstance(mod[1], nn.BatchNorm2d) else None
        return mod[0], bn
    raise TypeError(f"不支持的卷积容器类型: {type(mod).__name__}")


def _set_conv_inContainer(mod: nn.Module, new_conv: nn.Conv2d, new_bn: nn.BatchNorm2d | None = None) -> None:
    if isinstance(mod, BaseConv):
        mod.block[0] = new_conv
        if new_bn is not None and len(mod.block) > 1 and isinstance(mod.block[1], nn.BatchNorm2d):
            mod.block[1] = new_bn
    elif isinstance(mod, nn.Sequential) and len(mod) > 0 and isinstance(mod[0], nn.Conv2d):
        mod[0] = new_conv
        if new_bn is not None and len(mod) > 1 and isinstance(mod[1], nn.BatchNorm2d):
            mod[1] = new_bn
    else:
        raise TypeError(f"无法原地替换 Conv2d: {type(mod).__name__}")


def _clone_conv(
    conv: nn.Conv2d,
    *,
    in_channels: int,
    out_channels: int,
    groups: int,
    weight_data: torch.Tensor | None = None,
    bias_data: torch.Tensor | None = None,
) -> nn.Conv2d:
    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )
    with torch.no_grad():
        if weight_data is not None:
            new_conv.weight.copy_(weight_data)
        if new_conv.bias is not None and bias_data is not None:
            new_conv.bias.copy_(bias_data)
    return new_conv


def _clone_bn(bn: nn.BatchNorm2d, num_features: int, keep_idx: torch.Tensor | None = None) -> nn.BatchNorm2d:
    new_bn = nn.BatchNorm2d(
        num_features=num_features,
        eps=bn.eps,
        momentum=bn.momentum,
        affine=bn.affine,
        track_running_stats=bn.track_running_stats,
        device=bn.weight.device if bn.weight is not None else None,
        dtype=bn.weight.dtype if bn.weight is not None else None,
    )
    if keep_idx is not None:
        idx = keep_idx.to(device=bn.weight.device, dtype=torch.long)
        with torch.no_grad():
            if new_bn.weight is not None and bn.weight is not None:
                new_bn.weight.copy_(bn.weight[idx])
            if new_bn.bias is not None and bn.bias is not None:
                new_bn.bias.copy_(bn.bias[idx])
            if new_bn.running_mean is not None and bn.running_mean is not None:
                new_bn.running_mean.copy_(bn.running_mean[idx])
            if new_bn.running_var is not None and bn.running_var is not None:
                new_bn.running_var.copy_(bn.running_var[idx])
            if new_bn.num_batches_tracked is not None and bn.num_batches_tracked is not None:
                new_bn.num_batches_tracked.copy_(bn.num_batches_tracked)
    return new_bn


def _resize_out(mod: nn.Module, out_ch: int, keep_idx: torch.Tensor | None = None) -> None:
    """调整输出通道（支持 BaseConv / Sequential[Conv,BN]；若为纯 Conv2d 则直接更新容器中的属性需由调用方替换）。"""
    conv, bn = _conv_bn_parts(mod)
    if out_ch == conv.out_channels:
        return
    is_dw = conv.groups == conv.in_channels == conv.out_channels and conv.groups > 1
    new_in = out_ch if is_dw else conv.in_channels
    new_groups = out_ch if is_dw else conv.groups
    if keep_idx is not None:
        idx = keep_idx.to(device=conv.weight.device, dtype=torch.long)
        w = conv.weight[idx]
        b = conv.bias[idx] if conv.bias is not None else None
    else:
        w, b = None, None
    new_conv = _clone_conv(conv, in_channels=new_in, out_channels=out_ch, groups=new_groups, weight_data=w, bias_data=b)
    new_bn = _clone_bn(bn, out_ch, keep_idx) if bn is not None else None
    _set_conv_inContainer(mod, new_conv, new_bn)


def _resize_in(mod: nn.Module, in_ch: int, keep_idx: torch.Tensor | None = None) -> None:
    """调整输入通道（标准 groups=1 卷积或 DWConv）。"""
    conv, _bn = _conv_bn_parts(mod)
    if in_ch == conv.in_channels:
        return
    is_dw = conv.groups == conv.in_channels == conv.out_channels and conv.groups > 1
    if keep_idx is not None:
        idx = keep_idx.to(device=conv.weight.device, dtype=torch.long)
        w = conv.weight[idx] if is_dw else conv.weight[:, idx]
        b = (conv.bias[idx] if is_dw else conv.bias) if conv.bias is not None else None
    else:
        w, b = None, None
    new_out = in_ch if is_dw else conv.out_channels
    new_groups = in_ch if is_dw else conv.groups
    new_conv = _clone_conv(conv, in_channels=in_ch, out_channels=new_out, groups=new_groups, weight_data=w, bias_data=b)
    new_bn = _clone_bn(_bn, new_out, keep_idx) if (is_dw and _bn is not None) else _bn
    _set_conv_inContainer(mod, new_conv, new_bn)


def _score_conv_out(
    mod: nn.Module,
    *,
    criterion: str = "taylor1",
    grad_scores: Mapping[str, torch.Tensor] | None = None,
    module_name: str = "",
) -> torch.Tensor:
    """计算卷积模块各输出通道的重要性分数（shape=(C_out,)）。"""
    conv, bn = _conv_bn_parts(mod)
    if criterion == "taylor1" and grad_scores is not None:
        key_bn = f"{module_name}.block.1.weight" if isinstance(mod, BaseConv) else f"{module_name}.1.weight"
        key_cv = f"{module_name}.block.0.weight" if isinstance(mod, BaseConv) else (
            f"{module_name}.weight" if isinstance(mod, nn.Conv2d) else f"{module_name}.0.weight"
        )
        if bn is not None and key_bn in grad_scores:
            return grad_scores[key_bn].detach().cpu().float()
        if key_cv in grad_scores:
            return grad_scores[key_cv].detach().cpu().float()
    if criterion in ("bn_gamma", "taylor1") and bn is not None and bn.weight is not None:
        return bn.weight.detach().abs().cpu().float()
    w = conv.weight.detach().cpu().float()
    return w.abs().sum(dim=(1, 2, 3))


def _topk_indices(scores: torch.Tensor, keep: int) -> torch.Tensor:
    if keep >= scores.numel():
        return torch.arange(scores.numel(), dtype=torch.long)
    idx = torch.topk(scores, k=keep, largest=True).indices
    return torch.sort(idx).values


def _prune_c3k2(
    c3k2: nn.Module,
    module_prefix: str,
    *,
    out_ch: int | None = None,
    keep_out: torch.Tensor | None = None,
    prune_ratio_inner: float = 0.0,
    criterion: str = "taylor1",
    grad_scores: Mapping[str, torch.Tensor] | None = None,
    round_to: int = 8,
    min_ch: int = 16,
    spec_out: dict[str, Any] | None = None,
    spec_in: Mapping[str, Any] | None = None,
) -> None:
    """对 C3k2 做安全物理通道剪枝：先剪内部 Bottleneck 与 split c，再剪输出 cv2。"""
    orig_c = int(c3k2.c)
    n_blocks = len(c3k2.m)

    # 1. 内部子块隐藏通道（支持标准 Bottleneck 与 C3K）
    inner_m_specs: list[Any] = []
    for bi, block in enumerate(c3k2.m):
        if hasattr(block, "cv1") and hasattr(block, "cv2") and not hasattr(block, "m"):
            b_cv1, _ = _conv_bn_parts(block.cv1)
            orig_mid = b_cv1.out_channels
            if spec_in is not None:
                target_mid = int(spec_in["m_mid"][bi])
                keep_mid = None
            else:
                target_mid = _round_keep(orig_mid, prune_ratio_inner, round_to=round_to, min_ch=min_ch)
                sc_mid = _score_conv_out(
                    block.cv1, criterion=criterion, grad_scores=grad_scores, module_name=f"{module_prefix}.m.{bi}.cv1"
                )
                keep_mid = _topk_indices(sc_mid, target_mid)
            if target_mid < orig_mid:
                _resize_out(block.cv1, target_mid, keep_mid)
                _resize_in(block.cv2, target_mid, keep_mid)
            inner_m_specs.append(target_mid)
        elif hasattr(block, "m") and hasattr(block, "cv3"):
            # C3K 子块（继承自 C3）：先剪内部 Bottleneck mid，再剪分支隐藏通道 c_
            c3k_cv1, _ = _conv_bn_parts(block.cv1)
            orig_c3k_c = c3k_cv1.out_channels
            bm_specs: list[int] = []
            c3k_spec_in = spec_in["m_mid"][bi] if (spec_in is not None and isinstance(spec_in["m_mid"][bi], Mapping)) else None
            for ji, bm in enumerate(block.m):
                bm_cv1, _ = _conv_bn_parts(bm.cv1)
                orig_bm_mid = bm_cv1.out_channels
                if c3k_spec_in is not None:
                    target_bm_mid = int(c3k_spec_in["bm_mid"][ji])
                    keep_bm_mid = None
                else:
                    target_bm_mid = _round_keep(orig_bm_mid, prune_ratio_inner, round_to=round_to, min_ch=min_ch)
                    sc_bm = _score_conv_out(
                        bm.cv1, criterion=criterion, grad_scores=grad_scores, module_name=f"{module_prefix}.m.{bi}.m.{ji}.cv1"
                    )
                    keep_bm_mid = _topk_indices(sc_bm, target_bm_mid)
                if target_bm_mid < orig_bm_mid:
                    _resize_out(bm.cv1, target_bm_mid, keep_bm_mid)
                    _resize_in(bm.cv2, target_bm_mid, keep_bm_mid)
                bm_specs.append(target_bm_mid)

            if c3k_spec_in is not None:
                target_c3k_c = int(c3k_spec_in["c_"])
                keep_c3k_c = None
            else:
                target_c3k_c = _round_keep(orig_c3k_c, prune_ratio_inner, round_to=round_to, min_ch=min_ch)
                sc_c3k = (
                    _score_conv_out(block.cv1, criterion=criterion, grad_scores=grad_scores, module_name=f"{module_prefix}.m.{bi}.cv1")
                    + _score_conv_out(block.cv2, criterion=criterion, grad_scores=grad_scores, module_name=f"{module_prefix}.m.{bi}.cv2")
                )
                for ji, bm in enumerate(block.m):
                    sc_c3k = sc_c3k + _score_conv_out(
                        bm.cv2, criterion=criterion, grad_scores=grad_scores, module_name=f"{module_prefix}.m.{bi}.m.{ji}.cv2"
                    )
                keep_c3k_c = _topk_indices(sc_c3k[:orig_c3k_c], target_c3k_c) if target_c3k_c < orig_c3k_c else None

            if target_c3k_c < orig_c3k_c:
                _resize_out(block.cv1, target_c3k_c, keep_c3k_c)
                _resize_out(block.cv2, target_c3k_c, keep_c3k_c)
                for bm in block.m:
                    _resize_in(bm.cv1, target_c3k_c, keep_c3k_c)
                    _resize_out(bm.cv2, target_c3k_c, keep_c3k_c)
                keep_c3k_cv3_in = (
                    torch.cat([keep_c3k_c, orig_c3k_c + keep_c3k_c], dim=0)
                    if keep_c3k_c is not None
                    else None
                )
                _resize_in(block.cv3, 2 * target_c3k_c, keep_c3k_cv3_in)
            inner_m_specs.append({"c_": target_c3k_c, "bm_mid": bm_specs})
        else:
            inner_m_specs.append(-1)

    # 2. C3k2 split c（cv1 chunk(2,1) 两半共享同一通道数 c'）
    if spec_in is not None:
        new_c = int(spec_in["c"])
        keep_c = None
    else:
        new_c = _round_keep(orig_c, prune_ratio_inner, round_to=round_to, min_ch=min_ch)
        if new_c < orig_c:
            # 联合 cv1 后半分支与所有子块输出的重要性选出共同保留的 c' 通道
            sc_cv1 = _score_conv_out(
                c3k2.cv1, criterion=criterion, grad_scores=grad_scores, module_name=f"{module_prefix}.cv1"
            )
            sc_c = sc_cv1[:orig_c] + sc_cv1[orig_c : 2 * orig_c]
            for bi, block in enumerate(c3k2.m):
                if hasattr(block, "cv3"):
                    sc_c = sc_c + _score_conv_out(
                        block.cv3, criterion=criterion, grad_scores=grad_scores, module_name=f"{module_prefix}.m.{bi}.cv3"
                    )
                elif hasattr(block, "cv2"):
                    sc_c = sc_c + _score_conv_out(
                        block.cv2, criterion=criterion, grad_scores=grad_scores, module_name=f"{module_prefix}.m.{bi}.cv2"
                    )
            keep_c = _topk_indices(sc_c, new_c)
        else:
            keep_c = None

    if new_c < orig_c:
        if keep_c is not None:
            keep_cv1_out = torch.cat([keep_c, orig_c + keep_c], dim=0)
            keep_cv2_in = torch.cat([k * orig_c + keep_c for k in range(2 + n_blocks)], dim=0)
        else:
            keep_cv1_out = None
            keep_cv2_in = None
        _resize_out(c3k2.cv1, 2 * new_c, keep_cv1_out)
        for block in c3k2.m:
            if hasattr(block, "m") and hasattr(block, "cv3"):
                _resize_in(block.cv1, new_c, keep_c)
                _resize_in(block.cv2, new_c, keep_c)
                _resize_out(block.cv3, new_c, keep_c)
            elif hasattr(block, "cv1") and hasattr(block, "cv2"):
                _resize_in(block.cv1, new_c, keep_c)
                _resize_out(block.cv2, new_c, keep_c)
        _resize_in(c3k2.cv2, (2 + n_blocks) * new_c, keep_cv2_in)
        c3k2.c = new_c

    # 3. C3k2 输出 cv2（如果外部下游传入了 out_ch / keep_out）
    if out_ch is not None:
        _resize_out(c3k2.cv2, out_ch, keep_out)

    if spec_out is not None:
        cv2_conv, _ = _conv_bn_parts(c3k2.cv2)
        spec_out[module_prefix] = {
            "c": int(c3k2.c),
            "out": int(cv2_conv.out_channels),
            "m_mid": inner_m_specs,
        }


def _prune_c2psa(
    c2psa: nn.Module,
    module_prefix: str,
    *,
    c5_in: int,
    keep_in: torch.Tensor | None,
    c5_out: int,
    keep_out: torch.Tensor | None,
    prune_ratio: float = 0.0,
    criterion: str = "taylor1",
    grad_scores: Mapping[str, torch.Tensor] | None = None,
    round_to: int = 8,
    min_ch: int = 16,
    spec_out: dict[str, Any] | None = None,
    spec_in: Mapping[str, Any] | None = None,
) -> None:
    """对 C2PSA（含 Attention 分头 q/k/v 与 FFN）执行精确结构化剪枝。"""
    cv1_conv, _ = _conv_bn_parts(c2psa.cv1)
    orig_c5 = int(cv1_conv.out_channels)
    orig_c1 = orig_c5 // 2
    _resize_in(c2psa.cv1, c5_in, keep_in)

    # 内部通道 c5_inner 必须满足 8 的倍数（c1_inner=c5_inner//2 为 4 的倍数，兼容 heads=2）
    if spec_in is not None:
        new_c5 = int(spec_in["c5_inner"])
        ffn_mids = [int(v) for v in spec_in["ffn_mid"]]
        keep_x1 = keep_x2 = None
    else:
        new_c5 = _round_keep(orig_c5, prune_ratio, round_to=max(8, round_to), min_ch=max(16, min_ch))
        if new_c5 % 8 != 0:
            new_c5 = min(orig_c5, max(16, ((new_c5 + 7) // 8) * 8))
        ffn_mids = []
        keep_x1 = keep_x2 = None

    new_c1 = new_c5 // 2
    if new_c5 < orig_c5 and spec_in is None:
        sc_cv1 = _score_conv_out(
            c2psa.cv1, criterion=criterion, grad_scores=grad_scores, module_name=f"{module_prefix}.cv1"
        )
        # x1 前半需要按 heads=2 对称挑选，保证每个注意力头均匀保有 new_c1 // 2 通道
        psa1 = getattr(c2psa, "psa1", None)
        heads = int(getattr(getattr(psa1, "attn", None), "heads", 2))
        per_head_orig = orig_c1 // heads
        per_head_keep = new_c1 // heads
        x1_parts = [
            h * per_head_orig + _topk_indices(sc_cv1[h * per_head_orig : (h + 1) * per_head_orig], per_head_keep)
            for h in range(heads)
        ]
        keep_x1 = torch.cat(x1_parts, dim=0)
        keep_x2 = _topk_indices(sc_cv1[orig_c1:], new_c1)

    if new_c5 < orig_c5:
        keep_cv1_out = torch.cat([keep_x1, orig_c1 + keep_x2], dim=0) if keep_x1 is not None and keep_x2 is not None else None
        keep_cv2_in = torch.cat([keep_x1, orig_c1 + keep_x2], dim=0) if keep_x1 is not None and keep_x2 is not None else None
        _resize_out(c2psa.cv1, new_c5, keep_cv1_out)
        _resize_in(c2psa.cv2, new_c5, keep_cv2_in)

        for i in range(1, int(c2psa.n) + 1):
            psa = getattr(c2psa, f"psa{i}")
            attn = psa.attn
            heads = int(attn.heads)
            q_orig = orig_c1 // 2
            v_orig = orig_c1
            if keep_x1 is not None:
                sc_qkv = _score_conv_out(
                    attn.qkv, criterion=criterion, grad_scores=grad_scores, module_name=f"{module_prefix}.psa{i}.attn.qkv"
                )
                qk_per_head_orig = q_orig // heads
                qk_per_head_keep = (new_c1 // 2) // heads
                keep_q = torch.cat(
                    [h * qk_per_head_orig + _topk_indices(sc_qkv[h * qk_per_head_orig : (h + 1) * qk_per_head_orig], qk_per_head_keep) for h in range(heads)],
                    dim=0,
                )
                keep_k = torch.cat(
                    [q_orig + h * qk_per_head_orig + _topk_indices(sc_qkv[q_orig + h * qk_per_head_orig : q_orig + (h + 1) * qk_per_head_orig], qk_per_head_keep) for h in range(heads)],
                    dim=0,
                )
                keep_v = 2 * q_orig + keep_x1
                keep_qkv_out = torch.cat([keep_q, keep_k, keep_v], dim=0)
            else:
                keep_qkv_out = None

            new_qkv_c_list = [new_c1 // 2, new_c1 // 2, new_c1]
            _resize_in(attn.qkv, new_c1, keep_x1)
            _resize_out(attn.qkv, sum(new_qkv_c_list), keep_qkv_out)
            _resize_out(attn.cv_residual, new_c1, keep_x1)  # g=c1 depthwise 1x1 同步改 in/out/groups
            attn.qkv_c_list = new_qkv_c_list
            attn.dim_head = new_c1
            attn.scale = float(new_c1) ** -0.5

    # FFN 隐藏层（即使 c5_inner 不剪也可单独压缩 FFN 2x 扩展层）
    for i in range(1, int(c2psa.n) + 1):
        psa = getattr(c2psa, f"psa{i}")
        ffn0_conv, _ = _conv_bn_parts(psa.ffn[0])
        orig_ffn_mid = int(ffn0_conv.out_channels)
        if spec_in is not None:
            new_ffn_mid = ffn_mids[i - 1]
            keep_ffn = None
        else:
            new_ffn_mid = _round_keep(orig_ffn_mid, prune_ratio, round_to=round_to, min_ch=min_ch)
            sc_ffn = _score_conv_out(
                psa.ffn[0], criterion=criterion, grad_scores=grad_scores, module_name=f"{module_prefix}.psa{i}.ffn.0"
            )
            keep_ffn = _topk_indices(sc_ffn, new_ffn_mid)
            ffn_mids.append(new_ffn_mid)
        if new_c1 < orig_c1:
            _resize_in(psa.ffn[0], new_c1, keep_x1)
        if new_ffn_mid < orig_ffn_mid:
            _resize_out(psa.ffn[0], new_ffn_mid, keep_ffn)
            _resize_in(psa.ffn[1], new_ffn_mid, keep_ffn)
        if new_c1 < orig_c1:
            _resize_out(psa.ffn[1], new_c1, keep_x1)

    _resize_out(c2psa.cv2, c5_out, keep_out)
    if spec_out is not None:
        spec_out[module_prefix] = {
            "in": c5_in,
            "c5_inner": new_c5,
            "out": c5_out,
            "ffn_mid": ffn_mids,
        }


def compute_taylor1_scores(
    model: nn.Module,
    criterion_fn: nn.Module,
    dataloader: Any,
    device: torch.device,
    *,
    max_batches: int = 8,
) -> dict[str, torch.Tensor]:
    """用真实检测批数据（含 cls=2.0 + NWD）累加一阶 Taylor 重要性 ``|w * grad|``。"""
    model.to(device)
    was_training = model.training
    model.train()
    accum: dict[str, torch.Tensor] = {}
    model.zero_grad(set_to_none=True)
    batches_done = 0

    for imgs, targets in dataloader:
        imgs = imgs.to(device).float() / 255.0
        targets = targets.to(device)
        raw = model(imgs)
        if isinstance(raw, tuple):
            raw = raw[1]
        loss, _ = criterion_fn(raw, targets)
        model.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.grad is None:
                    continue
                score = (p.detach() * p.grad.detach()).abs()
                if p.ndim == 4:
                    ch_score = score.sum(dim=(1, 2, 3))
                elif p.ndim == 1:
                    ch_score = score
                else:
                    continue
                accum[name] = accum[name] + ch_score.cpu() if name in accum else ch_score.cpu()
        batches_done += 1
        if max_batches > 0 and batches_done >= max_batches:
            break

    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return accum


def _choose_keep_with_optional_grad(
    mod: nn.Module,
    module_name: str,
    keep: int,
    *,
    criterion: str,
    grad_scores: Mapping[str, torch.Tensor] | None,
) -> torch.Tensor:
    sc = _score_conv_out(mod, criterion=criterion, grad_scores=grad_scores, module_name=module_name)
    return _topk_indices(sc, keep)


def prune_yolo11_model(
    model: nn.Module,
    *,
    stage5_prune: float = 0.5,
    stage4_prune: float = 0.5,
    stage3_prune: float = 0.0,
    cv2_prune: float = 0.5,
    criterion: str = "taylor1",
    grad_scores: Mapping[str, torch.Tensor] | None = None,
    round_to: int = 8,
    min_ch: int = 16,
) -> dict[str, Any]:
    """对已初始化的 YOLO11 实例原地执行分层保护式结构剪枝，返回可复现 ``prune_spec``。

    支持：``Backbone/stage5``、``Backbone/stage4``、``Neck/c3k2_p4``、``Neck/reduce5/4``、
    可选 ``Stage3/c3k2_p3`` 与 ``Detect/cv2``；完全保护 ``stem/stage2/reduce3/c3k2_p2/detect.cv3``。
    """
    spec: dict[str, Any] = {
        "policy": {
            "stage5_prune": float(stage5_prune),
            "stage4_prune": float(stage4_prune),
            "stage3_prune": float(stage3_prune),
            "cv2_prune": float(cv2_prune),
            "round_to": int(round_to),
            "min_ch": int(min_ch),
        },
        "groups": {},
    }
    g: dict[str, Any] = spec["groups"]

    # 1) Backbone Stage3 输出 ch3（coupled -> stage4.0.in & neck.c3k2_p3.cv1[up:]）
    s3_cv2_conv, _ = _conv_bn_parts(model.backbone.stage3[1].cv2)
    orig_ch3 = int(s3_cv2_conv.out_channels)
    new_ch3 = _round_keep(orig_ch3, stage3_prune, round_to=round_to, min_ch=min_ch)
    keep_ch3 = _choose_keep_with_optional_grad(
        model.backbone.stage3[1].cv2, "backbone.stage3.1.cv2", new_ch3, criterion=criterion, grad_scores=grad_scores
    ) if new_ch3 < orig_ch3 else None
    if keep_ch3 is not None:
        _resize_in(model.backbone.stage4[0], new_ch3, keep_ch3)
    _prune_c3k2(
        model.backbone.stage3[1],
        "backbone.stage3.1",
        out_ch=new_ch3,
        keep_out=keep_ch3,
        prune_ratio_inner=stage3_prune,
        criterion=criterion,
        grad_scores=grad_scores,
        round_to=round_to,
        min_ch=min_ch,
        spec_out=g,
    )

    # 2) Backbone Stage4 输出 ch4（coupled -> stage5.0.in & neck.c3k2_p4.cv1[up:]）
    s4_cv2_conv, _ = _conv_bn_parts(model.backbone.stage4[1].cv2)
    orig_ch4 = int(s4_cv2_conv.out_channels)
    new_ch4 = _round_keep(orig_ch4, stage4_prune, round_to=round_to, min_ch=min_ch)
    keep_ch4 = _choose_keep_with_optional_grad(
        model.backbone.stage4[1].cv2, "backbone.stage4.1.cv2", new_ch4, criterion=criterion, grad_scores=grad_scores
    ) if new_ch4 < orig_ch4 else None
    if keep_ch4 is not None:
        _resize_in(model.backbone.stage5[0], new_ch4, keep_ch4)
    _prune_c3k2(
        model.backbone.stage4[1],
        "backbone.stage4.1",
        out_ch=new_ch4,
        keep_out=keep_ch4,
        prune_ratio_inner=stage4_prune,
        criterion=criterion,
        grad_scores=grad_scores,
        round_to=round_to,
        min_ch=min_ch,
        spec_out=g,
    )

    # 3) Backbone Stage5 内部通道与输出 c5（stage5.0 -> stage5.1 -> stage5.2 -> stage5.3 -> reduce5）
    s5_0_conv, _ = _conv_bn_parts(model.backbone.stage5[0])
    orig_c5 = int(s5_0_conv.out_channels)
    new_c5 = _round_keep(orig_c5, stage5_prune, round_to=max(8, round_to), min_ch=max(16, min_ch))
    if new_c5 % 8 != 0:
        new_c5 = min(orig_c5, max(16, ((new_c5 + 7) // 8) * 8))

    # stage5.0 out -> stage5.1 in
    keep_s5_0 = _choose_keep_with_optional_grad(
        model.backbone.stage5[0], "backbone.stage5.0", new_c5, criterion=criterion, grad_scores=grad_scores
    ) if new_c5 < orig_c5 else None
    if keep_s5_0 is not None:
        _resize_out(model.backbone.stage5[0], new_c5, keep_s5_0)
        _resize_in(model.backbone.stage5[1].cv1, new_c5, keep_s5_0)
    g["backbone.stage5.0"] = {"in": int(new_ch4), "out": int(new_c5)}

    # stage5.1 c3k2 out -> stage5.2 sppf.cv1 in
    keep_s5_1 = _choose_keep_with_optional_grad(
        model.backbone.stage5[1].cv2, "backbone.stage5.1.cv2", new_c5, criterion=criterion, grad_scores=grad_scores
    ) if new_c5 < orig_c5 else None
    if keep_s5_1 is not None:
        _resize_in(model.backbone.stage5[2].cv1, new_c5, keep_s5_1)
    _prune_c3k2(
        model.backbone.stage5[1],
        "backbone.stage5.1",
        out_ch=new_c5,
        keep_out=keep_s5_1,
        prune_ratio_inner=stage5_prune,
        criterion=criterion,
        grad_scores=grad_scores,
        round_to=round_to,
        min_ch=min_ch,
        spec_out=g,
    )

    # stage5.2 SPPF: cv1 out -> cat(4x) -> cv2 in/out
    sppf = model.backbone.stage5[2]
    sppf_cv1, _ = _conv_bn_parts(sppf.cv1)
    orig_sppf_c_ = int(sppf_cv1.out_channels)
    new_sppf_c_ = _round_keep(orig_sppf_c_, stage5_prune, round_to=round_to, min_ch=min_ch // 2)
    keep_sppf_c_ = _choose_keep_with_optional_grad(
        sppf.cv1, "backbone.stage5.2.cv1", new_sppf_c_, criterion=criterion, grad_scores=grad_scores
    ) if new_sppf_c_ < orig_sppf_c_ else None
    if keep_sppf_c_ is not None:
        _resize_out(sppf.cv1, new_sppf_c_, keep_sppf_c_)
        keep_sppf_cat = torch.cat([k * orig_sppf_c_ + keep_sppf_c_ for k in range(4)], dim=0)
        _resize_in(sppf.cv2, 4 * new_sppf_c_, keep_sppf_cat)
    keep_s5_2 = _choose_keep_with_optional_grad(
        sppf.cv2, "backbone.stage5.2.cv2", new_c5, criterion=criterion, grad_scores=grad_scores
    ) if new_c5 < orig_c5 else None
    if keep_s5_2 is not None:
        _resize_out(sppf.cv2, new_c5, keep_s5_2)
    g["backbone.stage5.2"] = {"in": int(new_c5), "c_": int(new_sppf_c_), "out": int(new_c5)}

    # stage5.3 C2PSA -> neck.reduce5
    keep_s5_3 = _choose_keep_with_optional_grad(
        model.backbone.stage5[3].cv2, "backbone.stage5.3.cv2", new_c5, criterion=criterion, grad_scores=grad_scores
    ) if new_c5 < orig_c5 else None
    _prune_c2psa(
        model.backbone.stage5[3],
        "backbone.stage5.3",
        c5_in=new_c5,
        keep_in=keep_s5_2,
        c5_out=new_c5,
        keep_out=keep_s5_3,
        prune_ratio=stage5_prune,
        criterion=criterion,
        grad_scores=grad_scores,
        round_to=round_to,
        min_ch=min_ch,
        spec_out=g,
    )
    if keep_s5_3 is not None:
        _resize_in(model.neck.reduce5, new_c5, keep_s5_3)

    # 4) Neck: reduce5 -> c3k2_p4 -> reduce4 -> c3k2_p3
    r5_conv, _ = _conv_bn_parts(model.neck.reduce5)
    orig_r5_out = int(r5_conv.out_channels)
    new_r5_out = _round_keep(orig_r5_out, stage4_prune, round_to=round_to, min_ch=min_ch)
    keep_r5_out = _choose_keep_with_optional_grad(
        model.neck.reduce5, "neck.reduce5", new_r5_out, criterion=criterion, grad_scores=grad_scores
    ) if new_r5_out < orig_r5_out else None
    if keep_r5_out is not None:
        _resize_out(model.neck.reduce5, new_r5_out, keep_r5_out)
    g["neck.reduce5"] = {"in": int(new_c5), "out": int(new_r5_out)}

    # neck.c3k2_p4.cv1 拼接 [up(x5) (orig_r5_out), p4 (orig_ch4)]
    k_r5 = keep_r5_out if keep_r5_out is not None else torch.arange(orig_r5_out, dtype=torch.long)
    k_p4 = (orig_r5_out + keep_ch4) if keep_ch4 is not None else (orig_r5_out + torch.arange(orig_ch4, dtype=torch.long))
    if keep_r5_out is not None or keep_ch4 is not None:
        _resize_in(model.neck.c3k2_p4.cv1, new_r5_out + new_ch4, torch.cat([k_r5, k_p4], dim=0))
    g["neck.c3k2_p4_in"] = int(new_r5_out + new_ch4)

    # 若保留 P34/P345 支路则不缩减 neck.c3k2_p4/p3 输出维度，只做内部与输入对齐；纯 P2/P23/P3 支持输出剪枝
    head_mode = getattr(model, "head_mode", getattr(model.neck, "head_mode", "p2"))
    p4_conv, _ = _conv_bn_parts(model.neck.c3k2_p4.cv2)
    orig_p4_out = int(p4_conv.out_channels)
    can_prune_p4_out = head_mode in ("p2", "p23", "p3")
    new_p4_out = _round_keep(orig_p4_out, stage4_prune, round_to=round_to, min_ch=min_ch) if can_prune_p4_out else orig_p4_out
    keep_p4_out = _choose_keep_with_optional_grad(
        model.neck.c3k2_p4.cv2, "neck.c3k2_p4.cv2", new_p4_out, criterion=criterion, grad_scores=grad_scores
    ) if new_p4_out < orig_p4_out else None
    if keep_p4_out is not None:
        _resize_in(model.neck.reduce4, new_p4_out, keep_p4_out)
    _prune_c3k2(
        model.neck.c3k2_p4,
        "neck.c3k2_p4",
        out_ch=new_p4_out,
        keep_out=keep_p4_out,
        prune_ratio_inner=stage4_prune,
        criterion=criterion,
        grad_scores=grad_scores,
        round_to=round_to,
        min_ch=min_ch,
        spec_out=g,
    )

    # neck.reduce4 -> c3k2_p3.cv1[:orig_r4_out]
    r4_conv, _ = _conv_bn_parts(model.neck.reduce4)
    orig_r4_out = int(r4_conv.out_channels)
    new_r4_out = _round_keep(orig_r4_out, stage4_prune, round_to=round_to, min_ch=min_ch) if head_mode in ("p2", "p23", "p3") else orig_r4_out
    keep_r4_out = _choose_keep_with_optional_grad(
        model.neck.reduce4, "neck.reduce4", new_r4_out, criterion=criterion, grad_scores=grad_scores
    ) if new_r4_out < orig_r4_out else None
    if keep_r4_out is not None:
        _resize_out(model.neck.reduce4, new_r4_out, keep_r4_out)
    g["neck.reduce4"] = {"in": int(new_p4_out), "out": int(new_r4_out)}

    # neck.c3k2_p3.cv1 拼接 [up(x4) (orig_r4_out), p3 (orig_ch3), (可选 p2_to_p3)]
    p3_cv1_conv, _ = _conv_bn_parts(model.neck.c3k2_p3.cv1)
    orig_p3_in = int(p3_cv1_conv.in_channels)
    extra_p2 = orig_p3_in - orig_r4_out - orig_ch3
    if keep_r4_out is not None or keep_ch3 is not None:
        k_r4 = keep_r4_out if keep_r4_out is not None else torch.arange(orig_r4_out, dtype=torch.long)
        k_s3 = (orig_r4_out + keep_ch3) if keep_ch3 is not None else (orig_r4_out + torch.arange(orig_ch3, dtype=torch.long))
        parts = [k_r4, k_s3]
        if extra_p2 > 0:
            parts.append(orig_r4_out + orig_ch3 + torch.arange(extra_p2, dtype=torch.long))
        _resize_in(model.neck.c3k2_p3.cv1, new_r4_out + new_ch3 + max(0, extra_p2), torch.cat(parts, dim=0))
    g["neck.c3k2_p3_in"] = int(new_r4_out + new_ch3 + max(0, extra_p2))

    # neck.c3k2_p3 输出（仅当纯 P2 单头时安全耦合到 neck.reduce3.in，P23/P3 不剪其输出保持 detect.ch）
    p3_conv, _ = _conv_bn_parts(model.neck.c3k2_p3.cv2)
    orig_p3_out = int(p3_conv.out_channels)
    new_p3_out = _round_keep(orig_p3_out, stage3_prune, round_to=round_to, min_ch=min_ch) if head_mode == "p2" else orig_p3_out
    keep_p3_out = _choose_keep_with_optional_grad(
        model.neck.c3k2_p3.cv2, "neck.c3k2_p3.cv2", new_p3_out, criterion=criterion, grad_scores=grad_scores
    ) if new_p3_out < orig_p3_out else None
    if keep_p3_out is not None:
        _resize_in(model.neck.reduce3, new_p3_out, keep_p3_out)
    _prune_c3k2(
        model.neck.c3k2_p3,
        "neck.c3k2_p3",
        out_ch=new_p3_out,
        keep_out=keep_p3_out,
        prune_ratio_inner=stage3_prune,
        criterion=criterion,
        grad_scores=grad_scores,
        round_to=round_to,
        min_ch=min_ch,
        spec_out=g,
    )
    if head_mode == "p2":
        g["neck.reduce3_in"] = int(new_p3_out)

    # 5) Detect/cv2 定位分支减负（支持标准Conv结构化通道剪枝）
    cv2_specs: list[dict[str, int]] = []
    if cv2_prune > 0.0 and getattr(model.detect, "interact", None) is None:
        for idx, branch in enumerate(model.detect.cv2):
            # 仅在 branch[0]/branch[1] 为 BaseConv(3x3) 时做通道剪枝
            if isinstance(branch[0], BaseConv) and isinstance(branch[1], BaseConv) and isinstance(branch[2], nn.Conv2d):
                b0_conv, _ = _conv_bn_parts(branch[0])
                b1_conv, _ = _conv_bn_parts(branch[1])
                orig_m0 = int(b0_conv.out_channels)
                orig_m1 = int(b1_conv.out_channels)
                new_m0 = _round_keep(orig_m0, cv2_prune, round_to=round_to, min_ch=min_ch)
                new_m1 = _round_keep(orig_m1, cv2_prune, round_to=round_to, min_ch=min_ch)
                if new_m0 < orig_m0:
                    k0 = _choose_keep_with_optional_grad(
                        branch[0], f"detect.cv2.{idx}.0", new_m0, criterion=criterion, grad_scores=grad_scores
                    )
                    _resize_out(branch[0], new_m0, k0)
                    _resize_in(branch[1], new_m0, k0)
                if new_m1 < orig_m1:
                    k1 = _choose_keep_with_optional_grad(
                        branch[1], f"detect.cv2.{idx}.1", new_m1, criterion=criterion, grad_scores=grad_scores
                    )
                    _resize_out(branch[1], new_m1, k1)
                    k1_dev = k1.to(device=branch[2].weight.device, dtype=torch.long)
                    w2 = branch[2].weight[:, k1_dev]
                    b2_data = branch[2].bias.detach().clone() if branch[2].bias is not None else None
                    branch[2] = _clone_conv(
                        branch[2], in_channels=new_m1, out_channels=branch[2].out_channels, groups=1, weight_data=w2, bias_data=b2_data
                    )
                cv2_specs.append({"m0": new_m0, "m1": new_m1})
    g["detect.cv2"] = cv2_specs
    return spec


def apply_prune_spec(model: nn.Module, spec: Mapping[str, Any]) -> nn.Module:
    """根据 ``prune_spec`` 仅重建剪枝后模块形状（用于 ``build_model`` 加载已有剪枝权重）。"""
    g: Mapping[str, Any] = spec["groups"]

    # Stage3 & Stage4
    if "backbone.stage3.1" in g:
        s3 = g["backbone.stage3.1"]
        _resize_in(model.backbone.stage4[0], int(s3["out"]))
        _prune_c3k2(model.backbone.stage3[1], "backbone.stage3.1", out_ch=int(s3["out"]), spec_in=s3)

    if "backbone.stage4.1" in g:
        s4 = g["backbone.stage4.1"]
        _resize_in(model.backbone.stage5[0], int(s4["out"]))
        _prune_c3k2(model.backbone.stage4[1], "backbone.stage4.1", out_ch=int(s4["out"]), spec_in=s4)

    # Stage5
    if "backbone.stage5.0" in g:
        s50 = g["backbone.stage5.0"]
        _resize_out(model.backbone.stage5[0], int(s50["out"]))
        _resize_in(model.backbone.stage5[1].cv1, int(s50["out"]))
    if "backbone.stage5.1" in g:
        s51 = g["backbone.stage5.1"]
        _resize_in(model.backbone.stage5[2].cv1, int(s51["out"]))
        _prune_c3k2(model.backbone.stage5[1], "backbone.stage5.1", out_ch=int(s51["out"]), spec_in=s51)
    if "backbone.stage5.2" in g:
        s52 = g["backbone.stage5.2"]
        sppf = model.backbone.stage5[2]
        _resize_out(sppf.cv1, int(s52["c_"]))
        _resize_in(sppf.cv2, 4 * int(s52["c_"]))
        _resize_out(sppf.cv2, int(s52["out"]))
    if "backbone.stage5.3" in g:
        s53 = g["backbone.stage5.3"]
        _prune_c2psa(
            model.backbone.stage5[3],
            "backbone.stage5.3",
            c5_in=int(s53["in"]),
            keep_in=None,
            c5_out=int(s53["out"]),
            keep_out=None,
            spec_in=s53,
        )
        _resize_in(model.neck.reduce5, int(s53["out"]))

    # Neck
    if "neck.reduce5" in g:
        _resize_out(model.neck.reduce5, int(g["neck.reduce5"]["out"]))
    if "neck.c3k2_p4_in" in g:
        _resize_in(model.neck.c3k2_p4.cv1, int(g["neck.c3k2_p4_in"]))
    if "neck.c3k2_p4" in g:
        p4 = g["neck.c3k2_p4"]
        _resize_in(model.neck.reduce4, int(p4["out"]))
        _prune_c3k2(model.neck.c3k2_p4, "neck.c3k2_p4", out_ch=int(p4["out"]), spec_in=p4)
    if "neck.reduce4" in g:
        _resize_out(model.neck.reduce4, int(g["neck.reduce4"]["out"]))
    if "neck.c3k2_p3_in" in g:
        _resize_in(model.neck.c3k2_p3.cv1, int(g["neck.c3k2_p3_in"]))
    if "neck.c3k2_p3" in g:
        p3 = g["neck.c3k2_p3"]
        if "neck.reduce3_in" in g:
            _resize_in(model.neck.reduce3, int(g["neck.reduce3_in"]))
        _prune_c3k2(model.neck.c3k2_p3, "neck.c3k2_p3", out_ch=int(p3["out"]), spec_in=p3)

    # Detect/cv2
    for idx, cv2_item in enumerate(g.get("detect.cv2") or []):
        branch = model.detect.cv2[idx]
        m0, m1 = int(cv2_item["m0"]), int(cv2_item["m1"])
        _resize_out(branch[0], m0)
        _resize_in(branch[1], m0)
        _resize_out(branch[1], m1)
        branch[2] = _clone_conv(
            branch[2],
            in_channels=m1,
            out_channels=branch[2].out_channels,
            groups=1,
            bias_data=branch[2].bias.detach().clone() if branch[2].bias is not None else None,
        )
    return model
