"""YOLOv8 标准结构（Anchor-Free）：Backbone(C2f) - PANet Neck - Detect(DFL)。

训练::
    model.train()  -> dict(boxes, scores, feats)
                      boxes:  (bs, 4*reg_max, N)  四边距离分布 logits
                      scores: (bs, nc, N)         分类 logits
                      feats:  三尺度特征图列表（供造格子点）

推理::
    model.eval()   -> (pred, raw)
                      pred: (bs, N, 5+nc)，xywh 像素 + obj(=1) + cls，兼容现有 NMS
                      raw : 与训练相同的 dict
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.detection.YOLO.common import Conv, DWConv, SPPF
from src.models.detection.YOLO.tal import dist2bbox, make_anchors
from src.models.detection.YOLO.yolov8_common import C2f

# variant -> (depth_multiple, width_multiple)；与 ultralytics YOLOv8 对齐
VARIANTS: dict[str, tuple[float, float]] = {
    "n": (0.33, 0.25),
    "s": (0.33, 0.50),
    "m": (0.67, 0.75),
    "l": (1.00, 1.00),
    "x": (1.00, 1.25),
}

DEFAULT_STRIDES: tuple[int, int, int] = (8, 16, 32)


def make_divisible(x: float, divisor: int = 8) -> int:
    return math.ceil(x / divisor) * divisor


class _Scaler:
    def __init__(self, gw: float, gd: float) -> None:
        self.gw, self.gd = gw, gd

    def c(self, channels: int) -> int:
        return make_divisible(channels * self.gw, 8)

    def n(self, repeats: int) -> int:
        return max(round(repeats * self.gd), 1) if repeats > 1 else repeats


class DFL(nn.Module):
    """Distribution Focal Loss 积分：把每边 reg_max 维分布变成期望距离。"""

    def __init__(self, c1: int = 16) -> None:
        super().__init__()
        self.c1 = c1
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, a = x.shape  # (bs, 4*reg_max, N)
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


class Backbone(nn.Module):
    """YOLOv8 CSPDarknet 风格骨干，输出 P3 / P4 / P5。"""

    def __init__(self, gw: float, gd: float, in_channels: int = 3) -> None:
        super().__init__()
        s = _Scaler(gw, gd)
        self.stem = Conv(in_channels, s.c(64), 3, 2)                 # /2
        self.stage2 = nn.Sequential(                                 # /4
            Conv(s.c(64), s.c(128), 3, 2),
            C2f(s.c(128), s.c(128), s.n(3), True),
        )
        self.stage3 = nn.Sequential(                                 # /8  P3
            Conv(s.c(128), s.c(256), 3, 2),
            C2f(s.c(256), s.c(256), s.n(6), True),
        )
        self.stage4 = nn.Sequential(                                 # /16 P4
            Conv(s.c(256), s.c(512), 3, 2),
            C2f(s.c(512), s.c(512), s.n(6), True),
        )
        self.stage5 = nn.Sequential(                                 # /32 P5
            Conv(s.c(512), s.c(1024), 3, 2),
            C2f(s.c(1024), s.c(1024), s.n(3), True),
            SPPF(s.c(1024), s.c(1024), 5),
        )
        self.out_channels = (s.c(256), s.c(512), s.c(1024))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.stage2(x)
        p3 = self.stage3(x)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5


class Neck(nn.Module):
    """YOLOv8 PANet：FPN 自顶向下 + PAN 自底向上。"""

    def __init__(self, ch3: int, ch4: int, ch5: int, gw: float, gd: float) -> None:
        super().__init__()
        s = _Scaler(gw, gd)
        c3, c4, c5 = s.c(256), s.c(512), s.c(1024)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

        self.reduce5 = Conv(ch5, c4, 1, 1)
        self.c2f_p4 = C2f(c4 + ch4, c4, s.n(3), False)
        self.reduce4 = Conv(c4, c3, 1, 1)
        self.c2f_p3 = C2f(c3 + ch3, c3, s.n(3), False)

        self.down3 = Conv(c3, c3, 3, 2)
        self.c2f_n4 = C2f(c3 + c3, c4, s.n(3), False)
        self.down4 = Conv(c4, c4, 3, 2)
        self.c2f_n5 = C2f(c4 + c4, c5, s.n(3), False)

        self.out_channels = (c3, c4, c5)

    def forward(
        self, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x5 = self.reduce5(p5)
        x4 = self.c2f_p4(torch.cat((self.up(x5), p4), 1))
        x3 = self.reduce4(x4)
        n3 = self.c2f_p3(torch.cat((self.up(x3), p3), 1))
        n4 = self.c2f_n4(torch.cat((self.down3(n3), x3), 1))
        n5 = self.c2f_n5(torch.cat((self.down4(n4), x5), 1))
        return n3, n4, n5


class TaskInteractBlock(nn.Module):
    """Lightweight box-to-cls interaction aligning localization edges with classification."""

    def __init__(
        self,
        c_box: int,
        c_cls: int,
        detach_box: bool = False,
        use_channel_mod: bool = True,
        init_gamma: float = 0.1,
    ) -> None:
        super().__init__()
        self.detach_box = bool(detach_box)
        self.box_to_cls = nn.Sequential(
            nn.Conv2d(c_box, c_cls, 1, bias=False),
            nn.BatchNorm2d(c_cls, eps=1e-3, momentum=0.03),
            nn.SiLU(),
        )
        self.spatial_align = nn.Sequential(
            nn.Conv2d(c_box, 1, 3, padding=1, bias=True),
            nn.Sigmoid(),
        )
        if use_channel_mod:
            hidden = max(16, (c_box + c_cls) // 4)
            self.channel_mod: nn.Module | None = nn.Sequential(
                nn.Conv2d(c_box + c_cls, hidden, 1, bias=True),
                nn.SiLU(),
                nn.Conv2d(hidden, c_cls, 1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.channel_mod = None
        self.gamma = nn.Parameter(torch.full((1, c_cls, 1, 1), float(init_gamma)))

    def forward(self, f_box: torch.Tensor, f_cls: torch.Tensor) -> torch.Tensor:
        f_box_src = f_box.detach() if self.detach_box else f_box
        sp_w = self.spatial_align(f_box_src)
        box_hint = self.box_to_cls(f_box_src)
        if self.channel_mod is not None:
            gap = torch.cat((f_box_src, f_cls), dim=1).mean(dim=(2, 3), keepdim=True)
            base = f_cls * (0.5 + self.channel_mod(gap))
        else:
            base = f_cls
        return base + self.gamma * (box_hint * sp_w)


def _normalize_task_interact_mode(task_interact: bool | str) -> str:
    if isinstance(task_interact, bool):
        return "v1" if task_interact else "none"
    mode = str(task_interact).strip().lower()
    if mode in ("false", "none", "off", "0", ""):
        return "none"
    if mode in ("true", "v1", "1"):
        return "v1"
    if mode in ("detach", "v2"):
        return "detach"
    raise ValueError(f"未知 task_interact 模式: {task_interact}（可选 False / True / 'v1' / 'detach' / 'v2'）")


class RepPDCDW(nn.Module):
    """Re-parameterizable Pixel Difference Depthwise Conv (PiDiNet ICCV'21 + CDCN CVPR'20) for W128 cls head.

    Training: parallel strictly-linear 3x3 DW branches summed BEFORE a single SiLU:
      1) Vanilla 3x3 DWConv + BN (intensity baseline)
      2) Central Difference DWConv (CDC: w_eff[center] = -sum(neighbors)) + BN (radial point contrast)
      3) Angular Difference DWConv (APDC: clockwise ring neighbor diff) + BN (tangential silhouette gradient)
      4) Identity BN shortcut
    Deploy (``switch_to_deploy``): algebraically folded into ONE standard 3x3 DWConv(bias=True) + SiLU,
    guaranteeing exact 366 ONNX nodes, identical FLOPs, and zero extra TensorRT FP16 latency vs plain W128.
    """

    _APDC_RING: tuple[int, ...] = (0, 1, 2, 5, 8, 7, 6, 3)

    def __init__(self, c: int, init_alpha: float = 0.2) -> None:
        super().__init__()
        self.c = int(c)
        self.deploy = False

        self.van_conv = nn.Conv2d(self.c, self.c, 3, stride=1, padding=1, groups=self.c, bias=False)
        self.van_bn = nn.BatchNorm2d(self.c, eps=1e-3, momentum=0.03)
        self.cdc_conv = nn.Conv2d(self.c, self.c, 3, stride=1, padding=1, groups=self.c, bias=False)
        self.cdc_bn = nn.BatchNorm2d(self.c, eps=1e-3, momentum=0.03)
        self.apdc_conv = nn.Conv2d(self.c, self.c, 3, stride=1, padding=1, groups=self.c, bias=False)
        self.apdc_bn = nn.BatchNorm2d(self.c, eps=1e-3, momentum=0.03)
        self.id_bn = nn.BatchNorm2d(self.c, eps=1e-3, momentum=0.03)
        self.alpha_cdc = nn.Parameter(torch.full((1, self.c, 1, 1), float(init_alpha)))
        self.alpha_apdc = nn.Parameter(torch.full((1, self.c, 1, 1), float(init_alpha)))
        self.act = nn.SiLU()

    @staticmethod
    def make_cdc_kernel(w: torch.Tensor) -> torch.Tensor:
        """Transform raw (C,1,3,3) weight into zero-sum Central Difference kernel."""
        w_eff = w.clone()
        w_eff[:, :, 1, 1] = w[:, :, 1, 1] - w.sum(dim=(2, 3))
        return w_eff

    @classmethod
    def make_apdc_kernel(cls, w: torch.Tensor) -> torch.Tensor:
        """Transform raw (C,1,3,3) weight into zero-sum Angular ring-difference kernel."""
        flat = w.view(w.shape[0], 1, 9)
        out = torch.zeros_like(flat)
        ring = cls._APDC_RING
        n = len(ring)
        for k in range(n):
            cur = ring[k]
            prev = ring[(k - 1) % n]
            out[:, :, cur] = flat[:, :, cur] - flat[:, :, prev]
        return out.view_as(w)

    @staticmethod
    def _fuse_bn_weight(w: torch.Tensor, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
        assert bn.running_mean is not None and bn.running_var is not None
        std = (bn.running_var.float() + bn.eps).sqrt()
        scale = bn.weight.float() / std
        wf = w.float() * scale.view(-1, 1, 1, 1)
        bf = bn.bias.float() - bn.running_mean.float() * scale
        return wf, bf

    @staticmethod
    def _fuse_identity_bn(bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
        assert bn.running_mean is not None and bn.running_var is not None
        c = bn.num_features
        std = (bn.running_var.float() + bn.eps).sqrt()
        scale = bn.weight.float() / std
        w = torch.zeros((c, 1, 3, 3), dtype=torch.float32, device=bn.weight.device)
        w[:, 0, 1, 1] = scale
        b = bn.bias.float() - bn.running_mean.float() * scale
        return w, b

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deploy:
            return self.rbr_reparam.weight.detach(), self.rbr_reparam.bias.detach()
        wv, bv = self._fuse_bn_weight(self.van_conv.weight, self.van_bn)
        wc, bc = self._fuse_bn_weight(self.make_cdc_kernel(self.cdc_conv.weight), self.cdc_bn)
        wa, ba = self._fuse_bn_weight(self.make_apdc_kernel(self.apdc_conv.weight), self.apdc_bn)
        wi, bi = self._fuse_identity_bn(self.id_bn)

        ac = self.alpha_cdc.float().view(-1, 1, 1, 1)
        aa = self.alpha_apdc.float().view(-1, 1, 1, 1)
        kernel = wv + wc * ac + wa * aa + wi
        bias = bv + bc * ac.view(-1) + ba * aa.view(-1) + bi
        return kernel, bias

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        ref = self.van_conv
        reparam = nn.Conv2d(
            self.c,
            self.c,
            3,
            stride=1,
            padding=1,
            groups=self.c,
            bias=True,
            device=ref.weight.device,
            dtype=ref.weight.dtype,
        )
        with torch.no_grad():
            reparam.weight.copy_(kernel.to(ref.weight.dtype))
            reparam.bias.copy_(bias.to(ref.weight.dtype))
        self.rbr_reparam = reparam
        for attr in (
            "van_conv",
            "van_bn",
            "cdc_conv",
            "cdc_bn",
            "apdc_conv",
            "apdc_bn",
            "id_bn",
            "alpha_cdc",
            "alpha_apdc",
        ):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.rbr_reparam(x))
        y_van = self.van_bn(self.van_conv(x))
        w_cdc = self.make_cdc_kernel(self.cdc_conv.weight)
        y_cdc = self.cdc_bn(F.conv2d(x, w_cdc, stride=1, padding=1, groups=self.c))
        w_apdc = self.make_apdc_kernel(self.apdc_conv.weight)
        y_apdc = self.apdc_bn(F.conv2d(x, w_apdc, stride=1, padding=1, groups=self.c))
        return self.act(y_van + self.alpha_cdc * y_cdc + self.alpha_apdc * y_apdc + self.id_bn(x))


class DiffLCM(nn.Module):
    """Differentiable Symmetric Directional Local Contrast Module (MPCM PR'16 + ALCNet TGRS'21).

    Computes multi-scale 8-direction opposite-pair sign-consistent local contrast on P2 features:
      p_axis = ReLU((x - m_pos) * (x - m_neg))
      c_r    = sqrt(min(p_NS, p_EW, p_NE_SW, p_NW_SE).clamp(max=1e4) + eps)
    Properties:
      - Zero on flat backgrounds AND monotonic straight cloud/horizon/wire edges & ramps
      - High on BOTH bright-on-dark (evening/mountain) AND dark-on-bright (sky) isolated point drones
      - Residual bipolar gate ``x * (1 + gamma * (2 * sigmoid(BN(Conv1x1(c))) - 1))`` starts near identity
        and learns to both amplify isolated point anomalies and suppress straight clutter.
    """

    def __init__(self, c: int, radii: tuple[int, ...] = (2, 4), init_gamma: float = 0.1, eps: float = 1e-4) -> None:
        super().__init__()
        self.c = int(c)
        self.radii = tuple(int(r) for r in radii)
        self.eps = float(eps)
        self.smooth = nn.AvgPool2d(kernel_size=3, stride=1, padding=1, count_include_pad=False)
        # 8 directional unit-impulse kernels grouped as 4 opposite pairs:
        # (N, S), (E, W), (NE, SW), (NW, SE) — registered as buffer (0 trainable params).
        dirs = ((0, 1), (2, 1), (1, 2), (1, 0), (0, 2), (2, 0), (0, 0), (2, 2))
        k_shift = torch.zeros(self.c * 8, 1, 3, 3, dtype=torch.float32)
        for ci in range(self.c):
            for di, (ry, rx) in enumerate(dirs):
                k_shift[ci * 8 + di, 0, ry, rx] = 1.0
        self.register_buffer("k_shift", k_shift)
        self.proj = nn.Sequential(
            nn.Conv2d(self.c * len(self.radii), self.c, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.c, eps=1e-3, momentum=0.03),
        )
        # Initialize BN bias to 0 so 2*sigmoid(0)-1 = 0 -> near-identity start at epoch 0
        nn.init.zeros_(self.proj[1].bias)
        self.gamma = nn.Parameter(torch.full((1, self.c, 1, 1), float(init_gamma)))

    def compute_contrast_maps(self, x: torch.Tensor) -> list[torch.Tensor]:
        b, c, h, w = x.shape
        xm = self.smooth(x)
        k_shift = self.k_shift.to(dtype=x.dtype)
        xu = x.view(b, c, 1, 1, h, w)
        maps: list[torch.Tensor] = []
        for r in self.radii:
            xp = F.pad(xm, (r, r, r, r), mode="replicate")
            nb = F.conv2d(xp, k_shift, dilation=r, groups=c).view(b, c, 4, 2, h, w)
            diff = xu - nb
            p_axes = F.relu(diff[:, :, :, 0] * diff[:, :, :, 1])  # (B, C, 4, H, W)
            p_min = p_axes.amin(dim=2)
            maps.append(torch.sqrt(p_min.clamp(max=1e4) + self.eps))
        return maps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c_cat = torch.cat(self.compute_contrast_maps(x), dim=1)
        gate = torch.sigmoid(self.proj(c_cat))
        return x * (1.0 + self.gamma * (2.0 * gate - 1.0))


class RepCtxDW(nn.Module):
    """Structurally re-parameterizable multi-scale context depthwise conv for W128 cls head.

    Training: parallel strictly-linear DWConv(3x3), dilated DWConv(3x3, d=2), strip DWConv(1x5 / 5x1),
    and identity BN, summed BEFORE a single shared SiLU activation.
    Deploy (``switch_to_deploy``): algebraically folded into ONE dense 5x5 DWConv(bias=True) + SiLU,
    preserving the exact ONNX node count and TensorRT graph regularity of plain W128.
    """

    def __init__(
        self,
        c: int,
        init_alpha: float = 0.1,
        dilation: int = 2,
        strip_k: int = 5,
    ) -> None:
        super().__init__()
        self.c = int(c)
        self.dilation = int(dilation)
        self.strip_k = int(strip_k)
        if self.strip_k % 2 == 0 or self.strip_k < 3:
            raise ValueError(f"strip_k 须为 >=3 的奇数，收到 {self.strip_k}")
        if self.dilation < 1:
            raise ValueError(f"dilation 须为正整数，收到 {self.dilation}")
        self.k_eq = max(3, 2 * self.dilation + 1, self.strip_k)
        self.deploy = False

        def _dw_bn(ksize: int | tuple[int, int], pad: int | tuple[int, int], dil: int = 1) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(self.c, self.c, ksize, stride=1, padding=pad, dilation=dil, groups=self.c, bias=False),
                nn.BatchNorm2d(self.c, eps=1e-3, momentum=0.03),
            )

        sp = self.strip_k // 2
        self.dw3 = _dw_bn(3, 1, 1)
        self.dw_d2 = _dw_bn(3, self.dilation, self.dilation)
        self.strip_h = _dw_bn((1, self.strip_k), (0, sp), 1)
        self.strip_v = _dw_bn((self.strip_k, 1), (sp, 0), 1)
        self.id_bn = nn.BatchNorm2d(self.c, eps=1e-3, momentum=0.03)
        self.alpha_d = nn.Parameter(torch.full((1, self.c, 1, 1), float(init_alpha)))
        self.alpha_s = nn.Parameter(torch.full((1, self.c, 1, 1), float(init_alpha)))
        self.act = nn.SiLU()

    @staticmethod
    def _fuse_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
        assert bn.running_mean is not None and bn.running_var is not None
        std = (bn.running_var.float() + bn.eps).sqrt()
        scale = bn.weight.float() / std
        w = conv.weight.float() * scale.view(-1, 1, 1, 1)
        b = bn.bias.float() - bn.running_mean.float() * scale
        return w, b

    @staticmethod
    def _fuse_identity_bn(bn: nn.BatchNorm2d, k_eq: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert bn.running_mean is not None and bn.running_var is not None
        c = bn.num_features
        std = (bn.running_var.float() + bn.eps).sqrt()
        scale = bn.weight.float() / std
        w = torch.zeros((c, 1, k_eq, k_eq), dtype=torch.float32, device=bn.weight.device)
        cy = k_eq // 2
        w[:, 0, cy, cy] = scale
        b = bn.bias.float() - bn.running_mean.float() * scale
        return w, b

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deploy:
            return self.rbr_reparam.weight.detach(), self.rbr_reparam.bias.detach()
        k = self.k_eq
        cy = k // 2
        w3, b3 = self._fuse_bn(self.dw3[0], self.dw3[1])
        wd, bd = self._fuse_bn(self.dw_d2[0], self.dw_d2[1])
        wh, bh = self._fuse_bn(self.strip_h[0], self.strip_h[1])
        wv, bv = self._fuse_bn(self.strip_v[0], self.strip_v[1])
        wi, bi = self._fuse_identity_bn(self.id_bn, k)

        ad = self.alpha_d.float().view(-1, 1, 1, 1)
        as_ = 0.5 * self.alpha_s.float().view(-1, 1, 1, 1)

        kernel = wi.clone()
        kernel[:, :, cy - 1 : cy + 2, cy - 1 : cy + 2] += w3
        d = self.dilation
        kernel[:, :, cy - d : cy + d + 1 : d, cy - d : cy + d + 1 : d] += wd * ad
        sp = self.strip_k // 2
        kernel[:, :, cy : cy + 1, cy - sp : cy + sp + 1] += wh * as_
        kernel[:, :, cy - sp : cy + sp + 1, cy : cy + 1] += wv * as_

        bias = bi + b3 + bd * ad.view(-1) + (bh + bv) * as_.view(-1)
        return kernel, bias

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        ref = self.dw3[0]
        reparam = nn.Conv2d(
            self.c,
            self.c,
            self.k_eq,
            stride=1,
            padding=self.k_eq // 2,
            groups=self.c,
            bias=True,
            device=ref.weight.device,
            dtype=ref.weight.dtype,
        )
        with torch.no_grad():
            reparam.weight.copy_(kernel.to(ref.weight.dtype))
            reparam.bias.copy_(bias.to(ref.weight.dtype))
        self.rbr_reparam = reparam
        for attr in ("dw3", "dw_d2", "strip_h", "strip_v", "id_bn", "alpha_d", "alpha_s"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.rbr_reparam(x))
        out = (
            self.dw3(x)
            + self.alpha_d * self.dw_d2(x)
            + 0.5 * self.alpha_s * (self.strip_h(x) + self.strip_v(x))
            + self.id_bn(x)
        )
        return self.act(out)


class MSContextDW(nn.Module):
    """Multi-scale isotropic + dilated + directional strip depthwise context for cls."""

    def __init__(
        self,
        c: int,
        init_alpha: float = 0.1,
        dilation: int = 2,
        strip_k: int = 5,
        include_strip: bool = True,
        decoupled: bool = False,
    ) -> None:
        super().__init__()
        self.decoupled = bool(decoupled)
        self.dw3 = DWConv(c, c, 3, 1)
        self.dw_d2 = nn.Sequential(
            nn.Conv2d(c, c, 3, stride=1, padding=dilation, dilation=dilation, groups=c, bias=False),
            nn.BatchNorm2d(c, eps=1e-3, momentum=0.03),
            nn.SiLU(),
        )
        if include_strip:
            pad = strip_k // 2
            self.strip_h: nn.Module | None = nn.Sequential(
                nn.Conv2d(c, c, (1, strip_k), stride=1, padding=(0, pad), groups=c, bias=False),
                nn.BatchNorm2d(c, eps=1e-3, momentum=0.03),
                nn.SiLU(),
            )
            self.strip_v: nn.Module | None = nn.Sequential(
                nn.Conv2d(c, c, (strip_k, 1), stride=1, padding=(pad, 0), groups=c, bias=False),
                nn.BatchNorm2d(c, eps=1e-3, momentum=0.03),
                nn.SiLU(),
            )
        else:
            self.strip_h = None
            self.strip_v = None
        if self.decoupled:
            self.alpha_ring = nn.Parameter(torch.full((1, c, 1, 1), float(init_alpha)))
            self.alpha_strip = nn.Parameter(torch.full((1, c, 1, 1), 0.01)) if include_strip else None
            self.ctx_alpha = None
        else:
            self.ctx_alpha = nn.Parameter(torch.full((1, c, 1, 1), float(init_alpha)))
            self.alpha_ring = None
            self.alpha_strip = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        core = self.dw3(x)
        surr = self.dw_d2(x)
        strip = (
            0.5 * (self.strip_h(x) + self.strip_v(x))
            if self.strip_h is not None and self.strip_v is not None
            else None
        )
        if self.decoupled:
            assert self.alpha_ring is not None
            out = core + self.alpha_ring * (core - surr)
            if strip is not None and self.alpha_strip is not None:
                out = out + self.alpha_strip * strip
            return out
        ctx = surr + strip if strip is not None else surr
        assert self.ctx_alpha is not None
        return core + self.ctx_alpha * ctx


class CoordAtt(nn.Module):
    """Coordinate attention encoding global row/col strip context for cls head."""

    def __init__(self, c: int, reduction: int = 8) -> None:
        super().__init__()
        mip = max(8, c // reduction)
        self.conv1 = nn.Conv2d(c, mip, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mip, eps=1e-3, momentum=0.03)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mip, c, 1, bias=True)
        self.conv_w = nn.Conv2d(mip, c, 1, bias=True)
        nn.init.constant_(self.conv_h.bias, 0.85)
        nn.init.constant_(self.conv_w.bias, 0.85)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _n, _c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.conv1(torch.cat((x_h, x_w), dim=2))))
        y_h, y_w = torch.split(y, (h, w), dim=2)
        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w.permute(0, 1, 3, 2)))
        return x * (0.25 + 1.5 * (a_h * a_w))


class SimAM(nn.Module):
    """Parameter-free 3D energy attention highlighting isolated foreground points."""

    def __init__(self, e_lambda: float = 1e-4) -> None:
        super().__init__()
        self.e_lambda = float(e_lambda)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        n = max(xf.shape[2] * xf.shape[3] - 1, 1)
        d = (xf - xf.mean(dim=(2, 3), keepdim=True)).square()
        v = d.sum(dim=(2, 3), keepdim=True) / n
        e_inv = d / (4.0 * (v + self.e_lambda)) + 0.5
        return x * torch.sigmoid(e_inv).to(x.dtype)


def _normalize_cls_context_mode(cls_context: bool | str) -> str:
    if isinstance(cls_context, bool):
        return "v1" if cls_context else "none"
    mode = str(cls_context).strip().lower()
    if mode in ("false", "none", "off", "0", ""):
        return "none"
    if mode in ("true", "v1", "1"):
        return "v1"
    if mode in ("dec", "dual", "ca", "ca_only", "ctx_simam", "simam", "rep_ctx", "pdc", "lcm", "pdc_lcm"):
        return mode
    raise ValueError(
        f"未知 cls_context 模式: {cls_context}"
        "（可选 False / True / 'v1' / 'dec' / 'dual' / 'ca' / 'ca_only' / 'ctx_simam' / 'simam' / 'rep_ctx' / 'pdc' / 'lcm' / 'pdc_lcm'）"
    )


class SKBoxDW(nn.Module):
    """Selective-Kernel Multi-Scale Depthwise Softmax block (SKNet, CVPR'19) for lightweight cv2 box branch.

    Runs parallel DWConv(3x3) (tight <16px edges) and DWConv(5x5) (16~32px contours), then uses GAP +
    1x1 MLP + per-channel Softmax over the 2 scales to adaptively fuse box-regression features.
    """

    def __init__(self, c: int, reduction: int = 4, min_mid: int = 16) -> None:
        super().__init__()
        self.c = int(c)
        c_mid = max(int(min_mid), self.c // int(reduction))
        self.dw3 = DWConv(self.c, self.c, 3)
        self.dw5 = DWConv(self.c, self.c, 5)
        self.fc1 = nn.Sequential(nn.Conv2d(self.c, c_mid, 1, bias=True), nn.SiLU())
        self.fc2 = nn.Conv2d(c_mid, self.c * 2, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y3 = self.dw3(x)
        y5 = self.dw5(x)
        s = (y3 + y5).mean(dim=(2, 3), keepdim=True)
        w = self.fc2(self.fc1(s)).view(x.shape[0], 2, self.c, 1, 1)
        w = F.softmax(w, dim=1)
        return w[:, 0] * y3 + w[:, 1] * y5


class DWResBlock(nn.Module):
    """Depthwise 3x3 + BN with internal identity residual summed BEFORE SiLU (zero extra params/FLOPs)."""

    def __init__(self, c: int, k: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c, c, k, stride=1, padding=k // 2, groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.bn(self.conv(x)))


BOX_MODES = ("std", "half", "dw", "dw_half", "dw_ca", "dw_sk", "dw_rep", "dw_shared", "dw_shared_rep")
CLS_S0_MODES = ("dw", "std", "dw_res", "dw_lin")


def _normalize_box_mode(box_mode: str | None) -> str:
    if box_mode is None:
        return "std"
    mode = str(box_mode).strip().lower()
    if mode in ("", "false", "none", "default"):
        return "std"
    if mode not in BOX_MODES:
        raise ValueError(f"未知 box_mode: {box_mode}（可选 {', '.join(BOX_MODES)}）")
    return mode


def _build_dw_trunk(
    in_ch: int,
    c3: int,
    mode: str,
    s0_rep: bool = False,
    s0_mode: str = "dw",
) -> tuple[nn.Module, nn.Sequential]:
    """Build lightweight 2-stage DW+PW trunk (matching W128 cv3), shared by cv3 or cv2/cv3 shared head.

    ``s0_mode`` isolates stage-0 structure (single-variable ablation for DW+PW selective norm suppression):
      - ``"dw"``:     DW3x3+BN+SiLU -> PW1x1+BN+SiLU (baseline)
      - ``"std"``:    Conv3x3(in_ch->c3)+BN+SiLU
      - ``"dw_res"``: SiLU(x + BN(DW3x3(x))) -> PW1x1+BN+SiLU
      - ``"dw_lin"``: BN(DW3x3(x)) -> PW1x1+BN+SiLU (intermediate SiLU removed)
    """
    if s0_mode == "std" and mode in ("lcm", "pdc_lcm"):
        s0: nn.Module = nn.Sequential(DiffLCM(in_ch), Conv(in_ch, c3, 3))
    elif s0_mode == "std":
        s0 = Conv(in_ch, c3, 3)
    else:
        if mode == "dual":
            stem0: nn.Module = MSContextDW(in_ch, dilation=2, include_strip=False)
        elif s0_rep:
            stem0 = RepPDCDW(in_ch)
        elif s0_mode == "dw_res":
            stem0 = DWResBlock(in_ch)
        elif s0_mode == "dw_lin":
            stem0 = DWConv(in_ch, in_ch, 3, act=False)
        else:
            stem0 = DWConv(in_ch, in_ch, 3)
        s0_layers: list[nn.Module] = [stem0, Conv(in_ch, c3, 1)]
        if mode in ("lcm", "pdc_lcm"):
            s0_layers.insert(0, DiffLCM(in_ch))
        s0 = nn.Sequential(*s0_layers)
    if mode == "dual":
        stem1: nn.Module = MSContextDW(c3, dilation=3, strip_k=7)
    elif mode in ("v1", "dec", "ca", "ctx_simam"):
        stem1 = MSContextDW(c3, decoupled=(mode == "dec"))
    elif mode == "rep_ctx":
        stem1 = RepCtxDW(c3)
    elif s0_rep or mode in ("pdc", "pdc_lcm"):
        stem1 = RepPDCDW(c3)
    else:
        stem1 = DWConv(c3, c3, 3)
    s1_layers: list[nn.Module] = [stem1, Conv(c3, c3, 1)]
    if mode in ("ca", "ca_only"):
        s1_layers.append(CoordAtt(c3))
    elif mode in ("ctx_simam", "simam"):
        s1_layers.append(SimAM())
    return s0, nn.Sequential(*s1_layers)


def _build_cv2_branch(in_ch: int, c_mid: int, reg_max: int, box_mode: str) -> nn.Sequential:
    if box_mode in ("dw", "dw_half"):
        b0: nn.Module = nn.Sequential(DWConv(in_ch, in_ch, 3), Conv(in_ch, c_mid, 1))
        b1: nn.Module = nn.Sequential(DWConv(c_mid, c_mid, 3), Conv(c_mid, c_mid, 1))
    elif box_mode == "dw_ca":
        b0 = nn.Sequential(DWConv(in_ch, in_ch, 3), Conv(in_ch, c_mid, 1))
        b1 = nn.Sequential(DWConv(c_mid, c_mid, 3), Conv(c_mid, c_mid, 1), CoordAtt(c_mid))
    elif box_mode == "dw_sk":
        b0 = nn.Sequential(SKBoxDW(in_ch), Conv(in_ch, c_mid, 1))
        b1 = nn.Sequential(SKBoxDW(c_mid), Conv(c_mid, c_mid, 1))
    elif box_mode == "dw_rep":
        b0 = nn.Sequential(RepPDCDW(in_ch), Conv(in_ch, c_mid, 1))
        b1 = nn.Sequential(RepPDCDW(c_mid), Conv(c_mid, c_mid, 1))
    else:
        b0 = Conv(in_ch, c_mid, 3)
        b1 = Conv(c_mid, c_mid, 3)
    return nn.Sequential(b0, b1, nn.Conv2d(c_mid, 4 * reg_max, 1))


class Detect(nn.Module):
    """Anchor-Free 检测头：框分支 (4*reg_max) + 分类分支 (nc)，无 objectness。"""

    def __init__(
        self,
        nc: int,
        ch: Sequence[int],
        strides: Sequence[int] = DEFAULT_STRIDES,
        reg_max: int = 16,
        dw_cls: bool = False,
        cls_min_ch: int | None = None,
        task_interact: bool | str = False,
        cls_context: bool | str = False,
        box_mode: str = "std",
        cls_s0_mode: str = "dw",
    ) -> None:
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = reg_max
        self.no = nc + reg_max * 4
        self.task_interact_mode = _normalize_task_interact_mode(task_interact)
        self.task_interact = self.task_interact_mode != "none"
        self.cls_context_mode = _normalize_cls_context_mode(cls_context)
        self.cls_context = self.cls_context_mode != "none"
        self.box_mode = _normalize_box_mode(box_mode)
        self.cls_s0_mode = str(cls_s0_mode).strip().lower()
        if self.cls_s0_mode not in CLS_S0_MODES:
            raise ValueError(f"未知 cls_s0_mode: {cls_s0_mode}（可选 {', '.join(CLS_S0_MODES)}）")
        if len(strides) != self.nl:
            raise ValueError("ch / strides 尺度数需一致")
        if cls_min_ch is not None and int(cls_min_ch) <= 0:
            raise ValueError(f"cls_min_ch 必须为正整数，收到 {cls_min_ch}")
        self.register_buffer("stride", torch.tensor(strides, dtype=torch.float32))

        c2 = max(16, ch[0] // 4, reg_max * 4)
        c2_mid = max(16, c2 // 2) if self.box_mode in ("half", "dw_half") else c2
        c3 = max(ch[0], min(nc, 100), 0 if cls_min_ch is None else int(cls_min_ch))
        if self.box_mode in ("dw_shared", "dw_shared_rep"):
            if self.task_interact:
                raise ValueError(f"box_mode={self.box_mode!r} 已共享 cv2/cv3 主干，不支持再开启 task_interact")
            s0_rep = self.box_mode == "dw_shared_rep"
            self.cv_share: nn.ModuleList | None = nn.ModuleList(
                nn.Sequential(*_build_dw_trunk(x, c3, self.cls_context_mode, s0_rep=s0_rep, s0_mode=self.cls_s0_mode)) for x in ch
            )
            self.cv2 = nn.ModuleList(nn.Sequential(nn.Conv2d(c3, 4 * reg_max, 1)) for _ in ch)
            self.cv3 = nn.ModuleList(nn.Sequential(nn.Conv2d(c3, nc, 1)) for _ in ch)
            self.interact: nn.ModuleList | None = None
        else:
            self.cv_share = None
            self.cv2 = nn.ModuleList(
                _build_cv2_branch(x, c2_mid, reg_max, self.box_mode) for x in ch
            )
            if dw_cls:
                self.cv3 = nn.ModuleList(
                    nn.Sequential(*_build_dw_trunk(x, c3, self.cls_context_mode, s0_mode=self.cls_s0_mode), nn.Conv2d(c3, nc, 1))
                    for x in ch
                )
            else:
                self.cv3 = nn.ModuleList(
                    nn.Sequential(
                        Conv(x, c3, 3),
                        MSContextDW(c3, decoupled=self.cls_context_mode == "dec") if self.cls_context else Conv(c3, c3, 3),
                        nn.Conv2d(c3, nc, 1),
                    )
                    for x in ch
                )
            if self.task_interact_mode == "detach":
                self.interact = nn.ModuleList(
                    TaskInteractBlock(c2_mid, c3, detach_box=True, use_channel_mod=False, init_gamma=0.02)
                    for _ in ch
                )
            elif self.task_interact_mode == "v1":
                self.interact = nn.ModuleList(TaskInteractBlock(c2_mid, c3) for _ in ch)
            else:
                self.interact = None
        self.dfl = DFL(reg_max) if reg_max > 1 else nn.Identity()
        self._init_biases()

    def _init_biases(self) -> None:
        for a, b, s in zip(self.cv2, self.cv3, self.stride.tolist()):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[: self.nc] = math.log(5 / self.nc / (640 / s) ** 2)

    def forward(self, x: list[torch.Tensor]):
        bs = x[0].shape[0]
        if self.cv_share is not None:
            box_list = []
            cls_list = []
            for i in range(self.nl):
                fs = self.cv_share[i](x[i])
                box_list.append(self.cv2[i](fs).view(bs, 4 * self.reg_max, -1))
                cls_list.append(self.cv3[i](fs).view(bs, self.nc, -1))
            boxes = torch.cat(box_list, dim=-1)
            scores = torch.cat(cls_list, dim=-1)
        elif self.interact is not None:
            box_list = []
            cls_list = []
            for i in range(self.nl):
                fb = self.cv2[i][1](self.cv2[i][0](x[i]))
                fc = self.cv3[i][1](self.cv3[i][0](x[i]))
                fc = self.interact[i](fb, fc)
                box_list.append(self.cv2[i][2](fb).view(bs, 4 * self.reg_max, -1))
                cls_list.append(self.cv3[i][2](fc).view(bs, self.nc, -1))
            boxes = torch.cat(box_list, dim=-1)
            scores = torch.cat(cls_list, dim=-1)
        else:
            boxes = torch.cat([self.cv2[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
            scores = torch.cat([self.cv3[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
        raw = {"boxes": boxes, "scores": scores, "feats": x}
        if self.training:
            return raw
        return self._decode_for_nms(raw), raw

    def _decode_for_nms(self, raw: dict[str, torch.Tensor]) -> torch.Tensor:
        """解码为 (bs, N, 5+nc)：xywh + obj(=1) + cls，兼容 YOLOv5 风格 NMS。"""
        feats = raw["feats"]
        anchors, strides = make_anchors(feats, self.stride, 0.5)
        dist = self.dfl(raw["boxes"])  # (bs, 4, N)
        # dist2bbox 要 (bs, N, 4)；anchors (N,2)
        dbox = dist2bbox(dist.permute(0, 2, 1), anchors.unsqueeze(0), xywh=True) * strides
        cls = raw["scores"].permute(0, 2, 1).sigmoid()
        obj = torch.ones((*cls.shape[:2], 1), device=cls.device, dtype=cls.dtype)
        return torch.cat((dbox, obj, cls), dim=-1)


class YOLOv8(nn.Module):
    """YOLOv8 检测模型。

    Args:
        nc: 类别数。
        variant: n / s / m / l / x。
        in_channels: 输入通道。
        depth_multiple / width_multiple: 覆盖 variant 缩放。
        reg_max: DFL 离散 bins，默认 16。
    """

    def __init__(
        self,
        nc: int = 80,
        variant: str = "s",
        in_channels: int = 3,
        depth_multiple: float | None = None,
        width_multiple: float | None = None,
        reg_max: int = 16,
    ) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"未知 variant: {variant}（可选 {', '.join(VARIANTS)}）")
        gd, gw = VARIANTS[variant]
        gd = gd if depth_multiple is None else depth_multiple
        gw = gw if width_multiple is None else width_multiple

        self.variant = variant
        self.backbone = Backbone(gw, gd, in_channels)
        self.neck = Neck(*self.backbone.out_channels, gw, gd)
        self.detect = Detect(nc, self.neck.out_channels, DEFAULT_STRIDES, reg_max=reg_max)

    @property
    def nc(self) -> int:
        return self.detect.nc

    def forward(self, x: torch.Tensor):
        return self.detect(list(self.neck(*self.backbone(x))))
