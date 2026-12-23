"""YOLO11 基础模块：在 YOLOv8 Conv/SPPF 之上增加 C3k2 和 C2PSA。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.detection.YOLO.common import Conv, DWConv
from src.models.detection.YOLO.yolov8_common import Bottleneck
from src.module.conv.PConv.PConv import PConv

BLOCK_TYPES = ("std", "pconv", "repconv")


def _conv_bn(c1: int, c2: int, k: int, s: int, p: int, g: int = 1) -> nn.Sequential:
    block = nn.Sequential()
    block.add_module("conv", nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False))
    block.add_module("bn", nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03))
    return block


class RepConv(nn.Module):
    """结构重参数化卷积：训练期为 3x3+1x1+Identity 多分支，部署期可融合为单个 Conv2d。"""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        p: int | None = None,
        g: int = 1,
        act: bool = True,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        if k % 2 == 0:
            raise ValueError(f"RepConv 仅支持奇数卷积核，收到 k={k}")
        pad = k // 2 if p is None else p
        if pad < k // 2:
            raise ValueError(f"RepConv padding 过小: k={k}, p={pad}")
        self.c1 = c1
        self.c2 = c2
        self.k = k
        self.s = s
        self.p = pad
        self.g = g
        self.deploy = deploy
        self.act = nn.SiLU() if act else nn.Identity()

        if deploy:
            self.rbr_reparam = nn.Conv2d(c1, c2, k, s, pad, groups=g, bias=True)
        else:
            self.rbr_identity = nn.BatchNorm2d(c1, eps=1e-3, momentum=0.03) if c2 == c1 and s == 1 else None
            self.rbr_dense = _conv_bn(c1, c2, k, s, pad, g=g)
            self.rbr_1x1 = _conv_bn(c1, c2, 1, s, pad - k // 2, g=g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "rbr_reparam"):
            return self.act(self.rbr_reparam(x))
        out = self.rbr_dense(x) + self.rbr_1x1(x)
        if self.rbr_identity is not None:
            out = out + self.rbr_identity(x)
        return self.act(out)

    def _pad_1x1_to_kxk(self, kernel1x1: torch.Tensor | int) -> torch.Tensor | int:
        if isinstance(kernel1x1, int) or self.k == 1:
            return kernel1x1
        pad = self.k // 2
        return F.pad(kernel1x1, [pad, pad, pad, pad])

    def _fuse_bn_tensor(self, branch: nn.Module | None) -> tuple[torch.Tensor | int, torch.Tensor | int]:
        if branch is None:
            return 0, 0
        if isinstance(branch, nn.Sequential):
            kernel = branch.conv.weight
            bn = branch.bn
        else:
            assert isinstance(branch, nn.BatchNorm2d)
            input_dim = self.c1 // self.g
            kernel = torch.zeros(
                (self.c1, input_dim, self.k, self.k),
                dtype=branch.weight.dtype,
                device=branch.weight.device,
            )
            for i in range(self.c1):
                kernel[i, i % input_dim, self.k // 2, self.k // 2] = 1
            bn = branch
        std = (bn.running_var + bn.eps).sqrt()
        scale = (bn.weight / std).reshape(-1, 1, 1, 1)
        return kernel * scale, bn.bias - bn.running_mean * bn.weight / std

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.rbr_dense)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.rbr_1x1)
        kernel_id, bias_id = self._fuse_bn_tensor(self.rbr_identity)
        return (
            kernel3x3 + self._pad_1x1_to_kxk(kernel1x1) + kernel_id,
            bias3x3 + bias1x1 + bias_id,
        )

    def switch_to_deploy(self) -> None:
        """将训练期多分支融合为单个部署卷积。"""
        if hasattr(self, "rbr_reparam"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        reparam = nn.Conv2d(
            in_channels=self.c1,
            out_channels=self.c2,
            kernel_size=self.k,
            stride=self.s,
            padding=self.p,
            groups=self.g,
            bias=True,
        )
        with torch.no_grad():
            reparam.weight.copy_(kernel)
            reparam.bias.copy_(bias)
        self.rbr_reparam = reparam
        for attr in ("rbr_dense", "rbr_1x1", "rbr_identity"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True


def fuse_repconv(module: nn.Module) -> nn.Module:
    """递归将模型中的 RepConv / RepCtxDW 等可重参数化模块融合为部署态单分支卷积。"""
    for child in module.modules():
        if isinstance(child, RepConv) or callable(getattr(child, "switch_to_deploy", None)):
            child.switch_to_deploy()
    return module


class FasterNetBlock(nn.Module):
    """FasterNet 块：PConv 空间混合 + 1x1 倒残差 MLP，面向 GPU 高吞吐推理。"""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        n_div: int = 4,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        eff_div = n_div if c1 % n_div == 0 else (2 if c1 % 2 == 0 else 1)
        hidden = max(1, int(c1 * mlp_ratio))
        self.pconv = PConv(c1, kernel_size=3, n_div=eff_div, stride=1, act=False, bn=False)
        self.pwconv1 = Conv(c1, hidden, 1, 1)
        self.pwconv2 = Conv(hidden, c2, 1, 1, act=False)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pwconv2(self.pwconv1(self.pconv(x)))
        return x + out if self.add else out


class RepBottleneck(nn.Module):
    """面向推理加速的重参数化残差块：单 RepConv(3x3) + 可选残差连接。"""

    def __init__(self, c1: int, c2: int, shortcut: bool = True) -> None:
        super().__init__()
        self.cv1 = RepConv(c1, c2, 3, 1, act=True)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cv1(x)
        return x + out if self.add else out


class SPDConv(nn.Module):
    """Space-to-Depth 无损空间重排下采样 + 步长 1 卷积，将 2H×2W 浅层细节注入 H×W。"""

    def __init__(self, c1: int, c2: int, k: int = 3) -> None:
        super().__init__()
        self.conv = Conv(4 * c1, c2, k, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s2d = torch.cat(
            (
                x[..., 0::2, 0::2],
                x[..., 1::2, 0::2],
                x[..., 0::2, 1::2],
                x[..., 1::2, 1::2],
            ),
            dim=1,
        )
        return self.conv(s2d)


def _build_c3k2_block(c1: int, c2: int, shortcut: bool = True, block_type: str = "std") -> nn.Module:
    if block_type == "std":
        return Bottleneck(c1, c2, shortcut, e=1.0)
    if block_type == "pconv":
        return FasterNetBlock(c1, c2, shortcut)
    if block_type == "repconv":
        return RepBottleneck(c1, c2, shortcut)
    raise ValueError(f"未知 block_type: {block_type}（可选 {', '.join(BLOCK_TYPES)}）")


class C3K(nn.Module):
    """C3k: C3 module with n Bottleneck blocks."""
    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        e: float = 0.5,
        block_type: str = "std",
    ) -> None:
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(
            *[
                _build_c3k2_block(c_, c_, shortcut, block_type=block_type)
                for _ in range(n)
            ]
        )
        self.cv3 = Conv(2 * c_, c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.m(self.cv1(x))
        y2 = self.cv2(x)
        return self.cv3(torch.cat((y1, y2), dim=1))

class C3k2(nn.Module):
    """C3k2：C3 模块，使用 2 个 Bottleneck 模块。"""
    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        e: float = 0.5,
        c3k: bool = False,
        block_type: str = "std",
    ) -> None:
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        if c3k:
            self.m = nn.ModuleList(C3K(self.c, self.c, 2, shortcut, e=1.0, block_type=block_type) for _ in range(n))
        else:
            self.m = nn.ModuleList(_build_c3k2_block(self.c, self.c, shortcut, block_type=block_type) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class Attention(nn.Module):
    """Attention module."""
    def __init__(self, c1: int, heads: int = 2) -> None:
        super().__init__()
        c2 = c1*heads
        self.qkv_c2_rate = [1, 1, 2]
        self.qkv_c_list = [c2//sum(self.qkv_c2_rate)*self.qkv_c2_rate[i] for i in range(len(self.qkv_c2_rate))]
        self.heads = heads
        self.dim_head = c2 // heads 
        if self.dim_head * heads != c2:
            raise ValueError(f"c2 must be divisible by heads: {c2} % {heads} != 0")
        self.qkv = Conv(c1, sum(self.qkv_c_list), 1, 1)
        self.scale = self.dim_head ** -0.5
        # self.cv_residual = Conv(self.qkv_c_list[2], c1, 3, 1) # 这里应该是DWConv
        self.cv_residual = Conv(c1, c1, 1, 1, g=c1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        # qkv = self.qkv(x).reshape(b, self.heads, self.dim_head, h * w).permute(0, 1, 3, 2).contiguous()  # 忘记把dim_head放到最后
        # print(qkv.shape)
        # q, k, v = qkv.split([i//self.heads for i in self.qkv_c_list], dim=-1)  # [b, heads, h * w, dim_head']
        # print("q.shape:", q.shape)
        # print("k.shape:", k.shape)
        # print("v.shape:", v.shape)

        # 1. 先分qkv
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.qkv_c_list, dim=1)
        # 2. 再分头
        q = q.reshape(b, self.heads, -1, h * w).transpose(-2, -1)
        k = k.reshape(b, self.heads, -1, h * w).transpose(-2, -1)
        v = v.reshape(b, self.heads, -1, h * w).transpose(-2, -1)


        # v_residual = v.clone().reshape(b, -1, h, w).contiguous()
        # 3. 需要先交换纬度
        v_residual = v.clone().transpose(-2, -1).reshape(b, -1, h, w).contiguous()

        # 4. 计算注意力
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        # print("attn.shape:", attn.shape)
        # print("v.shape:", v.shape)

        # 5. 计算v
        # attn_v = (attn @ v).reshape(b, -1, h, w) # [b, heads * dim_head', h * w]  这里好像有问题， 要先permute一下
        attn_v = (attn @ v)
        # print("attn_v.shape:", attn_v.shape)

        # 6. 再交换纬度, 可以用transpose 不用 permute
        # attn_v = attn_v.permute(0, 1, 3, 2).reshape(b, -1, h*w).view(b, -1, h, w).contiguous() # woc 写的好丑啊
        attn_v = attn_v.transpose(-2, -1).reshape(b, -1, h, w).contiguous()

        # 7. 再合并
        return self.cv_residual(v_residual) + attn_v


class PSABlockLegacy(nn.Module):
    """旧版 PSABlock（保留用于兼容旧权重或对照）。"""

    def __init__(self, c1: int, heads: int = 2, shortcut: bool = True) -> None:
        super().__init__()
        self.attention = Attention(c1, heads)
        self.ffn = nn.Sequential(
            Conv(c1, c1, 1, 1),
            Conv(c1, c1, 1, 1, act=False),
        )
        if shortcut:
            self.shortcut = Conv(c1, c1, 1, 1)
        else:
            self.shortcut = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attention(x) + x if self.shortcut else self.attention(x)
        x = self.ffn(x) + x if self.shortcut else self.ffn(x)
        return x


class PSABlock(nn.Module):
    """对齐原版 YOLO11 的 PSABlock：2x FFN 扩展 + 布尔残差开关 `self.add`。"""

    def __init__(self, c1: int, heads: int = 2, shortcut: bool = True) -> None:
        super().__init__()
        self.attn = Attention(c1, heads)
        self.ffn = nn.Sequential(
            Conv(c1, c1 * 2, 1, 1),
            Conv(c1 * 2, c1, 1, 1, act=False),
        )
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PSA(nn.Module):
    """C2PSA: C2PSA module."""

    def __init__(self, c1: int, heads: int = 2, shortcut: bool = True, n: int = 2) -> None:
        super().__init__()
        if n < 1:
            raise ValueError(f"C2PSA 块数 n 必须 >= 1，当前为 {n}")
        self.n = n
        self.cv1 = Conv(c1, c1, 1, 1)
        for i in range(1, n + 1):
            setattr(self, f"psa{i}", PSABlock(c1 // 2, heads, shortcut))
        self.cv2 = Conv(c1, c1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.cv1(x).chunk(2, 1)
        for i in range(1, self.n + 1):
            x1 = getattr(self, f"psa{i}")(x1)
        x = torch.cat((x1, x2), 1)
        return self.cv2(x)


class LocalContrastEnhance(nn.Module):
    """Multi-scale center-surround local contrast enhancer for weak tiny targets."""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.pool_s = nn.AvgPool2d(3, stride=1, padding=1)
        self.pool_l = nn.AvgPool2d(5, stride=1, padding=2)
        self.mix = nn.Sequential(
            nn.Conv2d(c * 2, c * 2, 3, padding=1, groups=c * 2, bias=False),
            nn.Conv2d(c * 2, c, 1, bias=False),
            nn.BatchNorm2d(c, eps=1e-3, momentum=0.03),
            nn.SiLU(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, 5, padding=2, bias=True),
            nn.Sigmoid(),
        )
        self.alpha = nn.Parameter(torch.full((1, c, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        diff_s = x - self.pool_s(x)
        diff_l = x - self.pool_l(x)
        contrast = self.mix(torch.cat((diff_s, diff_l), dim=1))
        abs_c = contrast.abs()
        sp = torch.cat((abs_c.mean(1, keepdim=True), abs_c.amax(1, keepdim=True)), dim=1)
        return x + self.alpha * (contrast * self.spatial_gate(sp))


class PostContrastEnhance(nn.Module):
    """Channel-preserving post-fusion contrast refiner for semantically filtered P2 features."""

    def __init__(self, c: int, init_alpha: float = 0.02) -> None:
        super().__init__()
        self.pool_s = nn.AvgPool2d(3, stride=1, padding=1)
        self.pool_l = nn.AvgPool2d(5, stride=1, padding=2)
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, 3, padding=1, bias=True),
            nn.Sigmoid(),
        )
        self.alpha = nn.Parameter(torch.full((1, c, 1, 1), float(init_alpha)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        diff = 0.5 * ((x - self.pool_s(x)) + (x - self.pool_l(x)))
        contrast = self.dw(diff)
        abs_c = contrast.abs()
        sp = torch.cat((abs_c.mean(1, keepdim=True), abs_c.amax(1, keepdim=True)), dim=1)
        return x + self.alpha * (contrast * self.spatial_gate(sp))


class SemanticGate(nn.Module):
    """Top-down P3->P2 semantic gate suppressing shallow background clutter."""

    def __init__(self, c_sem: int, c_low: int, hidden: int = 16) -> None:
        super().__init__()
        self.w_g = nn.Sequential(
            DWConv(c_sem, c_sem, 3, act=False),
            Conv(c_sem, hidden, 1, act=False),
        )
        self.w_x = Conv(c_low, hidden, 1, act=False)
        self.act = nn.SiLU()
        self.psi_conv = nn.Conv2d(hidden, 1, 1, bias=True)
        nn.init.constant_(self.psi_conv.bias, 0.85)
        r = max(8, c_low // 4)
        self.ch_fc1 = nn.Conv2d(c_sem, r, 1, bias=True)
        self.ch_fc2 = nn.Conv2d(r, c_low, 1, bias=True)
        nn.init.constant_(self.ch_fc2.bias, 0.85)

    def forward(self, g_sem: torch.Tensor, p_low: torch.Tensor) -> torch.Tensor:
        sp = torch.sigmoid(self.psi_conv(self.act(self.w_g(g_sem) + self.w_x(p_low))))
        ch = torch.sigmoid(self.ch_fc2(self.act(self.ch_fc1(g_sem.mean(dim=(2, 3), keepdim=True)))))
        return p_low * (0.25 + 1.5 * (sp * ch))


if __name__ == "__main__":
    x = torch.randn(1, 32, 32, 32)
    # ========================test Attention========================
    # attention = Attention(32, 2)
    # print(attention(x).shape)

    # ========================test C2PSA========================
    c2psa = C2PSA(32, 2, shortcut=True)
    print(c2psa(x).shape)