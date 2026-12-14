"""YOLO11 基础模块：在 YOLOv8 Conv/SPPF 之上增加 C3k2 和 C2PSA。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.detection.YOLO.common import Conv
from src.models.detection.YOLO.yolov8_common import Bottleneck

class C3K(nn.Module):
    """C3k: C3 module with n Bottleneck blocks."""
    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        e: float = 0.5,
    ) -> None:
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(
            *[
                Bottleneck(c_, c_, shortcut, e=1.0)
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
    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, e: float = 0.5, c3k: bool = False) -> None:
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        if c3k:
            self.m = nn.ModuleList(C3K(self.c, self.c, 2, shortcut, e=1.0) for _ in range(n))
        else:
            self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, e=1.0) for _ in range(n))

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


if __name__ == "__main__":
    x = torch.randn(1, 32, 32, 32)
    # ========================test Attention========================
    # attention = Attention(32, 2)
    # print(attention(x).shape)

    # ========================test C2PSA========================
    c2psa = C2PSA(32, 2, shortcut=True)
    print(c2psa(x).shape)