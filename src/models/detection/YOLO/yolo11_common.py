"""YOLO11 基础模块：在 YOLOv8 Conv/SPPF 之上增加 C3k2 和 C2PSA。"""

from __future__ import annotations

import torch
import torch.nn as nn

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
