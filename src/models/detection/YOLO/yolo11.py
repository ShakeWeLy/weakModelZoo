"""YOLO11 检测模型：C3k2 backbone / neck、SPPF、C2PSA 与 YOLOv8 DFL head。"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.detection.YOLO.common import Conv, SPPF
from src.models.detection.YOLO.yolov8 import (
    DEFAULT_STRIDES,
    VARIANTS,
    Detect,
    _Scaler,
)
from src.models.detection.YOLO.yolo11_common import C2PSA, C3k2


class YOLO11Backbone(nn.Module):
    """YOLO11 特征提取器，返回 stride 8/16/32 三尺度特征。"""

    def __init__(
        self,
        gw: float,
        gd: float,
        in_channels: int = 3,
        c2psa_n: int = 2,
        block_type: str = "std",
    ) -> None:
        super().__init__()
        s = _Scaler(gw, gd)
        self.stem = Conv(in_channels, s.c(64), 3, 2)
        self.stage2 = nn.Sequential(Conv(s.c(64), s.c(128), 3, 2), C3k2(s.c(128), s.c(128), s.n(2), block_type=block_type))
        self.stage3 = nn.Sequential(Conv(s.c(128), s.c(256), 3, 2), C3k2(s.c(256), s.c(256), s.n(2), block_type=block_type))
        self.stage4 = nn.Sequential(Conv(s.c(256), s.c(512), 3, 2), C3k2(s.c(512), s.c(512), s.n(2), block_type=block_type))
        self.stage5 = nn.Sequential(
            Conv(s.c(512), s.c(1024), 3, 2),
            C3k2(s.c(1024), s.c(1024), s.n(2), c3k=True, block_type=block_type),
            SPPF(s.c(1024), s.c(1024), 5),
            C2PSA(s.c(1024), n=c2psa_n),
        )
        self.out_channels = (s.c(256), s.c(512), s.c(1024))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.stage2(x)
        p3 = self.stage3(x)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5


class YOLO11Neck(nn.Module):
    """PANet neck，融合 backbone 的 P3/P4/P5 特征。"""

    def __init__(self, ch3: int, ch4: int, ch5: int, gw: float, gd: float, block_type: str = "std") -> None:
        super().__init__()
        s = _Scaler(gw, gd)
        c3, c4, c5 = s.c(256), s.c(512), s.c(1024)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.reduce5 = Conv(ch5, c4, 1, 1)
        self.c3k2_p4 = C3k2(c4 + ch4, c4, s.n(2), shortcut=False, block_type=block_type)
        self.reduce4 = Conv(c4, c3, 1, 1)
        self.c3k2_p3 = C3k2(c3 + ch3, c3, s.n(2), shortcut=False, block_type=block_type)
        self.down3 = Conv(c3, c3, 3, 2)
        self.c3k2_n4 = C3k2(c3 + c3, c4, s.n(2), shortcut=False, block_type=block_type)
        self.down4 = Conv(c4, c4, 3, 2)
        self.c3k2_n5 = C3k2(c4 + c4, c5, s.n(2), shortcut=False, block_type=block_type)
        self.out_channels = (c3, c4, c5)

    def forward(
        self, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x5 = self.reduce5(p5)
        x4 = self.c3k2_p4(torch.cat((self.up(x5), p4), 1))
        x3 = self.c3k2_p3(torch.cat((self.up(self.reduce4(x4)), p3), 1))
        n4 = self.c3k2_n4(torch.cat((self.down3(x3), self.reduce4(x4)), 1))
        n5 = self.c3k2_n5(torch.cat((self.down4(n4), x5), 1))
        return x3, n4, n5


class YOLO11(nn.Module):
    """YOLO11 检测模型，训练输出与现有 YOLOv8 DFL criterion 兼容。"""

    def __init__(
        self,
        nc: int = 80,
        variant: str = "s",
        in_channels: int = 3,
        depth_multiple: float | None = None,
        width_multiple: float | None = None,
        reg_max: int = 16,
        dw_cls: bool = False,
        c2psa_n: int | None = None,
        official: bool = False,
        block_type: str = "std",
    ) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"未知 variant: {variant}（可选 {', '.join(VARIANTS)}）")
        gd, gw = VARIANTS[variant]
        gd = gd if depth_multiple is None else depth_multiple
        gw = gw if width_multiple is None else width_multiple
        if official:
            dw_cls = True
            if c2psa_n is None:
                c2psa_n = _Scaler(gw, gd).n(2)
        self.variant = variant
        self.block_type = block_type
        self.backbone = YOLO11Backbone(
            gw, gd, in_channels, c2psa_n=2 if c2psa_n is None else c2psa_n, block_type=block_type
        )
        self.neck = YOLO11Neck(*self.backbone.out_channels, gw, gd, block_type=block_type)
        self.detect = Detect(nc, self.neck.out_channels, DEFAULT_STRIDES, reg_max=reg_max, dw_cls=dw_cls)

    @property
    def nc(self) -> int:
        return self.detect.nc

    def forward(self, x: torch.Tensor):
        return self.detect(list(self.neck(*self.backbone(x))))
