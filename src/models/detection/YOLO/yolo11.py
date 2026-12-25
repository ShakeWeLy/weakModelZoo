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
    make_divisible,
)
from src.models.detection.YOLO.yolo11_common import (
    C2PSA,
    C3k2,
    LocalContrastEnhance,
    PostContrastEnhance,
    SemanticGate,
    SPDConv,
)
from src.module.attention.SAM.sam import SAM

HEAD_MODES = ("p345", "p34", "p3", "p23", "p2")


def _normalize_p2_lce_mode(p2_lce: bool | str) -> str:
    if isinstance(p2_lce, bool):
        return "pre" if p2_lce else "none"
    mode = str(p2_lce).strip().lower()
    if mode in ("false", "none", "off", "0", ""):
        return "none"
    if mode in ("true", "pre", "v1", "1"):
        return "pre"
    if mode in ("post", "v2"):
        return "post"
    raise ValueError(f"未知 p2_lce 模式: {p2_lce}（可选 False / True / 'pre' / 'post' / 'v2'）")
HEAD_STRIDE_MAP: dict[str, tuple[int, ...]] = {
    "p345": DEFAULT_STRIDES,
    "p34": (8, 16),
    "p3": (8,),
    "p23": (4, 8),
    "p2": (4,),
}


class YOLO11Backbone(nn.Module):
    """YOLO11 特征提取器，返回 stride 8/16/32 三尺度特征。"""

    def __init__(
        self,
        gw: float,
        gd: float,
        in_channels: int = 3,
        c2psa_n: int = 2,
        block_type: str = "std",
        return_p2: bool = False,
        stage5_scale: float = 1.0,
        stage5_c3k: bool = True,
    ) -> None:
        super().__init__()
        if stage5_scale <= 0:
            raise ValueError(f"stage5_scale 必须为正数，收到 {stage5_scale}")
        s = _Scaler(gw, gd)
        self.return_p2 = return_p2
        c5 = s.c(1024) if stage5_scale == 1.0 else make_divisible(s.c(1024) * stage5_scale, 8)
        self.stem = Conv(in_channels, s.c(64), 3, 2)
        self.stage2 = nn.Sequential(Conv(s.c(64), s.c(128), 3, 2), C3k2(s.c(128), s.c(128), s.n(2), block_type=block_type))
        self.stage3 = nn.Sequential(Conv(s.c(128), s.c(256), 3, 2), C3k2(s.c(256), s.c(256), s.n(2), block_type=block_type))
        self.stage4 = nn.Sequential(Conv(s.c(256), s.c(512), 3, 2), C3k2(s.c(512), s.c(512), s.n(2), block_type=block_type))
        self.stage5 = nn.Sequential(
            Conv(s.c(512), c5, 3, 2),
            C3k2(c5, c5, s.n(2), c3k=stage5_c3k, block_type=block_type),
            SPPF(c5, c5, 5),
            C2PSA(c5, n=c2psa_n),
        )
        self.p2_channels = s.c(128)
        self.out_channels = (s.c(256), s.c(512), c5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = self.stem(x)
        p2 = self.stage2(x)
        p3 = self.stage3(p2)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return (p2, p3, p4, p5) if self.return_p2 else (p3, p4, p5)


class YOLO11Neck(nn.Module):
    """PANet / FPN neck，支持裁剪 P5/P4 检测支路、P2→P3 SPD-Conv 融合与 P2 检测输出。"""

    def __init__(
        self,
        ch3: int,
        ch4: int,
        ch5: int,
        gw: float,
        gd: float,
        block_type: str = "std",
        head_mode: str = "p345",
        p2_ch: int | None = None,
        p2_lce: bool | str = False,
        p2_sem_gate: bool = False,
        p2_sam: bool | int = False,
    ) -> None:
        super().__init__()
        if head_mode not in HEAD_MODES:
            raise ValueError(f"未知 head_mode: {head_mode}（可选 {', '.join(HEAD_MODES)}）")
        if p2_sem_gate and head_mode not in ("p2", "p23"):
            raise ValueError("p2_sem_gate=True 仅在 head_mode='p2'/'p23' 下有效")
        if isinstance(p2_sam, bool):
            sam_k = 7 if p2_sam else 0
        else:
            sam_k = int(p2_sam)
        if sam_k and head_mode not in ("p2", "p23"):
            raise ValueError("p2_sam 仅在 head_mode='p2'/'p23' 下有效")
        self.head_mode = head_mode
        self.p2_lce_mode = _normalize_p2_lce_mode(p2_lce)
        self.p2_sem_gate_enabled = bool(p2_sem_gate)
        self.p2_sam_kernel = sam_k
        s = _Scaler(gw, gd)
        c2, c3, c4, c5 = s.c(128), s.c(256), s.c(512), s.c(1024)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.reduce5 = Conv(ch5, c4, 1, 1)
        self.c3k2_p4 = C3k2(c4 + ch4, c4, s.n(2), shortcut=False, block_type=block_type)
        self.reduce4 = Conv(c4, c3, 1, 1)
        if self.p2_lce_mode == "pre":
            if p2_ch is None:
                raise ValueError("p2_lce='pre' 需要传入 Backbone 的 p2_ch")
            self.p2_lce: nn.Module | None = LocalContrastEnhance(p2_ch)
        elif self.p2_lce_mode == "post":
            post_ch = c2 if head_mode in ("p2", "p23") else c3
            self.p2_lce = PostContrastEnhance(post_ch)
        else:
            self.p2_lce = None
        use_p2_to_p3 = p2_ch is not None and head_mode not in ("p2", "p23")
        if use_p2_to_p3:
            assert p2_ch is not None
            self.p2_to_p3: SPDConv | None = SPDConv(p2_ch, p2_ch, k=3)
            p3_in = c3 + ch3 + p2_ch
        else:
            self.p2_to_p3 = None
            p3_in = c3 + ch3
        self.c3k2_p3 = C3k2(p3_in, c3, s.n(2), shortcut=False, block_type=block_type)

        if head_mode in ("p2", "p23"):
            if p2_ch is None:
                raise ValueError(f"head_mode={head_mode} 需要传入 Backbone 的 p2_ch")
            self.reduce3 = Conv(c3, c2, 1, 1)
            self.p2_sem_gate: SemanticGate | None = (
                SemanticGate(c2, p2_ch) if self.p2_sem_gate_enabled else None
            )
            self.c3k2_p2 = C3k2(c2 + p2_ch, c2, s.n(2), shortcut=False, block_type=block_type)
            self.p2_sam: SAM | None = SAM(kernel_size=sam_k) if sam_k else None
        else:
            self.p2_sem_gate = None
            self.p2_sam = None
        if head_mode == "p23":
            self.down2 = Conv(c2, c2, 3, 2)
            self.c3k2_n3 = C3k2(c2 + c2, c3, s.n(2), shortcut=False, block_type=block_type)

        if head_mode in ("p34", "p345"):
            self.down3 = Conv(c3, c3, 3, 2)
            self.c3k2_n4 = C3k2(c3 + c3, c4, s.n(2), shortcut=False, block_type=block_type)
        if head_mode == "p345":
            self.down4 = Conv(c4, c4, 3, 2)
            self.c3k2_n5 = C3k2(c4 + c4, c5, s.n(2), shortcut=False, block_type=block_type)

        if head_mode == "p2":
            self.out_channels: tuple[int, ...] = (c2,)
        elif head_mode == "p23":
            self.out_channels = (c2, c3)
        elif head_mode == "p3":
            self.out_channels = (c3,)
        elif head_mode == "p34":
            self.out_channels = (c3, c4)
        else:
            self.out_channels = (c3, c4, c5)

    def forward(self, *feats: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if len(feats) == 4:
            p2, p3, p4, p5 = feats
        else:
            p3, p4, p5 = feats
            p2 = None
        if self.p2_lce_mode == "pre" and self.p2_lce is not None and p2 is not None:
            p2 = self.p2_lce(p2)
        x5 = self.reduce5(p5)
        x4 = self.c3k2_p4(torch.cat((self.up(x5), p4), 1))
        x4_up = self.up(self.reduce4(x4))
        p3_parts = [x4_up, p3]
        if self.p2_to_p3 is not None and p2 is not None:
            p3_parts.append(self.p2_to_p3(p2))
        x3 = self.c3k2_p3(torch.cat(p3_parts, 1))
        if self.head_mode in ("p2", "p23"):
            assert p2 is not None
            x3_r = self.reduce3(x3)
            x3_up = self.up(x3_r)
            p2_fused = self.p2_sem_gate(x3_up, p2) if self.p2_sem_gate is not None else p2
            x2 = self.c3k2_p2(torch.cat((x3_up, p2_fused), 1))
            if self.p2_lce_mode == "post" and self.p2_lce is not None:
                x2 = self.p2_lce(x2)
            if self.p2_sam is not None:
                x2 = self.p2_sam(x2)
            if self.head_mode == "p2":
                return (x2,)
            n3 = self.c3k2_n3(torch.cat((self.down2(x2), x3_r), 1))
            return (x2, n3)
        if self.p2_lce_mode == "post" and self.p2_lce is not None:
            x3 = self.p2_lce(x3)
        if self.head_mode == "p3":
            return (x3,)
        n4 = self.c3k2_n4(torch.cat((self.down3(x3), self.reduce4(x4)), 1))
        if self.head_mode == "p34":
            return (x3, n4)
        n5 = self.c3k2_n5(torch.cat((self.down4(n4), x5), 1))
        return (x3, n4, n5)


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
        dw_cls: bool | None = None,
        cls_min_ch: int | None = None,
        c2psa_n: int | None = None,
        official: bool = False,
        block_type: str = "std",
        head_mode: str = "p345",
        p2_to_p3: bool = False,
        p2_lce: bool | str = False,
        p2_sem_gate: bool = False,
        p2_sam: bool | int = False,
        task_interact: bool | str = False,
        cls_context: bool | str = False,
        box_mode: str = "std",
        cls_s0_mode: str = "dw",
        stage5_scale: float = 1.0,
        stage5_c3k: bool = True,
    ) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"未知 variant: {variant}（可选 {', '.join(VARIANTS)}）")
        if head_mode not in HEAD_MODES:
            raise ValueError(f"未知 head_mode: {head_mode}（可选 {', '.join(HEAD_MODES)}）")
        gd, gw = VARIANTS[variant]
        gd = gd if depth_multiple is None else depth_multiple
        gw = gw if width_multiple is None else width_multiple
        resolved_dw_cls = bool(official) if dw_cls is None else bool(dw_cls)
        if official and c2psa_n is None:
            c2psa_n = _Scaler(gw, gd).n(2)
        p2_lce_mode = _normalize_p2_lce_mode(p2_lce)
        self.variant = variant
        self.block_type = block_type
        self.head_mode = head_mode
        self.p2_to_p3 = p2_to_p3
        self.p2_lce = p2_lce
        self.p2_lce_mode = p2_lce_mode
        self.p2_sem_gate = bool(p2_sem_gate)
        self.p2_sam = p2_sam
        self.task_interact = task_interact
        self.cls_context = cls_context
        self.box_mode = box_mode
        self.cls_s0_mode = cls_s0_mode
        self.stage5_scale = stage5_scale
        self.stage5_c3k = stage5_c3k
        if p2_to_p3 and head_mode in ("p2", "p23"):
            raise ValueError(f"head_mode={head_mode} 已直接包含 P2 特征融合与输出，无需再设 p2_to_p3=True")
        need_p2 = p2_to_p3 or p2_lce_mode == "pre" or head_mode in ("p2", "p23")
        self.backbone = YOLO11Backbone(
            gw,
            gd,
            in_channels,
            c2psa_n=2 if c2psa_n is None else c2psa_n,
            block_type=block_type,
            return_p2=need_p2,
            stage5_scale=stage5_scale,
            stage5_c3k=stage5_c3k,
        )
        self.neck = YOLO11Neck(
            *self.backbone.out_channels,
            gw,
            gd,
            block_type=block_type,
            head_mode=head_mode,
            p2_ch=self.backbone.p2_channels if need_p2 else None,
            p2_lce=p2_lce,
            p2_sem_gate=p2_sem_gate,
            p2_sam=p2_sam,
        )
        strides = HEAD_STRIDE_MAP[head_mode]
        self.detect = Detect(
            nc,
            self.neck.out_channels,
            strides,
            reg_max=reg_max,
            dw_cls=resolved_dw_cls,
            cls_min_ch=cls_min_ch,
            task_interact=task_interact,
            cls_context=cls_context,
            box_mode=box_mode,
            cls_s0_mode=cls_s0_mode,
        )

    @property
    def nc(self) -> int:
        return self.detect.nc

    def forward(self, x: torch.Tensor):
        return self.detect(list(self.neck(*self.backbone(x))))
