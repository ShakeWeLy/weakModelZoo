"""面向高分辨率 P2 弱小目标检测的知识蒸馏损失（Masked P2 CWD + DFL KL + Hard-BG/FG Cls KD）。

核心设计针对剪枝后的 P2+Lite5 模型特征分布规律：
1. ``kd_feat``（前景掩膜加权 CWD/MSE 特征对齐）：
   - 重点对齐 ``neck.c3k2_p2``（160×160）输出特征；
   - 按 GT 框扩张掩膜赋予前景及邻域高权重（避免 >99% 天空/建筑背景淹没微弱梯度）；
   - 支持 ``cwd``（Channel-Wise Spatial KL，Shu et al.）与 ``mse``，当师生通道不一致时自动挂载 1×1 线性对齐投影。
2. ``kd_dfl``（DFL 定位概率分布蒸馏）：
   - 在 GT 覆盖锚点上对齐 ``(B, N, 4, reg_max)`` 边界分布软标签，直接弥补 ``Detect/cv2`` 裁剪后的高 IoU 定位损失（``mAP@50:95`` 与 ``box_offset``）。
3. ``kd_cls``（前景 + 难负背景双域分类蒸馏）：
   - 在 GT 前景锚点提升弱目标分类响应（继续压低 ``cls_low``）；
   - 同时对“学生过度自信或师生分歧较大的非目标背景锚点”施加 Teacher 软监督，抑制剪枝微调带来的 ``FP`` 抬升。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.detection.YOLO.box import xywh2xyxy
from src.models.detection.YOLO.tal import make_anchors


class DetectionDistillLoss(nn.Module):
    """P2 弱小目标检测多维知识蒸馏损失（返回 ``(total_loss, [kd_feat, kd_dfl, kd_cls])``）。"""

    item_names: tuple[str, ...] = ("kd_feat", "kd_dfl", "kd_cls")

    def __init__(
        self,
        student_channels: Sequence[int],
        teacher_channels: Sequence[int],
        strides: Sequence[float] | torch.Tensor,
        *,
        nc: int = 1,
        reg_max: int = 16,
        feat_mode: str = "cwd",
        feat_gain: float = 0.25,
        dfl_gain: float = 0.5,
        cls_gain: float = 0.25,
        temp_feat: float = 2.0,
        temp_dfl: float = 2.0,
        temp_cls: float = 2.0,
        fg_mask_weight: float = 4.0,
        bg_mask_weight: float = 0.5,
        fg_cls_weight: float = 4.0,
        hard_bg_cls_weight: float = 2.0,
        hard_bg_thres: float = 0.05,
    ) -> None:
        super().__init__()
        if len(student_channels) != len(teacher_channels):
            raise ValueError(
                f"师生检测头尺度数必须一致: student={len(student_channels)} vs teacher={len(teacher_channels)}"
            )
        feat_mode_norm = str(feat_mode).strip().lower()
        if feat_mode_norm not in {"cwd", "mse"}:
            raise ValueError(f"未知 feat_mode: {feat_mode}（可选 cwd / mse）")

        self.nc = int(nc)
        self.reg_max = int(reg_max)
        self.feat_mode = feat_mode_norm
        self.feat_gain = float(feat_gain)
        self.dfl_gain = float(dfl_gain)
        self.cls_gain = float(cls_gain)
        self.temp_feat = max(float(temp_feat), 1e-3)
        self.temp_dfl = max(float(temp_dfl), 1e-3)
        self.temp_cls = max(float(temp_cls), 1e-3)
        self.fg_mask_weight = float(fg_mask_weight)
        self.bg_mask_weight = float(bg_mask_weight)
        self.fg_cls_weight = float(fg_cls_weight)
        self.hard_bg_cls_weight = float(hard_bg_cls_weight)
        self.hard_bg_thres = float(hard_bg_thres)

        if isinstance(strides, torch.Tensor):
            self.register_buffer("strides", strides.detach().clone().float())
        else:
            self.register_buffer("strides", torch.tensor(list(strides), dtype=torch.float32))

        self.proj = nn.ModuleList(
            nn.Identity() if int(cs) == int(ct) else nn.Conv2d(int(cs), int(ct), kernel_size=1, bias=False)
            for cs, ct in zip(student_channels, teacher_channels)
        )

    def describe(self) -> str:
        has_proj = any(not isinstance(m, nn.Identity) for m in self.proj)
        return (
            f"蒸馏 KD({self.feat_mode}{'+proj' if has_proj else ''}) "
            f"feat={self.feat_gain:g}(T={self.temp_feat:g}) "
            f"dfl={self.dfl_gain:g}(T={self.temp_dfl:g}) "
            f"cls={self.cls_gain:g}(T={self.temp_cls:g}, fg={self.fg_cls_weight:g}, hard_bg={self.hard_bg_cls_weight:g})"
        )

    def _build_anchor_fg_mask(
        self,
        targets: torch.Tensor,
        batch_size: int,
        anchor_points_px: torch.Tensor,
        stride_tensor: torch.Tensor,
        imgsz_hw: torch.Tensor,
    ) -> torch.Tensor:
        """为每个训练样本构建 [B, N] 前景锚点掩膜（微小目标保底命中最近中心锚点）。"""
        n_anchors = anchor_points_px.shape[0]
        device = anchor_points_px.device
        fg_mask = torch.zeros((batch_size, n_anchors), dtype=torch.bool, device=device)
        if targets.numel() == 0:
            return fg_mask

        ax = anchor_points_px[:, 0]
        ay = anchor_points_px[:, 1]
        pad = 0.5 * stride_tensor[:, 0]
        b_idx = targets[:, 0].long()
        scale = imgsz_hw[[1, 0, 1, 0]].to(device=device, dtype=targets.dtype)
        boxes_xyxy = xywh2xyxy(targets[:, 2:6].to(device)) * scale

        for b in range(batch_size):
            bm = b_idx == b
            if not bm.any():
                continue
            gt = boxes_xyxy[bm]  # (m, 4)
            x1 = gt[:, 0:1] - pad.unsqueeze(0)
            y1 = gt[:, 1:2] - pad.unsqueeze(0)
            x2 = gt[:, 2:3] + pad.unsqueeze(0)
            y2 = gt[:, 3:4] + pad.unsqueeze(0)
            in_box = (
                (ax.unsqueeze(0) >= x1)
                & (ax.unsqueeze(0) <= x2)
                & (ay.unsqueeze(0) >= y1)
                & (ay.unsqueeze(0) <= y2)
            )
            # 对极微小目标若中心落在网格边界外未命中任何扩张框，兜底绑定最近锚点
            missed = ~in_box.any(dim=1)
            if missed.any():
                cx = 0.5 * (gt[missed, 0] + gt[missed, 2])
                cy = 0.5 * (gt[missed, 1] + gt[missed, 3])
                dist2 = (ax.unsqueeze(0) - cx.unsqueeze(1)).square() + (ay.unsqueeze(0) - cy.unsqueeze(1)).square()
                nearest = dist2.argmin(dim=1)
                in_box[missed, nearest] = True
            fg_mask[b] = in_box.any(dim=0)
        return fg_mask

    def _feat_loss(
        self,
        s_feats: Sequence[torch.Tensor],
        t_feats: Sequence[torch.Tensor],
        fg_mask: torch.Tensor,
    ) -> torch.Tensor:
        device = s_feats[0].device
        total = torch.zeros((), device=device, dtype=torch.float32)
        offset = 0
        for s_f, t_f, proj in zip(s_feats, t_feats, self.proj):
            b, _, h, w = s_f.shape
            hw = h * w
            level_fg = fg_mask[:, offset : offset + hw].view(b, 1, h, w).float()
            offset += hw

            # 轻量 3×3 最大池化微扩前景核，让 P2 边缘上下文同步进入特征蒸馏域
            halo = F.max_pool2d(level_fg, kernel_size=3, stride=1, padding=1)
            raw_w = self.bg_mask_weight + (self.fg_mask_weight - self.bg_mask_weight) * halo
            # 在 softmax 之外做掩膜加权，避免前置乘子扭曲 softmax 分布尖锐度与梯度尺度
            spatial_w = (raw_w / raw_w.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)).clamp(max=8.0)

            sf_aligned = proj(s_f.float())
            tf = t_f.detach().float()

            if self.feat_mode == "cwd":
                sf_flat = sf_aligned.flatten(2) / self.temp_feat
                tf_flat = tf.flatten(2) / self.temp_feat
                p_t = F.softmax(tf_flat, dim=-1)
                log_p_s = F.log_softmax(sf_flat, dim=-1)
                kl_hw = p_t * (p_t.clamp(min=1e-8).log() - log_p_s)  # (B, C, HW)
                kl = (kl_hw * spatial_w.flatten(2)).sum(dim=-1).mean()
                total = total + kl * (self.temp_feat ** 2)
            else:
                diff2 = (sf_aligned - tf).square() * spatial_w
                total = total + diff2.mean()

        return total / max(len(s_feats), 1)

    def _dfl_loss(
        self,
        s_boxes: torch.Tensor,
        t_boxes: torch.Tensor,
        fg_mask: torch.Tensor,
        t_conf: torch.Tensor,
    ) -> torch.Tensor:
        device = s_boxes.device
        if self.reg_max <= 1 or not fg_mask.any():
            return torch.zeros((), device=device, dtype=torch.float32)

        b, n, _ = s_boxes.shape
        s_dist = s_boxes[fg_mask].float().view(-1, 4, self.reg_max)
        t_dist = t_boxes.detach()[fg_mask].float().view(-1, 4, self.reg_max)
        w_anchor = (1.0 + 2.0 * t_conf.detach()[fg_mask].float()).unsqueeze(-1)

        p_t = F.softmax(t_dist / self.temp_dfl, dim=-1)
        log_p_s = F.log_softmax(s_dist / self.temp_dfl, dim=-1)
        kl = (p_t * (p_t.clamp(min=1e-8).log() - log_p_s)).sum(dim=-1)  # (n_fg, 4)
        kl = (kl * w_anchor).sum() / (w_anchor.sum().clamp(min=1e-6) * 4.0)
        return kl * (self.temp_dfl ** 2)

    def _cls_loss(
        self,
        s_scores: torch.Tensor,
        t_scores: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> torch.Tensor:
        s_f = s_scores.float()
        t_f = t_scores.detach().float()
        s_prob = s_f.sigmoid()
        t_prob_raw = t_f.sigmoid()
        t_prob_temp = (t_f / self.temp_cls).sigmoid()

        # BCE-with-logits 对齐温度平滑后的 Teacher 分类分布
        bce = F.binary_cross_entropy_with_logits(s_f / self.temp_cls, t_prob_temp, reduction="none") * (
            self.temp_cls ** 2
        )

        max_prob = torch.maximum(s_prob.max(dim=-1).values, t_prob_raw.max(dim=-1).values)
        hard_bg = (~fg_mask) & (max_prob >= self.hard_bg_thres)
        weight = torch.full_like(fg_mask, 0.05, dtype=torch.float32)
        weight[hard_bg] = self.hard_bg_cls_weight
        weight[fg_mask] = self.fg_cls_weight

        w_exp = weight.unsqueeze(-1).expand_as(bce)
        return (bce * w_exp).sum() / w_exp.sum().clamp(min=1.0)

    def forward(
        self,
        student_preds: Mapping[str, Any],
        teacher_preds: Mapping[str, Any],
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_feats: Sequence[torch.Tensor] = student_preds["feats"]
        t_feats: Sequence[torch.Tensor] = teacher_preds["feats"]
        device = s_feats[0].device

        s_boxes = student_preds["boxes"].permute(0, 2, 1).contiguous()
        t_boxes = teacher_preds["boxes"].permute(0, 2, 1).contiguous()
        s_scores = student_preds["scores"].permute(0, 2, 1).contiguous()
        t_scores = teacher_preds["scores"].permute(0, 2, 1).contiguous()

        anchor_points, stride_tensor = make_anchors(s_feats, self.strides, 0.5)
        anchor_px = anchor_points * stride_tensor
        imgsz_hw = torch.tensor(s_feats[0].shape[2:], device=device, dtype=torch.float32) * self.strides[0]
        fg_mask = self._build_anchor_fg_mask(targets.to(device), s_boxes.shape[0], anchor_px, stride_tensor, imgsz_hw)
        t_conf = t_scores.detach().float().sigmoid().max(dim=-1).values

        items = torch.zeros(3, device=device, dtype=torch.float32)
        if self.feat_gain > 0.0:
            items[0] = self.feat_gain * self._feat_loss(s_feats, t_feats, fg_mask)
        if self.dfl_gain > 0.0:
            items[1] = self.dfl_gain * self._dfl_loss(s_boxes, t_boxes, fg_mask, t_conf)
        if self.cls_gain > 0.0:
            items[2] = self.cls_gain * self._cls_loss(s_scores, t_scores, fg_mask)

        total = items.sum()
        return total, items.detach()
