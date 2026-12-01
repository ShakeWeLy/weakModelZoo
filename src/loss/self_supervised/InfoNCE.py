"""双线性互信息判别器与对比损失：论文公式 (6)(7)。

D(z_i, h_j) = σ(z_i^T W_D h_j)

L = 1/2 Σ_m 1/|N^{(m)}| Σ_i [
      K log D(z_i, h_i^{Φ^m})
    + Σ_{j≠i}^K log(1 - D(z_i, h_j^{Φ^m}))
  ]
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BilinearDiscriminator(nn.Module):
    """公式 (7)：D(z, h) = sigmoid(z^T W_D h)。"""

    def __init__(self, dim: int):
        super().__init__()
        self.W_D = nn.Parameter(torch.randn(dim, dim) * 0.02)

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        z, h: [..., d]（前导维任意，需对齐）
        return: [...] 逐对打分
        """
        # (z @ W_D) * h 再 sum -> 等价于 z^T W_D h
        return torch.sigmoid((z @ self.W_D * h).sum(dim=-1))


def _sample_neg_indices(M: int, K: int, device: torch.device) -> torch.Tensor:
    """对每个 i 采 K 个 j≠i，返回 idx: [M, K]。"""
    if M <= 1:
        raise ValueError(f"负采样需要 M>=2，当前 M={M}")
    # 先从 [0, M-2] 采样，再映射跳过自身
    raw = torch.randint(0, M - 1, (M, K), device=device)
    eye = torch.arange(M, device=device).unsqueeze(1)  # [M, 1]
    idx = raw + (raw >= eye).long()
    return idx


def contrastive_loss_pair(
    disc: BilinearDiscriminator,
    z: torch.Tensor,
    h: torch.Tensor,
    K: int = 16,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    单侧节点类型上的对比损失（公式 6 中某一个 m）。

    z, h: [M, d]，同一节点顺序
    """
    M, d = z.shape
    if M < 2:
        # 该半球节点过少，返回 0（保持可反传图连通）
        return z.new_zeros(())

    K_eff = min(K, M - 1)
    pos = disc(z, h)  # [M]

    idx = _sample_neg_indices(M, K_eff, z.device)  # [M, K]
    h_neg = h[idx]  # [M, K, d]
    z_rep = z.unsqueeze(1).expand(-1, K_eff, -1)  # [M, K, d]
    neg = disc(z_rep.reshape(-1, d), h_neg.reshape(-1, d)).reshape(M, K_eff)

    # -(K log pos + Σ log(1-neg))，再对节点取 mean
    loss = -(
        K_eff * torch.log(pos + eps) + torch.log(1.0 - neg + eps).sum(dim=1)
    ).mean()
    return loss


class MIContrastiveLoss(nn.Module):
    """公式 (6)：左右半球分别算再平均；内含可学习判别器 W_D。"""

    def __init__(self, dim: int, K: int = 16, eps: float = 1e-8):
        super().__init__()
        self.disc = BilinearDiscriminator(dim)
        self.K = K
        self.eps = eps

    def forward(
        self,
        Z: torch.Tensor,
        h_list: list[torch.Tensor],
        mask_left: torch.Tensor,
        mask_right: torch.Tensor,
    ) -> torch.Tensor:
        """
        Z: [B, N, d]  HBN 表征
        h_list: [h_L, h_R]，每个 [B, N, d]
        mask_left / mask_right: [N] bool
        """
        assert len(h_list) >= 2
        B, N, d = Z.shape
        ml = mask_left.bool().to(Z.device)
        mr = mask_right.bool().to(Z.device)

        # 展平 batch 与节点，再按半球取子集
        z_flat = Z.reshape(B * N, d)
        hL_flat = h_list[0].reshape(B * N, d)
        hR_flat = h_list[1].reshape(B * N, d)

        # 每个图的左右掩码扩到 B*N
        ml_flat = ml.unsqueeze(0).expand(B, -1).reshape(-1)
        mr_flat = mr.unsqueeze(0).expand(B, -1).reshape(-1)

        loss_ln = contrastive_loss_pair(
            self.disc, z_flat[ml_flat], hL_flat[ml_flat], K=self.K, eps=self.eps
        )
        loss_rn = contrastive_loss_pair(
            self.disc, z_flat[mr_flat], hR_flat[mr_flat], K=self.K, eps=self.eps
        )
        # L = 1/2 (loss_LN + loss_RN)
        return 0.5 * (loss_ln + loss_rn)


# 兼容旧函数名：注意旧实现每次新建判别器是错误的，保留包装仅作调试
def contrastive_loss(z: torch.Tensor, h: torch.Tensor, K: int = 16) -> torch.Tensor:
    """临时包装：使用一次性判别器（不推荐训练用）。请改用 MIContrastiveLoss。"""
    disc = BilinearDiscriminator(z.size(-1)).to(z.device)
    return contrastive_loss_pair(disc, z, h, K=K)
