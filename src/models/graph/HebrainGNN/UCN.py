"""UCN 编码器：论文公式 (2)。

A_L^Φ = A_LR A_RL，A_R^Φ = A_RL A_LR
S = D^{-1/2} A D^{-1/2}
H^{Φ^m} = S^k H W_{Φ^m} + H W_o
"""

from __future__ import annotations

import torch
import torch.nn as nn


def normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    """对称归一化 S = D^{-1/2} A D^{-1/2}。adj: [B, N, N]"""
    deg = adj.sum(dim=2)  # [B, N]
    deg_inv_sqrt = deg.clamp(min=1e-6).pow(-0.5)
    # 广播形式，避免显式 diag_embed
    return deg_inv_sqrt.unsqueeze(-1) * adj * deg_inv_sqrt.unsqueeze(-2)


def build_ucn_adj(
    adj_lr: torch.Tensor,
    adj_rl: torch.Tensor,
    node_mask_left: torch.Tensor,
    node_mask_right: torch.Tensor,
    *,
    add_self_loop: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    由跨半球边构造 UCN 邻接（公式 2 前半）。

    adj_lr / adj_rl: [B, N, N]
    node_mask_left / node_mask_right: [N] bool 或 {0,1}
    返回:
      adj_L_ucn: [B, N, N] 左半球路径 L-R-L
      adj_R_ucn: [B, N, N] 右半球路径 R-L-R
    """
    # A_L^Φ = A_LR @ A_RL；A_R^Φ = A_RL @ A_LR
    adj_L = torch.bmm(adj_lr, adj_rl)
    adj_R = torch.bmm(adj_rl, adj_lr)

    mask_L = node_mask_left.to(dtype=adj_L.dtype, device=adj_L.device).view(1, -1)
    mask_R = node_mask_right.to(dtype=adj_R.dtype, device=adj_R.device).view(1, -1)
    # 只保留对应半球节点对 (broadcast: [1,N,1] * [B,N,N] * [1,1,N])
    adj_L = adj_L * mask_L.unsqueeze(-1) * mask_L.unsqueeze(1)
    adj_R = adj_R * mask_R.unsqueeze(-1) * mask_R.unsqueeze(1)

    # 二值化（UCN 无权）
    adj_L = (adj_L > 0).to(adj_L.dtype)
    adj_R = (adj_R > 0).to(adj_R.dtype)

    n = adj_L.size(1)
    eye = torch.eye(n, device=adj_L.device, dtype=adj_L.dtype).unsqueeze(0)
    adj_L = adj_L * (1.0 - eye)
    adj_R = adj_R * (1.0 - eye)
    if add_self_loop:
        adj_L = adj_L + eye
        adj_R = adj_R + eye
    return adj_L, adj_R


def split_inter_hemispheric(
    adj_inter: torch.Tensor,
    mask_left: torch.Tensor,
    mask_right: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从半球间邻接拆出 A_LR、A_RL。adj_inter: [B,N,N]"""
    ml = mask_left.to(dtype=adj_inter.dtype, device=adj_inter.device).view(1, -1)
    mr = mask_right.to(dtype=adj_inter.dtype, device=adj_inter.device).view(1, -1)
    # i 左 j 右
    adj_lr = adj_inter * ml.unsqueeze(-1) * mr.unsqueeze(1)
    # i 右 j 左
    adj_rl = adj_inter * mr.unsqueeze(-1) * ml.unsqueeze(1)
    return adj_lr, adj_rl


def _dense_sgc(S: torch.Tensor, H: torch.Tensor, k: int) -> torch.Tensor:
    """稠密 S^k H，S/H: [B,N,*]。"""
    S_k = S
    for _ in range(max(k, 1) - 1):
        S_k = torch.bmm(S_k, S)
    return torch.bmm(S_k, H)


def _sparse_sgc(S: torch.Tensor, H: torch.Tensor, k: int) -> torch.Tensor:
    """稀疏 fallback：逐 batch torch.spmm 连乘。S/H: [B,N,*]。"""
    B, N, C = H.shape
    outs = []
    for b in range(B):
        Sb = S[b].to_sparse()
        Hb = H[b]
        for _ in range(max(k, 1)):
            Hb = torch.spmm(Sb, Hb)
        outs.append(Hb)
    return torch.stack(outs, dim=0)


class UCNEncoder(nn.Module):
    """SGC 风格 UCN：H_out = S^k H W_phi + H W_o。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        k: int = 2,
        num_paths: int = 2,
        *,
        use_sparse: bool = False,
    ):
        super().__init__()
        self.k = k
        self.num_paths = num_paths
        self.use_sparse = use_sparse
        self.w_phi = nn.ModuleList(
            [nn.Linear(in_channels, out_channels) for _ in range(num_paths)]
        )
        self.w_o = nn.Linear(in_channels, out_channels)  # 共享自连接

    def forward(
        self,
        H: torch.Tensor,
        adj_ucn_list: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """
        H: [B, N, C]
        adj_ucn_list: 长度 P，每个 [B, N, N]（已含自连接）
        return: list of [B, N, C_out]，对应各路径 h^{Φ^m}
        """
        assert len(adj_ucn_list) == self.num_paths
        outs: list[torch.Tensor] = []
        skip = self.w_o(H)
        prop_fn = _sparse_sgc if self.use_sparse else _dense_sgc
        for p, adj in enumerate(adj_ucn_list):
            S = normalize_adj(adj)  # [B, N, N]
            h = prop_fn(S, H, self.k)  # S^k H
            h = self.w_phi[p](h) + skip
            outs.append(h)
        return outs


def merge_ucn_views(
    h_list: list[torch.Tensor],
    mask_left: torch.Tensor,
    mask_right: torch.Tensor,
) -> torch.Tensor:
    """将左右路径表征按半球掩码合并为单一 H^Φ ∈ [B, N, d]（供读出公式 8）。"""
    assert len(h_list) >= 2
    ml = mask_left.to(dtype=h_list[0].dtype, device=h_list[0].device).view(1, -1, 1)
    mr = mask_right.to(dtype=h_list[0].dtype, device=h_list[0].device).view(1, -1, 1)
    return h_list[0] * ml + h_list[1] * mr
