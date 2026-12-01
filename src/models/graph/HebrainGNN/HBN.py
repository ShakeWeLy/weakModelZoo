"""HBN 编码器：论文公式 (1)。

z_i^l = σ[ 1/C(i) Σ_r Σ_{j∈N_i^r} 1/|N_i^r| W_r f_r(e_ij) ⊗ z_j ] + W_o z_i
"""

from __future__ import annotations

import torch
import torch.nn as nn


class HBNHead(nn.Module):
    """单边类型聚合头（公式 1 中对某个 r 的求和项）。"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # f_r: e_ij (标量) -> C 维；W_r: C -> C_out
        self.f_r = nn.Linear(1, in_channels)
        self.w_r = nn.Linear(in_channels, out_channels)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        x: [B, N, C]
        adj: [B, N, N]（稠密 0/1 邻接）
        edge_weight: [B, N, N]
        return: [B, N, C_out]
        """
        # |N_i^r|
        neighbor_num = adj.sum(dim=2, keepdim=True).clamp(min=1)  # [B, N, 1]

        # f_r(e_ij): [B, N, N, C]
        ew = self.f_r(edge_weight.unsqueeze(-1))
        # Hadamard: f_r(e_ij) ⊗ z_j ；x.unsqueeze(2) 对齐终点维 j
        # ew * x.unsqueeze(2): [B,N,N,C]；再经 W_r -> [B,N,N,C_out]
        msg = self.w_r(ew * x.unsqueeze(2))
        # Σ_j A_ij * msg_ij / |N_i^r|
        msg = (adj.unsqueeze(-1) * msg).sum(dim=2) / neighbor_num  # [B, N, C_out]
        return msg


class baseHBN(nn.Module):
    """单层 HBN（公式 1 整体）。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_edge_type: int = 2,
        *,
        residual_outside_act: bool = True,
    ):
        """
        residual_outside_act:
          True  -> ReLU(聚合) + W_o z   （论文字面：W_o 在激活外）
          False -> ReLU(聚合 + W_o z)
        """
        super().__init__()
        self.c_r = num_edge_type
        self.residual_outside_act = residual_outside_act
        self.heads = nn.ModuleList(
            [HBNHead(in_channels, out_channels) for _ in range(self.c_r)]
        )
        self.w_o = nn.Linear(in_channels, out_channels)
        self.act = nn.ReLU(inplace=False)

    def forward(
        self,
        x: torch.Tensor,
        adj_list: list[torch.Tensor],
        edge_weight_list: list[torch.Tensor],
    ) -> torch.Tensor:
        """
        x: [B, N, C]
        adj_list / edge_weight_list: 长度 R=num_edge_type，每个 [B, N, N]
        return: [B, N, C_out]
        """
        assert len(adj_list) == self.c_r and len(edge_weight_list) == self.c_r

        # 公式(1) 聚合项：Σ_r head_r / C(i)，C(i)=|R_i|=R
        agg = 0.0
        for k, head in enumerate(self.heads):
            agg = agg + head(x, adj_list[k], edge_weight_list[k])
        agg = agg / float(self.c_r)

        # 自连接项 W_o z_i
        skip = self.w_o(x)

        if self.residual_outside_act:
            return self.act(agg) + skip
        return self.act(agg + skip)


class HBN(nn.Module):
    """多层堆叠 HBN 编码器。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_edge_type: int = 2,
        num_layers: int = 2,
        *,
        residual_outside_act: bool = True,
    ):
        super().__init__()
        layers = []
        for i in range(num_layers):
            c_in = in_channels if i == 0 else out_channels
            layers.append(
                baseHBN(
                    c_in,
                    out_channels,
                    num_edge_type,
                    residual_outside_act=residual_outside_act,
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(
        self,
        x: torch.Tensor,
        adj_list: list[torch.Tensor],
        edge_weight_list: list[torch.Tensor],
    ) -> torch.Tensor:
        """x: [B, N, C0] -> Z: [B, N, d]"""
        for layer in self.layers:
            x = layer(x, adj_list, edge_weight_list)
        return x
