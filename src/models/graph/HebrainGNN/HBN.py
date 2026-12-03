"""HBN 编码器：论文公式 (1)。

z_i^l = σ[ 1/C(i) Σ_r Σ_{j∈N_i^r} 1/|N_i^r| W_r f_r(e_ij) ⊗ z_j ] + W_o z_i

同构对照（Fig.5 右列）：``homogeneous=True`` 时所有边类型共享同一套 head 参数。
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
        return: [B, N, C_out]  —— 即该边类型下的节点分量 z_i^r（向量）
        """
        neighbor_num = adj.sum(dim=2, keepdim=True).clamp(min=1)  # [B, N, 1]
        ew = self.f_r(edge_weight.unsqueeze(-1))  # [B, N, N, C]
        msg = self.w_r(ew * x.unsqueeze(2))  # [B, N, N, C_out]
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
        homogeneous: bool = False,
    ):
        """
        residual_outside_act:
          True  -> ReLU(聚合) + W_o z
          False -> ReLU(聚合 + W_o z)
        homogeneous:
          True  -> 所有边类型共享同一 HBNHead（同构对照）
          False -> 每种边类型独立参数（异构）
        """
        super().__init__()
        self.c_r = num_edge_type
        self.residual_outside_act = residual_outside_act
        self.homogeneous = homogeneous
        if homogeneous:
            self.shared_head = HBNHead(in_channels, out_channels)
            self.heads = None
        else:
            self.shared_head = None
            self.heads = nn.ModuleList(
                [HBNHead(in_channels, out_channels) for _ in range(self.c_r)]
            )
        self.w_o = nn.Linear(in_channels, out_channels)
        self.act = nn.ReLU(inplace=False)

    def edge_messages(
        self,
        x: torch.Tensor,
        adj_list: list[torch.Tensor],
        edge_weight_list: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """返回各边类型分量 z^r，长度 R，每个 [B, N, C_out]。"""
        assert len(adj_list) == self.c_r and len(edge_weight_list) == self.c_r
        if self.homogeneous:
            head = self.shared_head
            assert head is not None
            return [head(x, adj_list[k], edge_weight_list[k]) for k in range(self.c_r)]
        assert self.heads is not None
        return [self.heads[k](x, adj_list[k], edge_weight_list[k]) for k in range(self.c_r)]

    def forward(
        self,
        x: torch.Tensor,
        adj_list: list[torch.Tensor],
        edge_weight_list: list[torch.Tensor],
        *,
        return_msgs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """
        x: [B, N, C]
        adj_list / edge_weight_list: 长度 R，每个 [B, N, N]
        return: [B, N, C_out]；若 return_msgs 则额外返回各边类型 z^r
        """
        msgs = self.edge_messages(x, adj_list, edge_weight_list)
        agg = sum(msgs) / float(self.c_r)
        skip = self.w_o(x)
        if self.residual_outside_act:
            out = self.act(agg) + skip
        else:
            out = self.act(agg + skip)
        if return_msgs:
            return out, msgs
        return out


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
        homogeneous: bool = False,
    ):
        super().__init__()
        self.homogeneous = homogeneous
        layers = []
        for i in range(num_layers):
            c_in = in_channels if i == 0 else out_channels
            layers.append(
                baseHBN(
                    c_in,
                    out_channels,
                    num_edge_type,
                    residual_outside_act=residual_outside_act,
                    homogeneous=homogeneous,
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

    def forward_with_edge_msgs(
        self,
        x: torch.Tensor,
        adj_list: list[torch.Tensor],
        edge_weight_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[list[torch.Tensor]]]:
        """
        前向并收集每层各边类型消息（供公式 11 EMS）。

        return:
          Z: [B, N, d]
          layer_msgs: 长度 L；layer_msgs[l] 长度 R，每个 [B, N, d]
            约定 R 顺序与 adj_list 一致：通常 [intra, inter]
        """
        layer_msgs: list[list[torch.Tensor]] = []
        for layer in self.layers:
            out = layer(x, adj_list, edge_weight_list, return_msgs=True)
            assert isinstance(out, tuple)
            x, msgs = out
            layer_msgs.append(msgs)
        return x, layer_msgs
