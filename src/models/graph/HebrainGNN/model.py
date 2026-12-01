"""HebrainGNN 整模型：HBN + UCN + 读出 + 分类（公式 1–10）。"""

from __future__ import annotations

import torch
import torch.nn as nn

from .HBN import HBN
from .UCN import (
    UCNEncoder,
    build_ucn_adj,
    merge_ucn_views,
    split_inter_hemispheric,
)


class GraphReadout(nn.Module):
    """公式 (8)(9)：对 2N 个节点加权求和，输出 d 维图级向量。

    实现：nn.Linear(2N, 1) 作用在节点维。
    输入 H_t: [B, 2N, d] -> permute [B, d, 2N] -> Linear -> [B, d, 1] -> [B, d]
    """

    def __init__(self, num_nodes_total: int):
        super().__init__()
        self.proj = nn.Linear(num_nodes_total, 1)

    def forward(self, H_t: torch.Tensor) -> torch.Tensor:
        # H_t: [B, 2N, d]
        x = H_t.transpose(1, 2)  # [B, d, 2N]
        gh = self.proj(x).squeeze(-1)  # [B, d]
        return gh


class ClassifierMLP(nn.Module):
    """公式 (9)：SoftmaxMLP(gh_t)。训练时返回 logits，外部再算 CE/BCE。"""

    def __init__(self, dim: int, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, num_classes),
        )

    def forward(self, gh: torch.Tensor) -> torch.Tensor:
        return self.net(gh)  # [B, num_classes]


class HebrainGNN(nn.Module):
    """Heterogeneous Graph-Based Multimodal Brain Network Learning。"""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 64,
        num_classes: int = 2,
        num_nodes: int = 90,
        num_edge_type: int = 2,
        num_hbn_layers: int = 2,
        sgc_k: int = 2,
        num_paths: int = 2,
        dropout: float = 0.5,
        *,
        residual_outside_act: bool = True,
        use_sparse_ucn: bool = False,
        homogeneous: bool = False,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.num_paths = num_paths
        self.homogeneous = homogeneous

        self.hbn = HBN(
            in_channels,
            hidden_dim,
            num_edge_type=num_edge_type,
            num_layers=num_hbn_layers,
            residual_outside_act=residual_outside_act,
            homogeneous=homogeneous,
        )
        self.ucn = UCNEncoder(
            hidden_dim,
            hidden_dim,
            k=sgc_k,
            num_paths=num_paths,
            use_sparse=use_sparse_ucn,
        )
        # 读出：拼接 Z 与 H^Φ -> [B, 2N, d]
        self.readout = GraphReadout(num_nodes_total=2 * num_nodes)
        self.classifier = ClassifierMLP(hidden_dim, num_classes, dropout=dropout)

    def encode(
        self,
        x: torch.Tensor,
        adj_list: list[torch.Tensor],
        edge_weight_list: list[torch.Tensor],
        mask_left: torch.Tensor,
        mask_right: torch.Tensor,
        *,
        adj_inter: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """
        返回:
          Z: [B, N, d]
          h_list: list of [B, N, d]（左右路径）
          H_phi: [B, N, d]（按掩码合并后的 UCN 视图）
        """
        # 公式(1)
        Z = self.hbn(x, adj_list, edge_weight_list)

        # 半球间边：默认取 adj_list[1] 为 r_inter
        if adj_inter is None:
            if len(adj_list) < 2:
                raise ValueError("需要至少 2 种边类型，或显式传入 adj_inter")
            adj_inter = adj_list[1]

        adj_lr, adj_rl = split_inter_hemispheric(adj_inter, mask_left, mask_right)
        adj_L, adj_R = build_ucn_adj(adj_lr, adj_rl, mask_left, mask_right)
        # 公式(2)：以 HBN 输出 Z 作为 UCN 输入 H
        h_list = self.ucn(Z, [adj_L, adj_R])
        H_phi = merge_ucn_views(h_list, mask_left, mask_right)
        return Z, h_list, H_phi

    def forward_graph(
        self,
        x: torch.Tensor,
        adj_list: list[torch.Tensor],
        edge_weight_list: list[torch.Tensor],
        mask_left: torch.Tensor,
        mask_right: torch.Tensor,
        *,
        adj_inter: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """公式 (8)(9)：返回 logits, gh, h_list, Z。"""
        Z, h_list, H_phi = self.encode(
            x, adj_list, edge_weight_list, mask_left, mask_right, adj_inter=adj_inter
        )
        # H_t = (z_1..z_N, h_1^Φ .. h_N^Φ) ∈ R^{B, 2N, d}
        H_t = torch.cat([Z, H_phi], dim=1)
        gh = self.readout(H_t)  # [B, d]
        logits = self.classifier(gh)  # [B, num_classes]
        return logits, gh, h_list, Z

    def forward(self, *args, **kwargs) -> torch.Tensor:
        logits, *_ = self.forward_graph(*args, **kwargs)
        return logits

    def set_encoder_trainable(self, trainable: bool) -> None:
        """Stage2 冻结/微调开关。"""
        for p in self.hbn.parameters():
            p.requires_grad = trainable
        for p in self.ucn.parameters():
            p.requires_grad = trainable

    @torch.no_grad()
    def extract_ssl_features(
        self,
        x: torch.Tensor,
        adj_list: list[torch.Tensor],
        edge_weight_list: list[torch.Tensor],
        mask_left: torch.Tensor,
        mask_right: torch.Tensor,
        *,
        adj_inter: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """SSL 线性探针用图级表征：mean(Z) ‖ mean(H^Φ) → [B, 2d]。"""
        Z, _, H_phi = self.encode(
            x, adj_list, edge_weight_list, mask_left, mask_right, adj_inter=adj_inter
        )
        return torch.cat([Z.mean(dim=1), H_phi.mean(dim=1)], dim=-1)
