import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_adjacency(adj: torch.Tensor, add_self_loops: bool = True) -> torch.Tensor:
    """对称归一化邻接矩阵 Â = D̃^{-1/2} Ã D̃^{-1/2}。

    adj: [N, N] 或 [B, N, N]
    return: 与 adj 同形状的归一化邻接矩阵
    """
    if adj.dim() == 2:
        adj = adj.unsqueeze(0)
        squeeze = True
    elif adj.dim() == 3:
        squeeze = False
    else:
        raise ValueError(f"adj 维度应为 2 或 3，当前为 {adj.dim()}")

    a = adj.to(dtype=torch.get_default_dtype())
    if add_self_loops:
        n = a.size(-1)
        eye = torch.eye(n, device=a.device, dtype=a.dtype).unsqueeze(0)
        a = a + eye

    # 度矩阵对角元 D̃_ii = Σ_j Ã_ij
    deg = a.sum(dim=-1).clamp_min(1e-12)
    deg_inv_sqrt = deg.pow(-0.5)
    # Â_ij = D̃_ii^{-1/2} Ã_ij D̃_jj^{-1/2}
    a_hat = deg_inv_sqrt.unsqueeze(-1) * a * deg_inv_sqrt.unsqueeze(-2)

    return a_hat.squeeze(0) if squeeze else a_hat


class baseGCN(nn.Module):
    """单层 Graph Convolutional Network (Kipf & Welling)。

    H' = Â H W + b，其中 Â 为对称归一化邻接矩阵。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bias: bool = True,
        add_self_loops: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.add_self_loops = add_self_loops
        self.weight = nn.Linear(in_channels, out_channels, bias=bias)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x:   [N, C] 或 [B, N, C]  节点特征
        adj: [N, N] 或 [B, N, N]  邻接矩阵
        return: [N, out] 或 [B, N, out]
        """
        if x.dim() not in (2, 3):
            raise ValueError(f"x 维度应为 2 或 3，当前为 {x.dim()}")
        if adj.dim() != x.dim():
            raise ValueError(f"x 与 adj 维度须一致，当前 x={x.dim()}D, adj={adj.dim()}D")
        if x.size(-2) != adj.size(-1) or adj.size(-1) != adj.size(-2):
            raise ValueError(
                f"节点数不一致或 adj 非方阵: x={tuple(x.shape)}, adj={tuple(adj.shape)}"
            )

        support = self.weight(x)  # [..., N, out]
        a_hat = normalize_adjacency(adj, add_self_loops=self.add_self_loops)
        # Â @ H: [..., N, N] x [..., N, out] -> [..., N, out]
        return torch.matmul(a_hat, support)


class GCN(nn.Module):
    """多层 GCN：隐层 ReLU + Dropout，输出层不加激活。"""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        bias: bool = True,
        add_self_loops: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers 至少为 1")

        self.dropout = dropout
        dims = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
        self.layers = nn.ModuleList(
            [
                baseGCN(dims[i], dims[i + 1], bias=bias, add_self_loops=add_self_loops)
                for i in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


if __name__ == "__main__":
    # 无 batch: [N, C], [N, N]
    x = torch.randn(10, 16)
    adj = (torch.rand(10, 10) > 0.7).float()
    layer = baseGCN(16, 32)
    print("baseGCN (N):", layer(x, adj).shape)

    # 有 batch: [B, N, C], [B, N, N]
    xb = torch.randn(2, 10, 16)
    adjb = (torch.rand(2, 10, 10) > 0.7).float()
    model = GCN(16, 32, 4, num_layers=2)
    print("GCN (B,N):", model(xb, adjb).shape)
