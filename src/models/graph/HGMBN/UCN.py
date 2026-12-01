import torch
import torch.nn as nn


def normalize_adj(adj):
    """对称归一化 S = D^{-1/2} A D^{-1/2}，adj: [B,N,N]"""
    deg = adj.sum(dim=2)                         # [B,N]
    deg_inv_sqrt = deg.clamp(min=1e-6).pow(-0.5) # [B,N]
    D_inv_sqrt = torch.diag_embed(deg_inv_sqrt)  # [B,N,N]
    return D_inv_sqrt @ adj @ D_inv_sqrt         # [B,N,N]


def build_ucn_adj(adj_lr, adj_rl, node_mask_left, node_mask_right, add_self_loop=True):
    """
    由 HBN 的跨半球边构造 UCN 邻接。
    adj_lr: [B,N,N] 左->右 半球间边（i 左，j 右）
    adj_rl: [B,N,N] 右->左 半球间边（i 右，j 左）
    node_mask_left:  [N] bool，True 表示该节点属左半球
    node_mask_right: [N] bool，True 表示该节点属右半球
    返回:
      adj_L_ucn: [B,N,N] 只在左半球节点间有边（L-R-L）
      adj_R_ucn: [B,N,N] 只在右半球节点间有边（R-L-R）
    """
    # 走两步：L -> R -> L
    adj_L = adj_lr @ adj_rl          # [B,N,N]，i,j 均为左节点时非零
    # 走两步：R -> L -> R
    adj_R = adj_rl @ adj_lr          # [B,N,N]，i,j 均为右节点时非零

    # 只保留对应半球节点，其余置零
    mask_L = node_mask_left.float()
    mask_R = node_mask_right.float()
    adj_L = adj_L * mask_L.unsqueeze(0) * mask_L.unsqueeze(1)
    adj_R = adj_R * mask_R.unsqueeze(0) * mask_R.unsqueeze(1)

    # 二值化（多跳连接强度难定，论文用无权图）
    adj_L = (adj_L > 0).float()
    adj_R = (adj_R > 0).float()

    # 去自环 + 加自连接
    eye = torch.eye(adj_L.size(1), device=adj_L.device).unsqueeze(0)
    adj_L = adj_L * (1 - eye)        # 去自环
    adj_R = adj_R * (1 - eye)
    if add_self_loop:
        adj_L = adj_L + eye
        adj_R = adj_R + eye

    return adj_L, adj_R


class UCNEncoder(nn.Module):
    """SGC: H_out = S^k H W_phi + H W_o，按路径类型各一套参数"""
    def __init__(self, in_channels, out_channels, k=2, num_paths=2):
        super().__init__()
        self.k = k
        self.num_paths = num_paths
        self.w_phi = nn.ModuleList(
            [nn.Linear(in_channels, out_channels) for _ in range(num_paths)]
        )
        self.w_o = nn.Linear(in_channels, out_channels)

    def forward(self, H, adj_ucn_list):
        """
        H: [B,N,C]  HBN 编码器输出（或初始特征）
        adj_ucn_list: list of [B,N,N]，每个元素是一条跨半球路径的 UCN 邻接（已含自连接）
        返回: list of [B,N,C_out]，对应每条路径的 UCN 表征 h^{Phi_m}
        """
        outs = []
        for p, adj in enumerate(adj_ucn_list):
            # S = D^{-1/2} A D^{-1/2}
            S = normalize_adj(adj)                    # [B,N,N]
            # S^k
            S_k = S
            for _ in range(self.k - 1):
                S_k = torch.bmm(S_k, S)               # [B,N,N]
            # S^k H W_phi + H W_o
            h = torch.bmm(S_k, H)                     # [B,N,C]
            h = self.w_phi[p](h)                      # [B,N,C_out]
            h = h + self.w_o(H)                       # [B,N,C_out]
            outs.append(h)
        return outs