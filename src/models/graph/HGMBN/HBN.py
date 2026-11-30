import torch 
import torch.nn as nn 

# class HBNHead(nn.Module):
#     def __init__(self, in_channels, out_channels):
#         super().__init__()
#         self.w_r = nn.Linear(in_channels, out_channels)
#         self.f_r = nn.Linear(1, in_channels)

#     def forward(self, x, adj, edge_weight):
#         '''
#         x: [N, C] 
#         adj: [N, N] 邻接矩阵
#         edge_weight: [N, N] 边权重(N)
#         return: [N, C]
#         '''
#         # edge_weight: [N,N] 边权矩阵，e_ij
#         neighbor_num = adj.sum(dim=1, keepdim=True).clamp(min=1)  # [N,1]
#         # 对每条边 (i,j) 映射边权，再与邻居 j 的特征逐元素乘
#         ew = self.f_r(edge_weight.unsqueeze(-1))   # [N,N,C]
#         msg = self.w_r(ew * x.unsqueeze(0))        # [N,N,C_out]，第 i 行第 j 列是 W_r(f_r(e_ij)⊗x_j)
#         msg = (adj.unsqueeze(-1) * msg).sum(dim=1) # [N,C_out] 按邻居求和
#         msg = msg / neighbor_num                    # 1/|N_i^r|
#         return msg
class HBNHead(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.w_r = nn.Linear(in_channels, out_channels)
        self.f_r = nn.Linear(1, in_channels)

    def forward(self, x, adj, edge_weight):
        # x: [B,N,C], adj: [B,N,N], edge_weight: [B,N,N]
        B, N, C = x.shape
        neighbor_num = adj.sum(dim=2, keepdim=True).clamp(min=1)   # [B,N,1]

        ew = self.f_r(edge_weight.unsqueeze(-1))                   # [B,N,N,C]
        # x 广播到 [B,N,N,C]：第 i 行第 j 列取 x[b,j]
        msg = self.w_r(ew * x.unsqueeze(2))                        # [B,N,N,C_out]
        # 按邻居 j 聚合
        msg = (adj.unsqueeze(-1) * msg).sum(dim=2)                 # [B,N,C_out]
        msg = msg / neighbor_num                                   # [B,N,C_out]
        return msg


class baseHBN(nn.Module):
    def __init__(self, in_channels, out_channels, num_edge_type):
        super().__init__()
        self.c_r = num_edge_type
        self.heads = nn.ModuleList([HBNHead(in_channels, out_channels) for _ in range(self.c_r)])
        self.w_o = nn.Linear(in_channels, out_channels)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x, adj_list, edge_weight_list):
        x_r = 0.0
        for k, head in enumerate(self.heads):
            x_r = x_r + head(x, adj_list[k], edge_weight_list[k])
        x_r = x_r / self.c_r
        x_o = self.w_o(x)
        return self.relu(x_r) + x_o   # 论文：激活只包聚合项


# class baseHBN(nn.Module):
#     def __init__(self, in_channels, out_channels, num_edge_type ):
#         '''
#         in_channels = C
#         '''
#         super(baseHBN, self).__init__()
#         self.c_r = num_edge_type
#         self.layers = nn.Sequential(
#             self.w_r = nn.Linear(in_channels, out_channels),
#             self.w_o = nn.Linear(in_channels, out_channels),
#             self.f_r = nn.Linear(1, in_channels),  # maps edge_weight to the same space as X
#             self.relu = nn.ReLU(inplace=True),
#         )
#     def forward(self, x, adj, edge_weight):
#         '''
#         x: [N, C] 
#         adj: [N, N] 邻接矩阵
#         edge_weight: [N] 边权重(N)
#         return: [N, C]
#         '''
#         # for i in x.size(0):
#         #     for j in adj.size(0):
#         #         if adj[i, j] == 1:
#         neighbor_num = adj.sum(dim=1)  # [N]
#         edge_weight = edge_weight.unsqueeze(1)  # [N] -> [N, 1]
#         edge_weight = self.f_r(edge_weight)  # [N, 1] -> [N, in_channels]
#         temp = edge_weight * x  # [N, C] * [N, C] -> [N, C]
#         x_r = self.w_r(temp)  # [N, C] -> [N, out_channels]
#         x_r = x_r / neighbor_num
#         x_o = self.w_o(x)  # [N, C] -> [N, out_channels]
#         return self.relu(x_r + x_o)


class HBN(nn.Module):
    def __init__(self, in_channels, out_channels, num_edge_type, num_layers):
        super().__init__()
        layers = []
        for i in range(num_layers):
            c_in = in_channels if i == 0 else out_channels
            layers.append(baseHBN(c_in, out_channels, num_edge_type))
        self.layers = nn.ModuleList(layers)

    def forward(self, x, adj_list, edge_weight_list):
        # x: [B,N,C], adj_list: list of [B,N,N] per edge type
        # edge_weight_list: list of [B,N,N] per edge type
        for layer in self.layers:
            x = layer(x, adj_list, edge_weight_list)
        return x