import torch 
import torch.nn as nn 



class baseHBN(nn.Module):
    def __init__(self, in_channels, out_channels, num_edge_type ):
        '''
        in_channels = C
        '''
        super(baseHBN, self).__init__()
        self.c_r = num_edge_type
        self.layers = nn.Sequential(
            self.w_r = nn.Linear(in_channels, out_channels),
            self.w_o = nn.Linear(in_channels, out_channels),
            self.f_r = nn.Linear(1, in_channels),  # maps edge_weight to the same space as X
            self.relu = nn.ReLU(inplace=True),
        )
    def forward(self, x, adj, edge_weight):
        '''
        x: [N, C] 
        adj: [N, N] 邻接矩阵
        edge_weight: [N] 边权重(N)
        return: [N, C]
        '''
        # for i in x.size(0):
        #     for j in adj.size(0):
        #         if adj[i, j] == 1:
        neighbor_num = adj.sum(dim=1)  # [N]
        edge_weight = edge_weight.unsqueeze(1)  # [N] -> [N, 1]
        edge_weight = self.f_r(edge_weight)  # [N, 1] -> [N, in_channels]
        temp = edge_weight * x  # [N, C] * [N, C] -> [N, C]
        x_r = self.w_r(temp)  # [N, C] -> [N, out_channels]
        x_r = x_r / neighbor_num
        x_o = self.w_o(x)  # [N, C] -> [N, out_channels]
        return self.relu(x_r + x_o)


class HBN(nn.Module):
    def __init__(self, in_channels, out_channels, num_layers):
        super(HBN, self).__init__()
        self.layers = nn.ModuleList([baseHBN(in_channels, out_channels) for _ in range(num_layers)])

    def forward(self, x, adj, edge_weight):
        for layer in self.layers:
            x = layer(x, adj, edge_weight)
        return x