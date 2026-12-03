import torch.nn as nn
from torch_geometric.nn import GCNConv, SAGEConv, GINConv, global_mean_pool
from torch_geometric.data import Data


CONV_MAP = {
    'gcn': GCNConv,
    'sage': SAGEConv,
    'gin': GINConv
}


class NormModule(nn.Module):
    NORM_MAP = {
        'layer_norm': nn.LayerNorm,
        'batch_norm': nn.BatchNorm1d,
        'none': nn.Identity
    }

    def __init__(self, norm_str: str, dim: int):
        super().__init__()
        self.norm = self.NORM_MAP[norm_str](dim)
    
    def forward(self, x):
        return self.norm(x)
    


class ActivateModule(nn.Module):
    ACTIVATION_MAP = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "elu": nn.ELU,
        "gelu": nn.GELU,
        "none": nn.Identity,
    }
    def __init__(self, act_str: str):
        super().__init__()
        self.act = self.ACTIVATION_MAP[act_str]()

    def forward(self, x):
        return self.act(x)



class FeedForwardLayer(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, bias, act_str='gelu', drop=0.3):
        super(FeedForwardLayer, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(in_dim, hid_dim, bias=bias),
            nn.Dropout(drop),
            ActivateModule(act_str),
            nn.Linear(hid_dim, out_dim, bias=bias),
            nn.Dropout(drop)
            
        )
    
    def forward(self, x):
        x = self.layer(x)
        return x


class GNNLayer(nn.Module):
    def __init__(self, conv_name: str, in_dim: int, out_dim: int, 
                 normalize: bool=True, bias: bool=True, norm_str: str='layer_norm',
                 act_str: str='relu', drop=0.1):
        super().__init__()
        self.conv = CONV_MAP[conv_name](in_channels=in_dim, out_channels=out_dim,
                                        normalize=normalize, bias=bias)
        self.norm = NormModule(norm_str, out_dim)
        self.fc = FeedForwardLayer(out_dim, out_dim, out_dim, bias, act_str, drop)
    
    def forward(self, x, edge_index, edge_weight):
        x = self.conv(x, edge_index, edge_weight)
        x = self.norm(x)
        x = self.fc(x)

        return x
        


class PooLedSubgraphGNN(nn.Module):
    def __init__(self, conv_name: str, n_layers: int, 
                 in_dim: int, hid_dim: int, 
                 normalize: bool=True, bias: bool=True, 
                 norm_str: str='layer_norm', act_str: 'str'='relu', drop=0.1):
        super(PooLedSubgraphGNN, self).__init__()

        self.convs = nn.ModuleList([
            GNNLayer(conv_name, in_dim, hid_dim, normalize, bias, norm_str, act_str, drop)

        ])

        for _ in range(n_layers - 1):
            self.convs.append(
                GNNLayer(conv_name, hid_dim, hid_dim, normalize, bias, norm_str, act_str, drop)
            )
        
        self.out_norm = NormModule(norm_str, hid_dim)
        self.out_fc = FeedForwardLayer(hid_dim, hid_dim, hid_dim, bias, act_str, drop)
    
    def forward(self, graph: Data):

        x = graph.x
        for conv in self.convs:
            x = conv(x, graph.edge_index, graph.edge_weight)

        x = self.out_norm(x)
        x = global_mean_pool(x, graph.batch)
        return x 

