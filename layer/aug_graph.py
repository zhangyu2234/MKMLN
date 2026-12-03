import torch
import torch.nn as nn
from torch_geometric.utils import is_undirected, to_undirected, degree
from torch_geometric.data import Data, Dataset


def knn_graphs(weights, top_k, dim=-1, return_weights=False, is_to_undirected=False):

    N = weights.shape[0] # BM
    device = weights.device
    topk_vals, topk_idx = weights.topk(k=top_k+1, dim=dim)

    topk_indices = topk_idx[:, 1:]
    topk_vals = topk_vals[:, 1:]

    row = torch.arange(N, device=device).unsqueeze(1).expand(N, top_k) # BM, k
    col = topk_indices
    
    edge_index = torch.stack([row.flatten(), col.flatten()], dim=0)

    if is_to_undirected:
        edge_index = to_undirected(edge_index)
    
    if return_weights:
        row, col = edge_index
        edge_weight = weights[row, col]
    
    else:
        edge_weight = None
    
    return edge_index, edge_weight




class SparsePerturbation(nn.Module):
    def __init__(self, num_generators, hid_dim, att_dim):
        super(SparsePerturbation, self).__init__()

        self.num_generators = num_generators
        self.geneartors = nn.Parameter(torch.empty(num_generators, hid_dim)) # M, h
        nn.init.orthogonal_(self.geneartors.data)
        
        self.att_proj = nn.Linear(hid_dim, att_dim)

    def forward(self, x, edge_index, edge_weight, batch, batch_size, knn):
        M = self.num_generators
        B = batch_size
        N = x.shape[0]

        weights = torch.sigmoid(self.att_proj(self.geneartors).repeat(B, 1) @ self.att_proj(x).t()) 

        knn_edge_index, add_edge_weight = knn_graphs(weights, knn, return_weights=True)
        add_edge_src, add_edge_dst = knn_edge_index

        add_edge_index = torch.stack([add_edge_src+N, add_edge_dst], dim=0)
        add_edge_index, add_edge_weight = to_undirected(add_edge_index, add_edge_weight, num_nodes=N + B*M)

        new_edge_index = torch.concat((edge_index, add_edge_index), dim=-1)
        new_edge_weight = torch.concat((edge_weight, add_edge_weight), dim=-1)

        xp = torch.concat((x, self.geneartors.repeat(B, 1)), dim=0) 

        add_batch = torch.arange(B, B+B*M, device=x.device)
        new_batch = torch.concat((batch, add_batch)) 

        aug_graph = Data(
            x = xp, edge_index = new_edge_index,
            edge_weight = new_edge_weight,
            batch = new_batch,
            batch_size = batch_size
        )

        return aug_graph