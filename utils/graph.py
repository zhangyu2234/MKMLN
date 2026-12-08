"""Feature graph construction helpers extracted from construct_graph.ipynb."""
"""
The original graph settings use cosine similarity, no self loops, undirected edges, and `k=45` for HUST, `k=30` for SEU, or `k=15` for QP. 
These settings were determined through iterative tuning based on validation accuracy.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data


def knn_edge_index(x, k=None, metric='cosine', include_self=False, make_undirected=True):
    """
    Build a sparse kNN graph for node features.

    x: numpy array or torch tensor with shape (num_nodes, feature_dim)
    metric: 'cosine' or 'euclidean'
    return:
        edge_index: LongTensor with shape (2, num_edges)
        edge_weight: FloatTensor with shape (num_edges,), binary weights
        score_matrix: cosine similarity matrix or negative Euclidean distance matrix
    """
    if not torch.is_tensor(x):
        x = torch.tensor(x, dtype=torch.float32)
    else:
        x = x.float()

    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    num_nodes = x.size(0)
    if num_nodes <= 1:
        return torch.empty((2, 0), dtype=torch.long), torch.empty(0, dtype=torch.float32), torch.empty((num_nodes, num_nodes))

    max_k = num_nodes if include_self else num_nodes - 1
    k = min(int(k), max_k)
    if k <= 0:
        return torch.empty((2, 0), dtype=torch.long), torch.empty(0, dtype=torch.float32), torch.empty((num_nodes, num_nodes))

    if metric == 'cosine':
        x_score = F.normalize(x, p=2, dim=-1, eps=1e-12)
        score_matrix = x_score @ x_score.t()
    elif metric == 'euclidean':
        score_matrix = -torch.cdist(x, x, p=2)
    else:
        raise ValueError("metric must be 'cosine' or 'euclidean'")

    scores = score_matrix.clone()
    if not include_self:
        scores.fill_diagonal_(float('-inf'))

    _, topk_idx = torch.topk(scores, k=k, dim=1)
    src = torch.arange(num_nodes, dtype=torch.long).view(-1, 1).expand(-1, k).reshape(-1)
    dst = topk_idx.reshape(-1)
    edge_index = torch.stack([src, dst], dim=0).contiguous()

    if make_undirected:
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        flat = edge_index[0] * num_nodes + edge_index[1]
        flat = torch.unique(flat, sorted=True)
        edge_index = torch.stack([flat // num_nodes, flat % num_nodes], dim=0).long().contiguous()

    edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32)
    return edge_index, edge_weight, score_matrix


def build_tool_knn_graph(npz_path, data_name_map=None, k=None, metric='cosine', make_undirected=True, tool_name=None):
    data_np = np.load(npz_path, allow_pickle=True)
    x = data_np['x'].astype(np.float32)
    y = data_np['y'].astype(np.int64)

    num_nodes = x.shape[0]
    x_flat = x.reshape(num_nodes, -1)
    edge_index, edge_weight, score_matrix = knn_edge_index(
        x_flat,
        k=k,
        metric=metric,
        include_self=False,
        make_undirected=make_undirected,
    )

    graph = Data(
        x=torch.tensor(x_flat, dtype=torch.float32),
        y=torch.tensor(y, dtype=torch.long),
        edge_index=edge_index,
        edge_weight=edge_weight,
        num_nodes=num_nodes,
        tool_name=tool_name if tool_name is not None else Path(npz_path).stem,
    )

    if data_name_map is not None:
        graph.data_name_map = torch.full((num_nodes,), int(data_name_map), dtype=torch.long)

    return graph, score_matrix
