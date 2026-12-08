"""Feature graph construction helpers extracted from construct_graph.ipynb."""

import torch
import torch.nn.functional as F


def knn_edge_index(x, k=10, metric='cosine', include_self=False, make_undirected=True):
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
