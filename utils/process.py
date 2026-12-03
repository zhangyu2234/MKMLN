import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
import re
from torch_geometric.data import Batch
import torch_geometric.transforms as T
from torch_geometric.transforms import BaseTransform
from torch_geometric.data import Data, Dataset
from typing import Optional, List, Dict
from torch_geometric.loader import NeighborSampler
from torch_geometric.utils.num_nodes import maybe_num_nodes
from torch_geometric.utils import is_undirected, to_undirected, degree
import gc
import time
from torch.utils.data import ConcatDataset, WeightedRandomSampler
from torch_geometric.loader import DataLoader
from torch_scatter import scatter_mean
import numpy as np
import os
import glob
from copy import deepcopy



def unify_feature_dimension(x, uni_dim, center=True):
    if x.dim() > 2:
        x = x.reshape(x.size(0), -1)

    if x.dim() == 1:
        x = x.unsqueeze(-1)
    
    num_nodes, original_dim = x.shape
    device = x.device

    if num_nodes == 0 or original_dim == 0:
        return torch.zeros((num_nodes, uni_dim), device=device, dtype=torch.float)
    
    x = x.float()

    if center:
        x = x - x.mean(dim=0, keepdim=True)
    
    if original_dim >= uni_dim:
        U, S, Vt = torch.svd(x, some=True)
        k = min(U.shape[1], uni_dim)

        U_k = U[:, :k]
        S_k = S[:k]
        x_reduced = U_k * S_k

        if k < uni_dim:
            padding = torch.zeros((num_nodes, uni_dim-k), device=device, dtype=torch.float)
            x_reduced = torch.cat((x_reduced, padding), dim=-1) # N, uni_dim

    
    else:
        U, S, Vt = torch.svd(x, some=True)
        k = U.shape[1]
        x_reduced = U * S

        if k < uni_dim:
            padding = torch.zeros((num_nodes, uni_dim-k), device=device, dtype=torch.float)
            x_reduced = torch.cat((x_reduced, padding), dim=-1)
        
        else:
            x_reduced = x_reduced[:, :uni_dim]
    
    x_reduced = torch.nan_to_num(x_reduced, nan=0.0, posinf=0.0, neginf=0.0)

    return x_reduced


class UnifyFeatureDims(BaseTransform):
    def __init__(self, uni_dim, mode='random', center=True, seed=None, projection=None):
        assert mode in ['random', 'svd']

        self.uni_dim = uni_dim
        self.mode = mode
        self.center = center
        self.seed = seed
        self.projection = projection

    def _get_projection(self, in_dim, device, dtype):
        if self.projection is not None:
            if tuple(self.projection.shape) != (in_dim, self.uni_dim):
                raise ValueError(
                    f'projection shape {tuple(self.projection.shape)} does not match '
                    f'({in_dim}, {self.uni_dim})'
                )
            return self.projection.to(device=device, dtype=dtype)

        if self.seed is None:
            projection = torch.randn(in_dim, self.uni_dim, device=device, dtype=dtype)
        else:
            generator = torch.Generator(device=device)
            generator.manual_seed(self.seed)
            projection = torch.randn(
                in_dim, self.uni_dim, device=device, dtype=dtype, generator=generator
            )

        self.projection = projection.detach().cpu()
        return projection

    def forward(self, data: Data):
        if data.x is None:
            raise ValueError('data.x is None; cannot unify feature dimensions')

        if data.x.dim() > 2:
            data.x = data.x.reshape(data.x.size(0), -1)

        d = data.x.shape[-1]
        x = data.x.float() # n, d

        if self.mode == 'random':
            if self.center:
                x = x - x.mean(dim=0, keepdim=True)
            x = x / (x.std(dim=0, keepdim=True, unbiased=False) + 1e-6)
            data.x = x @ self._get_projection(d, x.device, x.dtype)
        
        else:
            data.x = unify_feature_dimension(x, self.uni_dim, center=self.center)
        
        return data


def transform_data_features(data: Data, uni_dim, mode='random', center=True,
                            inplace=False, transform=None, seed=None):
    
    if transform is None:
        transform = UnifyFeatureDims(uni_dim, mode=mode, center=center, seed=seed)

    target = data if inplace else deepcopy(data)
    return transform(target)


def transform_data_dict_features(data_dict: Dict[str, Data], uni_dim, mode='random',
                                 center=True, inplace=False, seed=None):

    transform = UnifyFeatureDims(uni_dim, mode=mode, center=center, seed=seed)
    output = data_dict if inplace else {}

    for name, data in data_dict.items():
        output[name] = transform_data_features(
            data,
            uni_dim=uni_dim,
            mode=mode,
            center=center,
            inplace=inplace,
            transform=transform,
            seed=seed,
        )

    return output, transform



class Node2GraphDataset(Dataset):
    def __init__(self, data:Data, 
                 k_hops: int=2, 
                 num_neighbors: Optional[List[int]]=None, # [10, 10]
                 data_name_map: int=None,
                 input_node_idx: torch.tensor=None,
                 labeled: bool=False):
        
        super(Node2GraphDataset, self).__init__()

        assert len(num_neighbors) == k_hops
        
        self.data = data
        self.k_hops = k_hops
        self.input_node_idx = input_node_idx if input_node_idx is not None else torch.arange(data.num_nodes)
        self.data_name_map = data_name_map

        self.sampler = NeighborSampler(
            data.edge_index,
            sizes=num_neighbors,
            node_idx = self.input_node_idx,
            num_nodes=data.num_nodes
        )
        
        self._labeled = labeled

        if labeled and hasattr(data, 'y'):
            self.labels = data.y
    
    @property
    def num_classes(self):
        return torch.unique(self.data.y).numel()
    
    @property
    def num_features(self):
        return self.data.x.shape[-1]
    
    @property
    def dataset_type(self):
        return 'node'
    
    def len(self):
        return len(self.input_node_idx)
    

    def get(self, idx):
        target_node = self.input_node_idx[idx].reshape(-1)
        batch_size, n_id, adjs = self.sampler.sample(target_node)

        edge_index_list = []
        for adj in adjs:
            edge_index_list.append(adj.edge_index)
        
        if len(edge_index_list) > 0:
            edge_index = torch.cat(edge_index_list, dim=1)
        
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        
        data = Data(
            x = self.data.x[n_id].clone(),
            edge_index=edge_index,
            edge_weight = self.data.edge_weight[torch.cat([adj.e_id for adj in adjs])] \
            if hasattr(self.data, 'edge_weight') and self.data.edge_weight is not None \
            else torch.ones_like(edge_index[0]).float(),
            data_name_map = self.data_name_map,
            data_type='node'
        )

        if self._labeled:
            data.y = self.data.y[target_node]
        
        return data




# Loader

def get_mix_loader(data_dicts: Dict, data_name_dict: Dict, num_neighbors, batch_size, num_works=0):
    datasets = []

    for data_name in data_dicts.keys():
        data = data_dicts[data_name]
        datasets.append(Node2GraphDataset(data, num_neighbors=num_neighbors, data_name_map=data_name_dict[data_name]))
    
    weights = []
    for d in datasets:
        n = len(d) 
        weights.extend([1.0 / n]*n)
    
    datasets = ConcatDataset(datasets) 
    sampler = WeightedRandomSampler(weights, num_samples=len(datasets), replacement=True)
    loader = DataLoader(datasets, batch_size=batch_size, sampler=sampler, num_workers=num_works)

    return loader