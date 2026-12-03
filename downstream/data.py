"""Graph loading, shared feature projection, and sampled target neighborhoods."""

from pathlib import Path
import pickle
import random
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from utils.process import Node2GraphDataset, transform_data_dict_features


def prepare_graphs(path, config, target_names):
    with Path(path).open("rb") as handle:
        raw = pickle.load(handle)
    expected = {name for names in config["domains"]["groups"].values() for name in names}
    if not isinstance(raw, dict) or set(raw) != expected:
        raise ValueError("The graph archive must match the complete configured domain inventory.")
    transformed, projections = {}, {}
    for group_name, group in config["features"]["groups"].items():
        # Preserve archive order within groups to retain the original prototype indexing.
        members = {name: graph.clone().cpu() for name, graph in raw.items() if name in group["domains"]}
        for name, graph in members.items():
            if graph.x is None or graph.x.ndim != 2 or graph.x.shape[0] == 0 or graph.x.shape[1] != group["input_dim"]:
                raise ValueError(f"{name}: invalid feature dimensions.")
            if not torch.isfinite(graph.x).all():
                raise ValueError(f"{name}: nonfinite features.")
            edge = graph.edge_index
            if edge is None or edge.dtype != torch.long or edge.ndim != 2 or edge.shape[0] != 2:
                raise ValueError(f"{name}: edge_index must have shape [2, E] and dtype long.")
            if edge.numel() and (edge.min() < 0 or edge.max() >= graph.num_nodes):
                raise ValueError(f"{name}: edge indices are out of range.")
            weights = getattr(graph, "edge_weight", None)
            if weights is not None and (weights.shape != (edge.shape[1],) or not torch.isfinite(weights).all()):
                raise ValueError(f"{name}: invalid edge weights.")
        projected, transform = transform_data_dict_features(
            members, uni_dim=config["features"]["dimension"], mode=config["features"]["mode"],
            center=config["features"]["center"], seed=group["seed"],
        )
        transformed.update(projected)
        projections[group_name] = getattr(transform, "projection", None)
    for name in target_names:
        graph = transformed[name]
        labels = graph.y
        if labels is None or labels.numel() != graph.num_nodes or not torch.isfinite(labels).all():
            raise ValueError(f"{name}: one finite class label per node is required.")
        labels = labels.reshape(-1)
        if not torch.equal(labels, labels.long()) or not torch.equal(torch.unique(labels.long()), torch.arange(torch.unique(labels).numel())):
            raise ValueError(f"{name}: labels must be contiguous class IDs starting at zero.")
        graph.y = labels.long()
    if any(not torch.isfinite(graph.x).all() for graph in transformed.values()):
        raise ValueError("Nonfinite values after feature projection.")
    return transformed, projections


class ConfigurableNode2GraphDataset(Node2GraphDataset):
    def get(self, idx):
        target_node = self.input_node_idx[idx].reshape(-1)
        _, n_id, adjs = self.sampler.sample(target_node)
        # A single sampling hop returns one Adj object instead of a list.
        if hasattr(adjs, "edge_index"):
            adjs = [adjs]
        edge_index = torch.cat([adj.edge_index for adj in adjs], dim=1) if adjs else torch.empty((2, 0), dtype=torch.long)
        weights = getattr(self.data, "edge_weight", None)
        edge_weight = (weights[torch.cat([adj.e_id for adj in adjs])] if weights is not None and adjs
                       else torch.ones(edge_index.shape[1]))
        graph = Data(x=self.data.x[n_id].clone(), edge_index=edge_index, edge_weight=edge_weight,
                     data_name_map=self.data_name_map, data_type="node")
        if self._labeled:
            graph.y = self.data.y[target_node]
        return graph


def seed_training(seed):
    # Preserve the original training-seed policy; split generation uses its own RNG.
    random.seed(seed)
    torch.manual_seed(seed)


def make_loader(ctx, samples, shuffle, seed):
    return DataLoader(samples, batch_size=ctx.batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed), exclude_keys=["edge_attr"])
