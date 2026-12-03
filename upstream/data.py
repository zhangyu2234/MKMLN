"""Graph loading, shared feature projections, and sampled subgraph data loaders."""

from pathlib import Path
import pickle

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch.utils.data import ConcatDataset, WeightedRandomSampler

from utils.process import Node2GraphDataset, transform_data_dict_features
from utils.sampler import search_triangels

def prepare_data(config):
    path = Path(config["data"]["path"]).expanduser()
    if not path.is_file() and not path.is_absolute() and config["data"]["search_parent"]:
        candidate = Path("..") / path
        if candidate.is_file():
            path = candidate
    if not path.is_file():
        raise FileNotFoundError(f"Graph archive not found: {path}. Set CONFIG['data']['path'].")
    # Only load a graph archive from a trusted source: pickle can execute Python code.
    with path.open("rb") as handle:
        raw_graphs = pickle.load(handle)
    if not isinstance(raw_graphs, dict) or not raw_graphs:
        raise ValueError("The graph archive must contain a nonempty dictionary of PyG Data objects.")
    groups = config["features"]["groups"]
    expected = {name for group in groups.values() for name in group["domains"]}
    if config["data"]["require_all_domains"] and set(raw_graphs) != expected:
        raise ValueError(f"Domain mismatch. Missing: {sorted(expected - set(raw_graphs))}; extra: {sorted(set(raw_graphs) - expected)}")
    if set(raw_graphs) - expected:
        raise ValueError("Every loaded domain must be assigned to a feature group.")
    projected, transforms = {}, {}
    for group_name, group in groups.items():
        # Preserve archive insertion order within each group, as in the source notebook.
        members = {name: data.clone().cpu() for name, data in raw_graphs.items() if name in group["domains"]}
        if not members:
            continue
        for name, graph in members.items():
            if graph.x is None or graph.x.ndim != 2 or graph.x.shape[0] == 0 or graph.x.shape[1] != group["input_dim"]:
                raise ValueError(f"{name}: expected nonempty node features with {group['input_dim']} columns.")
            if not torch.isfinite(graph.x).all():
                raise ValueError(f"{name}: features contain NaN or infinity.")
            edges = graph.edge_index
            if edges is None or edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype != torch.long:
                raise ValueError(f"{name}: edge_index must be a LongTensor with shape [2, E].")
            if edges.numel() and (edges.min() < 0 or edges.max() >= graph.num_nodes):
                raise ValueError(f"{name}: edge indices are out of range.")
            weights = getattr(graph, "edge_weight", None)
            if weights is not None and (weights.shape != (edges.shape[1],) or not torch.isfinite(weights).all()):
                raise ValueError(f"{name}: invalid edge weights.")
        outputs, transform = transform_data_dict_features(
            members, uni_dim=config["features"]["dimension"], mode=config["features"]["mode"],
            center=config["features"]["center"], seed=group["seed"],
        )
        projected.update(outputs)
        transforms[group_name] = transform
    heldout = config["data"]["heldout_domains"]
    unknown = set(heldout) - expected
    if unknown:
        raise ValueError(f"Unknown held-out domains: {sorted(unknown)}")
    names = config["data"]["source_domains"]
    if names is None:
        names = [name for name in projected if name not in heldout]
    if not names or len(names) != len(set(names)) or set(names) - set(projected):
        raise ValueError("source_domains must select distinct loaded domains, with at least one source.")
    if set(names) & set(heldout):
        raise ValueError("Source and held-out domains must not overlap.")
    if config["training"]["global_enabled"] and len(names) < 2:
        raise ValueError("Global cross-domain gluing requires at least two source domains; otherwise disable it.")
    for name, graph in projected.items():
        if not torch.isfinite(graph.x).all():
            raise ValueError(f"{name}: projected features are not finite.")
    sources = {name: projected[name] for name in names}
    print("Graph archive:", path.resolve())
    print("Source domains:", names)
    print("Held-out domains:", heldout)
    return sources, {name: i for i, name in enumerate(names)}, transforms


class ConfigurableNode2GraphDataset(Node2GraphDataset):
    def get(self, idx):
        target_node = self.input_node_idx[idx].reshape(-1)
        _, n_id, adjs = self.sampler.sample(target_node)
        # NeighborSampler returns one Adj object, rather than a list, for a single hop.
        if hasattr(adjs, "edge_index"):
            adjs = [adjs]
        edge_index = torch.cat([adj.edge_index for adj in adjs], dim=1) if adjs else torch.empty((2, 0), dtype=torch.long)
        source_weights = getattr(self.data, "edge_weight", None)
        edge_weight = source_weights[torch.cat([adj.e_id for adj in adjs])] if source_weights is not None and adjs else torch.ones(edge_index.shape[1])
        graph = Data(x=self.data.x[n_id].clone(), edge_index=edge_index, edge_weight=edge_weight,
                     data_name_map=self.data_name_map, data_type="node")
        if self._labeled:
            graph.y = self.data.y[target_node]
        return graph


def make_node_dataset(data, domain_id, config):
    neighbors = config["sampling"]["neighbors"]
    return ConfigurableNode2GraphDataset(data, k_hops=len(neighbors), num_neighbors=neighbors, data_name_map=domain_id)


def make_mix_loader(graphs, domain_ids, config):
    datasets = [make_node_dataset(data, domain_ids[name], config) for name, data in graphs.items()]
    weights = [1.0 / len(dataset) for dataset in datasets for _ in range(len(dataset))]
    combined = ConcatDataset(datasets)
    sampler = WeightedRandomSampler(weights, num_samples=len(combined), replacement=True)
    return DataLoader(combined, batch_size=config["sampling"]["batch_size"], sampler=sampler,
                      num_workers=config["sampling"]["num_workers"])


def sample_paths(edge_index, num_paths, rounds, strategy):
    paths, mappings, _ = search_triangels(
        edge_index, num_patch_samples=num_paths, patch_sample_times=rounds,
        return_relabel_mapping=True, sampling_strategy=strategy,
    )
    if paths.numel() == 0:
        return [torch.empty((3, 0), dtype=torch.long, device=edge_index.device) for _ in range(rounds)], [
            torch.empty(0, dtype=torch.long, device=edge_index.device) for _ in range(rounds)]
    if paths.ndim == 2:
        return [paths], [mappings]
    return list(paths.unbind(0)), list(mappings)
