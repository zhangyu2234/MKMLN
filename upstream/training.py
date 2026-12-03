"""The original three-stage upstream optimization loop.

Global kNN selection and relabeled global path indexing retain the notebook's
semantics. This module changes organization, not the scientific training protocol.
"""

import gc

import torch
from torch_geometric.data import Batch

from .data import make_node_dataset, sample_paths

def train_step(model, optimizer, loader, epoch, device, graphs, domain_ids, config):
    model.train()
    total_loss, total_updates = 0.0, 0
    sampling, training = config["sampling"], config["training"]
    limit = training["max_batches_per_stage"]

    def update(loss):
        nonlocal total_loss, total_updates
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss; inspect features and hyperparameters.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=training["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        total_loss += float(loss.detach())
        total_updates += 1

    print("Stage 1: local contrastive and prototype learning")
    for batch_idx, data in enumerate(loader):
        if limit is not None and batch_idx >= limit:
            break
        optimizer.zero_grad()
        data = data.to(device)
        z, z_tan = model(data)
        loss = training["contrastive_weight"] * model.local_struct_loss(z, z_tan)
        if epoch >= max(1, training["warmup_epochs"]) and training["prototype_weight"]:
            loss = loss + training["prototype_weight"] * model.prototype_loss(z, data.data_name_map)
        update(loss)
        model.update_prototype(z.detach(), z_tan.detach(), data.data_name_map)
        if (batch_idx + 1) % training["log_every"] == 0:
            print(f"Epoch {epoch + 1}, batch {batch_idx + 1}, local loss: {loss.item():.6f}")
        del z, z_tan, data, loss
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if training["global_enabled"]:
        print("Stage 2: global manifold gluing")
        for batch_idx, data in enumerate(loader):
            if limit is not None and batch_idx >= limit:
                break
            optimizer.zero_grad()
            data = data.to(device)
            z, z_tan = model(data)
            with torch.no_grad():
                edges, _ = model.knn_graph(z, top_k=sampling["global_knn"], is_cross=True,
                                          data_name_map=data.data_name_map, is_to_undirected=True)
                paths, _ = sample_paths(edges, sampling["global_num_paths"], sampling["global_rounds"], sampling["strategy"])
            if any(path.numel() for path in paths):
                loss = sum(model.manifold_gluing_loss(z_tan, path) for path in paths) / len(paths)
                update(loss)
                if (batch_idx + 1) % training["log_every"] == 0:
                    print(f"Epoch {epoch + 1}, batch {batch_idx + 1}, global loss: {loss.item():.6f}")
                del loss
            del z, z_tan, data
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if training["local_enabled"]:
        print("Stage 3: local manifold refinement")
        for name, data in graphs.items():
            dataset = make_node_dataset(data, domain_ids[name], config)
            with torch.no_grad():
                paths, mappings = sample_paths(data.edge_index, sampling["local_num_paths"],
                                               sampling["local_rounds"], sampling["strategy"])
            for round_idx, (path, mapping) in enumerate(zip(paths, mappings)):
                if limit is not None and round_idx >= limit:
                    break
                if path.numel() == 0:
                    continue
                node_ids = mapping[torch.unique(path)]
                graph = Batch.from_data_list([dataset[i] for i in node_ids.cpu().tolist()]).to(device)
                optimizer.zero_grad()
                z, z_tan = model(graph)
                loss = model.manifold_gluing_loss(z_tan, path.to(device))
                update(loss)
                if (round_idx + 1) % training["log_every"] == 0:
                    print(f"Epoch {epoch + 1}, domain {name}, local geometry loss: {loss.item():.6f}")
                del z, z_tan, graph, loss
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            del dataset, paths, mappings
            gc.collect()
    return total_loss / max(1, total_updates)
