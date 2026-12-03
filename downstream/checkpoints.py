"""Load source weights and construct identically configured target adapters."""

import re
import torch
import torch.nn as nn
from .data import ConfigurableNode2GraphDataset
from .models import MKMLN, MKMLNAdapter


def validate_source_metadata(ctx, payload, source_names, path):
    saved_config = payload.get("config") if isinstance(payload, dict) else None
    if not saved_config:
        print(f"Legacy source checkpoint: verify architecture and projections manually: {path}")
        return
    if saved_config.get("features") != ctx.config["features"]:
        raise ValueError(f"Source checkpoint feature configuration differs: {path}")
    saved_model = saved_config.get("model", saved_config.get("backbone", {}))
    for key, value in ctx.config["backbone"].items():
        if key == "conv_name" and key not in saved_model and value == "gcn":
            continue
        if key not in saved_model or saved_model[key] != value:
            raise ValueError(f"Source checkpoint backbone setting differs: {key} in {path}")
    saved_domains = payload.get("identity", {}).get("domains")
    if saved_domains is not None and saved_domains != source_names:
        raise ValueError(f"Source checkpoint domain order differs: {path}")
    for group, projection in payload.get("feature_projections", {}).items():
        current = ctx.feature_projections.get(group)
        if projection is not None and (current is None or not torch.equal(projection.cpu(), current.cpu())):
            raise ValueError(f"Source checkpoint projection differs for {group}: {path}")


def get_target(ctx, target):
    group = ctx.target_groups[target]
    path = ctx.checkpoint_paths[group]
    source_names = [name for name in ctx.graphs if name not in ctx.groups[group]]
    if not source_names:
        raise ValueError(f"No source domains remain after excluding target group {group}.")
    # Full trusted loads also support upstream checkpoints containing NumPy RNG state.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload)
    validate_source_metadata(ctx, payload, source_names, path)
    sanitized = {re.sub(r"[^a-zA-Z0-9_]", "_", name) for name in source_names}
    for prefix in ("prototype_manager.proto_z_", "prototype_manager.proto_metric_"):
        recorded = {key[len(prefix):] for key in state if key.startswith(prefix)}
        if recorded != sanitized:
            raise ValueError(f"{path}: expected prototypes {sorted(sanitized)}, got {sorted(recorded)}")
    backbone = MKMLN(source_names=source_names, in_dim=ctx.config["features"]["dimension"], **ctx.config["backbone"])
    backbone.load_state_dict(state)
    backbone.to(ctx.device)
    backbone.prototype_manager.rebuild_cache_from_buffers()
    backbone.frozen()
    backbone.eval()
    if not all(torch.isfinite(value).all() for value in backbone.state_dict().values()):
        raise ValueError(f"Source checkpoint contains nonfinite tensors: {path}")
    graph = ctx.graphs[target].clone()
    neighbors = ctx.config["sampling"]["neighbors"]
    dataset = ConfigurableNode2GraphDataset(graph, k_hops=len(neighbors), num_neighbors=neighbors, labeled=True)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(ctx.eval_seed)
        cached_eval_samples = [dataset[i] for i in range(len(dataset))]
    return dataset, cached_eval_samples, backbone, path, source_names


def new_adapter(ctx, backbone, dataset, init_mode):
    if init_mode not in ("original", "identity"):
        raise ValueError(f"Unknown initialization {init_mode!r}")
    settings = ctx.config["adapter"]
    model = MKMLNAdapter(
        feature_dim=dataset.num_features, pretrained_model=backbone,
        in_dim=ctx.config["features"]["dimension"], hid_dim=ctx.config["backbone"]["hid_dim"],
        drop=settings["dropout"], align_coef=settings["align_coef"], align_knn=settings["align_knn"],
        align_samples=settings["align_samples"], num_generators=ctx.config["backbone"]["num_generators"],
        num_cls=dataset.num_classes, route_metric_coef=settings["route_metric_coef"],
        route_temperature=settings["route_temperature"], route_top_k=settings["route_top_k"],
        path_sampling=settings["path_sampling"],
    )
    if init_mode == "identity":
        nn.init.eye_(model.input_lin.weight)
        nn.init.zeros_(model.input_lin.bias)
        nn.init.eye_(model.prompt_z)
    return model.to(ctx.device)
