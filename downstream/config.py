"""Editable downstream defaults, validation, and JSON override loading."""

from copy import deepcopy
import json
import math
from pathlib import Path
import re


CONFIG = {
    "paths": {
        "graph_archive": "all_dat_dict.pkl",
        "search_parent": True,
        "output_dir": "downstream_configurable",
        "prior_splits": None,
        "checkpoints": {
            "gear": "checkpoints_center_diff_loss_gear/checkpoint_epoch_100.pth",
            "bear": "checkpoints_center_diff_loss_bear/checkpoint_epoch_100.pth",
            "hust": "checkpoints_center_diff_loss_hust/checkpoint_epoch_100.pth",
            "qp": "checkpoints_center_diff_loss_qp/checkpoint_epoch_100.pth",
        },
    },
    "domains": {
        "groups": {
            "gear": ["gear20", "gear30"],
            "bear": ["bearing20", "bearing30"],
            "hust": ["hust60", "hust70", "hust75", "hust80"],
            "qp": ["QP880", "QP8801", "QP8802", "QP8803"],
        },
        "targets": None,
    },
    "features": {
        "dimension": 128,
        "mode": "random",  # Options: random, svd.
        "center": True,
        "groups": {
            "vibration": {
                "domains": ["bearing20", "bearing30", "gear20", "gear30", "hust60", "hust70", "hust75", "hust80"],
                "input_dim": 96,
                "seed": 43,
            },
            "qp": {"domains": ["QP880", "QP8801", "QP8802", "QP8803"], "input_dim": 128, "seed": 44},
        },
    },
    "backbone": {
        "num_generators": 32,
        "hid_dim": 256,
        "att_dim": 512,
        "conv_name": "gcn",  # The provided encoder uses GCN.
        "n_layers": 2,
        "normalize": True,
        "bias": True,
        "norm_str": "layer_norm",  # Options: layer_norm, batch_norm, none.
        "act_str": "relu",  # Options: relu, tanh, sigmoid, elu, gelu, none.
        "drop": 0.2,
        "knn": 5,
        "temperature": 1.0,
        "geo_regular_coef": 0.1,
        "shape_regular_coef": 1.0,  # Relative multiplier: effective shape weight = 0.1 * 1.0.
        "perturb_epsilon": 0.1,
    },
    "adapter": {
        "dropout": 0.1,
        "align_coef": 1.0,  # Preserve the backbone's effective Ricci/shape weights of 0.1/0.1.
        "align_knn": 3,
        "align_samples": 800,
        "route_metric_coef": 0.1,
        "route_temperature": 1.0,
        "route_top_k": None,  # None reuses align_knn; otherwise a positive integer.
        "path_sampling": "weighted",  # Options: weighted, uniform.
    },
    "episodes": {
        "count": 100,
        "k_shot": 1,
        "val_fraction": 0.1,
        "split_seed": None,
        "max_split_attempts": 10000,
        "train_seeds": [3407, 3408, 3409, 3410, 3411],
    },
    "sampling": {"neighbors": [10, 10], "batch_size": 128, "eval_seed": 2026},
    "training": {
        "device": "auto",  # Options: auto, cpu, cuda, cuda:0, etc.
        "deterministic": True,
        "epochs": 200,
        "check_every": 5,
        "save_every": 20,
        "head_lr": 0.001,
        "weight_decay": 0.0,
        "gradient_clip": 5.0,
        "init_mode": "original",  # Shared by all targets; options: original, identity.
        "mapping_lr": 0.001,  # Shared by all targets and training seeds.
    },
    "bootstrap": {"seed": 2026, "resamples": 10000, "batch_size": 500, "confidence": 0.95},
    "output": {"resume": True, "keep_training_checkpoints": False},
}


def validate_config(config):
    def integer(value, name, minimum=1):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")

    def number(value, name, minimum=0.0, strict=False):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
        if value < minimum or (strict and value == minimum):
            raise ValueError(f"Invalid value for {name}: {value}.")

    def seed(value, name, optional=False):
        if optional and value is None:
            return
        integer(value, name, 0)
        if value >= 2**32:
            raise ValueError(f"{name} must be smaller than 2**32.")

    groups = config["domains"]["groups"]
    domains = [name for names in groups.values() for name in names]
    if not domains or len(domains) != len(set(domains)) or any(not names for names in groups.values()):
        raise ValueError("Domain groups must be nonempty and disjoint.")
    if any(not isinstance(n, str) or not n or re.fullmatch(r"[A-Za-z0-9_-]+", n) is None for n in domains):
        raise ValueError("Domain names may contain letters, digits, underscores, and hyphens only.")
    safe = [re.sub(r"[^a-zA-Z0-9_]", "_", n) for n in domains]
    if len(safe) != len(set(safe)):
        raise ValueError("Domain names collide after prototype-name sanitization.")
    targets = config["domains"]["targets"]
    if targets is not None and (not targets or len(targets) != len(set(targets)) or set(targets) - set(domains)):
        raise ValueError("targets must select distinct configured domains.")
    features = config["features"]
    integer(features["dimension"], "features.dimension")
    if features["mode"] not in ("random", "svd"):
        raise ValueError("Unsupported feature projection mode.")
    projected_names = []
    for group_name, group in features["groups"].items():
        integer(group["input_dim"], f"features.groups.{group_name}.input_dim")
        seed(group["seed"], f"features.groups.{group_name}.seed")
        projected_names.extend(group["domains"])
    if len(projected_names) != len(set(projected_names)) or set(projected_names) != set(domains):
        raise ValueError("Feature groups must cover every configured domain exactly once.")
    model = config["backbone"]
    for key in ("num_generators", "hid_dim", "att_dim", "n_layers", "knn"):
        integer(model[key], f"backbone.{key}")
    if model["num_generators"] > model["hid_dim"]:
        raise ValueError("num_generators must not exceed hid_dim for the QR tangent frame.")
    if model["conv_name"] != "gcn":
        raise ValueError("This release supports the original GCN encoder.")
    if model["norm_str"] not in ("layer_norm", "batch_norm", "none") or model["act_str"] not in ("relu", "tanh", "sigmoid", "elu", "gelu", "none"):
        raise ValueError("Unsupported backbone normalization or activation.")
    for key in ("temperature", "perturb_epsilon"):
        number(model[key], f"backbone.{key}", strict=True)
    for key in ("geo_regular_coef", "shape_regular_coef"):
        number(model[key], f"backbone.{key}")
    adapter = config["adapter"]
    for value, name in ((model["drop"], "backbone.drop"), (adapter["dropout"], "adapter.dropout")):
        number(value, name)
        if value >= 1:
            raise ValueError(f"{name} must be smaller than one.")
    for key in ("align_knn", "align_samples"):
        integer(adapter[key], f"adapter.{key}")
    if adapter["route_top_k"] is not None:
        integer(adapter["route_top_k"], "adapter.route_top_k")
    for key in ("align_coef", "route_metric_coef"):
        number(adapter[key], f"adapter.{key}")
    number(adapter["route_temperature"], "adapter.route_temperature", strict=True)
    if adapter["path_sampling"] not in ("weighted", "uniform"):
        raise ValueError("Unsupported alignment path sampling strategy.")
    episodes, sampling, training = config["episodes"], config["sampling"], config["training"]
    for key in ("count", "k_shot", "max_split_attempts"):
        integer(episodes[key], f"episodes.{key}")
    if not 0 < episodes["val_fraction"] < 1:
        raise ValueError("val_fraction must lie strictly between zero and one.")
    seed(episodes["split_seed"], "episodes.split_seed", optional=True)
    seeds = episodes["train_seeds"]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("train_seeds must contain distinct integers.")
    for value in seeds:
        seed(value, "episodes.train_seeds")
    integer(sampling["batch_size"], "sampling.batch_size")
    seed(sampling["eval_seed"], "sampling.eval_seed")
    if not sampling["neighbors"]:
        raise ValueError("At least one neighbor-sampling hop is required.")
    for value in sampling["neighbors"]:
        if value != -1:
            integer(value, "sampling.neighbors")
    for key in ("epochs", "check_every", "save_every"):
        integer(training[key], f"training.{key}")
    for key in ("head_lr", "gradient_clip"):
        number(training[key], f"training.{key}", strict=True)
    number(training["weight_decay"], "training.weight_decay")
    if training["init_mode"] not in ("original", "identity"):
        raise ValueError("training.init_mode must be original or identity.")
    number(training["mapping_lr"], "training.mapping_lr", strict=True)
    bootstrap = config["bootstrap"]
    seed(bootstrap["seed"], "bootstrap.seed")
    for key in ("resamples", "batch_size"):
        integer(bootstrap[key], f"bootstrap.{key}")
    if not 0 < bootstrap["confidence"] < 1:
        raise ValueError("bootstrap.confidence must lie strictly between zero and one.")


# Inventory mappings are replaced as a whole rather than merged with unrelated domains.
_INVENTORIES = {("domains", "groups"), ("features", "groups"), ("paths", "checkpoints")}


def _merge(base, overrides, trail=()):
    if not isinstance(overrides, dict):
        raise ValueError("Configuration overrides must be a JSON object.")
    unknown = set(overrides) - set(base)
    if unknown:
        location = ".".join(trail) or "root"
        raise ValueError(f"Unknown configuration keys at {location}: {sorted(unknown)}")
    for key, value in overrides.items():
        path = trail + (key,)
        if path in _INVENTORIES:
            if not isinstance(value, dict):
                raise ValueError(f"{'.'.join(path)} must be an object.")
            base[key] = deepcopy(value)
        elif isinstance(base[key], dict):
            _merge(base[key], value, path)
        else:
            base[key] = deepcopy(value)
    return base


def load_config(path=None, overrides=None):
    """Return independent validated settings, optionally merging JSON and Python overrides.

    Relative data/output paths are interpreted from the working directory, including when
    a JSON override file lives in another directory. Inventory mappings replace the defaults.
    """
    config = deepcopy(CONFIG)
    if path is not None:
        _merge(config, json.loads(Path(path).read_text(encoding="utf-8")))
    if overrides is not None:
        _merge(config, overrides)
    validate_config(config)
    return config
