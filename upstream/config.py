"""Upstream defaults, validation, and optional JSON configuration overrides.

Edit CONFIG for ordinary runs. JSON overrides are recursively merged, except that
features.groups replaces the complete feature-group inventory.
"""

from copy import deepcopy
import json
import math
from pathlib import Path
import re

CONFIG = {
    "data": {
        "path": "all_dat_dict.pkl",
        "search_parent": True,
        "source_domains": None,
        "heldout_domains": ["QP8801", "QP8802", "QP8803", "QP880"],
        "require_all_domains": True,
    },
    "features": {
        "dimension": 128,
        "mode": "random",  # Options: "random", "svd".
        "center": True,
        "groups": {
            "vibration": {
                "domains": ["bearing20", "bearing30", "gear20", "gear30",
                            "hust60", "hust70", "hust75", "hust80"],
                "input_dim": 96,
                "seed": 43,
            },
            "qp": {
                "domains": ["QP880", "QP8801", "QP8802", "QP8803"],
                "input_dim": 128,
                "seed": 44,
            },
        },
    },
    "model": {
        "num_generators": 32,
        "hid_dim": 256,
        "att_dim": 512,
        "n_layers": 2,
        "normalize": True,
        "bias": True,
        "norm_str": "layer_norm",  # Options: "layer_norm", "batch_norm", "none".
        "act_str": "relu",  # Options: "relu", "tanh", "sigmoid", "elu", "gelu", "none".
        "drop": 0.2,
        "knn": 5,
        "temperature": 1.0,
        "geo_regular_coef": 0.1,
        "shape_regular_coef": 1.0,  # Relative multiplier: effective shape weight = 0.1 * 1.0.
        "perturb_epsilon": 0.1,
        "prototype_ema": 0.99,
        "prototype_temperature": 1.0,
    },
    "sampling": {
        "neighbors": [10, 10],
        "batch_size": 32,
        "num_workers": 0,  # Use zero for the original single-process sampling behavior.
        "global_knn": 5,
        "global_num_paths": 200,
        "global_rounds": 5,
        "local_num_paths": 50,
        "local_rounds": 20,
        "strategy": "weighted",  # Options: "weighted", "uniform".
    },
    "training": {
        "device": "auto",  # Options: "auto", "cpu", "cuda", "cuda:0", etc.
        "seed": None,
        "deterministic": False,
        "epochs": 100,
        "learning_rate": 1e-3,
        "weight_decay": 1e-5,
        "warmup_epochs": 1,
        "contrastive_weight": 1.0,
        "prototype_weight": 1.0,
        "gradient_clip": 5.0,
        "global_enabled": True,
        "local_enabled": True,
        "log_every": 10,
        "max_batches_per_stage": None,  # Set a positive integer for a short smoke run.
    },
    "output": {
        "checkpoint_dir": "checkpoints_mkmln_configurable",
        "save_every": 10,
        "resume": None,
    },
}


def validate_config(config):
    def positive(value, name, integer=False):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number.")
        if integer and not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")

    m, s, t = config["model"], config["sampling"], config["training"]
    positive(config["features"]["dimension"], "features.dimension", True)
    for key in ("num_generators", "hid_dim", "att_dim", "n_layers", "knn"):
        positive(m[key], f"model.{key}", True)
    if m["num_generators"] > m["hid_dim"]:
        raise ValueError("num_generators must not exceed hid_dim because the tangent frame uses QR.")
    for key in ("temperature", "prototype_temperature", "perturb_epsilon"):
        positive(m[key], f"model.{key}")
    if not 0 <= m["drop"] < 1 or not 0 <= m["prototype_ema"] < 1:
        raise ValueError("drop and prototype_ema must lie in [0, 1).")
    for key in ("geo_regular_coef", "shape_regular_coef"):
        if not math.isfinite(m[key]) or m[key] < 0:
            raise ValueError(f"model.{key} must be finite and nonnegative.")
    if m["norm_str"] not in ("layer_norm", "batch_norm", "none"):
        raise ValueError("Unsupported normalization.")
    if m["act_str"] not in ("relu", "tanh", "sigmoid", "elu", "gelu", "none"):
        raise ValueError("Unsupported activation.")
    if config["features"]["mode"] not in ("random", "svd"):
        raise ValueError("Feature mode must be random or svd.")
    neighbors = s["neighbors"]
    if not neighbors or any(not isinstance(n, int) or isinstance(n, bool) or (n <= 0 and n != -1) for n in neighbors):
        raise ValueError("neighbors must contain positive integers or -1.")
    for key in ("batch_size", "global_knn", "global_num_paths", "global_rounds", "local_num_paths", "local_rounds"):
        positive(s[key], f"sampling.{key}", True)
    if s["num_workers"] != 0:
        raise ValueError("Use num_workers=0 to preserve the original sampling and resume behavior.")
    if s["strategy"] not in ("weighted", "uniform"):
        raise ValueError("Sampling strategy must be weighted or uniform.")
    for key in ("epochs", "log_every"):
        positive(t[key], f"training.{key}", True)
    for key in ("learning_rate", "gradient_clip"):
        positive(t[key], f"training.{key}")
    for key in ("weight_decay", "contrastive_weight", "prototype_weight"):
        if not math.isfinite(t[key]) or t[key] < 0:
            raise ValueError(f"training.{key} must be finite and nonnegative.")
    if not isinstance(t["warmup_epochs"], int) or t["warmup_epochs"] < 0:
        raise ValueError("warmup_epochs must be a nonnegative integer.")
    if t["max_batches_per_stage"] is not None:
        positive(t["max_batches_per_stage"], "training.max_batches_per_stage", True)
    if t["seed"] is not None and (not isinstance(t["seed"], int) or not 0 <= t["seed"] < 2**32):
        raise ValueError("seed must be None or an integer in [0, 2**32).")
    positive(config["output"]["save_every"], "output.save_every", True)
    group_names = []
    for name, group in config["features"]["groups"].items():
        positive(group["input_dim"], f"features.groups.{name}.input_dim", True)
        if not isinstance(group["seed"], int) or isinstance(group["seed"], bool) or not 0 <= group["seed"] < 2**32:
            raise ValueError(f"features.groups.{name}.seed must be a fixed integer in [0, 2**32).")
        group_names.extend(group["domains"])
    if not group_names or len(group_names) != len(set(group_names)):
        raise ValueError("Feature groups must contain unique, non-overlapping domain names.")
    if any(not isinstance(n, str) or not n for n in group_names):
        raise ValueError("Domain names must be nonempty strings.")
    safe_names = [re.sub(r"[^a-zA-Z0-9_]", "_", n) for n in group_names]
    if len(safe_names) != len(set(safe_names)):
        raise ValueError("Domain names collide after sanitization for prototype buffers.")


def _merge_settings(base, overrides, path=""):
    """Merge known settings without allowing misspelled configuration keys."""
    if not isinstance(overrides, dict):
        raise ValueError(f"{path or 'Configuration'} must be an object.")
    result = deepcopy(base)
    for key, value in overrides.items():
        location = f"{path}.{key}" if path else key
        if key not in base:
            raise ValueError(f"Unknown configuration setting: {location}")
        if location == "features.groups":
            if not isinstance(value, dict):
                raise ValueError("features.groups must be an object.")
            for name, group in value.items():
                if not isinstance(group, dict) or set(group) != {"domains", "input_dim", "seed"}:
                    raise ValueError(f"Feature group {name!r} requires domains, input_dim, and seed.")
            result[key] = deepcopy(value)
        elif isinstance(base[key], dict):
            result[key] = _merge_settings(base[key], value, location)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path=None, overrides=None):
    """Return an independent validated configuration from defaults and optional overrides.

    Relative data, checkpoint, and output paths are resolved from the current
    working directory, matching the notebook. The JSON file location does not
    change the working directory. The graph path may use its parent fallback.
    """
    config = deepcopy(CONFIG)
    if path is not None:
        with Path(path).expanduser().open("r", encoding="utf-8") as handle:
            config = _merge_settings(config, json.load(handle))
    if overrides is not None:
        config = _merge_settings(config, overrides)
    validate_config(config)
    return config
