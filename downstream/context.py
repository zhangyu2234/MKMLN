"""Explicit experiment state and runtime setup, created only when a run is requested."""

from dataclasses import dataclass, field
import os
from pathlib import Path

import torch

from .config import load_config
from .data import prepare_graphs


@dataclass
class ExperimentContext:
    """Pass settings and loaded inputs explicitly between downstream modules."""

    config: dict
    groups: dict
    target_groups: dict
    data_path: Path
    checkpoint_paths: dict
    output_dir: Path
    prior_splits: object
    device: torch.device
    graphs: dict = field(default_factory=dict)
    feature_projections: dict = field(default_factory=dict)

    @property
    def num_episodes(self):
        return self.config["episodes"]["count"]

    @property
    def train_seeds(self):
        return tuple(self.config["episodes"]["train_seeds"])

    @property
    def k_shot(self):
        return self.config["episodes"]["k_shot"]

    @property
    def val_fraction(self):
        return self.config["episodes"]["val_fraction"]

    @property
    def eval_seed(self):
        return self.config["sampling"]["eval_seed"]

    @property
    def batch_size(self):
        return self.config["sampling"]["batch_size"]

    @property
    def epochs(self):
        return self.config["training"]["epochs"]

    @property
    def check_every(self):
        return self.config["training"]["check_every"]

    @property
    def align_coef(self):
        return self.config["adapter"]["align_coef"]

    @property
    def head_lr(self):
        return self.config["training"]["head_lr"]

    @property
    def bootstrap_seed(self):
        return self.config["bootstrap"]["seed"]

    @property
    def ci_label(self):
        return f"ci{self.config['bootstrap']['confidence'] * 100:g}"


def resolve_input_path(value, search_parent=True):
    """Resolve a configured input from the working directory, then optionally its parent."""
    path = Path(value).expanduser()
    if not path.exists() and not path.is_absolute() and search_parent:
        candidate = Path("..") / path
        if candidate.exists():
            path = candidate
    if not path.exists():
        raise FileNotFoundError(f"Input path not found: {path}. Update the downstream configuration.")
    return path.resolve()


def create_context(config=None):
    """Validate settings, configure the device, and load graphs without starting training."""
    config = load_config(overrides=config)
    # This must be set before CUDA matrix multiplication initializes a workspace.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(config["training"]["deterministic"])
    torch.backends.cudnn.benchmark = False
    requested = config["training"]["device"]
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select cpu or auto.")

    groups = {group: tuple(names) for group, names in config["domains"]["groups"].items()}
    all_targets = {name: group for group, names in groups.items() for name in names}
    selected = config["domains"]["targets"] or list(all_targets)
    target_groups = {name: all_targets[name] for name in selected}
    paths = config["paths"]
    search_parent = paths["search_parent"]
    required_groups = dict.fromkeys(target_groups.values())
    missing = set(required_groups) - set(paths["checkpoints"])
    if missing:
        raise ValueError(f"Missing source checkpoint paths for selected groups: {sorted(missing)}")
    context = ExperimentContext(
        config=config,
        groups=groups,
        target_groups=target_groups,
        data_path=resolve_input_path(paths["graph_archive"], search_parent),
        checkpoint_paths={group: resolve_input_path(paths["checkpoints"][group], search_parent)
                          for group in required_groups},
        output_dir=Path(paths["output_dir"]).expanduser().resolve(),
        prior_splits=(None if paths["prior_splits"] is None
                      else resolve_input_path(paths["prior_splits"], search_parent)),
        device=device,
    )
    context.graphs, context.feature_projections = prepare_graphs(context.data_path, config, target_groups)
    print(f"{len(target_groups)} targets x {context.num_episodes} episodes; "
          f"training seeds {context.train_seeds}; device {device}")
    print("Output directory:", context.output_dir)
    print("Loaded domains:", list(context.graphs))
    return context
