"""Checkpoint identity, model restoration, and experiment-state persistence."""

from copy import deepcopy
import json
from pathlib import Path
import random
import re

import numpy as np
import torch

from utils.storage import atomic_output

def checkpoint_identity(config, domain_names):
    # Runtime paths, epoch budget, and logging frequency may change on resume.
    training = {k: v for k, v in config["training"].items()
                if k not in ("device", "epochs", "log_every", "seed")}
    return {"features": config["features"], "model": config["model"],
            "sampling": config["sampling"], "training": training, "domains": list(domain_names)}


def capture_rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng_state(states):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"].cpu())
    if states.get("cuda") is not None and torch.cuda.is_available():
        if len(states["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA device count differs from the saved RNG state.")
        torch.cuda.set_rng_state_all([state.cpu() for state in states["cuda"]])


def restore_checkpoint(model, optimizer, config, domain_names, device):
    directory = Path(config["output"]["checkpoint_dir"])
    resume = config["output"]["resume"]
    if resume is None:
        if directory.exists() and any(directory.glob("checkpoint_epoch_*.pth")):
            raise FileExistsError("The output directory already contains checkpoints. Select resume='latest' or a new directory.")
        return 0
    if resume == "latest":
        candidates = [p for p in directory.glob("checkpoint_epoch_*.pth")
                      if re.fullmatch(r"checkpoint_epoch_\d+\.pth", p.name)]
        if not candidates:
            raise FileNotFoundError(f"No checkpoints found in {directory}.")
        path = max(candidates, key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    else:
        path = Path(resume)
    metadata_path = directory / "config.json"
    if metadata_path.is_file():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if checkpoint_identity(existing["config"], existing["source_domains"]) != checkpoint_identity(config, domain_names):
            raise ValueError("The output directory belongs to a different experiment; choose a new directory.")
    # Checkpoints must come from a trusted source because full state uses pickle.
    payload = torch.load(path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        if "identity" in payload and payload["identity"] != checkpoint_identity(config, domain_names):
            raise ValueError("Checkpoint configuration/domain order differs from this experiment.")
        if "identity" not in payload:
            print("Legacy checkpoint: configuration and source-domain order cannot be verified automatically.")
        model.load_state_dict(payload["model_state_dict"])
        if "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
            print("Restored optimizer settings:", [(g["lr"], g["weight_decay"]) for g in optimizer.param_groups])
        start_epoch = int(payload["epoch"]) + 1
        if "rng_state" in payload:
            restore_rng_state(payload["rng_state"])
        else:
            print("Legacy checkpoint: RNG state is unavailable.")
    else:
        model.load_state_dict(payload)
        match = re.fullmatch(r"checkpoint_epoch_(\d+)\.pth", path.name)
        if match is None:
            raise ValueError("Model-only checkpoint filename must be checkpoint_epoch_N.pth to recover the epoch.")
        start_epoch = int(match.group(1))
        print("Loaded model-only checkpoint; optimizer and random states start fresh.")
    unexpected = set(model.prototype_manager.prototype_keys) - set(model.prototype_manager.datasets_list)
    if unexpected:
        raise ValueError(f"Checkpoint contains prototypes for unexpected domains: {sorted(unexpected)}")
    later_checkpoints = [p for p in directory.glob("checkpoint_epoch_*.pth")
                         if re.fullmatch(r"checkpoint_epoch_\d+\.pth", p.name)
                         and int(p.stem.rsplit("_", 1)[1]) > start_epoch]
    if later_checkpoints:
        raise FileExistsError("The output directory contains later checkpoints; select latest or a new directory.")
    print(f"Resumed {path}; next epoch: {start_epoch + 1}")
    return start_epoch


def save_run_metadata(directory, config, domain_names):
    """Save the effective configuration and source order without starting training."""
    directory = Path(directory)
    metadata = {"config": config, "source_domains": list(domain_names),
                "torch_version": str(torch.__version__)}
    with atomic_output(directory / "config.json") as handle:
        handle.write(json.dumps(metadata, indent=2).encode("utf-8"))


def save_checkpoint(path, epoch, model, optimizer, mean_loss, config, domain_names, transforms):
    """Publish a complete checkpoint with the notebook-compatible payload keys."""
    projections = {name: getattr(transform, "projection", None) for name, transform in transforms.items()}
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "total_loss": mean_loss,
        "config": deepcopy(config),
        "identity": checkpoint_identity(config, domain_names),
        "feature_projections": projections,
        "rng_state": capture_rng_state(),
    }
    with atomic_output(path) as handle:
        torch.save(payload, handle)
