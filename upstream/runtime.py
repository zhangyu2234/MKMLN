"""Configure random generators, deterministic operations, and device selection."""

import os
import random

import numpy as np
import torch

def configure_runtime(config):
    deterministic = config["training"]["deterministic"]
    if deterministic:
        # Configure CUDA matrix multiplication before any CUDA initialization.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed = config["training"]["seed"]
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    requested = config["training"]["device"]
    selected = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    device = torch.device(selected)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; select cpu or auto.")
    return device
