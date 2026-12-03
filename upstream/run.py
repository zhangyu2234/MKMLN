"""Run upstream pretraining: python -m upstream.run [--config overrides.json]."""

import argparse
from copy import deepcopy
from pathlib import Path

from .config import load_config, validate_config


def run_experiment(config):
    """Train or resume an upstream experiment using an explicit configuration.

    Importing this module performs no experiment work. Inputs and outputs are
    accessed only when this function is called. Return a small completion record.
    """
    import torch

    from .checkpoints import restore_checkpoint, save_checkpoint, save_run_metadata
    from .data import make_mix_loader, prepare_data
    from .models import MKMLN
    from .runtime import configure_runtime
    from .training import train_step

    config = deepcopy(config)
    validate_config(config)
    device = configure_runtime(config)
    print("Device:", device)
    graphs, domain_ids, transforms = prepare_data(config)
    domain_names = list(graphs)
    model = MKMLN(
        in_dim=config["features"]["dimension"], conv_name="gcn",
        dataset_names=domain_names, **config["model"],
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    start_epoch = restore_checkpoint(model, optimizer, config, domain_names, device)
    directory = Path(config["output"]["checkpoint_dir"])
    save_run_metadata(directory, config, domain_names)
    mean_loss = None
    completed_epochs = start_epoch
    for epoch in range(start_epoch, config["training"]["epochs"]):
        loader = make_mix_loader(graphs, domain_ids, config)
        mean_loss = train_step(model, optimizer, loader, epoch, device, graphs, domain_ids, config)
        completed_epochs = epoch + 1
        print(f"Epoch {completed_epochs}/{config['training']['epochs']}, mean update loss: {mean_loss:.6f}")
        if completed_epochs % config["output"]["save_every"] == 0 or completed_epochs == config["training"]["epochs"]:
            path = directory / f"checkpoint_epoch_{completed_epochs}.pth"
            save_checkpoint(path, epoch, model, optimizer, mean_loss, config, domain_names, transforms)
            print("Saved checkpoint:", path)
    return {"completed_epochs": completed_epochs, "mean_loss": mean_loss,
            "checkpoint_dir": directory, "source_domains": domain_names}


def main(argv=None):
    """Parse CLI arguments before loading the numerical training dependencies."""
    parser = argparse.ArgumentParser(description="Run configurable MKMLN upstream pretraining.")
    parser.add_argument("--config", type=Path, help="Optional JSON overrides for upstream/config.py defaults.")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    run_experiment(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
