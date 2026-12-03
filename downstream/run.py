"""Command-line entry point: python -m downstream.run [--config settings.json]."""

import argparse

from .config import load_config


def run_experiment(config=None):
    """Run the supplied configuration, importing the ML stack only when requested."""
    from .experiment import run_experiment as execute
    return execute(config)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run or resume MKMLN few-shot evaluation with one shared target configuration.",
        epilog="Edit downstream/config.py for defaults. JSON overrides merge regular sections; "
               "domain groups, feature groups, and checkpoint inventories replace their defaults.",
    )
    parser.add_argument("--config", metavar="JSON", help="Optional JSON configuration overrides.")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    # Defer the ML stack until after --help and configuration validation.
    summary = run_experiment(config)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
