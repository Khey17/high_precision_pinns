from __future__ import annotations

import argparse
from dataclasses import replace

from .config import load_config
from .train import train


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="High-precision Burgers PINN reproduction")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train", help="train and evaluate one experiment")
    train_parser.add_argument("--config", required=True, help="YAML experiment config")
    train_parser.add_argument("--lambda", dest="lambda_value", type=float)
    train_parser.add_argument("--asymptotics", choices=("weak", "exact"))
    train_parser.add_argument("--steps", type=int)
    train_parser.add_argument("--batch-size", type=int)
    train_parser.add_argument("--optimizer", choices=("ssbroyden1", "adam"))
    train_parser.add_argument("--device", choices=("cpu", "cuda"))
    train_parser.add_argument("--output", dest="output_dir")
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = load_config(args.config)
    overrides = {
        name: getattr(args, name)
        for name in (
            "lambda_value",
            "asymptotics",
            "steps",
            "batch_size",
            "optimizer",
            "device",
            "output_dir",
        )
        if getattr(args, name) is not None
    }
    config = replace(config, **overrides)
    config.validate()
    train(config)


if __name__ == "__main__":
    main()
