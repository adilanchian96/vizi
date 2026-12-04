"""Command-line entry point for the visual-search experiment."""

import argparse
import json
from pathlib import Path

from .evaluation import evaluate_model
from .stimuli import generate_dataset, save_sample_grid
from .training import train_model


def _read_config(path):
    with Path(path).open(encoding="utf-8") as file:
        config = json.load(file)
    if config["canvas_size"] < 64:
        raise ValueError("canvas_size must be at least 64")
    if config["trials_per_cell"] < 2 or config["trials_per_cell"] % 2:
        raise ValueError("trials_per_cell must be a positive even number")
    if set(config["seeds"]) != {"train", "validation", "test"}:
        raise ValueError("seeds must define train, validation, and test")
    if len(set(config["seeds"].values())) != 3:
        raise ValueError("Train, validation, and test seeds must be distinct")
    if config["model"]["max_steps"] < 1:
        raise ValueError("model.max_steps must be positive")
    if config["training"]["epochs"] < 1 or config["training"]["batch_size"] < 1:
        raise ValueError("training.epochs and training.batch_size must be positive")
    return config


def _generate(config, output):
    manifests = generate_dataset(
        output,
        config["seeds"],
        trials_per_cell=config["trials_per_cell"],
        canvas_size=config["canvas_size"],
    )
    save_sample_grid(Path(output) / "sample_stimulus_grid.png", canvas_size=config["canvas_size"])
    for split, manifest in manifests.items():
        print(f"{split} manifest: {manifest}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate, train, and evaluate a recurrent visual-search model."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("generate", "train", "evaluate", "smoke"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--config", required=True)
        subparser.add_argument("--data", default="data")
        subparser.add_argument("--output", default="outputs/experiment")
        if command == "evaluate":
            subparser.add_argument("--checkpoint", required=True)
        elif command == "smoke":
            subparser.add_argument("--checkpoint")

    args = parser.parse_args()
    config = _read_config(args.config)
    if args.command == "generate":
        _generate(config, args.data)
    elif args.command == "train":
        train_model(config, args.data, args.output)
    elif args.command == "evaluate":
        evaluate_model(args.data, args.checkpoint, args.output)
    else:
        smoke_root = Path(args.output)
        data_dir = Path(args.data)
        _generate(config, data_dir)
        checkpoint = args.checkpoint or smoke_root / "model.pt"
        train_model(config, data_dir, smoke_root)
        evaluate_model(data_dir, checkpoint, smoke_root / "test")


if __name__ == "__main__":
    main()
