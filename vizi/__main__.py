"""Command-line entry point for the visual-search experiment."""

import argparse
import json
from pathlib import Path

from .controls import diagnose_crop_recognition, diagnose_evidence_integration
from .crop_detector import evaluate_crop_detector, train_crop_detector
from .evaluation import evaluate_model
from .evidence import compare_gru_to_max_evidence, evaluate_max_evidence_baseline
from .stimuli import generate_dataset, save_sample_grid
from .training import train_model


BOARD_ARCHITECTURES = ("recurrent", "active_search")
CROP_ARCHITECTURES = ("crop_blue_circle_detector",)
ARCHITECTURES = BOARD_ARCHITECTURES + CROP_ARCHITECTURES


def _read_config(path, allow_crop_detector=False):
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
    model = config["model"]
    architecture = model.get("architecture", "recurrent")
    allowed = ARCHITECTURES if allow_crop_detector else BOARD_ARCHITECTURES
    if architecture not in allowed:
        raise ValueError(f"model.architecture must be one of {allowed}")
    model["architecture"] = architecture
    if model.get("max_steps", 1) < 1:
        raise ValueError("model.max_steps must be positive")
    if model["hidden_size"] < 1:
        raise ValueError("model.hidden_size must be positive")
    if architecture == "active_search":
        grid_size = model.get("grid_size", 4)
        if grid_size < 1:
            raise ValueError("model.grid_size must be positive")
        if config["canvas_size"] % grid_size:
            raise ValueError("canvas_size must divide evenly into model.grid_size")
        temperature = model.get("gumbel_temperature", 2.0)
        if temperature <= 0:
            raise ValueError("model.gumbel_temperature must be positive")
        preview_size = model.get("preview_size", 16)
        if preview_size < 1:
            raise ValueError("model.preview_size must be positive")
        if preview_size > config["canvas_size"]:
            raise ValueError("model.preview_size must be <= canvas_size")
        model["grid_size"] = grid_size
        model["gumbel_temperature"] = temperature
        model["preview_size"] = preview_size
    if architecture == "crop_blue_circle_detector":
        grid_size = model.get("grid_size", 4)
        if grid_size < 1:
            raise ValueError("model.grid_size must be positive")
        if config["canvas_size"] % grid_size:
            raise ValueError("canvas_size must divide evenly into model.grid_size")
        model["grid_size"] = grid_size
        model["max_steps"] = model.get("max_steps", 1)
    training = config["training"]
    if training["epochs"] < 1 or training["batch_size"] < 1:
        raise ValueError("training.epochs and training.batch_size must be positive")
    patience = training.get("early_stopping_patience", 30)
    if patience < 1:
        raise ValueError("training.early_stopping_patience must be positive")
    training["early_stopping_patience"] = patience
    entropy_coef = float(training.get("location_entropy_coef", 0.0))
    if entropy_coef < 0:
        raise ValueError("training.location_entropy_coef must be non-negative")
    training["location_entropy_coef"] = entropy_coef
    return config


def _generate(config, output):
    manifests = generate_dataset(
        output,
        config["seeds"],
        trials_per_cell=config["trials_per_cell"],
        canvas_size=config["canvas_size"],
    )
    save_sample_grid(
        Path(output) / "sample_stimulus_grid.png",
        canvas_size=config["canvas_size"],
    )
    for split, manifest in manifests.items():
        print(f"{split} manifest: {manifest}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate, train, evaluate, and diagnose visual-search models, "
            "including crop-level evidence controls."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("generate", "train", "evaluate", "smoke"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--config", required=True)
        subparser.add_argument("--data", default="data")
        subparser.add_argument("--output", default="outputs/experiment")
        if command == "evaluate":
            subparser.add_argument("--checkpoint", required=True)
            subparser.add_argument(
                "--look-policy",
                choices=("learned", "random"),
                default="learned",
                help="active_search only: learned policy or random without replacement",
            )
            subparser.add_argument("--look-seed", type=int, default=0)
        elif command == "smoke":
            subparser.add_argument("--checkpoint")

    diagnose_crops = subparsers.add_parser("diagnose-crops")
    diagnose_crops.add_argument("--config", required=True)
    diagnose_crops.add_argument("--checkpoint", required=True)
    diagnose_crops.add_argument("--output", required=True)
    diagnose_crops.add_argument("--samples-per-class", type=int, default=64)
    diagnose_crops.add_argument("--seed", type=int, default=0)

    diagnose_evidence = subparsers.add_parser("diagnose-evidence")
    diagnose_evidence.add_argument("--config", required=True)
    diagnose_evidence.add_argument("--checkpoint", required=True)
    diagnose_evidence.add_argument("--data", default="data")
    diagnose_evidence.add_argument("--output", required=True)
    diagnose_evidence.add_argument("--seed", type=int, default=0)

    train_crops = subparsers.add_parser("train-crop-detector")
    train_crops.add_argument("--config", required=True)
    train_crops.add_argument("--data", default="data")
    train_crops.add_argument("--output", required=True)

    eval_crops = subparsers.add_parser("evaluate-crop-detector")
    eval_crops.add_argument("--config", required=True)
    eval_crops.add_argument("--data", default="data")
    eval_crops.add_argument("--checkpoint", required=True)
    eval_crops.add_argument("--output", required=True)

    max_evidence = subparsers.add_parser("evaluate-max-evidence")
    max_evidence.add_argument("--config", required=True)
    max_evidence.add_argument("--data", default="data")
    max_evidence.add_argument("--crop-checkpoint", required=True)
    max_evidence.add_argument("--output", required=True)
    max_evidence.add_argument("--seed", type=int, default=0)

    compare = subparsers.add_parser("compare-evidence")
    compare.add_argument("--config", required=True)
    compare.add_argument("--data", default="data")
    compare.add_argument("--crop-checkpoint", required=True)
    compare.add_argument("--active-checkpoint", required=True)
    compare.add_argument("--output", required=True)
    compare.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    allow_crop = args.command in {
        "train-crop-detector",
        "evaluate-crop-detector",
        "evaluate-max-evidence",
        "compare-evidence",
    }
    config = _read_config(args.config, allow_crop_detector=allow_crop)

    if args.command == "generate":
        _generate(config, args.data)
    elif args.command == "train":
        train_model(config, args.data, args.output)
    elif args.command == "evaluate":
        evaluate_model(
            args.data,
            args.checkpoint,
            args.output,
            canvas_size=config["canvas_size"],
            look_policy=args.look_policy,
            look_seed=args.look_seed,
        )
    elif args.command == "diagnose-crops":
        diagnose_crop_recognition(
            args.checkpoint,
            args.output,
            canvas_size=config["canvas_size"],
            samples_per_class=args.samples_per_class,
            seed=args.seed,
        )
    elif args.command == "diagnose-evidence":
        diagnose_evidence_integration(
            args.checkpoint,
            args.data,
            args.output,
            canvas_size=config["canvas_size"],
            seed=args.seed,
        )
    elif args.command == "train-crop-detector":
        train_crop_detector(config, args.data, args.output)
    elif args.command == "evaluate-crop-detector":
        evaluate_crop_detector(
            args.data,
            args.checkpoint,
            args.output,
            canvas_size=config["canvas_size"],
        )
    elif args.command == "evaluate-max-evidence":
        evaluate_max_evidence_baseline(
            args.data,
            args.crop_checkpoint,
            args.output,
            canvas_size=config["canvas_size"],
            seed=args.seed,
        )
    elif args.command == "compare-evidence":
        compare_gru_to_max_evidence(
            args.data,
            args.crop_checkpoint,
            args.active_checkpoint,
            args.output,
            canvas_size=config["canvas_size"],
            seed=args.seed,
        )
    else:
        smoke_root = Path(args.output)
        data_dir = Path(args.data)
        _generate(config, data_dir)
        checkpoint = args.checkpoint or smoke_root / "model.pt"
        train_model(config, data_dir, smoke_root)
        evaluate_model(
            data_dir,
            checkpoint,
            smoke_root / "test",
            canvas_size=config["canvas_size"],
        )


if __name__ == "__main__":
    main()
