"""Training and validation for recurrent and active-search models."""

import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import ManifestDataset
from .model import build_model
from .stopping import choose_validation_threshold


def _presence_probabilities(model, pixels):
    outputs = model(pixels)
    if isinstance(outputs, tuple):
        logits, _ = outputs
    else:
        logits = outputs
    return torch.sigmoid(logits)


def train_model(config, data_dir, output_dir):
    torch.manual_seed(config["seeds"]["train"])
    random.seed(config["seeds"]["train"])
    torch.set_num_threads(1)

    model_config = config["model"]
    training_config = config["training"]
    architecture = model_config.get("architecture", "recurrent")
    model = build_model(model_config)
    train_data = ManifestDataset(Path(data_dir) / "train" / "manifest.csv")
    validation_data = ManifestDataset(
        Path(data_dir) / "validation" / "manifest.csv"
    )
    generator = torch.Generator().manual_seed(config["seeds"]["train"])
    loader = DataLoader(
        train_data,
        batch_size=training_config["batch_size"],
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=training_config["learning_rate"]
    )
    loss_function = nn.BCEWithLogitsLoss()
    epoch_losses = []

    for epoch in range(training_config["epochs"]):
        model.train()
        total_loss = 0.0
        seen = 0
        for pixels, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(pixels)
            step_logits = outputs[0] if isinstance(outputs, tuple) else outputs
            targets = labels[:, None].expand_as(step_logits)
            loss = loss_function(step_logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * pixels.shape[0]
            seen += pixels.shape[0]
        epoch_losses.append(total_loss / seen)
        print(f"epoch {epoch + 1}/{training_config['epochs']} loss={epoch_losses[-1]:.4f}")

    model.eval()
    probability_rows = []
    labels = []
    with torch.no_grad():
        for pixels, label in DataLoader(
            validation_data, batch_size=training_config["batch_size"], shuffle=False
        ):
            probabilities = _presence_probabilities(model, pixels)
            probability_rows.extend(probabilities.tolist())
            labels.extend(int(value) for value in label.tolist())

    threshold = choose_validation_threshold(
        probability_rows,
        labels,
        training_config["minimum_validation_accuracy"],
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "model.pt"
    checkpoint = {
        "architecture": architecture,
        "state_dict": model.state_dict(),
        "hidden_size": model_config["hidden_size"],
        "max_steps": model_config["max_steps"],
        "threshold": threshold,
        "training_seed": config["seeds"]["train"],
    }
    if architecture == "active_search":
        checkpoint["grid_size"] = model_config.get("grid_size", 4)
        checkpoint["gumbel_temperature"] = model_config.get("gumbel_temperature", 1.0)
    torch.save(checkpoint, checkpoint_path)
    summary = {
        "architecture": architecture,
        "epochs": training_config["epochs"],
        "training_trials": len(train_data),
        "validation_trials": len(validation_data),
        "epoch_losses": epoch_losses,
        "validation_threshold": threshold,
        "threshold_selection_minimum_accuracy": training_config[
            "minimum_validation_accuracy"
        ],
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"validation confidence threshold={threshold:.4f}")
    print(f"saved checkpoint: {checkpoint_path}")
    return checkpoint_path
