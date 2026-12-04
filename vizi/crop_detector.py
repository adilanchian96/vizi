"""Crop-level blue-circle detector trained from cell labels, not board labels."""

import copy
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .crop_labels import cell_blue_circle_labels, cell_loss_weights
from .data import ManifestDataset
from .model import extract_grid_crops
from .stimuli import GRID_SIZE


class CropBlueCircleDetector(nn.Module):
    """Answer: does this sharp crop contain a blue circle?"""

    def __init__(self, hidden_size=64):
        super().__init__()
        if hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        self.hidden_size = hidden_size
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, hidden_size, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, crops):
        if crops.ndim == 5:
            batch, cells = crops.shape[:2]
            flat = crops.reshape(batch * cells, *crops.shape[2:])
            logits = self.head(self.encoder(flat)).squeeze(-1)
            return logits.reshape(batch, cells)
        if crops.ndim == 4:
            return self.head(self.encoder(crops)).squeeze(-1)
        raise ValueError("crops must have shape [N,3,H,W] or [B,cells,3,H,W]")


class CellLabeledBoardDataset(Dataset):
    """Boards plus per-cell blue-circle labels for crop-head training."""

    def __init__(
        self,
        manifest_path,
        canvas_size=128,
        grid_size=GRID_SIZE,
        blue_square_weight=5.0,
    ):
        self.boards = ManifestDataset(manifest_path)
        self.canvas_size = canvas_size
        self.grid_size = grid_size
        self.blue_square_weight = blue_square_weight

    def __len__(self):
        return len(self.boards)

    def __getitem__(self, index):
        pixels, _board_label = self.boards[index]
        record = self.boards.records[index]
        labels = cell_blue_circle_labels(
            record,
            canvas_size=self.canvas_size,
            grid_size=self.grid_size,
        )
        weights = cell_loss_weights(
            record,
            canvas_size=self.canvas_size,
            grid_size=self.grid_size,
            blue_square_weight=self.blue_square_weight,
        )
        return (
            pixels,
            torch.tensor(labels, dtype=torch.float32),
            torch.tensor(weights, dtype=torch.float32),
        )


def _crop_metrics(logits, labels):
    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= 0.5).float()
    correct = (predictions == labels).float()
    positive = labels == 1
    negative = labels == 0
    predicted_positive = predictions == 1
    positive_recall = (
        float(correct[positive].mean()) if int(positive.sum()) else None
    )
    positive_precision = (
        float((labels[predicted_positive] == 1).float().mean())
        if int(predicted_positive.sum())
        else None
    )
    f1 = None
    if positive_recall is not None and positive_precision is not None:
        denom = positive_recall + positive_precision
        f1 = (
            2 * positive_recall * positive_precision / denom if denom > 0 else 0.0
        )
    return {
        "accuracy": float(correct.mean()),
        "positive_recall": positive_recall,
        "positive_precision": positive_precision,
        "positive_f1": f1,
        "negative_accuracy": (
            float(correct[negative].mean()) if int(negative.sum()) else None
        ),
        "n_positive": int(positive.sum()),
        "n_negative": int(negative.sum()),
    }


def _count_cell_labels(dataset):
    positives = 0
    negatives = 0
    for item in dataset:
        labels = item[1]
        positives += int(labels.sum().item())
        negatives += int((1.0 - labels).sum().item())
    return positives, negatives


def _selection_score(metrics):
    """Prefer detectors that find blue circles without collapsing to always-no."""
    if metrics["positive_f1"] is not None:
        return metrics["positive_f1"]
    return 0.0


def _evaluate_split(model, dataset, batch_size):
    model.eval()
    logits_all = []
    labels_all = []
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            pixels, labels = batch[0], batch[1]
            crops = extract_grid_crops(pixels, dataset.grid_size)
            logits = model(crops)
            logits_all.append(logits.reshape(-1))
            labels_all.append(labels.reshape(-1))
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)
    return _crop_metrics(logits, labels)


def train_crop_detector(config, data_dir, output_dir):
    torch.manual_seed(config["seeds"]["train"])
    random.seed(config["seeds"]["train"])
    torch.set_num_threads(1)

    model_config = config["model"]
    training_config = config["training"]
    grid_size = model_config.get("grid_size", GRID_SIZE)
    canvas_size = config["canvas_size"]
    model = CropBlueCircleDetector(hidden_size=model_config["hidden_size"])
    blue_square_weight = float(training_config.get("blue_square_weight", 5.0))
    train_data = CellLabeledBoardDataset(
        Path(data_dir) / "train" / "manifest.csv",
        canvas_size,
        grid_size,
        blue_square_weight=blue_square_weight,
    )
    validation_data = CellLabeledBoardDataset(
        Path(data_dir) / "validation" / "manifest.csv",
        canvas_size,
        grid_size,
        blue_square_weight=blue_square_weight,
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
    n_positive, n_negative = _count_cell_labels(train_data)
    # Rare blue-circle cells: weight positives by negatives/positives (~31x here).
    pos_weight_value = training_config.get("positive_class_weight")
    if pos_weight_value is None:
        pos_weight_value = n_negative / max(n_positive, 1)
    pos_weight = torch.tensor([float(pos_weight_value)], dtype=torch.float32)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    patience = training_config.get("early_stopping_patience", 30)
    best_score = float("-inf")
    best_epoch = 0
    best_state = None
    best_validation = None
    epochs_without_improvement = 0
    epoch_losses = []
    epoch_validations = []
    epochs_ran = 0

    for epoch in range(training_config["epochs"]):
        model.train()
        total_loss = 0.0
        seen = 0
        for pixels, labels, weights in loader:
            optimizer.zero_grad(set_to_none=True)
            crops = extract_grid_crops(pixels, grid_size)
            logits = model(crops)
            per_cell_loss = loss_function(logits, labels)
            loss = (per_cell_loss * weights).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * pixels.shape[0]
            seen += pixels.shape[0]
        train_loss = total_loss / seen
        epoch_losses.append(train_loss)
        validation = _evaluate_split(
            model, validation_data, training_config["batch_size"]
        )
        score = _selection_score(validation)
        epoch_validations.append(
            {"epoch": epoch + 1, "train_loss": train_loss, **validation}
        )
        epochs_ran = epoch + 1
        print(
            f"epoch {epoch + 1}/{training_config['epochs']} "
            f"train_loss={train_loss:.4f} "
            f"val_acc={validation['accuracy']:.4f} "
            f"val_pos_recall={validation['positive_recall']} "
            f"val_pos_f1={validation['positive_f1']}"
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            best_validation = validation
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(
                    f"early stopping at epoch {epoch + 1} "
                    f"(no positive-F1 improvement for {patience} epochs)"
                )
                break

    if best_state is None:
        raise RuntimeError("Crop-detector training produced no checkpoint")
    model.load_state_dict(best_state)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "crop_detector.pt"
    torch.save(
        {
            "architecture": "crop_blue_circle_detector",
            "state_dict": model.state_dict(),
            "hidden_size": model_config["hidden_size"],
            "grid_size": grid_size,
            "canvas_size": canvas_size,
            "best_epoch": best_epoch,
            "positive_class_weight": float(pos_weight_value),
            "blue_square_weight": blue_square_weight,
            "training_seed": config["seeds"]["train"],
        },
        checkpoint_path,
    )
    summary = {
        "architecture": "crop_blue_circle_detector",
        "epochs_planned": training_config["epochs"],
        "epochs_ran": epochs_ran,
        "best_epoch": best_epoch,
        "selection_metric": "positive_f1",
        "best_validation_positive_f1": best_score,
        "best_validation": best_validation,
        "train_positive_cells": n_positive,
        "train_negative_cells": n_negative,
        "positive_class_weight": float(pos_weight_value),
        "blue_square_weight": blue_square_weight,
        "epoch_losses": epoch_losses,
        "epoch_validations": epoch_validations,
        "interpretation": (
            "Supervised with per-cell blue-circle labels from the stimulus "
            "generator. Board-level presence is not used as the crop target. "
            "Loss uses positive class weighting so rare target cells are not "
            "ignored, and upweights blue-square hard negatives. Checkpoints "
            "are chosen by validation positive F1."
        ),
    }
    (output_dir / "crop_detector_training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"best epoch={best_epoch} "
        f"validation positive F1={best_score:.4f} "
        f"pos_weight={float(pos_weight_value):.2f}"
    )
    print(f"saved checkpoint: {checkpoint_path}")
    return checkpoint_path


def load_crop_detector(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = CropBlueCircleDetector(hidden_size=checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def evaluate_crop_detector(data_dir, checkpoint_path, output_dir, canvas_size=128):
    model, checkpoint = load_crop_detector(checkpoint_path)
    grid_size = checkpoint.get("grid_size", GRID_SIZE)
    test_data = CellLabeledBoardDataset(
        Path(data_dir) / "test" / "manifest.csv", canvas_size, grid_size
    )
    metrics = _evaluate_split(model, test_data, batch_size=32)
    summary = {
        "split": "test",
        "architecture": "crop_blue_circle_detector",
        "overall": metrics,
        "interpretation": (
            "Held-out per-cell accuracy for 'does this crop contain a blue circle?', "
            "including empty cells, blue squares, and orange circles as negatives."
        ),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "crop_detector_test_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"saved: {path}")
    return summary
