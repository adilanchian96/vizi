"""Training and validation for recurrent and active-search models."""

import copy
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import ManifestDataset
from .model import build_model
from .stopping import choose_validation_threshold


def _presence_logits(model, pixels):
    outputs = model(pixels)
    if isinstance(outputs, tuple):
        return outputs[0]
    return outputs


def _location_entropy(location_logits):
    """Mean entropy of the look policy over batch and steps."""
    probabilities = F.softmax(location_logits, dim=-1)
    log_probabilities = torch.log(probabilities.clamp_min(1e-8))
    return -(probabilities * log_probabilities).sum(dim=-1).mean()


def _budget_accuracies(probability_rows, labels, conditions, condition_name):
    """Accuracy after exactly k steps/looks on one search condition."""
    matched = [
        (probabilities, label)
        for probabilities, label, condition in zip(
            probability_rows, labels, conditions
        )
        if condition == condition_name
    ]
    if not matched:
        return {}
    max_steps = len(matched[0][0])
    accuracies = {}
    for budget in range(1, max_steps + 1):
        correct = sum(
            int(probabilities[budget - 1] >= 0.5) == int(label)
            for probabilities, label in matched
        )
        accuracies[f"k{budget}"] = correct / len(matched)
    return accuracies


def _mean_budget_accuracy(budget_accuracies):
    if not budget_accuracies:
        return None
    return sum(budget_accuracies.values()) / len(budget_accuracies)


def _run_validation(model, validation_data, batch_size, loss_function):
    """Score validation loss and conjunction accuracy at each step/look budget."""
    model.eval()
    probability_rows = []
    labels = []
    conditions = []
    total_loss = 0.0
    seen = 0
    loader = DataLoader(validation_data, batch_size=batch_size, shuffle=False)
    index = 0
    with torch.no_grad():
        for pixels, batch_labels in loader:
            logits = _presence_logits(model, pixels)
            targets = batch_labels[:, None].expand_as(logits)
            loss = loss_function(logits, targets)
            total_loss += loss.item() * pixels.shape[0]
            seen += pixels.shape[0]
            probabilities = torch.sigmoid(logits)
            for row, label in zip(probabilities.tolist(), batch_labels.tolist()):
                probability_rows.append(row)
                labels.append(int(label))
                conditions.append(validation_data.records[index]["condition"])
                index += 1

    conjunction = _budget_accuracies(
        probability_rows, labels, conditions, "conjunction"
    )
    feature = _budget_accuracies(probability_rows, labels, conditions, "feature")
    return {
        "validation_loss": total_loss / seen if seen else None,
        "conjunction_budget_accuracy": conjunction,
        "feature_budget_accuracy": feature,
        "conjunction_budget_mean": _mean_budget_accuracy(conjunction),
        "feature_budget_mean": _mean_budget_accuracy(feature),
        "probability_rows": probability_rows,
        "labels": labels,
    }


def _checkpoint_payload(model, model_config, architecture, threshold, training_seed, best_epoch):
    checkpoint = {
        "architecture": architecture,
        "state_dict": model.state_dict(),
        "hidden_size": model_config["hidden_size"],
        "max_steps": model_config["max_steps"],
        "threshold": threshold,
        "training_seed": training_seed,
        "best_epoch": best_epoch,
    }
    if architecture == "active_search":
        checkpoint["grid_size"] = model_config.get("grid_size", 4)
        checkpoint["gumbel_temperature"] = model_config.get(
            "gumbel_temperature", 2.0
        )
        checkpoint["preview_size"] = model_config.get("preview_size", 16)
    return checkpoint


def train_model(config, data_dir, output_dir):
    torch.manual_seed(config["seeds"]["train"])
    random.seed(config["seeds"]["train"])
    torch.set_num_threads(1)

    model_config = config["model"]
    training_config = config["training"]
    architecture = model_config.get("architecture", "recurrent")
    patience = training_config.get("early_stopping_patience", 30)
    location_entropy_coef = float(training_config.get("location_entropy_coef", 0.0))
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
    epoch_validations = []
    best_score = float("-inf")
    best_epoch = 0
    best_state = None
    best_validation = None
    epochs_without_improvement = 0
    epochs_planned = training_config["epochs"]
    epochs_ran = 0

    for epoch in range(epochs_planned):
        model.train()
        total_loss = 0.0
        seen = 0
        for pixels, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(pixels)
            if isinstance(outputs, tuple):
                step_logits = outputs[0]
                location_logits = outputs[2] if len(outputs) > 2 else None
            else:
                step_logits = outputs
                location_logits = None
            targets = labels[:, None].expand_as(step_logits)
            loss = loss_function(step_logits, targets)
            if (
                architecture == "active_search"
                and location_entropy_coef > 0
                and location_logits is not None
            ):
                # Encourage trying different cells; does not reward look count.
                loss = loss - location_entropy_coef * _location_entropy(
                    location_logits
                )
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * pixels.shape[0]
            seen += pixels.shape[0]
        train_loss = total_loss / seen
        epoch_losses.append(train_loss)

        validation = _run_validation(
            model,
            validation_data,
            training_config["batch_size"],
            loss_function,
        )
        score = validation["conjunction_budget_mean"]
        if score is None:
            score = -validation["validation_loss"]
        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": validation["validation_loss"],
            "conjunction_budget_mean": validation["conjunction_budget_mean"],
            "conjunction_budget_accuracy": validation["conjunction_budget_accuracy"],
            "feature_budget_mean": validation["feature_budget_mean"],
            "feature_budget_accuracy": validation["feature_budget_accuracy"],
        }
        epoch_validations.append(epoch_record)
        epochs_ran = epoch + 1

        conjunction = validation["conjunction_budget_accuracy"]
        conjunction_k1 = conjunction.get("k1")
        conjunction_k2 = conjunction.get("k2")
        print(
            f"epoch {epoch + 1}/{epochs_planned} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={validation['validation_loss']:.4f} "
            f"conj_budget_mean={validation['conjunction_budget_mean']:.4f}"
            + (
                f" conj@k1={conjunction_k1:.4f}"
                if conjunction_k1 is not None
                else ""
            )
            + (
                f" conj@k2={conjunction_k2:.4f}"
                if conjunction_k2 is not None
                else ""
            )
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
                    f"(no conjunction-budget improvement for {patience} epochs)"
                )
                break

    if best_state is None:
        raise RuntimeError("Training produced no checkpoint")

    model.load_state_dict(best_state)
    threshold = choose_validation_threshold(
        best_validation["probability_rows"],
        best_validation["labels"],
        training_config["minimum_validation_accuracy"],
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "model.pt"
    torch.save(
        _checkpoint_payload(
            model,
            model_config,
            architecture,
            threshold,
            config["seeds"]["train"],
            best_epoch,
        ),
        checkpoint_path,
    )
    summary = {
        "architecture": architecture,
        "epochs_planned": epochs_planned,
        "epochs_ran": epochs_ran,
        "best_epoch": best_epoch,
        "early_stopping_patience": patience,
        "location_entropy_coef": location_entropy_coef,
        "selection_metric": "conjunction_budget_mean",
        "best_conjunction_budget_mean": best_validation["conjunction_budget_mean"],
        "best_conjunction_budget_accuracy": best_validation[
            "conjunction_budget_accuracy"
        ],
        "best_feature_budget_accuracy": best_validation["feature_budget_accuracy"],
        "training_trials": len(train_data),
        "validation_trials": len(validation_data),
        "epoch_losses": epoch_losses,
        "epoch_validations": epoch_validations,
        "validation_threshold": threshold,
        "threshold_selection_minimum_accuracy": training_config[
            "minimum_validation_accuracy"
        ],
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"best epoch={best_epoch} "
        f"conjunction_budget_mean={best_validation['conjunction_budget_mean']:.4f}"
    )
    print(f"validation confidence threshold={threshold:.4f}")
    print(f"saved checkpoint: {checkpoint_path}")
    return checkpoint_path
