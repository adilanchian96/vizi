"""Diagnostic controls that isolate crop recognition from look policy."""

import csv
import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import nn

from .data import ManifestDataset
from .model import ActiveVisualSearch, load_trained_model
from .stimuli import (
    BACKGROUND_COLOR,
    DISTRACTOR_COLOR,
    OBJECT_RADIUS,
    TARGET_COLOR,
    grid_cell_index,
)


CROP_CLASSES = ("blue_circle", "blue_square", "orange_circle")


def _draw_object_crop(shape, color, cell_size):
    image = Image.new("RGB", (cell_size, cell_size), BACKGROUND_COLOR)
    draw = ImageDraw.Draw(image)
    center = cell_size / 2
    bounds = (
        center - OBJECT_RADIUS,
        center - OBJECT_RADIUS,
        center + OBJECT_RADIUS,
        center + OBJECT_RADIUS,
    )
    if shape == "circle":
        draw.ellipse(bounds, fill=color)
    else:
        draw.rectangle(bounds, fill=color)
    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return (
        pixels.reshape(cell_size, cell_size, 3).permute(2, 0, 1).float().div_(255.0)
    )


def _synthetic_crops(samples_per_class, cell_size, seed):
    rng = random.Random(seed)
    crops = []
    labels = []
    class_specs = (
        ("circle", TARGET_COLOR),
        ("square", TARGET_COLOR),
        ("circle", DISTRACTOR_COLOR),
    )
    for class_index, (shape, color) in enumerate(class_specs):
        for _ in range(samples_per_class):
            crop = _draw_object_crop(shape, color, cell_size)
            if rng.random() < 0.5:
                crop = torch.flip(crop, dims=(-1,))
            crops.append(crop)
            labels.append(class_index)
    return torch.stack(crops), torch.tensor(labels, dtype=torch.long)


def diagnose_crop_recognition(
    checkpoint_path,
    output_dir,
    canvas_size=128,
    samples_per_class=64,
    seed=0,
):
    """Control 1: can the crop pathway separate target-like crops?"""
    model, _, architecture = load_trained_model(checkpoint_path)
    if architecture != "active_search":
        raise ValueError("Crop recognition control requires an active_search checkpoint")
    if not isinstance(model, ActiveVisualSearch):
        raise ValueError("Expected ActiveVisualSearch weights")

    cell_size = canvas_size // model.grid_size
    crops, labels = _synthetic_crops(samples_per_class, cell_size, seed)
    with torch.no_grad():
        features = torch.relu(model.crop_projection(model.crop_encoder(crops)))
        state = features.new_zeros(features.shape)
        state = model.recurrent(features, state)
        presence = torch.sigmoid(model.presence_head(state).squeeze(-1))

    presence_by_class = {}
    for class_index, name in enumerate(CROP_CLASSES):
        values = presence[labels == class_index]
        presence_by_class[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(unbiased=False)),
        }

    probe = nn.Linear(features.shape[-1], len(CROP_CLASSES))
    optimizer = torch.optim.Adam(probe.parameters(), lr=0.05)
    loss_function = nn.CrossEntropyLoss()
    for _ in range(200):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(probe(features.detach()), labels)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        predictions = probe(features).argmax(dim=-1)
    confusion = {
        name: {
            other: int(((labels == class_index) & (predictions == other_index)).sum())
            for other_index, other in enumerate(CROP_CLASSES)
        }
        for class_index, name in enumerate(CROP_CLASSES)
    }
    accuracy = float((predictions == labels).float().mean())
    target_vs_rest = float(
        (
            ((labels == 0) & (predictions == 0))
            | ((labels != 0) & (predictions != 0))
        )
        .float()
        .mean()
    )

    summary = {
        "control": "crop_recognition",
        "samples_per_class": samples_per_class,
        "presence_after_single_crop": presence_by_class,
        "linear_probe_accuracy": accuracy,
        "linear_probe_target_vs_rest_accuracy": target_vs_rest,
        "linear_probe_confusion": confusion,
        "interpretation": (
            "Presence scores come from one GRU update on a sharp crop starting "
            "from a zero state (policy bypassed). The linear probe asks whether "
            "crop features separate blue circles, blue squares, and orange circles. "
            "If either check fails, the detector—not the look policy—is the bottleneck."
        ),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "crop_recognition.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"saved: {path}")
    return summary


def _random_cells_without_replacement(max_steps, cell_count, rng):
    order = list(range(cell_count))
    rng.shuffle(order)
    return order[:max_steps]


def diagnose_evidence_integration(
    checkpoint_path,
    data_dir,
    output_dir,
    canvas_size=128,
    seed=0,
):
    """Control 2: does presence rise when a forced random tour hits the target?"""
    model, _, architecture = load_trained_model(checkpoint_path)
    if architecture != "active_search":
        raise ValueError("Evidence control requires an active_search checkpoint")

    test_data = ManifestDataset(Path(data_dir) / "test" / "manifest.csv")
    rng = random.Random(seed)
    present_deltas = []
    stayed_high_after_later_distractors = []
    rows = []

    with torch.no_grad():
        for index, (pixels, label) in enumerate(test_data):
            record = test_data.records[index]
            truth = int(label.item())
            cells = _random_cells_without_replacement(
                model.max_steps, model.cell_count, rng
            )
            logits, _ = model.forward_with_cells(
                pixels.unsqueeze(0),
                torch.tensor([cells], dtype=torch.long),
            )
            probabilities = torch.sigmoid(logits)[0].tolist()
            target_cell = None
            if truth and record["target_x"] not in ("", None):
                target_cell = grid_cell_index(
                    float(record["target_x"]),
                    float(record["target_y"]),
                    canvas_size=canvas_size,
                )
            first_target_look = None
            if target_cell is not None:
                for step, cell in enumerate(cells, start=1):
                    if cell == target_cell:
                        first_target_look = step
                        break
            delta = None
            stayed_high = None
            if first_target_look is not None:
                before = (
                    probabilities[first_target_look - 2]
                    if first_target_look > 1
                    else 0.5
                )
                after = probabilities[first_target_look - 1]
                delta = after - before
                present_deltas.append(delta)
                later = probabilities[first_target_look:]
                stayed_high = bool(later) and min(later) >= 0.5
                stayed_high_after_later_distractors.append(int(stayed_high))
            rows.append(
                {
                    "condition": record["condition"],
                    "set_size": int(record["set_size"]),
                    "target_present": truth,
                    "look_cells_json": json.dumps(cells, separators=(",", ":")),
                    "presence_probabilities_json": json.dumps(
                        probabilities, separators=(",", ":")
                    ),
                    "first_target_look": (
                        first_target_look if first_target_look is not None else ""
                    ),
                    "presence_delta_at_target": (
                        delta if delta is not None else ""
                    ),
                    "stayed_high_after_target": (
                        int(stayed_high) if stayed_high is not None else ""
                    ),
                }
            )

    summary = {
        "control": "evidence_integration",
        "look_policy": "random_without_replacement",
        "trials": len(rows),
        "present_trials_with_target_look": len(present_deltas),
        "mean_presence_delta_at_target": (
            sum(present_deltas) / len(present_deltas) if present_deltas else None
        ),
        "fraction_stayed_high_after_later_distractors": (
            sum(stayed_high_after_later_distractors)
            / len(stayed_high_after_later_distractors)
            if stayed_high_after_later_distractors
            else None
        ),
        "interpretation": (
            "Policy is bypassed: each trial gets a random sequence of distinct "
            "cells. On target-present trials that hit the target cell, we measure "
            "whether presence rises at that look and whether it stays >= 0.5 after "
            "later distractor crops. If both hold, crop evidence can accumulate and "
            "the location policy is the remaining bottleneck."
        ),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_path = output_dir / "evidence_integration_trials.csv"
    fieldnames = list(rows[0])
    with trials_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    summary_path = output_dir / "evidence_integration.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"saved: {summary_path}")
    return summary


def random_look_cells(batch_size, max_steps, cell_count, generator):
    """Sample look sequences without replacement for a random-search baseline."""
    sequences = []
    for _ in range(batch_size):
        perm = torch.randperm(cell_count, generator=generator)[:max_steps]
        sequences.append(perm)
    return torch.stack(sequences, dim=0)
