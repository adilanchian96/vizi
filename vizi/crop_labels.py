"""Per-cell blue-circle labels derived from stimulus ground truth."""

import json

from .stimuli import GRID_SIZE, grid_cell_index


def cell_blue_circle_labels(record, canvas_size=128, grid_size=GRID_SIZE):
    """Return length-16 labels: 1 iff that grid cell contains the blue-circle target."""
    labels = [0] * (grid_size * grid_size)
    items = json.loads(record["items_json"])
    for item in items:
        if not item.get("is_target"):
            continue
        cell = grid_cell_index(
            item["x"], item["y"], canvas_size=canvas_size, grid_size=grid_size
        )
        if cell is None:
            raise ValueError("Target item is missing coordinates")
        labels[cell] = 1
    if int(record["target_present"]) == 1 and sum(labels) != 1:
        raise ValueError("Target-present trial must mark exactly one blue-circle cell")
    if int(record["target_present"]) == 0 and sum(labels) != 0:
        raise ValueError("Target-absent trial must not mark a blue-circle cell")
    return labels


def cell_loss_weights(
    record,
    canvas_size=128,
    grid_size=GRID_SIZE,
    blue_square_weight=5.0,
):
    """Upweight blue-square cells so the crop head learns not to call them targets."""
    weights = [1.0] * (grid_size * grid_size)
    items = json.loads(record["items_json"])
    for item in items:
        if item.get("is_target"):
            continue
        if item.get("color") == "blue" and item.get("shape") == "square":
            cell = grid_cell_index(
                item["x"], item["y"], canvas_size=canvas_size, grid_size=grid_size
            )
            if cell is not None:
                weights[cell] = blue_square_weight
    return weights
