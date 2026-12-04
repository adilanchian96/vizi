"""Seeded generation of simple visual-search stimuli."""

import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


CONDITIONS = ("feature", "conjunction")
SET_SIZES = (4, 8, 12, 16)
GRID_SIZE = 4
TARGET_COLOR = (40, 105, 230)
DISTRACTOR_COLOR = (245, 145, 35)
BACKGROUND_COLOR = (255, 255, 255)
OBJECT_RADIUS = 8
MANIFEST_FIELDS = (
    "filename",
    "split",
    "seed",
    "trial_index",
    "condition",
    "set_size",
    "target_present",
    "target_x",
    "target_y",
    "items_json",
)


def _grid_centers(canvas_size):
    cell_size = canvas_size / GRID_SIZE
    return [
        (round((column + 0.5) * cell_size), round((row + 0.5) * cell_size))
        for row in range(GRID_SIZE)
        for column in range(GRID_SIZE)
    ]


def grid_cell_index(x, y, canvas_size=128, grid_size=GRID_SIZE):
    """Map a canvas coordinate to a flat 4×4 cell index (row-major)."""
    if x is None or y is None:
        return None
    cell_size = canvas_size / grid_size
    column = min(grid_size - 1, max(0, int(x // cell_size)))
    row = min(grid_size - 1, max(0, int(y // cell_size)))
    return row * grid_size + column


def make_trial(condition, set_size, target_present, rng, canvas_size=128):
    """Return one rendered trial and its complete ground-truth record."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown search condition: {condition}")
    if set_size not in SET_SIZES:
        raise ValueError(f"Set size must be one of {SET_SIZES}")
    if canvas_size < 4 * OBJECT_RADIUS:
        raise ValueError("Canvas is too small for the fixed 4x4 grid and objects")

    occupied = rng.sample(_grid_centers(canvas_size), set_size)
    target_location = rng.randrange(set_size) if target_present else None
    distractors = ["orange_circle"] * (set_size - int(target_present))
    if condition == "conjunction" and distractors:
        for index in range(len(distractors)):
            distractors[index] = rng.choice(("orange_circle", "blue_square"))
        rng.shuffle(distractors)

    image = Image.new("RGB", (canvas_size, canvas_size), BACKGROUND_COLOR)
    draw = ImageDraw.Draw(image)
    items = []
    distractor_index = 0
    for index, (x, y) in enumerate(occupied):
        is_target = index == target_location
        if is_target:
            shape, color = "circle", TARGET_COLOR
        else:
            distractor = distractors[distractor_index]
            distractor_index += 1
            shape = "square" if distractor == "blue_square" else "circle"
            color = TARGET_COLOR if distractor == "blue_square" else DISTRACTOR_COLOR

        bounds = (
            x - OBJECT_RADIUS,
            y - OBJECT_RADIUS,
            x + OBJECT_RADIUS,
            y + OBJECT_RADIUS,
        )
        if shape == "circle":
            draw.ellipse(bounds, fill=color)
        else:
            draw.rectangle(bounds, fill=color)
        items.append(
            {
                "x": x,
                "y": y,
                "shape": shape,
                "color": "blue" if color == TARGET_COLOR else "orange",
                "is_target": is_target,
            }
        )

    target_x, target_y = occupied[target_location] if target_present else (None, None)
    record = {
        "target_present": int(bool(target_present)),
        "target_x": target_x,
        "target_y": target_y,
        "items": items,
    }
    return image, record


def generate_split(output_dir, split, seed, trials_per_cell=40, canvas_size=128):
    """Generate a balanced split and write PNGs plus its ground-truth CSV."""
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown data split: {split}")
    if trials_per_cell < 2 or trials_per_cell % 2:
        raise ValueError("trials_per_cell must be a positive even number")

    split_dir = Path(output_dir) / split
    image_dir = split_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    records = []
    trial_index = 0
    for condition in CONDITIONS:
        for set_size in SET_SIZES:
            presences = [True] * (trials_per_cell // 2) + [False] * (
                trials_per_cell // 2
            )
            rng.shuffle(presences)
            for target_present in presences:
                image, truth = make_trial(
                    condition, set_size, target_present, rng, canvas_size
                )
                filename = f"{trial_index:05d}.png"
                image.save(image_dir / filename, format="PNG")
                records.append(
                    {
                        "filename": f"images/{filename}",
                        "split": split,
                        "seed": seed,
                        "trial_index": trial_index,
                        "condition": condition,
                        "set_size": set_size,
                        "target_present": truth["target_present"],
                        "target_x": truth["target_x"],
                        "target_y": truth["target_y"],
                        "items_json": json.dumps(truth["items"], separators=(",", ":")),
                    }
                )
                trial_index += 1

    with (split_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    return split_dir / "manifest.csv"


def generate_dataset(output_dir, seeds, trials_per_cell=40, canvas_size=128):
    """Generate independent train, validation, and test datasets."""
    if set(seeds) != {"train", "validation", "test"}:
        raise ValueError("seeds must define train, validation, and test")
    if len(set(seeds.values())) != 3:
        raise ValueError("Train, validation, and test seeds must be distinct")
    return {
        split: generate_split(
            output_dir, split, seeds[split], trials_per_cell, canvas_size
        )
        for split in ("train", "validation", "test")
    }


def save_sample_grid(path, seed=8675309, canvas_size=128):
    """Save a labeled example grid across conditions, set sizes, and presence."""
    label_height = 22
    cell_width = canvas_size
    cell_height = canvas_size + label_height
    grid = Image.new(
        "RGB",
        (len(SET_SIZES) * cell_width, 4 * cell_height),
        (238, 240, 244),
    )
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default()
    rng = random.Random(seed)
    row = 0
    for condition in CONDITIONS:
        for target_present in (True, False):
            column = 0
            for set_size in SET_SIZES:
                image, _ = make_trial(
                    condition, set_size, target_present, rng, canvas_size
                )
                left = column * cell_width
                top = row * cell_height
                grid.paste(image, (left, top + label_height))
                condition_label = "feature" if condition == "feature" else "conj"
                presence_label = "yes" if target_present else "no"
                label = f"{condition_label} n={set_size} {presence_label}"
                draw.text((left + 3, top + 5), label, fill=(20, 20, 20), font=font)
                column += 1
            row += 1
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    grid.save(path, format="PNG")
