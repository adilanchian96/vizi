"""Max-evidence baseline and GRU comparison on identical crop tours."""

import csv
import json
import random
from pathlib import Path

import torch

from .crop_detector import load_crop_detector
from .data import ManifestDataset
from .model import extract_grid_crops, load_trained_model
from .stimuli import GRID_SIZE, grid_cell_index


def _tour_order(cell_count, rng):
    order = list(range(cell_count))
    rng.shuffle(order)
    return order


def _choose_threshold(score_rows, labels, candidates=None):
    """Pick a validation threshold that favors accuracy, then fewer false alarms."""
    if candidates is None:
        values = sorted(
            {score for row in score_rows for score in row}
            | {0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95}
        )
        candidates = [value for value in values if 0.5 <= value <= 1.0]
        if not candidates:
            candidates = [0.5]
    best = None
    for threshold in candidates:
        correct = 0
        false_alarms = 0
        misses = 0
        for row, label in zip(score_rows, labels):
            running_max = 0.0
            prediction = 0
            for score in row:
                running_max = max(running_max, score)
                if running_max >= threshold:
                    prediction = 1
                    break
            correct += int(prediction == label)
            if label == 0 and prediction == 1:
                false_alarms += 1
            if label == 1 and prediction == 0:
                misses += 1
        accuracy = correct / len(labels) if labels else 0.0
        # Prefer high accuracy, then fewer FAs, then fewer misses, then higher threshold.
        item = (accuracy, -false_alarms, -misses, threshold, threshold)
        if best is None or item > best:
            best = item
    return best[4]


def _running_max_trace(scores):
    """Full-tour running max; used for diagnostics even if decisions stop early."""
    running_max = 0.0
    trace = []
    for score in scores:
        running_max = max(running_max, score)
        trace.append(running_max)
    return trace


def _max_evidence_decision(scores, threshold):
    running_trace = _running_max_trace(scores)
    for step, running_max in enumerate(running_trace, start=1):
        if running_max >= threshold:
            return {
                "prediction": 1,
                "step": step,
                "timeout": False,
                "status": "found_target_evidence",
                "running_max_trace": running_trace[:step],
                "full_running_max_trace": running_trace,
            }
    return {
        "prediction": 0,
        "step": len(scores),
        "timeout": False,
        "status": "searched_all_absent",
        "running_max_trace": running_trace,
        "full_running_max_trace": running_trace,
    }


def evaluate_max_evidence_baseline(
    data_dir,
    crop_checkpoint,
    output_dir,
    canvas_size=128,
    seed=0,
    threshold=None,
):
    """Random full-grid tours with a remember-the-strongest-target-evidence rule."""
    detector, crop_meta = load_crop_detector(crop_checkpoint)
    grid_size = crop_meta.get("grid_size", GRID_SIZE)
    cell_count = grid_size * grid_size
    validation = ManifestDataset(Path(data_dir) / "validation" / "manifest.csv")
    test_data = ManifestDataset(Path(data_dir) / "test" / "manifest.csv")

    def _tour_scores(dataset, rng):
        rows = []
        labels = []
        with torch.no_grad():
            for index, (pixels, label) in enumerate(dataset):
                order = _tour_order(cell_count, rng)
                crops = extract_grid_crops(pixels.unsqueeze(0), grid_size)[0]
                ordered = crops[order]
                scores = torch.sigmoid(detector(ordered)).tolist()
                rows.append(
                    {
                        "record": dataset.records[index],
                        "label": int(label.item()),
                        "order": order,
                        "scores": scores,
                    }
                )
                labels.append(int(label.item()))
        return rows, labels

    val_rng = random.Random(seed)
    val_rows, val_labels = _tour_scores(validation, val_rng)
    if threshold is None:
        threshold = _choose_threshold(
            [row["scores"] for row in val_rows], val_labels
        )

    test_rng = random.Random(seed + 1)
    test_rows, _ = _tour_scores(test_data, test_rng)
    result_rows = []
    deltas = []
    stayed_high = []
    for row in test_rows:
        decision = _max_evidence_decision(row["scores"], threshold)
        record = row["record"]
        truth = row["label"]
        target_cell = None
        if truth:
            target_cell = grid_cell_index(
                float(record["target_x"]),
                float(record["target_y"]),
                canvas_size=canvas_size,
                grid_size=grid_size,
            )
        first_target_look = None
        if target_cell is not None:
            for step, cell in enumerate(row["order"], start=1):
                if cell == target_cell:
                    first_target_look = step
                    break
        delta = ""
        stayed = ""
        full_trace = decision["full_running_max_trace"]
        if first_target_look is not None:
            before = (
                full_trace[first_target_look - 2] if first_target_look > 1 else 0.0
            )
            after = full_trace[first_target_look - 1]
            delta = after - before
            deltas.append(delta)
            later = full_trace[first_target_look - 1 :]
            stayed = int(bool(later) and min(later) >= threshold)
            stayed_high.append(stayed)
        result_rows.append(
            {
                "condition": record["condition"],
                "set_size": int(record["set_size"]),
                "target_present": truth,
                "prediction": decision["prediction"],
                "correctness": int(decision["prediction"] == truth),
                "steps_to_decision": decision["step"],
                "decision_status": decision["status"],
                "look_cells_json": json.dumps(row["order"], separators=(",", ":")),
                "crop_scores_json": json.dumps(row["scores"], separators=(",", ":")),
                "running_max_json": json.dumps(full_trace, separators=(",", ":")),
                "first_target_look": (
                    first_target_look if first_target_look is not None else ""
                ),
                "presence_delta_at_target": delta,
                "stayed_high_after_target": stayed,
            }
        )

    accuracy = sum(row["correctness"] for row in result_rows) / len(result_rows)
    present = [row for row in result_rows if row["target_present"] == 1]
    absent = [row for row in result_rows if row["target_present"] == 0]
    summary = {
        "method": "max_evidence_random_tour",
        "threshold": threshold,
        "trials": len(result_rows),
        "accuracy": accuracy,
        "misses": sum(row["prediction"] == 0 for row in present),
        "false_alarms": sum(row["prediction"] == 1 for row in absent),
        "mean_steps_present": (
            sum(row["steps_to_decision"] for row in present) / len(present)
            if present
            else None
        ),
        "mean_steps_absent": (
            sum(row["steps_to_decision"] for row in absent) / len(absent)
            if absent
            else None
        ),
        "present_trials_with_target_look": len(deltas),
        "mean_presence_delta_at_target": (
            sum(deltas) / len(deltas) if deltas else None
        ),
        "fraction_stayed_high_after_later_distractors": (
            sum(stayed_high) / len(stayed_high) if stayed_high else None
        ),
        "interpretation": (
            "Each trial tours all 16 cells in random order without replacement. "
            "The running score is the strongest blue-circle crop evidence so far. "
            "Present is declared when that max crosses the threshold; absent is "
            "declared only after the full tour if it never does. Early "
            "'not found yet' is therefore distinct from 'searched everywhere, absent'."
        ),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_path = output_dir / "max_evidence_trials.csv"
    with trials_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)
    summary_path = output_dir / "max_evidence_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"saved: {summary_path}")
    return summary


def compare_gru_to_max_evidence(
    data_dir,
    crop_checkpoint,
    active_checkpoint,
    output_dir,
    canvas_size=128,
    seed=0,
    threshold=None,
):
    """Run GRU presence and max-evidence on the same random crop sequences."""
    detector, crop_meta = load_crop_detector(crop_checkpoint)
    active_model, active_threshold, architecture = load_trained_model(active_checkpoint)
    if architecture != "active_search":
        raise ValueError("GRU comparison requires an active_search checkpoint")
    grid_size = crop_meta.get("grid_size", GRID_SIZE)
    cell_count = grid_size * grid_size
    test_data = ManifestDataset(Path(data_dir) / "test" / "manifest.csv")
    validation = ManifestDataset(Path(data_dir) / "validation" / "manifest.csv")

    def collect(dataset, rng):
        collected = []
        with torch.no_grad():
            for index, (pixels, label) in enumerate(dataset):
                order = _tour_order(cell_count, rng)
                crops = extract_grid_crops(pixels.unsqueeze(0), grid_size)
                crop_scores = torch.sigmoid(detector(crops[0, order])).tolist()
                cells = torch.tensor([order], dtype=torch.long)
                gru_logits, _ = active_model.forward_with_cells(
                    pixels.unsqueeze(0), cells
                )
                gru_scores = torch.sigmoid(gru_logits)[0].tolist()
                collected.append(
                    {
                        "record": dataset.records[index],
                        "label": int(label.item()),
                        "order": order,
                        "crop_scores": crop_scores,
                        "gru_scores": gru_scores,
                    }
                )
        return collected

    if threshold is None:
        val_rows = collect(validation, random.Random(seed))
        threshold = _choose_threshold(
            [row["crop_scores"] for row in val_rows],
            [row["label"] for row in val_rows],
        )

    test_rows = collect(test_data, random.Random(seed + 1))
    comparison_rows = []
    for row in test_rows:
        max_decision = _max_evidence_decision(row["crop_scores"], threshold)
        # GRU: use final score after the full shared tour (forced comparison).
        gru_final = int(row["gru_scores"][-1] >= 0.5)
        gru_running = []
        running = 0.0
        # Also score GRU with a max-of-presence rule on the same sequence for fairness.
        for score in row["gru_scores"]:
            running = max(running, score)
            gru_running.append(running)
        gru_max_decision = _max_evidence_decision(row["gru_scores"], active_threshold)
        comparison_rows.append(
            {
                "condition": row["record"]["condition"],
                "set_size": int(row["record"]["set_size"]),
                "target_present": row["label"],
                "look_cells_json": json.dumps(row["order"], separators=(",", ":")),
                "max_evidence_prediction": max_decision["prediction"],
                "max_evidence_correctness": int(
                    max_decision["prediction"] == row["label"]
                ),
                "max_evidence_steps": max_decision["step"],
                "gru_final_prediction": gru_final,
                "gru_final_correctness": int(gru_final == row["label"]),
                "gru_max_prediction": gru_max_decision["prediction"],
                "gru_max_correctness": int(
                    gru_max_decision["prediction"] == row["label"]
                ),
                "crop_scores_json": json.dumps(
                    row["crop_scores"], separators=(",", ":")
                ),
                "gru_scores_json": json.dumps(row["gru_scores"], separators=(",", ":")),
            }
        )

    def _acc(key):
        return sum(row[key] for row in comparison_rows) / len(comparison_rows)

    summary = {
        "method": "identical_tour_comparison",
        "max_evidence_threshold": threshold,
        "active_threshold": active_threshold,
        "trials": len(comparison_rows),
        "max_evidence_accuracy": _acc("max_evidence_correctness"),
        "gru_final_accuracy": _acc("gru_final_correctness"),
        "gru_max_rule_accuracy": _acc("gru_max_correctness"),
        "interpretation": (
            "Both methods see the same random without-replacement crop sequence. "
            "Max-evidence uses the crop blue-circle head and remembers the strongest "
            "score. GRU final uses the active-search presence probability after the "
            "last look. GRU max-rule applies the same remember-the-max rule to GRU "
            "presence scores for a matched comparison."
        ),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_path = output_dir / "evidence_comparison_trials.csv"
    with trials_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)
    summary_path = output_dir / "evidence_comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"saved: {summary_path}")
    return summary
