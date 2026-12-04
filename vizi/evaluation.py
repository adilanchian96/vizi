"""Held-out trial evaluation for recurrent and active-search models."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .controls import random_look_cells
from .data import ManifestDataset
from .model import load_trained_model
from .stopping import apply_stopping_rule
from .stimuli import CONDITIONS, SET_SIZES, grid_cell_index


BASELINE_RESULT_FIELDS = (
    "condition",
    "set_size",
    "target_present",
    "prediction",
    "correctness",
    "steps_to_decision",
    "timeout",
    "forced_choice_prediction",
    "forced_choice_correctness",
)

ACTIVE_RESULT_FIELDS = BASELINE_RESULT_FIELDS + (
    "total_looks",
    "unique_cells",
    "look_cells_json",
    "presence_probabilities_json",
    "first_target_look",
    "looked_at_target_before_decision",
    "miss_kind",
)


def _summary(rows):
    decisions = [row for row in rows if not row["timeout"]]
    correct = sum(row["correctness"] == 1 for row in decisions)
    present_decisions = [row for row in decisions if row["target_present"] == 1]
    absent_decisions = [row for row in decisions if row["target_present"] == 0]
    misses = [row for row in present_decisions if row["prediction"] == 0]
    summary = {
        "trials": len(rows),
        "decisions": len(decisions),
        "accuracy": correct / len(decisions) if decisions else None,
        "misses": len(misses),
        "false_alarms": sum(row["prediction"] == 1 for row in absent_decisions),
        "timeouts": len(rows) - len(decisions),
        "timeout_rate": (len(rows) - len(decisions)) / len(rows) if rows else None,
        "forced_choice_accuracy": (
            sum(row["forced_choice_correctness"] == 1 for row in rows) / len(rows)
            if rows
            else None
        ),
    }
    if rows and "miss_kind" in rows[0]:
        summary["misses_never_looked_at_target"] = sum(
            row["miss_kind"] == "never_looked_at_target" for row in misses
        )
        summary["misses_looked_at_target"] = sum(
            row["miss_kind"] == "looked_at_target" for row in misses
        )
        decided_looks = [
            row["total_looks"]
            for row in decisions
            if row.get("total_looks") not in ("", None)
        ]
        summary["mean_looks_decided"] = (
            sum(decided_looks) / len(decided_looks) if decided_looks else None
        )
    return summary


def _budget_accuracy(rows, budget):
    correct = 0
    for row in rows:
        probabilities = json.loads(row["presence_probabilities_json"])
        prediction = int(probabilities[budget - 1] >= 0.5)
        correct += int(prediction == row["target_present"])
    return correct / len(rows) if rows else None


def _plot_decision_steps(rows, path, ylabel, title):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, condition in zip(axes, CONDITIONS):
        for target_present, label, marker in (
            (1, "Target present", "o"),
            (0, "Target absent", "s"),
        ):
            means = []
            for set_size in SET_SIZES:
                steps = [
                    row["steps_to_decision"]
                    for row in rows
                    if row["condition"] == condition
                    and row["target_present"] == target_present
                    and row["set_size"] == set_size
                    and row["steps_to_decision"] is not None
                ]
                means.append(sum(steps) / len(steps) if steps else float("nan"))
            axis.plot(SET_SIZES, means, marker=marker, label=label)
        axis.set_title(f"{condition.capitalize()} search")
        axis.set_xlabel("Set size (items)")
        axis.set_xticks(SET_SIZES)
        axis.grid(True, alpha=0.3)
        axis.legend()
    axes[0].set_ylabel(ylabel)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _plot_budget_accuracy(rows, path, max_steps):
    figure, axis = plt.subplots(figsize=(7, 4))
    budgets = list(range(1, max_steps + 1))
    for condition in CONDITIONS:
        subset = [row for row in rows if row["condition"] == condition]
        accuracies = [_budget_accuracy(subset, budget) for budget in budgets]
        axis.plot(budgets, accuracies, marker="o", label=f"{condition} search")
    axis.set_xlabel("Look budget k")
    axis.set_ylabel("Accuracy after exactly k looks")
    axis.set_xticks(budgets)
    axis.set_ylim(0.0, 1.05)
    axis.grid(True, alpha=0.3)
    axis.legend()
    axis.set_title("Same boards and look sequence under forced look budgets")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _active_trial_row(record, probabilities, cells, decision, canvas_size):
    truth = int(record["target_present"])
    target_x = record["target_x"]
    target_y = record["target_y"]
    target_cell = (
        grid_cell_index(
            float(target_x), float(target_y), canvas_size=canvas_size
        )
        if truth and target_x not in ("", None) and target_y not in ("", None)
        else None
    )
    look_cells = [int(cell) for cell in cells]
    decision_looks = (
        look_cells
        if decision.timeout
        else look_cells[: decision.step]
    )
    first_target_look = None
    if target_cell is not None:
        for step, cell in enumerate(look_cells, start=1):
            if cell == target_cell:
                first_target_look = step
                break
    looked_before_decision = int(
        target_cell is not None and target_cell in decision_looks
    )
    forced_choice = int(probabilities[-1] >= 0.5)
    prediction = decision.prediction if not decision.timeout else ""
    correctness = (
        int(decision.prediction == truth) if not decision.timeout else ""
    )
    miss_kind = ""
    if not decision.timeout and truth == 1 and decision.prediction == 0:
        miss_kind = (
            "looked_at_target"
            if looked_before_decision
            else "never_looked_at_target"
        )
    return {
        "condition": record["condition"],
        "set_size": int(record["set_size"]),
        "target_present": truth,
        "prediction": prediction,
        "correctness": correctness,
        "steps_to_decision": decision.step,
        "timeout": int(decision.timeout),
        "forced_choice_prediction": forced_choice,
        "forced_choice_correctness": int(forced_choice == truth),
        "total_looks": len(decision_looks),
        "unique_cells": len(set(decision_looks)),
        "look_cells_json": json.dumps(look_cells, separators=(",", ":")),
        "presence_probabilities_json": json.dumps(
            probabilities, separators=(",", ":")
        ),
        "first_target_look": (
            first_target_look if first_target_look is not None else ""
        ),
        "looked_at_target_before_decision": (
            looked_before_decision if truth == 1 else ""
        ),
        "miss_kind": miss_kind,
    }


def evaluate_model(
    data_dir,
    checkpoint_path,
    output_dir,
    canvas_size=128,
    look_policy="learned",
    look_seed=0,
):
    if look_policy not in ("learned", "random"):
        raise ValueError("look_policy must be 'learned' or 'random'")
    torch.set_num_threads(1)
    test_data = ManifestDataset(Path(data_dir) / "test" / "manifest.csv")
    model, threshold, architecture = load_trained_model(checkpoint_path)
    if look_policy == "random" and architecture != "active_search":
        raise ValueError("Random look policy requires an active_search checkpoint")
    look_generator = torch.Generator().manual_seed(look_seed)
    rows = []
    with torch.no_grad():
        for index, (pixels, label) in enumerate(test_data):
            record = test_data.records[index]
            truth = int(label.item())
            if architecture == "active_search":
                if look_policy == "random":
                    cells = random_look_cells(
                        1, model.max_steps, model.cell_count, look_generator
                    )
                    logits, cells = model.forward_with_cells(
                        pixels.unsqueeze(0), cells
                    )
                else:
                    outputs = model(pixels.unsqueeze(0))
                    logits, cells = outputs[0], outputs[1]
                probabilities = torch.sigmoid(logits)[0].tolist()
                look_cells = cells[0].tolist()
                decision = apply_stopping_rule(probabilities, threshold)
                rows.append(
                    _active_trial_row(
                        record, probabilities, look_cells, decision, canvas_size
                    )
                )
            else:
                probabilities = torch.sigmoid(model(pixels.unsqueeze(0)))[0].tolist()
                decision = apply_stopping_rule(probabilities, threshold)
                forced_choice = int(probabilities[-1] >= 0.5)
                rows.append(
                    {
                        "condition": record["condition"],
                        "set_size": int(record["set_size"]),
                        "target_present": truth,
                        "prediction": (
                            decision.prediction if not decision.timeout else ""
                        ),
                        "correctness": (
                            int(decision.prediction == truth)
                            if not decision.timeout
                            else ""
                        ),
                        "steps_to_decision": decision.step,
                        "timeout": int(decision.timeout),
                        "forced_choice_prediction": forced_choice,
                        "forced_choice_correctness": int(forced_choice == truth),
                    }
                )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = (
        ACTIVE_RESULT_FIELDS
        if architecture == "active_search"
        else BASELINE_RESULT_FIELDS
    )
    with (output_dir / "test_trials.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["condition"], row["set_size"])].append(row)
    summary = {
        "split": "test",
        "architecture": architecture,
        "look_policy": look_policy if architecture == "active_search" else None,
        "confidence_threshold": threshold,
        "overall": _summary(rows),
        "by_condition_and_set_size": {
            f"{condition}_n{set_size}": _summary(group)
            for (condition, set_size), group in sorted(grouped.items())
        },
    }
    if architecture == "active_search":
        max_steps = len(json.loads(rows[0]["presence_probabilities_json"]))
        summary["by_look_budget"] = {
            f"k{budget}": {
                "accuracy": _budget_accuracy(rows, budget),
                "by_condition": {
                    condition: _budget_accuracy(
                        [row for row in rows if row["condition"] == condition],
                        budget,
                    )
                    for condition in CONDITIONS
                },
            }
            for budget in range(1, max_steps + 1)
        }
        if look_policy == "random":
            summary["interpretation"] = (
                "Random search without replacement bypasses the learned location "
                "policy: each trial gets a fresh permutation of distinct cells. "
                "Free stopping and look-budget metrics otherwise match the learned "
                "active-search evaluation. Use this as a baseline for whether a "
                "learned policy can find the target in fewer looks at comparable "
                "accuracy."
            )
            plot_title = "Random-search looks without replacement"
        else:
            summary["interpretation"] = (
                "Free stopping uses the first presence score in the recorded look "
                "sequence that crosses the shared confidence threshold. Look-budget "
                "accuracies reuse that same sequence: budget k is the yes/no answer "
                "after exactly k looks on the same boards. Misses among decided "
                "target-present trials split into never looked at the target versus "
                "looked at the target but answered absent. Target coordinates are "
                "evaluation-only and never enter the model."
            )
            plot_title = "Active-search looks (not reaction time)"
        _plot_decision_steps(
            rows,
            output_dir / "decision_steps.png",
            "Mean looks to decision (timeouts excluded)",
            plot_title,
        )
        _plot_budget_accuracy(rows, output_dir / "look_budget_accuracy.png", max_steps)
    else:
        summary["interpretation"] = (
            "Accuracy is among decided trials. Timeouts are excluded from decision "
            "steps and reported separately; forced-choice accuracy uses the final "
            "step prediction for every trial."
        )
        _plot_decision_steps(
            rows,
            output_dir / "decision_steps.png",
            "Mean decision steps (timeouts excluded)",
            "Recurrent decision steps (not reaction time)",
        )

    (output_dir / "test_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["overall"], indent=2))
    print(f"saved test trials: {output_dir / 'test_trials.csv'}")
    return summary
