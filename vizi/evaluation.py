"""Held-out trial evaluation and decision-step summaries."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .data import ManifestDataset
from .model import RecurrentVisualSearch
from .stopping import apply_stopping_rule
from .stimuli import CONDITIONS, SET_SIZES


RESULT_FIELDS = (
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


def _load_model(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = RecurrentVisualSearch(
        hidden_size=checkpoint["hidden_size"], max_steps=checkpoint["max_steps"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, float(checkpoint["threshold"])


def _summary(rows):
    decisions = [row for row in rows if not row["timeout"]]
    correct = sum(row["correctness"] == 1 for row in decisions)
    present_decisions = [row for row in decisions if row["target_present"] == 1]
    absent_decisions = [row for row in decisions if row["target_present"] == 0]
    return {
        "trials": len(rows),
        "decisions": len(decisions),
        "accuracy": correct / len(decisions) if decisions else None,
        "misses": sum(row["prediction"] == 0 for row in present_decisions),
        "false_alarms": sum(row["prediction"] == 1 for row in absent_decisions),
        "timeouts": len(rows) - len(decisions),
        "timeout_rate": (len(rows) - len(decisions)) / len(rows) if rows else None,
        "forced_choice_accuracy": (
            sum(row["forced_choice_correctness"] == 1 for row in rows) / len(rows)
            if rows
            else None
        ),
    }


def _plot_decision_steps(rows, path):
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
    axes[0].set_ylabel("Mean decision steps (timeouts excluded)")
    figure.suptitle("Recurrent decision steps (not reaction time)")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def evaluate_model(data_dir, checkpoint_path, output_dir):
    torch.set_num_threads(1)
    test_data = ManifestDataset(Path(data_dir) / "test" / "manifest.csv")
    model, threshold = _load_model(checkpoint_path)
    rows = []
    with torch.no_grad():
        for index, (pixels, label) in enumerate(test_data):
            probabilities = torch.sigmoid(model(pixels.unsqueeze(0)))[0].tolist()
            decision = apply_stopping_rule(probabilities, threshold)
            truth = int(label.item())
            forced_choice = int(probabilities[-1] >= 0.5)
            rows.append(
                {
                    "condition": test_data.records[index]["condition"],
                    "set_size": int(test_data.records[index]["set_size"]),
                    "target_present": truth,
                    "prediction": decision.prediction if not decision.timeout else "",
                    "correctness": (
                        int(decision.prediction == truth) if not decision.timeout else ""
                    ),
                    "steps_to_decision": decision.step,
                    "timeout": int(decision.timeout),
                    "forced_choice_prediction": forced_choice,
                    "forced_choice_correctness": int(forced_choice == truth),
                }
            )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "test_trials.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["condition"], row["set_size"])].append(row)
    summary = {
        "split": "test",
        "confidence_threshold": threshold,
        "overall": _summary(rows),
        "by_condition_and_set_size": {
            f"{condition}_n{set_size}": _summary(group)
            for (condition, set_size), group in sorted(grouped.items())
        },
        "interpretation": (
            "Accuracy is among decided trials. Timeouts are excluded from decision "
            "steps and reported separately; forced-choice accuracy uses the final "
            "step prediction for every trial."
        ),
    }
    (output_dir / "test_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _plot_decision_steps(rows, output_dir / "decision_steps.png")
    print(json.dumps(summary["overall"], indent=2))
    print(f"saved test trials: {output_dir / 'test_trials.csv'}")
    return summary
