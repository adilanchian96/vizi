"""Confidence-threshold selection and per-trial stopping behavior."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    prediction: int
    step: int | None
    timeout: bool


def apply_stopping_rule(step_probabilities, threshold):
    """Return the first confident answer, or timeout plus the cap's last answer."""
    if not 0.5 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0.5 and 1.0")
    if not step_probabilities:
        raise ValueError("At least one step probability is required")
    last_prediction = None
    for step, probability in enumerate(step_probabilities, start=1):
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Probabilities must be between 0.0 and 1.0")
        last_prediction = int(probability >= 0.5)
        confidence = max(probability, 1.0 - probability)
        if confidence >= threshold:
            return Decision(last_prediction, step, False)
    return Decision(last_prediction, None, True)


def choose_validation_threshold(probability_rows, labels, minimum_accuracy=0.75):
    """Choose one global threshold from validation predictions only."""
    if not 0.0 <= minimum_accuracy <= 1.0:
        raise ValueError("minimum_accuracy must be between 0.0 and 1.0")
    if len(probability_rows) != len(labels) or not labels:
        raise ValueError("Validation probabilities and labels must be non-empty and aligned")

    candidates = {0.5}
    for row in probability_rows:
        if not row:
            raise ValueError("Every validation trial needs at least one step")
        for probability in row:
            if not 0.0 <= probability <= 1.0:
                raise ValueError("Probabilities must be between 0.0 and 1.0")
            candidates.add(max(probability, 1.0 - probability))

    scored = []
    for threshold in sorted(candidates):
        decisions = [
            apply_stopping_rule(row, threshold) for row in probability_rows
        ]
        decided = [
            (decision, label)
            for decision, label in zip(decisions, labels)
            if not decision.timeout
        ]
        coverage = len(decided) / len(labels)
        accuracy = (
            sum(decision.prediction == int(label) for decision, label in decided)
            / len(decided)
            if decided
            else 0.0
        )
        scored.append((threshold, accuracy, coverage))

    eligible = [item for item in scored if item[1] >= minimum_accuracy]
    if eligible:
        return eligible[0][0]
    return max(scored, key=lambda item: (item[1], item[2], -item[0]))[0]
