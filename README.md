# Recurrent visual-search experiment

This small, CPU-runnable PyTorch project asks whether a recurrent vision model
uses more decision steps as the display gets larger in conjunction search than
in feature search. A step is one update through the same shared-weight recurrent
block. These steps are not human reaction times: this project does not measure
wall-clock latency or convert steps to milliseconds.

## What it does

- Generates PNG trials on a white 128×128 canvas with a fixed 4×4 placement
  grid and fixed-size objects. The target is always a blue circle.
- In feature search, every distractor is an orange circle. In conjunction
  search, distractors are blue squares and orange circles; their proportions
  vary randomly across trials.
- Balances target-present and target-absent trials for both conditions and set
  sizes 4, 8, 12, and 16. Each split has a distinct seed.
- Saves each split's `manifest.csv` with the label, target coordinates, and
  item-level ground truth. These are for training/evaluation bookkeeping only:
  the model's `forward` method receives image pixels, never labels, filenames,
  coordinates, condition, or set-size metadata.
- Encodes the whole image with a small CNN. A GRU cell with shared weights
  updates its hidden state up to 12 times by default and predicts presence after
  every update. Training supervises every step with the presence label; it does
  not use desired step counts or a one-item-per-step rule.
- Selects one confidence threshold on validation data. The lowest threshold
  meeting the configured validation decision-accuracy target is frozen for all
  test conditions. If no threshold meets the target, it uses the one with the
  best validation decision accuracy (then coverage).
- Writes trial-level test results, a step plot, and accuracy/miss/false-alarm/
  timeout summaries. Timeouts have blank decision and step fields and are not
  plotted as decisions at the cap. The separate forced-choice accuracy uses the
  final prediction for every trial, including timeouts.

The committed example image is
[`assets/sample_stimulus_grid.png`](assets/sample_stimulus_grid.png). It shows
the four set sizes for each search condition and target-presence state.

## Install

Python 3.10+ is recommended. Install the tested, vulnerability-checked
dependencies in a virtual environment:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproducible experiment commands

Run these commands from the repository root. Generation writes separate
`train`, `validation`, and `test` directories and a sample grid under `data/`.
The default configuration uses independent seeds 101, 202, and 303.

```sh
python -m vizi generate --config configs/default.json --data data
python -m vizi train --config configs/default.json --data data --output outputs/experiment
python -m vizi evaluate --config configs/default.json --data data \
  --checkpoint outputs/experiment/model.pt --output outputs/experiment/test
```

`outputs/experiment/test/test_trials.csv` has one row per held-out trial.
`prediction` and `correctness` are blank for timeouts; the final-step
forced-choice prediction and correctness are separate columns. The
`test_summary.json` reports decision accuracy, misses, false alarms, timeout
rate, and forced-choice accuracy overall and by condition/set size.
`decision_steps.png` plots mean decision steps by condition and set size, with
target-present and target-absent trials separated. Only decided trials
contribute to the plot; the summary exposes timeouts alongside it.

The default settings are an example experiment, not evidence that the expected
effect will appear. Inspect the seed manifest, trial outputs, and timeout rates
before interpreting the plot.

## Smoke test (not experimental results)

The tiny config uses two trials in each condition/set-size cell, one training
epoch, and a two-step cap. Run the end-to-end smoke test separately from the
default experiment:

```sh
python -m vizi smoke --config configs/smoke.json \
  --data outputs/smoke/data --output outputs/smoke
```

This generates all three seeded splits, trains once, selects a validation
threshold, evaluates the smoke test split, and writes the same CSV, JSON, and
plot artifacts under `outputs/smoke/`. Smoke-test scores are only a wiring
check; they are not actual experimental results.

Run the focused unit tests with:

```sh
python -m unittest discover -s tests -v
```
