# Recurrent and active-search visual-search experiment

This small, CPU-runnable PyTorch project asks whether decision effort grows with
set size more for conjunction search than for feature search. Boards and the
yes/no target-present task are shared across two model families:

- **`recurrent` (baseline):** a step is one shared-weight GRU update over the
  same pooled image embedding.
- **`active_search`:** a step is one discrete look at a cell on the fixed 4×4
  placement grid. The model starts from a coarse whole-board encoding, chooses a
  cell for a close-up, updates its presence guess, and may look again. Revisiting
  cells is allowed.

These steps are not human reaction times: this project does not measure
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
- Selects one confidence threshold on validation data. The lowest threshold
  meeting the configured validation decision-accuracy target is frozen for all
  test conditions. If no threshold meets the target, it uses the one with the
  best validation decision accuracy (then coverage).
- Writes trial-level test results, a step/look plot, and accuracy/miss/false-alarm/
  timeout summaries. Timeouts have blank decision and step fields and are not
  plotted as decisions at the cap. The separate forced-choice accuracy uses the
  final prediction for every trial, including timeouts.

### Active-search extras

Active search records one look sequence through budget \(K\) per trial, with a
presence score after every look. Free stopping uses the first score that crosses
the shared threshold. Look-budget evaluation reuses that same sequence: budget
\(k\) is the yes/no answer after exactly \(k\) looks on the same boards. Trial
logs include total looks, unique cells, the look sequence, presence scores, the
step of the first target-cell look, and a miss split into **never looked at the
target** versus **looked at the target but answered absent**. Target coordinates
are used only for those evaluation metrics.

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

Shared boards (generate once):

```sh
python -m vizi generate --config configs/default.json --data data
```

Baseline recurrent model:

```sh
python -m vizi train --config configs/default.json --data data --output outputs/experiment
python -m vizi evaluate --config configs/default.json --data data \
  --checkpoint outputs/experiment/model.pt --output outputs/experiment/test
```

Active-search model on the same boards:

```sh
python -m vizi train --config configs/active_search.json --data data \
  --output outputs/active_search
python -m vizi evaluate --config configs/active_search.json --data data \
  --checkpoint outputs/active_search/model.pt --output outputs/active_search/test
```

`test_trials.csv` has one row per held-out trial. For active search it also
stores look sequences and per-look presence scores.
`test_summary.json` reports decision accuracy, misses, false alarms, timeout
rate, forced-choice accuracy, and—for active search—miss decomposition plus
accuracy by look budget. `decision_steps.png` plots mean decision steps/looks
by condition and set size. Active search also writes `look_budget_accuracy.png`.

The default settings are an example experiment, not evidence that the expected
effect will appear. Inspect the seed manifest, trial outputs, and timeout rates
before interpreting the plots.

## Smoke test (not experimental results)

The tiny configs use two trials in each condition/set-size cell, one training
epoch, and a two-step cap. Run the end-to-end smoke test separately from the
default experiment:

```sh
python -m vizi smoke --config configs/smoke.json \
  --data outputs/smoke/data --output outputs/smoke
python -m vizi smoke --config configs/active_search_smoke.json \
  --data outputs/active_search_smoke/data --output outputs/active_search_smoke
```

Smoke-test scores are only a wiring check; they are not actual experimental
results.

Run the focused unit tests with:

```sh
python -m unittest discover -s tests -v
```
