# Recurrent and active-search visual-search experiment

This small, CPU-runnable PyTorch project asks whether decision effort grows with
set size more for conjunction search than for feature search. Boards and the
yes/no target-present task are shared across two model families:

- **`recurrent` (baseline):** a step is one shared-weight GRU update over the
  same pooled image embedding.
- **`active_search`:** a step is one discrete look at a cell on the fixed 4×4
  placement grid. The model starts from a downsampled whole-board preview
  (`preview_size`, default 16) that makes local shape hard to resolve, chooses a
  cell for a sharp close-up, updates its presence guess, and may look again.
  Training uses the yes/no presence loss plus an optional look-policy entropy
  bonus (`location_entropy_coef`) so the model tries different cells; there is
  still no bonus for look count. Revisiting cells is allowed.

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
- Trains for up to 100 epochs by default (~1000 optimizer updates at batch size
  32). After every epoch it logs validation loss and accuracy at each
  step/look budget for conjunction and feature boards, keeps the checkpoint
  with the best mean conjunction look-budget accuracy, and stops early if that
  metric does not improve for 30 epochs.
- Selects one confidence threshold on the best validation checkpoint. The lowest
  threshold meeting the configured validation decision-accuracy target is frozen
  for all test conditions. If no threshold meets the target, it uses the one
  with the best validation decision accuracy (then coverage).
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

When a learned look policy collapses, two controls isolate the failure:

1. `diagnose-crops` — can the crop pathway separate blue circles, blue squares,
   and orange circles?
2. `diagnose-evidence` — bypass the policy, feed a random tour of distinct cells,
   and check whether presence rises at the target look and stays high afterward.

If crop features separate objects but board presence barely moves, set the
location policy aside and fix evidence use:

1. Train a crop head on per-cell blue-circle labels (`train-crop-detector`),
   with positive class weighting so rare blue-circle cells are not ignored.
2. Evaluate a **max-evidence** baseline that tours all 16 cells randomly and
   remembers the strongest target score (`evaluate-max-evidence`). Present can
   fire early; absent only after a full tour.
3. Compare that baseline with the GRU on identical tours (`compare-evidence`).
   Only then put a learned location policy back in against random search.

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

Controls and random-search baseline (use any trained active_search checkpoint):

```sh
python -m vizi diagnose-crops --config configs/active_search.json \
  --checkpoint outputs/active_search_explore/model.pt \
  --output outputs/active_search_explore/controls
python -m vizi diagnose-evidence --config configs/active_search.json \
  --checkpoint outputs/active_search_explore/model.pt --data data \
  --output outputs/active_search_explore/controls
python -m vizi evaluate --config configs/active_search.json --data data \
  --checkpoint outputs/active_search_explore/model.pt \
  --look-policy random --output outputs/active_search_explore/random_test
```

Crop-level evidence path (immediate milestone):

```sh
python -m vizi train-crop-detector --config configs/crop_detector.json --data data \
  --output outputs/crop_detector
python -m vizi evaluate-crop-detector --config configs/crop_detector.json --data data \
  --checkpoint outputs/crop_detector/crop_detector.pt \
  --output outputs/crop_detector/test
python -m vizi evaluate-max-evidence --config configs/crop_detector.json --data data \
  --crop-checkpoint outputs/crop_detector/crop_detector.pt \
  --output outputs/crop_detector/max_evidence
python -m vizi compare-evidence --config configs/crop_detector.json --data data \
  --crop-checkpoint outputs/crop_detector/crop_detector.pt \
  --active-checkpoint outputs/active_search_explore/model.pt \
  --output outputs/crop_detector/compare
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
