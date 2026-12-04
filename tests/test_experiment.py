import csv
import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from vizi.evaluation import _active_trial_row, _budget_accuracy
from vizi.controls import random_look_cells
from vizi.crop_detector import CropBlueCircleDetector
from vizi.crop_labels import cell_blue_circle_labels, cell_loss_weights
from vizi.evidence import _max_evidence_decision, _running_max_trace
from vizi.model import (
    ActiveVisualSearch,
    RecurrentVisualSearch,
    extract_grid_crops,
    make_coarse_preview,
)
from vizi.stimuli import (
    CONDITIONS,
    GRID_SIZE,
    SET_SIZES,
    generate_split,
    grid_cell_index,
    make_trial,
)
from vizi.stopping import Decision, apply_stopping_rule, choose_validation_threshold
from vizi.training import _budget_accuracies, _mean_budget_accuracy


class StimulusTests(unittest.TestCase):
    def test_labels_and_items_match_each_search_condition(self):
        rng = random.Random(37)
        for condition in CONDITIONS:
            for set_size in SET_SIZES:
                for present in (False, True):
                    image, record = make_trial(condition, set_size, present, rng)
                    self.assertEqual(image.size, (128, 128))
                    self.assertEqual(record["target_present"], int(present))
                    self.assertEqual(len(record["items"]), set_size)
                    targets = [item for item in record["items"] if item["is_target"]]
                    self.assertEqual(len(targets), int(present))
                    if present:
                        self.assertEqual(targets[0]["shape"], "circle")
                        self.assertEqual(targets[0]["color"], "blue")
                        self.assertEqual(
                            (record["target_x"], record["target_y"]),
                            (targets[0]["x"], targets[0]["y"]),
                        )
                    else:
                        self.assertIsNone(record["target_x"])
                        self.assertIsNone(record["target_y"])
                    distractors = [item for item in record["items"] if not item["is_target"]]
                    if condition == "feature":
                        self.assertTrue(
                            all(
                                item["shape"] == "circle" and item["color"] == "orange"
                                for item in distractors
                            )
                        )
                    else:
                        self.assertTrue(
                            all(
                                (item["shape"], item["color"])
                                in (("circle", "orange"), ("square", "blue"))
                                for item in distractors
                            )
                        )

    def test_conjunction_distractor_proportions_vary(self):
        blue_square_counts = []
        for seed in range(20):
            _, record = make_trial(
                "conjunction", 16, False, random.Random(seed)
            )
            blue_square_counts.append(
                sum(item["shape"] == "square" for item in record["items"])
            )
        self.assertGreater(len(set(blue_square_counts)), 1)

    def test_generated_manifest_is_balanced_and_seeded(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = generate_split(directory, "test", 42, trials_per_cell=2)
            with manifest.open(newline="", encoding="utf-8") as file:
                records = list(csv.DictReader(file))
            self.assertEqual(len(records), 2 * len(CONDITIONS) * len(SET_SIZES))
            for condition in CONDITIONS:
                for set_size in SET_SIZES:
                    cell = [
                        row
                        for row in records
                        if row["condition"] == condition
                        and int(row["set_size"]) == set_size
                    ]
                    self.assertEqual(
                        [int(row["target_present"]) for row in cell].count(1), 1
                    )
                    self.assertEqual(
                        [int(row["target_present"]) for row in cell].count(0), 1
                    )
                    self.assertTrue(
                        all(
                            (Path(directory) / "test" / row["filename"]).is_file()
                            for row in cell
                        )
                    )

    def test_grid_cell_index_matches_occupied_centers(self):
        rng = random.Random(11)
        _, record = make_trial("feature", 4, True, rng)
        target_cell = grid_cell_index(record["target_x"], record["target_y"])
        self.assertIsInstance(target_cell, int)
        self.assertGreaterEqual(target_cell, 0)
        self.assertLess(target_cell, GRID_SIZE * GRID_SIZE)
        for item in record["items"]:
            cell = grid_cell_index(item["x"], item["y"])
            self.assertEqual(
                cell,
                grid_cell_index(item["x"], item["y"], canvas_size=128),
            )


class StoppingRuleTests(unittest.TestCase):
    def test_stops_on_first_confident_yes_or_no(self):
        yes = apply_stopping_rule([0.55, 0.81, 0.99], threshold=0.8)
        no = apply_stopping_rule([0.12, 0.2, 0.01], threshold=0.8)
        self.assertEqual((yes.prediction, yes.step, yes.timeout), (1, 2, False))
        self.assertEqual((no.prediction, no.step, no.timeout), (0, 1, False))

    def test_timeout_has_no_decision_step_but_keeps_final_prediction(self):
        result = apply_stopping_rule([0.52, 0.48, 0.6], threshold=0.9)
        self.assertEqual((result.prediction, result.step, result.timeout), (1, None, True))

    def test_threshold_uses_validation_only_and_can_timeout(self):
        threshold = choose_validation_threshold(
            [[0.52, 0.7], [0.48, 0.3]], [1, 0], minimum_accuracy=1.0
        )
        self.assertGreaterEqual(threshold, 0.5)
        self.assertLessEqual(threshold, 1.0)
        self.assertEqual(
            apply_stopping_rule([0.52, 0.7], threshold).prediction,
            1,
        )


class ActiveSearchTests(unittest.TestCase):
    def test_extract_grid_crops_preserves_cell_contents(self):
        pixels = torch.zeros(1, 3, 8, 8)
        pixels[0, 0, 0:2, 2:4] = 0.25
        pixels[0, 1, 4:6, 6:8] = 0.75
        crops = extract_grid_crops(pixels, grid_size=4)
        self.assertEqual(tuple(crops.shape), (1, 16, 3, 2, 2))
        self.assertTrue(torch.allclose(crops[0, 1, 0], torch.full((2, 2), 0.25)))
        self.assertTrue(torch.allclose(crops[0, 11, 1], torch.full((2, 2), 0.75)))

    def test_active_forward_returns_presence_and_cells(self):
        model = ActiveVisualSearch(hidden_size=8, max_steps=3, preview_size=16)
        model.eval()
        pixels = torch.rand(2, 3, 128, 128)
        logits, cells, location_logits = model(pixels)
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertEqual(tuple(cells.shape), (2, 3))
        self.assertEqual(tuple(location_logits.shape), (2, 3, 16))
        self.assertTrue(((cells >= 0) & (cells < 16)).all())

    def test_coarse_preview_preserves_shape_but_blurs_local_structure(self):
        pixels = torch.zeros(1, 3, 128, 128)
        pixels[0, 0, 40:48, 40:48] = 1.0
        preview = make_coarse_preview(pixels, preview_size=16)
        self.assertEqual(tuple(preview.shape), tuple(pixels.shape))
        self.assertLess(float(preview[0, 0, 44, 44]), 1.0)
        self.assertGreater(float(preview[0, 0].sum()), 0.0)

    def test_forward_with_cells_bypasses_location_policy(self):
        model = ActiveVisualSearch(hidden_size=8, max_steps=3, preview_size=16)
        model.eval()
        pixels = torch.rand(1, 3, 128, 128)
        cells = torch.tensor([[0, 5, 15]], dtype=torch.long)
        logits, used = model.forward_with_cells(pixels, cells)
        self.assertEqual(tuple(logits.shape), (1, 3))
        self.assertEqual(used.tolist(), [[0, 5, 15]])

    def test_random_look_cells_are_unique_within_trial(self):
        generator = torch.Generator().manual_seed(0)
        cells = random_look_cells(4, max_steps=8, cell_count=16, generator=generator)
        self.assertEqual(tuple(cells.shape), (4, 8))
        for row in cells:
            self.assertEqual(len(set(row.tolist())), 8)

    def test_cell_labels_mark_only_the_blue_circle_target(self):
        image, record = make_trial("conjunction", 8, True, random.Random(3))
        manifest_row = {
            "target_present": record["target_present"],
            "items_json": json.dumps(record["items"]),
        }
        labels = cell_blue_circle_labels(manifest_row)
        self.assertEqual(sum(labels), 1)
        target_cell = grid_cell_index(record["target_x"], record["target_y"])
        self.assertEqual(labels[target_cell], 1)
        self.assertEqual(image.size, (128, 128))
        weights = cell_loss_weights(manifest_row, blue_square_weight=5.0)
        for item in record["items"]:
            cell = grid_cell_index(item["x"], item["y"])
            if item["shape"] == "square" and item["color"] == "blue":
                self.assertEqual(weights[cell], 5.0)

    def test_max_evidence_finds_early_and_absents_only_after_full_tour(self):
        found = _max_evidence_decision([0.1, 0.9, 0.2], threshold=0.8)
        absent = _max_evidence_decision([0.1, 0.2, 0.3], threshold=0.8)
        self.assertEqual(
            (found["prediction"], found["step"], found["status"]),
            (1, 2, "found_target_evidence"),
        )
        self.assertEqual(found["full_running_max_trace"], [0.1, 0.9, 0.9])
        self.assertEqual(
            (absent["prediction"], absent["step"], absent["status"]),
            (0, 3, "searched_all_absent"),
        )
        self.assertEqual(_running_max_trace([0.2, 0.4, 0.3]), [0.2, 0.4, 0.4])

    def test_crop_detector_forward_shapes(self):
        model = CropBlueCircleDetector(hidden_size=8)
        single = model(torch.rand(5, 3, 32, 32))
        grid = model(torch.rand(2, 16, 3, 32, 32))
        self.assertEqual(tuple(single.shape), (5,))
        self.assertEqual(tuple(grid.shape), (2, 16))

    def test_recurrent_baseline_still_returns_step_logits(self):
        model = RecurrentVisualSearch(hidden_size=8, max_steps=3)
        logits = model(torch.rand(2, 3, 128, 128))
        self.assertEqual(tuple(logits.shape), (2, 3))

    def test_shared_sequence_feeds_free_stop_and_budgets(self):
        probabilities = [0.55, 0.82, 0.91]
        cells = [5, 5, 2]
        decision = apply_stopping_rule(probabilities, threshold=0.8)
        row = _active_trial_row(
            {
                "condition": "conjunction",
                "set_size": "8",
                "target_present": "1",
                "target_x": "48",
                "target_y": "48",
            },
            probabilities,
            cells,
            decision,
            canvas_size=128,
        )
        self.assertEqual(decision.step, 2)
        self.assertEqual(row["total_looks"], 2)
        self.assertEqual(row["unique_cells"], 1)
        self.assertEqual(row["first_target_look"], 1)
        self.assertEqual(row["looked_at_target_before_decision"], 1)
        self.assertEqual(
            _budget_accuracy([row], 1),
            float(int(probabilities[0] >= 0.5) == 1),
        )
        self.assertEqual(
            _budget_accuracy([row], 2),
            float(int(probabilities[1] >= 0.5) == 1),
        )

    def test_miss_split_never_looked_versus_looked(self):
        never = _active_trial_row(
            {
                "condition": "conjunction",
                "set_size": "4",
                "target_present": "1",
                "target_x": "16",
                "target_y": "16",
            },
            [0.1, 0.2],
            [15, 14],
            Decision(prediction=0, step=1, timeout=False),
            canvas_size=128,
        )
        looked = _active_trial_row(
            {
                "condition": "conjunction",
                "set_size": "4",
                "target_present": "1",
                "target_x": "16",
                "target_y": "16",
            },
            [0.1, 0.2],
            [0, 14],
            Decision(prediction=0, step=1, timeout=False),
            canvas_size=128,
        )
        self.assertEqual(never["miss_kind"], "never_looked_at_target")
        self.assertEqual(looked["miss_kind"], "looked_at_target")
        self.assertEqual(never["first_target_look"], "")
        self.assertEqual(looked["first_target_look"], 1)

    def test_conjunction_budget_metric_ignores_feature_trials(self):
        accuracies = _budget_accuracies(
            [[0.9, 0.1], [0.1, 0.9], [0.9, 0.9]],
            [1, 1, 0],
            ["conjunction", "conjunction", "feature"],
            "conjunction",
        )
        self.assertEqual(accuracies["k1"], 0.5)
        self.assertEqual(accuracies["k2"], 0.5)
        self.assertEqual(_mean_budget_accuracy(accuracies), 0.5)


if __name__ == "__main__":
    unittest.main()
