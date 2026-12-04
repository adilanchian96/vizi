import csv
import random
import tempfile
import unittest
from pathlib import Path

import torch

from vizi.evaluation import _active_trial_row, _budget_accuracy
from vizi.model import ActiveVisualSearch, RecurrentVisualSearch, extract_grid_crops
from vizi.stimuli import (
    CONDITIONS,
    GRID_SIZE,
    SET_SIZES,
    generate_split,
    grid_cell_index,
    make_trial,
)
from vizi.stopping import Decision, apply_stopping_rule, choose_validation_threshold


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
        model = ActiveVisualSearch(hidden_size=8, max_steps=3)
        model.eval()
        pixels = torch.rand(2, 3, 128, 128)
        logits, cells = model(pixels)
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertEqual(tuple(cells.shape), (2, 3))
        self.assertTrue(((cells >= 0) & (cells < 16)).all())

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


if __name__ == "__main__":
    unittest.main()
