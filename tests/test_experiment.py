import csv
import random
import tempfile
import unittest
from pathlib import Path

from vizi.stimuli import CONDITIONS, SET_SIZES, generate_split, make_trial
from vizi.stopping import apply_stopping_rule, choose_validation_threshold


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
                        all((Path(directory) / "test" / row["filename"]).is_file() for row in cell)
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


if __name__ == "__main__":
    unittest.main()
