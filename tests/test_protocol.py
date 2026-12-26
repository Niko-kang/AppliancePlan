"""Edge cases for the offline and execution-based metrics."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT))

from actions import score_correction, score_plan
from demo import EXAMPLE, interact
from execution import summarize
from find_error import find_error_steps
from grounding import grounding_summary
from runtime import process_images
from test_bbox import parse_coordinates_from_text
from test_keypage import calculate_metrics, classify_result, page_label

from optional.data_enhancement.data_enhancement_bbox import process_error_results
from src.train.sequence import limit_response


class ProtocolTests(unittest.TestCase):
    def test_positional_scoring(self):
        truth = "press(Power Key, on, 1)\nwait(2)\nopen(door)"
        answer = "PRESS(powerkey,ON,1)\nwait(8)\nOpen(door)"
        self.assertEqual(
            score_plan(answer, truth), {"exact_match": 0, "step_match": 2 / 3}
        )
        self.assertEqual(find_error_steps(truth, answer), [2])
        self.assertEqual(
            score_plan(answer.replace("8", "2"), truth),
            {"exact_match": 1, "step_match": 1},
        )
        self.assertEqual(
            score_plan(truth + "\nstop()", truth), {"exact_match": 0, "step_match": 1}
        )
        self.assertEqual(
            score_plan("explanation\nopen(door)", "open(door)")["step_match"], 0
        )

    def test_closed_loop(self):
        self.assertEqual(
            score_correction("move(cup,table,base)", "move(cup,shelf,base)")[
                "exact_match"
            ],
            0,
        )
        self.assertEqual(
            score_correction("press(power,off,1)", "press(power,on,1)")["exact_match"],
            0,
        )
        self.assertEqual(
            score_correction("open(DOOR)\nwait(5)", "open(door)")["exact_match"], 1
        )
        with self.assertRaises(ValueError):
            score_correction("open(door)", "open(door)\nclose(door)")

    def test_keypage(self):
        self.assertEqual(page_label("No, this is not a product overview"), "no")
        self.assertEqual(page_label("Yes."), "yes")
        self.assertEqual(page_label("yesterday"), "invalid")
        self.assertEqual(page_label("not a product overview"), "no")
        rows = [
            classify_result(
                {"prediction": "yes", "generated_text_raw": v, "ground_truth": gt}
            )
            for v, gt in [
                ("yes", "yes"),
                ("", "yes"),
                ("uncertain", "no"),
                ("No, product overview is elsewhere", "no"),
            ]
        ]
        report = calculate_metrics(rows)
        self.assertEqual(report["recall"], 0.5)
        self.assertEqual(report["accuracy"], 0.5)
        self.assertEqual(report["invalid"], 2)
        with self.assertRaises(ValueError):
            classify_result({"ground_truth": "unknown", "prediction": "no"})

    def test_box_coverage_and_rank(self):
        invalid = {
            "part_name": "door",
            "coord_type": "bbox",
            "metrics": {"valid_prediction": False, "iou": 0},
        }
        wrong = {
            "part_name": "door",
            "gt_coords": [[1, 2, 3, 4]],
            "metrics": {"iou": 0},
            "confidence": 0.9,
        }
        hit = dict(wrong, metrics={"iou": 1}, confidence=0.5)
        summary = grounding_summary([wrong, hit, invalid])
        self.assertIn("Average IoU: 0.33333333", summary)
        self.assertIn("ratio: 1/3", summary)
        self.assertIn("mAP@0.5 (by part_name): 0.166667", summary)
        self.assertIn("Average IoU: 0.00000000", grounding_summary([invalid]))
        self.assertIn(
            "mAP@0.5 unavailable", grounding_summary([dict(hit, confidence=None)])
        )
        for text in ["[3,1,2,4]", "[2,2,2,3]", "unavailable"]:
            self.assertEqual(parse_coordinates_from_text(text), (None, None))

    def test_expansion_uses_all_boxes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pool = root / "data_enhancement_bbox"
            pool.mkdir()
            (pool / "pool.json").write_text("[{}, {}, {}, {}]")
            rows = [
                {"gt_bbox": [1, 2, 3, 4], "IoU": 1},
                {"metrics": {}},
                {"metrics": {}},
            ]
            (root / "bbox_summary_report.txt").write_text(grounding_summary(rows))
            self.assertEqual(len(process_error_results(folder, folder)), 2)
            (root / "bbox_summary_report.txt").write_text(
                "Average IoU: 1.0000\nMean IoU over all box samples (unscored = 0): 0.3333\n"
            )
            self.assertEqual(len(process_error_results(folder, folder)), 2)
            (root / "bbox_summary_report.txt").write_text(grounding_summary(rows[:1]))
            self.assertEqual(process_error_results(folder, folder), [])

    def test_token_budget(self):
        self.assertEqual(limit_response(23, 12, 32, 0), 9)
        self.assertEqual(limit_response(23, 4, 32, 0), 4)
        for length in [0, 22, 23]:
            with self.assertRaises(ValueError):
                limit_response(23, 4, length, 0)

    def test_interactive_history(self):
        self.assertEqual(process_images([EXAMPLE])[1], [(1280, 720)])
        calls = []

        def predict(prompt, paths):
            calls.append((prompt, paths))
            return "open(door)\nclose(door)"

        responses = iter(["open(door)", "now.jpg", ""])
        interact(predict, "test", ["page"], "before", lambda _: next(responses))
        self.assertEqual(calls[1][1], ["page", Path("now.jpg")])
        self.assertIn("Executed actions:\nopen(door)", calls[1][0])

    def test_observed_metrics(self):
        row = dict(
            id="a",
            completed_steps=2,
            total_steps=2,
            success=True,
            correction_success=[True, False],
        )
        second = dict(
            id="b",
            completed_steps=1,
            total_steps=4,
            success=False,
            correction_success=[True],
        )
        result = summarize([row, second])
        self.assertEqual(result["task_success_rate"], 0.5)
        self.assertEqual(result["task_completion_rate"], 0.625)
        self.assertEqual(result["step_wise_success_rate"], 2 / 3)
        self.assertIsNone(
            summarize([dict(row, correction_success=[])])["step_wise_success_rate"]
        )
        with self.assertRaises(ValueError):
            summarize([row, row])
