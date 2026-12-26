"""CPU tests. Model generation and DeepSpeed are stubbed only inside temporary directories."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT))

from aggregate_eval_results import aggregate_bbox_results, read_results
from error_analysis import analyze_errors
from runtime import devices, load_samples, process_images
from split_train_data import split_data

from src.model_type import qwen_model_type
from tools.select_checkpoint import select


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.env = dict(
            os.environ,
            PYTHONPATH=str(self.tmp),
            CUDA_VISIBLE_DEVICES="3,5",
            PYTHON_BIN=sys.executable,
            MPLBACKEND="Agg",
            MPLCONFIGDIR=str(self.tmp / "mpl"),
        )
        self.image = self.tmp / "input.png"
        Image.new("RGB", (112, 112)).save(self.image)
        self.row = {
            "image": self.image.name,
            "conversations": [
                {"from": "human", "value": "<image>\nWhat next?"},
                {"from": "gpt", "value": "press(power)"},
            ],
        }

    def run_cli(self, *args, ok=True):
        result = subprocess.run(
            args,
            cwd=self.tmp,
            env=self.env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=90,
        )
        self.assertEqual(result.returncode == 0, ok, result.stdout[-1800:])
        return result.stdout

    def test_devices(self):
        for visible in ("", "-1", "0,0"):
            with patch.dict(
                os.environ, CUDA_VISIBLE_DEVICES=visible
            ), self.assertRaises(ValueError):
                devices()
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,5"):
            self.assertEqual(devices(), ["3", "5"])

    def test_model_config(self):
        for tag in ("qwen2_vl", "qwen2_5_vl", "other"):
            config = SimpleNamespace(
                from_pretrained=lambda name: SimpleNamespace(model_type=tag)
            )
            with patch.dict(
                sys.modules, transformers=SimpleNamespace(AutoConfig=config)
            ):
                if tag == "other":
                    with self.assertRaises(ValueError):
                        qwen_model_type("renamed")
                else:
                    self.assertEqual(qwen_model_type("renamed"), tag)

    def test_lora_bias_selection(self):
        with patch.dict(
            sys.modules,
            torch=SimpleNamespace(device=lambda x: x),
            transformers=SimpleNamespace(Trainer=object),
        ):
            from src.train import train_utils
        params = [
            ("block.q.lora_A.default.weight", 1),
            ("block.q.base_layer.bias", 2),
            ("block.v.bias", 3),
        ]
        with patch.object(
            train_utils, "maybe_zero_3", side_effect=lambda v, **kwargs: v
        ):
            result = train_utils.get_peft_state_maybe_zero_3(iter(params), "lora_only")
            self.assertEqual(result, dict(params[:2]))

    def test_images(self):
        path = self.tmp / "input.json"
        for images in (self.image.name, [str(self.image)]):
            path.write_text(json.dumps([dict(self.row, image=images)]))
            paths = load_samples(path, self.tmp)[0]["image"]
            self.assertEqual(process_images(paths)[1], [(112, 112)])
        self.image.write_text("broken")
        with self.assertRaises(OSError):
            process_images(paths)
        self.image.unlink()
        with self.assertRaises(FileNotFoundError):
            load_samples(path, self.tmp)

    def test_grounding(self):
        rows = [
            {"gt_coords": [[1, 2, 3, 4]], "metrics": {"iou": 1, "center_distance": 0}},
            {"gt_bbox": [1, 2, 3, 4], "IoU": 0},
            {"coord_type": "points", "metrics": {"hit_rate": 1}},
            {"coord_type": "bbox", "metrics": {}},
        ]
        path = self.tmp / "bbox_X_inference_0.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)))
        aggregate_bbox_results(self.tmp)
        summary = (self.tmp / "bbox_summary_report.txt").read_text()
        for line in (
            "Valid bbox pairs: 2",
            "Average IoU: 0.3333",
            "Valid-only IoU: 0.5000",
            "Point samples: 1",
            "Invalid predictions (IoU = 0): 1",
        ):
            self.assertIn(line, summary)
        path.write_text("{")
        with self.assertRaises(ValueError):
            aggregate_bbox_results(self.tmp)

    def test_missing_duplicate_and_partial_shards(self):
        data = self.tmp / "annotations"
        data.mkdir()
        (data / "X.json").write_text("[{},{}]")
        path = self.tmp / "plan_X_inference_0.jsonl"
        for content in ("", "{}"):
            path.write_text(content)
            with self.assertRaises(ValueError):
                read_results(self.tmp, data)
        path.write_text("{}\n{}")
        self.assertEqual(len(read_results(self.tmp, data)), 2)
        (self.tmp / "plan_X_inference_1.jsonl").write_text(path.read_text())
        with self.assertRaises(ValueError):
            read_results(self.tmp, data)

    def test_error_rate_counts_failed_examples(self):
        row = {"answer": "", "Ground Truth": "press(power)\nwait(1)"}
        (self.tmp / "x_inference_0.jsonl").write_text(json.dumps(row))
        report = analyze_errors(str(self.tmp), str(self.tmp), 0)
        self.assertEqual((report["error_rate"], report["total_errors"]), (1, 2))

    def test_merge_and_split(self):
        out = self.tmp / "merged.json"
        args = (
            sys.executable,
            ROOT / "tools/merge_train_data.py",
            "--output_file",
            out,
            "--input_dir",
        )
        self.run_cli(*args, ROOT / "examples")
        self.assertEqual(len(json.loads(out.read_text())), 3)
        train = self.tmp / "train.json"
        val = self.tmp / "val.json"
        split_data(out, train, val)
        self.assertEqual([len(json.loads(p.read_text())) for p in (train, val)], [2, 1])
        for settings in (
            (out, train, val, 1),
            (out, train, train, 0.5),
            (val, train, out, 0.5),
        ):
            with self.assertRaises(ValueError):
                split_data(*settings)
        data = self.tmp / "data"
        data.mkdir()
        self.run_cli(*args, data, ok=False)
        for content in ("{", "[]", "[true]"):
            (data / "bad.json").write_text(content)
            self.run_cli(*args, data, ok=False)
        self.assertEqual(len(json.loads(out.read_text())), 3)

    def test_action_comparison(self):
        from test import score_plan

        from actions import compare_action_params

        scores = score_plan("press(power)\nwait(1)", "press(power)\nwait(2)")
        self.assertEqual(scores, {"exact_match": 0.0, "step_match": 0.5})
        self.assertFalse(
            compare_action_params(
                ("move", ["cup", "a", "b"]), ("move", ["cup", "c", "b"])
            )
        )
        self.assertFalse(
            compare_action_params(
                ("move", ["cup", "a", "b"]), ("move", ["cup", "a", "c"])
            )
        )

    def test_checkpoint(self):
        for step in (9, 12):
            (self.tmp / f"checkpoint-{step}").mkdir()
        state = {
            "log_history": [
                {"step": 9, "eval_loss": 0.1},
                {"step": 12, "eval_loss": 0.2},
            ]
        }
        (self.tmp / "checkpoint-12/trainer_state.json").write_text(json.dumps(state))
        self.assertEqual(select(self.tmp, "latest").name, "checkpoint-12")
        self.assertEqual(select(self.tmp, "best_eval_loss").name, "checkpoint-9")

    def test_training_launcher(self):
        hostfile = self.tmp / "hosts"
        hostfile.write_text("worker slots=8\n")
        self.env.update(
            HOSTFILE=str(hostfile),
            MODEL_PATH="base",
            IMAGE_PATH=str(self.tmp),
            WORK_ROOT=str(self.tmp),
            EXP_NAME="run",
            PATH=f"{self.tmp}:{os.environ['PATH']}",
            GLOBAL_BATCH_SIZE="512",
            BATCH_PER_DEVICE="4",
            MAX_ITERATIONS="2",
        )
        train = ("bash", ROOT / "scripts/train_flywheel.sh")
        stub = self.tmp / "deepspeed"
        stub.write_text(
            """#!/usr/bin/env bash
set -eu
echo "$@" >> launched
while [[ "$1" != --output_dir ]]; do shift; done
mkdir -p "$2/checkpoint-9"
"""
        )
        stub.chmod(0o755)
        base = self.tmp / "run/iteration_0"
        for split in ["Train_data", "Test_data"]:
            self.run_cli(*train, ok=False)
            (base / split).mkdir(parents=True)
            (base / split / "data.json").write_text(
                json.dumps([dict(self.row, id=split)])
            )
        self.env["BATCH_PER_DEVICE"] = "6"
        self.assertIn("divisible", self.run_cli(*train, ok=False))
        self.assertFalse((self.tmp / "launched").exists())
        self.env["BATCH_PER_DEVICE"] = "4"
        self.run_cli(*train)
        self.assertEqual(
            (self.tmp / "launched")
            .read_text()
            .count("--gradient_accumulation_steps 16"),
            2,
        )

    def test_four_evaluators(self):
        (self.tmp / "transformers.py").write_text(
            """
from types import SimpleNamespace
class AutoProcessor:
    tokenizer = SimpleNamespace(eos_token_id=42)
    @classmethod
    def from_pretrained(cls, name):
        return cls()
    def apply_chat_template(self, messages, **options):
        return next(part["text"] for part in messages[0]["content"] if "text" in part)
"""
        )
        (self.tmp / "vllm.py").write_text(
            """
from types import SimpleNamespace
import os
assert os.environ['CUDA_VISIBLE_DEVICES'] in ('3','5')
SamplingParams = SimpleNamespace
class LLM:
    def __init__(self, **kwargs):
        pass
    def generate(self, inputs, **options):
        assert inputs[0]["multi_modal_data"]["image"][0].size == (112,112)
        return [SimpleNamespace(outputs=[SimpleNamespace(text=inputs[0]["prompt"])])]
"""
        )
        self.env["CUDA_VISIBLE_DEVICES"] = "3"
        demo = self.run_cli(
            sys.executable,
            ROOT / "eval/demo.py",
            "--model_name",
            "org/model",
            "--image",
            self.image,
            "--task",
            "press(power)",
        )
        self.assertIn("press(power)", demo)
        self.env["CUDA_VISIBLE_DEVICES"] = "3,5"
        output = self.tmp / "output"
        args = [
            "bash",
            ROOT / "scripts/run_all_evals_single_node.sh",
            "--root_path",
            self.tmp,
            "--model_path",
            "org/model",
            "--out_dir",
            output,
        ]
        for task, text in (
            ("plan", "press(power)"),
            ("bbox", "[1,2,30,40]"),
            ("keypage", "yes"),
            ("close_loop", "press(power)"),
        ):
            data = self.tmp / task
            data.mkdir()
            self.row["conversations"][0]["value"] = text
            self.row["conversations"][1]["value"] = text
            (data / "A_oven_en.json").write_text(json.dumps([self.row]))
            if task == "plan":
                (data / "B_oven_en.jsonl").write_text(json.dumps(self.row))
            args.extend(["--" + task + "_data", data])
        self.run_cli(*args)
        for task, pattern, score in (
            ("plan", "summary_report*.txt", "Overall Exact Match Average: 1.000"),
            ("bbox", "bbox_summary_report.txt", "Average IoU: 1.0000"),
            ("keypage", "keypage_summary_report*.txt", "Accuracy: 1.0000"),
            ("close_loop", "merged_close_loop*.txt", "Exact Match Accuracy: 1.0000"),
        ):
            (path,) = (output / task).glob(pattern)
            self.assertIn(score, path.read_text())
        self.assertEqual(
            len((output / "plan/merged_plan_results.jsonl").read_text().splitlines()), 2
        )
        self.run_cli(*args, ok=False)
        self.image.unlink()
        self.run_cli(
            *args[:6],
            "--out_dir",
            self.tmp / "second",
            "--plan_data",
            self.tmp / "plan",
            ok=False,
        )


if __name__ == "__main__":
    unittest.main()
