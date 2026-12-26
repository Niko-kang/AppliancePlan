#!/usr/bin/env python3
"""Merge prediction shards from a single task and compute its metrics."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from runtime import MODULES, input_files


def read_results(directory, test_data_path, task=None):
    files = sorted(directory.glob("*_inference_*.jsonl"))
    if not files:
        raise ValueError(f"No inference shards found under {directory}")
    expected = None
    if test_data_path:
        expected = {}
        for path in input_files(Path(test_data_path)):
            with path.open(encoding="utf-8") as f:
                size = (
                    sum(bool(line.strip()) for line in f)
                    if path.suffix == ".jsonl"
                    else len(json.load(f))
                )
            expected[path.stem] = size
    results = []
    for path in files:
        before = len(results)
        with path.open(encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("Expected an object")
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
                results.append(row)
        count = len(results) - before
        if not count:
            raise ValueError(f"Empty prediction file: {path}")
        if expected is not None:
            stem = path.name.rsplit("_inference_", 1)[0]
            prefixes = [task] if task else MODULES
            matches = [
                k for k in expected if any(stem == f"{name}_{k}" for name in prefixes)
            ]
            if not matches and stem in expected:
                matches = [stem]
            if len(matches) != 1 or expected.pop(matches[0]) != count:
                raise ValueError(
                    f"Unexpected, duplicate or incomplete prediction file: {path}"
                )
    if expected:
        raise ValueError(f"Missing predictions for {sorted(expected)}")
    return results


def report_grounding(rows, directory):
    boxes, distances, hits, point_distances, masks = [], [], [], [], []
    box_count = 0
    for row in rows:
        metrics = row.get("metrics") or {}
        if (row.get("coord_type") or metrics.get("type")) == "points":
            for key, values in (
                ("hit_rate", hits),
                ("avg_distance", point_distances),
                ("mask_accuracy", masks),
            ):
                if metrics.get(key) is not None:
                    values.append(metrics[key])
            continue
        box_count += 1
        iou = metrics.get("iou", row.get("IoU"))
        if iou is None or not (row.get("gt_coords") or row.get("gt_bbox")):
            continue
        if not 0 <= iou <= 1:
            raise ValueError(f"Invalid IoU: {iou}")
        boxes.append(iou)
        distance = metrics.get("center_distance", row.get("center_distance"))
        if distance is not None and math.isfinite(distance):
            distances.append(distance)
    lines = [
        "Grounding evaluation",
        f"Total samples: {len(rows)}",
        f"Valid bbox pairs: {len(boxes)}",
        f"Unscored bbox samples: {box_count-len(boxes)}",
        f"Point samples: {len(rows)-box_count}",
    ]
    if boxes:
        above = sum(iou >= 0.5 for iou in boxes)
        lines += [
            f"Average IoU: {mean(boxes):.4f}",
            f"IoU >= 0.5 ratio: {above}/{len(boxes)} ({above/len(boxes):.2%})",
        ]
    if box_count:
        lines.append(
            f"Mean IoU over all box samples (unscored = 0): {sum(boxes)/box_count:.4f}"
        )
    if distances:
        lines.append(f"Average center distance: {mean(distances):.2f} px")
    for label, values in (
        ("Point hit rate", hits),
        ("Point distance (px)", point_distances),
        ("Mask accuracy", masks),
    ):
        if values:
            lines.append(f"{label}: {mean(values):.4f} ({len(values)} samples)")
    (directory / "bbox_summary_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


def aggregate(test_script, result_dir, test_data_path="", model_name="", root_path=""):
    directory = Path(result_dir)
    task = next(k for k, v in MODULES.items() if test_script == v + ".py")
    rows = read_results(directory, test_data_path, task)
    merged = directory / f"merged_{task}_results.jsonl"
    with merged.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    if task == "bbox":
        report_grounding(rows, directory)
    elif task == "close_loop":
        from test_close_loop import test_totally_same

        test_totally_same(merged)
    elif task == "keypage":
        from test_keypage import evaluate_keypage_results

        evaluate_keypage_results(rows, test_data_path, model_name, str(directory))
    else:
        from test import evaluate_pl_results

        evaluate_pl_results(rows, test_data_path, model_name, str(directory))
    return True


def aggregate_bbox_results(result_dir):
    return aggregate("test_bbox.py", result_dir)


def aggregate_plan_results(result_dir, test_data_path, model_name, root_path):
    return aggregate("test.py", result_dir, test_data_path, model_name, root_path)


def aggregate_keypage_results(result_dir, test_data_path, model_name, root_path):
    return aggregate(
        "test_keypage.py", result_dir, test_data_path, model_name, root_path
    )


def aggregate_close_loop_results(result_dir, root_path):
    return aggregate("test_close_loop.py", result_dir, root_path=root_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test_script", required=True, choices=[m + ".py" for m in MODULES.values()]
    )
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--test_data_path", default="")
    parser.add_argument("--model_name", default="")
    parser.add_argument("--root_path", default="")
    parser.add_argument("--eval_name", default="")
    args = parser.parse_args()
    aggregate(
        args.test_script,
        args.result_dir,
        args.test_data_path,
        args.model_name,
        args.root_path,
    )
