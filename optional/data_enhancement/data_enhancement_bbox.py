#!/usr/bin/env python3
"""Select additional grounding data based on average IoU."""
import json
import logging
import os
import random
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SUMMARY_FILE_NAME = "bbox_summary_report.txt"


def collect_random_half(enhancement_dir):
    """Sample half of the examples from each pool file."""
    collected = []

    if not os.path.exists(enhancement_dir):
        logger.warning(f"Missing augmentation pool: {enhancement_dir}")
        return collected

    json_files = [
        p
        for p in Path(enhancement_dir).rglob("*.json")
        if p.is_file() and not p.name.endswith("checkpoint.json")
    ]

    if not json_files:
        logger.warning(f"No JSON files in {enhancement_dir}")
        return collected

    rng = random.Random(42)

    logger.info(f"Sampling half of each of {len(json_files)} files")

    for json_file in json_files:
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                content = json.load(f)
                if not isinstance(content, list):
                    content = [content]
                if not content:
                    continue
                sample_size = max(1, len(content) // 2)
                subset = (
                    rng.sample(content, sample_size)
                    if sample_size < len(content)
                    else content
                )
                collected.extend(subset)
                logger.info(
                    f"{json_file.name}: {len(content)} samples, selected {len(subset)}"
                )
        except json.JSONDecodeError as e:
            logger.warning(f"Invalid JSON in {json_file.name}: {e}")
        except Exception as e:
            logger.error(f"Cannot process {json_file.name}: {e}")

    logger.info(f"Collected {len(collected)} additional samples")
    return collected


def process_error_results(result_dir, iteration_dir):
    """Read the grounding report and sample if performance is below threshold."""
    enhancement_dir = os.path.join(iteration_dir, "data_enhancement_bbox")

    logger.info(f"Reading evaluation results in {result_dir}")

    result_path = Path(result_dir)
    summary_candidates = list(result_path.glob("bbox_summary_report*.txt"))
    if not summary_candidates:
        summary_candidates = list(result_path.rglob("bbox_summary_report*.txt"))

    if not summary_candidates:
        logger.warning("Missing bbox_summary_report*.txt. Aggregate predictions first.")
        try:
            existing_files = [p.name for p in result_path.iterdir() if p.is_file()]
            logger.info(f"Contents of {result_dir}: {existing_files}")
        except Exception as e:
            logger.debug(f"Cannot list directory: {e}")
        return []

    summary_candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    summary_file = summary_candidates[0]
    logger.info(f"Using report {summary_file}")

    average_iou = None
    all_boxes_mean = None

    with summary_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("Mean IoU over all box samples"):
                all_boxes_mean = float(line.rsplit(":", 1)[-1])
            if line.startswith("Average IoU:"):
                try:
                    average_iou = float(line.split(":")[1])
                except ValueError:
                    logger.warning(f"Cannot parse average IoU: {line}")

    # Legacy reports listed a valid-only average before the all-sample metric.
    if all_boxes_mean is not None:
        average_iou = all_boxes_mean
    if average_iou is None:
        logger.warning("Missing average IoU, skipping augmentation")
        return []

    logger.info(f"Average IoU: {average_iou:.4f}")

    if average_iou >= 0.5:
        logger.info("Average IoU reached 0.5, skipping augmentation")
        return []

    logger.info("Average IoU below 0.5, sampling additional data")
    return collect_random_half(enhancement_dir)


def main():
    """Write grounding examples and augmentation statistics."""
    if len(sys.argv) < 5:
        print(
            "Usage: python data_enhancement_bbox.py <config_dir> <new_data_dir> <result_dir> <iteration>"
        )
        print("Arguments")
        print("  config_dir: log directory for this iteration")
        print("  new_data_dir: output directory for additional training data")
        print("  result_dir: bounding box predictions and report directory")
        print("  iteration: index of the experiment round")
        sys.exit(1)

    config_dir = sys.argv[1]
    new_data_dir = sys.argv[2]
    result_dir = sys.argv[3]
    iteration = int(sys.argv[4])

    logger.info("Bounding box augmentation")
    logger.info(f"  Configuration: {config_dir}")
    logger.info(f"  Output directory: {new_data_dir}")
    logger.info(f"  Results: {result_dir}")
    logger.info(f"  Iteration: {iteration}")

    os.makedirs(new_data_dir, exist_ok=True)
    os.makedirs(config_dir, exist_ok=True)

    if config_dir.endswith("/log"):
        iteration_dir = os.path.dirname(config_dir)
    else:
        iteration_dir = config_dir
    logger.info(f"Iteration directory: {iteration_dir}")

    collected_data = process_error_results(result_dir, iteration_dir)

    if not collected_data:
        logger.warning("No matching data found")
        return

    logger.info(f"Writing {len(collected_data)} collected samples")

    if collected_data:
        output_file = os.path.join(new_data_dir, f"enhanced_bbox_iter_{iteration}.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(collected_data, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved {len(collected_data)} additional samples to {output_file}")

        summary = {
            "iteration": iteration,
            "total_collected_samples": len(collected_data),
            "source_dir": result_dir,
            "enhancement_dir": os.path.join(iteration_dir, "data_enhancement_bbox"),
            "output_file": output_file,
        }

        summary_file = os.path.join(
            config_dir, f"enhancement_bbox_summary_iter_{iteration}.json"
        )
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        logger.info(f"Bounding box augmentation report saved to {summary_file}")

        print("Bounding box augmentation statistics")
        print(f"  Collected: {len(collected_data)}")
        print(f"  Output: {output_file}")

    else:
        logger.warning("No samples collected")

    logger.info("Bounding box augmentation complete")


if __name__ == "__main__":
    main()
