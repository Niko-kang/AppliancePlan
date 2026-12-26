#!/usr/bin/env python3
"""Select additional page examples based on recall and F1."""
import json
import logging
import os
import random
import re
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SUMMARY_PATTERN = re.compile(r"keypage_summary_report.*\\.txt$")


def extract_image_filename(image_path):
    """Get the filename component of an image path."""
    if isinstance(image_path, list):
        if not image_path:
            return None
        image_path = image_path[-1]

    if isinstance(image_path, str):
        return os.path.basename(image_path)

    return None


def extract_metrics_from_summary(summary_file: Path):
    """Read recall and F1 from a classification report."""
    recall = None
    f1 = None

    with summary_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("Recall"):
                try:
                    recall = float(line.split(":")[1])
                except ValueError:
                    logger.warning(f"Cannot parse recall: {line}")
            elif line.startswith("F1 Score"):
                try:
                    f1 = float(line.split(":")[1])
                except ValueError:
                    logger.warning(f"Cannot parse F1: {line}")

    return recall, f1


def collect_random_half(enhancement_dir):
    """Sample half of each source file."""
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
    """Decide whether to augment from recall and F1."""
    enhancement_dir = os.path.join(iteration_dir, "data_enhancement_keypage")

    logger.info(f"Reading evaluation results in {result_dir}")

    result_path = Path(result_dir)
    print(result_path)
    # summary_files = [
    #     p for p in result_path.rglob("*.txt") if SUMMARY_PATTERN.match(p.name)
    # ]
    summary_files = list(result_path.glob("keypage_summary_report*.txt"))

    if not summary_files:
        logger.warning("Missing key-page report, skipping augmentation")
        return []

    summary_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    summary_file = summary_files[0]
    logger.info(f"Using report {summary_file}")

    recall, f1 = extract_metrics_from_summary(summary_file)

    if recall is None or f1 is None:
        logger.warning("Missing recall or F1, skipping augmentation")
        return []

    logger.info(f"Recall: {recall:.4f}, F1: {f1:.4f}")

    if recall >= 0.7 and f1 >= 0.7:
        logger.info("Recall and F1 reached 0.7, skipping augmentation")
        return []

    logger.info("Below threshold, sampling additional data")
    return collect_random_half(enhancement_dir)


def main():
    """Write key-page examples and augmentation statistics."""
    if len(sys.argv) < 5:
        print(
            "Usage: python data_enhancement_keypage.py <config_dir> <new_data_dir> <result_dir> <iteration>"
        )
        print("Arguments")
        print("  config_dir: log directory for this iteration")
        print("  new_data_dir: output directory for additional training data")
        print("  result_dir: evaluation directory containing JSONL files")
        print("  iteration: index of the experiment round")
        sys.exit(1)

    config_dir = sys.argv[1]
    new_data_dir = sys.argv[2]
    result_dir = sys.argv[3]
    iteration = int(sys.argv[4])

    logger.info("Key-page augmentation")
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
        output_file = os.path.join(
            new_data_dir, f"enhanced_keypage_iter_{iteration}.json"
        )
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(collected_data, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved {len(collected_data)} additional samples to {output_file}")

        summary = {
            "iteration": iteration,
            "total_collected_samples": len(collected_data),
            "source_dir": result_dir,
            "enhancement_dir": os.path.join(iteration_dir, "data_enhancement_keypage"),
            "output_file": output_file,
        }

        summary_file = os.path.join(
            config_dir, f"enhancement_keypage_summary_iter_{iteration}.json"
        )
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        logger.info(f"Key-page augmentation report saved to {summary_file}")

        print("Key-page augmentation statistics")
        print(f"  Collected: {len(collected_data)}")
        print(f"  Output: {output_file}")

    else:
        logger.warning("No samples collected")

    logger.info("Key-page augmentation complete")


if __name__ == "__main__":
    main()
