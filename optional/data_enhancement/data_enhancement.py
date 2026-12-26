#!/usr/bin/env python3
"""Sample additional planning examples when exact match is below threshold."""

import json
import logging
import os
import random
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EXACT_THRESHOLD = float(os.getenv("PLAN_ENHANCEMENT_THRESHOLD", 0.7))
SAMPLE_RATIO = 0.5
RNG_SEED = int(os.getenv("PLAN_ENHANCEMENT_SEED", 42))
SUMMARY_PREFIX = "summary_report_"
OUTPUT_FILENAME_TEMPLATE = "enhanced_plan_iter_{iteration}.json"
SUMMARY_OUTPUT_TEMPLATE = "enhancement_plan_summary_iter_{iteration}.json"


def usage():
    print(
        "Usage: python data_enhancement.py <config_dir> <new_data_dir> <result_dir> <iteration>"
    )
    print("Arguments")
    print("  config_dir: log directory for this iteration")
    print("  new_data_dir: output directory for additional training data")
    print("  result_dir: evaluation output directory")
    print("  iteration: integer round index")


def resolve_iteration_dir(config_dir: str) -> Path:
    cfg_path = Path(config_dir)
    if cfg_path.name == "log":
        return cfg_path.parent
    return cfg_path


def find_latest_summary(result_dir: Path):
    summary_files = list(result_dir.glob(f"{SUMMARY_PREFIX}*.txt"))
    if not summary_files:
        summary_files = list(result_dir.rglob(f"{SUMMARY_PREFIX}*.txt"))
    if not summary_files:
        return None
    summary_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return summary_files[0]


def parse_exact_match(summary_file: Path):
    try:
        with summary_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("Overall Exact Match Average"):
                    try:
                        value = float(line.split(":")[1].strip())
                        return value
                    except (IndexError, ValueError):
                        logger.warning(f"Cannot parse exact match: {line}")
                        return None
    except Exception as exc:
        logger.warning(f"Cannot read {summary_file}: {exc}")
    return None


def collect_random_samples(enhancement_dir: Path):
    rng = random.Random(RNG_SEED)
    collected = []

    if not enhancement_dir.exists():
        logger.warning(f"Missing augmentation pool: {enhancement_dir}")
        return collected

    json_files = [
        p
        for p in enhancement_dir.rglob("*.json")
        if p.is_file() and not p.name.endswith("checkpoint.json")
    ]

    if not json_files:
        logger.warning(f"No JSON files in {enhancement_dir}")
        return collected

    logger.info(
        f"Sampling from {len(json_files)} files at {int(SAMPLE_RATIO * 100)}% per file"
    )

    for json_file in json_files:
        try:
            with json_file.open("r", encoding="utf-8") as f:
                content = json.load(f)
                if not isinstance(content, list):
                    content = [content]
                if not content:
                    continue
                sample_size = max(1, int(len(content) * SAMPLE_RATIO))
                sample_size = min(sample_size, len(content))
                subset = (
                    rng.sample(content, sample_size)
                    if sample_size < len(content)
                    else content
                )
                collected.extend(subset)
                logger.info(
                    f"{json_file.name}: {len(content)} samples, selected {len(subset)}"
                )
        except json.JSONDecodeError as exc:
            logger.warning(f"Invalid JSON in {json_file.name}: {exc}")
        except Exception as exc:
            logger.error(f"Cannot process {json_file.name}: {exc}")

    logger.info(f"Collected {len(collected)} additional samples")
    return collected


def save_enhanced_data(samples, new_data_dir: Path, iteration: int):
    if not samples:
        logger.warning("No samples selected, skipping output")
        return None, 0

    os.makedirs(new_data_dir, exist_ok=True)
    output_path = new_data_dir / OUTPUT_FILENAME_TEMPLATE.format(iteration=iteration)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    logger.info(f"Saved {len(samples)} additional samples to {output_path}")
    return output_path, len(samples)


def save_summary(
    summary_path: Path, iteration: int, metric: float, sample_count: int, output_path
):
    summary = {
        "iteration": iteration,
        "exact_match_threshold": EXACT_THRESHOLD,
        "exact_match_value": metric,
        "enhancement_triggered": metric < EXACT_THRESHOLD,
        "enhanced_samples": sample_count,
        "summary_file_used": str(summary_path),
        "enhanced_file": str(output_path) if output_path else None,
    }

    summary_output = summary_path.parent / SUMMARY_OUTPUT_TEMPLATE.format(
        iteration=iteration
    )
    with summary_output.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info(f"Augmentation report saved to {summary_output}")


def main():
    if len(sys.argv) < 5:
        usage()
        sys.exit(1)

    config_dir = Path(sys.argv[1])
    new_data_dir = Path(sys.argv[2])
    result_dir = Path(sys.argv[3])
    iteration = int(sys.argv[4])

    logger.info("Planning augmentation")
    logger.info(f"  Configuration: {config_dir}")
    logger.info(f"  Output directory: {new_data_dir}")
    logger.info(f"  Results: {result_dir}")
    logger.info(f"  Iteration: {iteration}")

    iteration_dir = resolve_iteration_dir(config_dir)
    enhancement_dir = iteration_dir / "data_enhancement"

    summary_file = find_latest_summary(result_dir)
    if not summary_file:
        logger.warning("No summary_report_*.txt found, skipping augmentation")
        return

    logger.info(f"Using report {summary_file}")

    exact_match = parse_exact_match(summary_file)
    if exact_match is None:
        logger.warning(
            "Cannot parse Overall Exact Match Average, skipping augmentation"
        )
        return

    logger.info(f"Overall exact match: {exact_match:.4f}")

    if exact_match >= EXACT_THRESHOLD:
        logger.info("Exact match reached %.2f, skipping augmentation", EXACT_THRESHOLD)
        return

    samples = collect_random_samples(enhancement_dir)
    if not samples:
        logger.warning("No additional samples available")
        return

    output_path, sample_count = save_enhanced_data(samples, new_data_dir, iteration)
    if output_path:
        save_summary(summary_file, iteration, exact_match, sample_count, output_path)

    logger.info("Planning augmentation complete")


if __name__ == "__main__":
    main()
