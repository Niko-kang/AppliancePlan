#!/usr/bin/env python3
"""Identify incorrect actions in predicted plans."""
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from find_error import find_error_steps

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def analyze_errors(result_dir, config_dir, iteration):
    """Compare each prediction with its reference and record mismatched steps."""
    logger.info("Analyzing errors")
    logger.info(f"  Results: {result_dir}")
    logger.info(f"  Configuration: {config_dir}")
    logger.info(f"  Iteration: {iteration}")

    total_errors = 0
    total_samples = 0
    error_samples = []

    result_files = list(Path(result_dir).glob("*_inference_*.jsonl"))

    if not result_files:
        logger.warning(f"No inference files in {result_dir}")
        return {
            "total_samples": 0,
            "total_errors": 0,
            "error_rate": 0.0,
            "error_samples": [],
            "iteration": iteration,
        }

    logger.info(f"Found {len(result_files)} prediction files")

    for result_file in result_files:
        logger.info(f"Reading {result_file.name}")

        with open(result_file, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if line.strip():
                    try:
                        data = json.loads(line)
                        total_samples += 1
                        predicted = data.get("answer", "").strip()
                        ground_truth = data.get("Ground Truth", "").strip()

                        error_steps = find_error_steps(ground_truth, predicted)

                        if error_steps:
                            total_errors += len(error_steps)
                            error_sample = {
                                "id": data.get("id", ""),
                                "predicted": predicted,
                                "ground_truth": ground_truth,
                                "error_steps": error_steps,
                                "error_count": len(error_steps),
                                "file_info": data.get("file_info", {}),
                                "line_number": line_no,
                            }
                            error_samples.append(error_sample)

                            logger.debug(
                                f"Sample {data.get('id', '')} has {len(error_steps)} incorrect steps: {error_steps}"
                            )

                    except json.JSONDecodeError as e:
                        raise ValueError(f"Invalid JSON on line {line_no}: {e}") from e
                    except Exception as e:
                        raise ValueError(f"Cannot process line {line_no}: {e}") from e

    error_rate = len(error_samples) / total_samples if total_samples > 0 else 0.0

    error_analysis = {
        "total_samples": total_samples,
        "total_errors": total_errors,
        "error_rate": error_rate,
        "error_samples": error_samples,
        "iteration": iteration,
        "result_dir": result_dir,
        "config_dir": config_dir,
    }

    error_analysis_file = os.path.join(
        config_dir, f"error_analysis_iter_{iteration}.json"
    )
    with open(error_analysis_file, "w", encoding="utf-8") as f:
        json.dump(error_analysis, f, ensure_ascii=False, indent=2)

    logger.info("Analysis complete")
    logger.info(f"  Samples: {total_samples}")
    logger.info(f"  Errors: {total_errors}")
    logger.info(f"  Error rate: {error_rate:.3f}")
    logger.info(f"  Samples with errors: {len(error_samples)}")
    logger.info(f"  Results saved to {error_analysis_file}")

    return error_analysis


def generate_error_summary(error_analysis):
    """Write summary statistics and up to twenty examples."""
    total_samples = error_analysis["total_samples"]
    total_errors = error_analysis["total_errors"]
    error_rate = error_analysis["error_rate"]
    error_samples = error_analysis["error_samples"]
    iteration = error_analysis["iteration"]

    summary = []
    summary.append("=" * 100)
    summary.append(f"Error summary for iteration {iteration}")
    summary.append("=" * 100)
    summary.append(f"Generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    summary.append(f"Samples: {total_samples}")
    summary.append(f"Errors: {total_errors}")
    summary.append(f"Error rate: {error_rate:.3f} ({error_rate*100:.1f}%)")
    summary.append(f"Samples with errors: {len(error_samples)}")
    summary.append(f"Correct samples: {total_samples - len(error_samples)}")
    summary.append("")

    if error_samples:
        summary.append("Examples with errors")
        summary.append("-" * 100)

        error_samples_sorted = sorted(
            error_samples, key=lambda x: x["error_count"], reverse=True
        )

        for i, sample in enumerate(error_samples_sorted[:20]):
            summary.append(f"{i+1}. Sample ID: {sample['id']}")
            summary.append(f"   Error count: {sample['error_count']}")
            summary.append(f"   Incorrect steps: {sample['error_steps']}")
            summary.append(
                f"   Source: {sample.get('file_info', {}).get('filename', 'N/A')}"
            )
            summary.append("   Prediction:")
            summary.append(f"     {sample['predicted']}")
            summary.append("   Reference:")
            summary.append(f"     {sample['ground_truth']}")
            summary.append("")

        if len(error_samples) > 20:
            summary.append(
                f"... and {len(error_samples) - 20} more samples with errors"
            )

    summary.append("=" * 100)

    return "\n".join(summary)


def generate_detailed_error_log(error_analysis):
    """Write the full per-sample error log."""
    total_samples = error_analysis["total_samples"]
    total_errors = error_analysis["total_errors"]
    error_rate = error_analysis["error_rate"]
    error_samples = error_analysis["error_samples"]
    iteration = error_analysis["iteration"]

    log = []
    log.append("=" * 120)
    log.append(f"Detailed error log for iteration {iteration}")
    log.append("=" * 120)
    log.append(f"Generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.append(f"Results: {error_analysis.get('result_dir', 'N/A')}")
    log.append(f"Configuration: {error_analysis.get('config_dir', 'N/A')}")
    log.append("")

    log.append("Statistics")
    log.append("-" * 120)
    log.append(f"Samples: {total_samples}")
    log.append(f"Errors: {total_errors}")
    log.append(f"Error rate: {error_rate:.3f} ({error_rate*100:.1f}%)")
    log.append(f"Samples with errors: {len(error_samples)}")
    log.append(f"Correct samples: {total_samples - len(error_samples)}")
    log.append("")

    if error_samples:
        error_step_counts = {}
        for sample in error_samples:
            for step in sample["error_steps"]:
                error_step_counts[step] = error_step_counts.get(step, 0) + 1

        log.append("Errors by step")
        log.append("-" * 120)
        for step, count in sorted(error_step_counts.items()):
            log.append(f"Step {step}: {count} errors")
        log.append("")

        log.append("All samples with errors")
        log.append("-" * 120)

        error_samples_sorted = sorted(
            error_samples, key=lambda x: x["error_count"], reverse=True
        )

        for i, sample in enumerate(error_samples_sorted):
            log.append(f"Sample {i+1}/{len(error_samples)}")
            log.append(f"  Sample ID: {sample['id']}")
            log.append(f"  Error count: {sample['error_count']}")
            log.append(f"  Incorrect steps: {sample['error_steps']}")
            log.append(f"  Source: {sample.get('file_info', {})}")
            log.append(f"  Line: {sample.get('line_number', 'N/A')}")
            log.append("  Prediction:")
            log.append(f"    {sample['predicted']}")
            log.append("  Reference:")
            log.append(f"    {sample['ground_truth']}")
            log.append("")

    log.append("=" * 120)
    log.append(f"Log completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.append("=" * 120)

    return "\n".join(log)


def main():
    """Analyze a single experiment round."""
    if len(sys.argv) < 4:
        print("Usage: python error_analysis.py <result_dir> <config_dir> <iteration>")
        print("Arguments")
        print("  result_dir: evaluation output directory")
        print("  config_dir: experiment configuration directory")
        print("  iteration: current round")
        sys.exit(1)

    result_dir = sys.argv[1]
    config_dir = sys.argv[2]
    iteration = int(sys.argv[3])

    if not os.path.exists(result_dir):
        print(f"Missing results directory: {result_dir}")
        sys.exit(1)

    if not os.path.exists(config_dir):
        print(f"Missing configuration directory: {config_dir}")
        sys.exit(1)

    try:
        error_analysis = analyze_errors(result_dir, config_dir, iteration)

        summary = generate_error_summary(error_analysis)

        os.makedirs(config_dir, exist_ok=True)

        summary_file = os.path.join(config_dir, f"error_summary_iter_{iteration}.txt")
        with open(summary_file, "w", encoding="utf-8") as f:
            f.write(summary)

        detailed_log = generate_detailed_error_log(error_analysis)

        detailed_log_file = os.path.join(
            config_dir, f"error_detailed_log_iter_{iteration}.txt"
        )
        with open(detailed_log_file, "w", encoding="utf-8") as f:
            f.write(detailed_log)

        print(summary)
        print(f"Summary saved to {summary_file}")
        print(f"Detailed log saved to {detailed_log_file}")

        print("Error analysis")
        print(f"  Samples: {error_analysis['total_samples']}")
        print(f"  Errors: {error_analysis['total_errors']}")
        print(f"  Error rate: {error_analysis['error_rate']:.3f}")
        print(f"  Samples with errors: {len(error_analysis['error_samples'])}")

    except Exception as e:
        logger.error(f"Error analysis failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
