#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate open-loop appliance plans with one model per GPU."""

import json
import logging
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from runtime import main, process_images
from tqdm import tqdm

__test__ = False

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def extract_file_info(filename):
    """Extract the appliance identifier, category and language from a filename."""
    name_without_ext = Path(filename).stem
    parts = name_without_ext.split("_", 2)

    if len(parts) >= 3:
        code = parts[0]
        appliance_type = parts[1]
        language = parts[2]
    elif len(parts) == 2:
        code = parts[0]
        appliance_type = parts[1]
        language = "unknown"
    else:
        code = name_without_ext
        appliance_type = "unknown"
        language = "unknown"

    return code, appliance_type, language


def run_pl_inference(llm, processor, test_data, output_file, max_new_tokens=1024):
    """Generate and save one plan per sample."""
    from vllm import SamplingParams

    try:
        eos_id = getattr(processor.tokenizer, "eos_token_id", None)
        stop_ids = [eos_id] if isinstance(eos_id, int) else None

        sampling_params = SamplingParams(
            temperature=0.1,
            top_p=0.001,
            repetition_penalty=1.05,
            max_tokens=max_new_tokens,
            stop_token_ids=stop_ids,
        )

        results = []

        for sample in tqdm(test_data, desc="PL Inference"):
            question = sample["conversations"][0]["value"]
            img_paths = sample.get("image", [])

            images, image_sizes = process_images(img_paths)

            messages = [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": question}]
                    + [{"image": img} for img in images],
                }
            ]

            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            multi_modal_data = {"image": [img for img in images]}

            llm_inputs = {
                "prompt": prompt,
                "multi_modal_data": multi_modal_data,
            }

            outputs = llm.generate([llm_inputs], sampling_params=sampling_params)
            generated = outputs[0].outputs[0].text.strip().lower()

            result = {
                "id": sample.get("id"),
                "task": sample.get("task", ""),
                "question": question,
                "answer": generated,
                "Ground Truth": sample["conversations"][1]["value"].lower(),
                "file_info": sample.get("file_info", {}),
                "image": sample.get("image", []),
            }
            results.append(result)

        with open(output_file, "w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

        logger.info(f"Predictions saved to {output_file}")
        return results

    except Exception as e:
        logger.exception(f"Inference failed: {str(e)}")
        raise


def exact_match_by_actions(pred_actions, gt_actions):
    """Compare atomic actions and arguments after normalization."""
    if not pred_actions or not gt_actions:
        return False

    if len(pred_actions) != len(gt_actions):
        return False

    for pred_action, gt_action in zip(pred_actions, gt_actions):
        pred_name = pred_action[0].strip().lower()
        gt_name = gt_action[0].strip().lower()
        if pred_name != gt_name:
            return False

        pred_params = [re.sub(r"\s+", "", p.strip()).lower() for p in pred_action[1]]
        gt_params = [re.sub(r"\s+", "", p.strip()).lower() for p in gt_action[1]]

        if len(pred_params) != len(gt_params):
            return False

        for pred_param, gt_param in zip(pred_params, gt_params):
            if pred_param != gt_param:
                return False

    return True


def score_plan(predicted: str, ground_truth: str) -> dict:
    """Return the exact and partial scores for a predicted plan."""
    if not predicted or not ground_truth:
        return {"exact_match": 0.0, "step_match": 0.0}

    pred_actions = parse_plan(predicted)
    gt_actions = parse_plan(ground_truth)

    if not pred_actions or not gt_actions:
        return {"exact_match": 0.0, "step_match": 0.0}

    exact_match = 1.0 if exact_match_by_actions(pred_actions, gt_actions) else 0.0

    step_match = step_by_step_match(pred_actions, gt_actions)

    return {"exact_match": exact_match, "step_match": step_match}


def step_by_step_match(pred_actions, gt_actions):
    """Credit the matching prefix up to the first incorrect action."""
    if not pred_actions or not gt_actions:
        return 0.0

    min_len = min(len(pred_actions), len(gt_actions))
    correct_count = 0

    for i in range(min_len):
        pred_action = pred_actions[i]
        gt_action = gt_actions[i]

        if pred_action[0] == gt_action[0] and pred_action[1] == gt_action[1]:
            correct_count += 1
        else:
            break

    return correct_count / len(gt_actions) if gt_actions else 0.0


def parse_plan(plan_text: str):
    """Parse an action sequence into names and arguments."""
    pattern = r"([A-Za-z]+)\(([^)]*)\)"
    actions = []
    for name, params in re.findall(pattern, plan_text):
        params = [p.strip() for p in params.split(",") if p.strip()]
        actions.append((name.strip(), params))
    return actions


def parameter_score(pred_params, gt_params):
    """Compare arguments with a relative penalty for numeric deviations."""
    if not gt_params:
        return 1.0 if not pred_params else 0.0

    scores = []
    for i, gt in enumerate(gt_params):
        if i < len(pred_params):
            scores.append(single_param_score(pred_params[i], gt))
        else:
            scores.append(0.0)
    return sum(scores) / len(scores)


def single_param_score(pred, gt):
    """Match text and score numeric differences separately."""
    pred, gt = pred.strip().lower(), gt.strip().lower()

    if pred == gt:
        return 1.0

    num_pred = extract_number(pred)
    num_gt = extract_number(gt)

    text_pred = re.sub(r"[\d\.°％%]+", "", pred).strip()
    text_gt = re.sub(r"[\d\.°％%]+", "", gt).strip()

    text_match = (
        1.0
        if (text_pred and text_gt and (text_pred in text_gt or text_gt in text_pred))
        else 0.0
    )

    num_score = 1.0
    if num_pred is not None and num_gt is not None and num_gt != 0:
        diff = abs(num_pred - num_gt)
        percent = min(diff / abs(num_gt), 1.0)
        num_score = round(1 - percent, 4)

    if text_pred or text_gt:
        return round(0.5 * text_match + 0.5 * num_score, 4)
    else:
        return num_score


def extract_number(s: str):
    """Extract the numeric component of a value such as a temperature."""
    m = re.search(r"(\d+(\.\d+)?)", s)
    return float(m.group(1)) if m else None


def evaluate_pl_results(
    inference_results, test_folder, model_name, custom_result_dir=None
):
    """Score plans and report results by source."""
    appliance_exact_scores = defaultdict(list)
    appliance_step_scores = defaultdict(list)
    file_results = []

    for result in inference_results:
        file_info = result.get("file_info", {})
        appliance_type = file_info.get("appliance_type", "unknown")

        predicted_plan = result.get("answer", "").strip()
        ground_truth = result.get("Ground Truth", "").strip()

        scores = score_plan(predicted_plan, ground_truth)

        file_result = {
            "file": file_info.get("filename", "unknown"),
            "code": file_info.get("code", "unknown"),
            "appliance_type": appliance_type,
            "language": file_info.get("language", "unknown"),
            "exact_match": scores["exact_match"],
            "step_match": scores["step_match"],
            "predicted": predicted_plan,
            "ground_truth": ground_truth,
        }

        file_results.append(file_result)
        appliance_exact_scores[appliance_type].append(scores["exact_match"])
        appliance_step_scores[appliance_type].append(scores["step_match"])

    generate_report(
        file_results,
        appliance_exact_scores,
        appliance_step_scores,
        test_folder,
        model_name,
        custom_result_dir,
    )


def generate_report(
    file_results,
    appliance_exact_scores,
    appliance_step_scores,
    test_folder,
    model_name,
    custom_result_dir=None,
):
    """Write a report for one group of predictions."""
    report = []
    report.append("=" * 80)
    report.append("PLAN EVALUATION REPORT - DUAL EVALUATION")
    report.append("=" * 80)
    report.append(f"Model: {model_name}")
    report.append(f"Test Folder: {test_folder}")
    report.append(f"Total Files: {len(file_results)}")
    report.append(f"Evaluation Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")

    report.append("BY APPLIANCE TYPE:")
    report.append("-" * 60)
    report.append(
        f"{'Appliance Type':<15} {'Exact Match':<12} {'Step Match':<12} {'Count':<8}"
    )
    report.append("-" * 60)

    for appliance_type in sorted(appliance_exact_scores.keys()):
        exact_scores = appliance_exact_scores[appliance_type]
        step_scores = appliance_step_scores[appliance_type]

        exact_avg = sum(exact_scores) / len(exact_scores) if exact_scores else 0.0
        step_avg = sum(step_scores) / len(step_scores) if step_scores else 0.0
        count = len(exact_scores)

        report.append(
            f"{appliance_type:<15} {exact_avg:<12.3f} {step_avg:<12.3f} {count:<8}"
        )

    report.append("")

    all_exact_scores = [result["exact_match"] for result in file_results]
    all_step_scores = [result["step_match"] for result in file_results]

    overall_exact_avg = (
        sum(all_exact_scores) / len(all_exact_scores) if all_exact_scores else 0.0
    )
    overall_step_avg = (
        sum(all_step_scores) / len(all_step_scores) if all_step_scores else 0.0
    )

    perfect_exact_matches = sum(1 for score in all_exact_scores if score == 1.0)
    perfect_step_matches = sum(1 for score in all_step_scores if score == 1.0)

    report.append("OVERALL STATISTICS:")
    report.append("-" * 60)
    report.append(f"Overall Exact Match Average: {overall_exact_avg:.3f}")
    report.append(f"Overall Step Match Average:  {overall_step_avg:.3f}")
    report.append(
        f"Perfect Exact Matches (1.0): {perfect_exact_matches}/{len(all_exact_scores)} "
        f"({(perfect_exact_matches/len(all_exact_scores)*100 if all_exact_scores else 0):.1f}%)"
    )
    report.append(
        f"Perfect Step Matches (1.0):  {perfect_step_matches}/{len(all_step_scores)} "
        f"({(perfect_step_matches/len(all_step_scores)*100 if all_step_scores else 0):.1f}%)"
    )
    report.append("")

    report.append("DETAILED RESULTS:")
    report.append("-" * 80)
    report.append(f"{'File':<25} {'Appliance':<12} {'Exact':<8} {'Step':<8}")
    report.append("-" * 80)

    for result in sorted(
        file_results, key=lambda x: (x["appliance_type"], -x["exact_match"])
    ):
        report.append(
            f"{result['file']:<25} {result['appliance_type']:<12} "
            f"{result['exact_match']:<8.3f} {result['step_match']:<8.3f}"
        )

    if custom_result_dir:
        save_base = custom_result_dir
    else:
        save_base = "results/plan"
    os.makedirs(save_base, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = Path(save_base) / f"dual_evaluation_report_{timestamp}.txt"

    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print("\n".join(report))
    logger.info(f"Scoring report saved to {report_file}")

    generate_summary_report(
        file_results,
        appliance_exact_scores,
        appliance_step_scores,
        model_name,
        timestamp,
        custom_result_dir,
    )


def generate_summary_report(
    file_results,
    appliance_exact_scores,
    appliance_step_scores,
    model_name,
    timestamp,
    custom_result_dir=None,
):
    """Summarize results across groups."""
    summary = []
    summary.append("=" * 100)
    summary.append("SUMMARY STATISTICS BY APPLIANCE TYPE")
    summary.append("=" * 100)
    summary.append(f"Model: {model_name}")
    summary.append(f"Evaluation Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    summary.append("")

    summary.append("APPLIANCE TYPE SUMMARY:")
    summary.append("-" * 80)
    summary.append(
        f"{'Appliance Type':<20} {'Exact Match Avg':<15} {'Step Match Avg':<15} "
        f"{'Count':<8} {'Exact Perfect':<12} {'Step Perfect':<12}"
    )
    summary.append("-" * 80)

    for appliance_type in sorted(appliance_exact_scores.keys()):
        exact_scores = appliance_exact_scores[appliance_type]
        step_scores = appliance_step_scores[appliance_type]

        exact_avg = sum(exact_scores) / len(exact_scores) if exact_scores else 0.0
        step_avg = sum(step_scores) / len(step_scores) if step_scores else 0.0
        count = len(exact_scores)

        exact_perfect = sum(1 for score in exact_scores if score == 1.0)
        step_perfect = sum(1 for score in step_scores if score == 1.0)

        summary.append(
            f"{appliance_type:<20} {exact_avg:<15.3f} {step_avg:<15.3f} "
            f"{count:<8} {exact_perfect:<12} {step_perfect:<12}"
        )

    summary.append("")

    all_exact_scores = [result["exact_match"] for result in file_results]
    all_step_scores = [result["step_match"] for result in file_results]

    overall_exact_avg = (
        sum(all_exact_scores) / len(all_exact_scores) if all_exact_scores else 0.0
    )
    overall_step_avg = (
        sum(all_step_scores) / len(all_step_scores) if all_step_scores else 0.0
    )
    total_count = len(file_results)

    overall_exact_perfect = sum(1 for score in all_exact_scores if score == 1.0)
    overall_step_perfect = sum(1 for score in all_step_scores if score == 1.0)

    summary.append("OVERALL SUMMARY:")
    summary.append("-" * 80)
    summary.append(f"Total Files: {total_count}")
    summary.append(f"Overall Exact Match Average: {overall_exact_avg:.3f}")
    summary.append(f"Overall Step Match Average:  {overall_step_avg:.3f}")
    summary.append(
        f"Overall Exact Perfect: {overall_exact_perfect}/{total_count} "
        f"({(overall_exact_perfect/total_count*100 if total_count else 0):.1f}%)"
    )
    summary.append(
        f"Overall Step Perfect:  {overall_step_perfect}/{total_count} "
        f"({(overall_step_perfect/total_count*100 if total_count else 0):.1f}%)"
    )

    if custom_result_dir:
        save_base = custom_result_dir
    else:
        save_base = "results/plan"
    os.makedirs(save_base, exist_ok=True)

    summary_file = Path(save_base) / f"summary_report_{timestamp}.txt"

    with open(summary_file, "w", encoding="utf-8") as f:
        f.write("\n".join(summary))

    logger.info(f"Summary saved to {summary_file}")


def test_totally_same(input_jsonl):
    """Score JSONL predictions and write a companion text report."""
    input_jsonl = Path(input_jsonl)
    total = 0
    exact_correct = 0
    step_sum = 0.0
    per_item_scores = []
    non_exact_cases = []

    with input_jsonl.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_no}: {e}") from e

            total += 1
            pred = data.get("answer", "").strip()
            gt = data.get("Ground Truth", "").strip()

            scores = score_plan(pred, gt)

            exact = 1.0 if scores.get("exact_match", 0.0) == 1.0 else 0.0
            step = float(scores.get("step_match", 0.0))

            exact_correct += exact
            step_sum += step

            per_item_scores.append(
                {"id": data.get("id"), "exact": exact, "step": round(step, 6)}
            )

            if exact == 0.0:
                non_exact_cases.append(
                    {
                        "id": data.get("id"),
                        "step": round(step, 6),
                        "predicted": pred,
                        "ground_truth": gt,
                    }
                )

    exact_acc = exact_correct / total if total else 0.0
    step_acc = step_sum / total if total else 0.0

    print(f"Total: {total}")
    print(f"Exact Match Accuracy: {exact_acc:.4f}")
    print(f"Step Match Accuracy:  {step_acc:.4f}")

    txt_path = input_jsonl.with_suffix(".txt")
    with txt_path.open("w", encoding="utf-8") as ft:
        ft.write(f"Total: {total}\n")
        ft.write(f"Exact Match Accuracy: {exact_acc:.4f}\n")
        ft.write(f"Step Match Accuracy:  {step_acc:.4f}\n\n")

        ft.write("Per-item scores:\n")
        for item in per_item_scores:
            ft.write(json.dumps(item, ensure_ascii=False) + "\n")

        ft.write("\nNon-exact cases (gt vs pred):\n")
        for item in non_exact_cases:
            ft.write(f"ID: {item.get('id', 'N/A')}\n")
            ft.write(f"Step Match: {item.get('step', 0):.6f}\n")
            ft.write(f"Predicted-----:\n{item.get('predicted', '')}\n")
            ft.write(f"\nGround Truth--:\n{item.get('ground_truth', '')}\n")
            ft.write("-" * 80 + "\n")

    print(f"All results saved to: {txt_path.absolute()}")


if __name__ == "__main__":
    main("plan")
