#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate closed-loop action adjustments."""

import json
import logging
import re
from datetime import datetime
from pathlib import Path

from runtime import main, process_images
from tqdm import tqdm

__test__ = False

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("close_loop_eval")


def extract_file_info(filename):
    """Extract appliance metadata from the filename."""

    parts = Path(filename).stem.split("_")
    if len(parts) >= 3:
        code = parts[0]
        appliance_type = parts[1]
        language = parts[2] if len(parts) > 2 else "en"
        return code, appliance_type, language
    return filename, "unknown", "en"


def parse_plan(plan_text: str):
    """Parse action names and arguments."""
    pattern = r"([A-Za-z]+)\(([^)]*)\)"
    actions = []
    for name, params in re.findall(pattern, plan_text):
        params = [p.strip() for p in params.split(",") if p.strip()]
        actions.append((name.strip(), params))
    return actions


def compare_action_params(pred_action, gt_action):
    pred_name = pred_action[0].strip().lower()
    gt_name = gt_action[0].strip().lower()
    if pred_name != gt_name:
        return False

    pred_params = [re.sub(r"\s+", "", p.strip()).lower() for p in pred_action[1]]
    gt_params = [re.sub(r"\s+", "", p.strip()).lower() for p in gt_action[1]]

    if len(pred_params) != len(gt_params):
        return False

    if len(gt_params) in (0, 1):
        return pred_params == gt_params

    if len(gt_params) == 2:
        return pred_params == gt_params

    # The benchmark ignores the intermediate argument of three-argument actions.
    if len(gt_params) == 3:
        return pred_params[0] == gt_params[0] and pred_params[2] == gt_params[2]

    return pred_params == gt_params


def exact_match_by_actions(pred_actions, gt_actions):
    if len(pred_actions) != len(gt_actions):
        return False

    for pred_action, gt_action in zip(pred_actions, gt_actions):
        if not compare_action_params(pred_action, gt_action):
            return False

    return True


def step_by_step_match(pred_actions, gt_actions):
    if not pred_actions or not gt_actions:
        return 0.0

    min_len = min(len(pred_actions), len(gt_actions))
    correct_count = 0

    for i in range(min_len):
        if compare_action_params(pred_actions[i], gt_actions[i]):
            correct_count += 1
        else:
            break

    return correct_count / len(gt_actions) if gt_actions else 0.0


def score_plan(predicted: str, ground_truth: str) -> dict:
    """Compute exact and partial action scores."""
    if not predicted or not ground_truth:
        return {"exact_match": 0.0, "step_match": 0.0}

    pred_actions = parse_plan(predicted)
    gt_actions = parse_plan(ground_truth)

    if not pred_actions or not gt_actions:
        return {"exact_match": 0.0, "step_match": 0.0}

    exact_match = 1.0 if exact_match_by_actions(pred_actions, gt_actions) else 0.0

    step_match = step_by_step_match(pred_actions, gt_actions)

    return {"exact_match": exact_match, "step_match": step_match}


def test_totally_same(input_jsonl):
    """Write action scores next to a prediction file."""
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
            gt = data.get("Ground Truth", "").strip().lower()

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

    logger.info(f"Total: {total}")
    logger.info(f"Exact Match Accuracy: {exact_acc:.4f}")
    logger.info(f"Step Match Accuracy:  {step_acc:.4f}")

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

    logger.info(f"All results saved to: {txt_path.absolute()}")


def run_close_loop_inference(
    llm,
    processor,
    test_data,
    output_file,
    max_new_tokens=512,
):
    """Generate one closed-loop response per sample."""
    from vllm import SamplingParams

    results = []

    for sample in tqdm(test_data, desc="Processing samples"):
        try:
            img_paths = sample.get("image", [])

            if isinstance(img_paths, str):
                img_paths = [img_paths]
            elif not isinstance(img_paths, list):
                logger.error(
                    f"Error processing sample {sample.get('id', 'unknown')}: invalid image field type {type(img_paths)}"
                )
                continue
            if not img_paths:
                logger.warning(
                    f"No images found for sample {sample.get('id', 'unknown')}"
                )
                continue

            images, image_sizes = process_images(img_paths)

            conversations = sample.get("conversations", [])
            user_message = None
            assistant_message = None

            for conv in conversations:
                if conv.get("from") == "human":
                    user_message = conv.get("value", "")
                elif conv.get("from") == "gpt":
                    assistant_message = conv.get("value", "")

            if not user_message:
                logger.warning(
                    f"No user message found for sample {sample.get('id', 'unknown')}"
                )
                continue

            messages = [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": user_message}]
                    + [{"image": img} for img in images],
                }
            ]

            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            multi_modal_data = {"image": [img for img in images]}

            sampling_params = SamplingParams(
                temperature=0.25,
                max_tokens=max_new_tokens,
                stop=None,
            )

            llm_inputs = {"prompt": prompt, "multi_modal_data": multi_modal_data}
            outputs = llm.generate([llm_inputs], sampling_params=sampling_params)

            if outputs and len(outputs) > 0:
                generated_text = outputs[0].outputs[0].text.strip().lower()

                if "\n" in generated_text:
                    generated_text = generated_text.split("\n")[0].strip()

                pred_actions = parse_plan(generated_text)
                if pred_actions:
                    first_action = pred_actions[0]
                    first_step = f"{first_action[0]}({', '.join(first_action[1])})"
                    generated_text = first_step

                result = {
                    "id": sample.get("id", ""),
                    "file_info": sample.get("file_info", {}),
                    "image": img_paths,
                    "question": user_message,
                    "answer": generated_text,
                    "Ground Truth": (assistant_message or "").strip().lower(),
                    "timestamp": datetime.now().isoformat(),
                }

                results.append(result)

                with open(output_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")

            else:
                logger.warning(
                    f"No output generated for sample {sample.get('id', 'unknown')}"
                )

        except Exception as e:
            logger.error(f"Error processing sample {sample.get('id', 'unknown')}: {e}")
            raise

    return results


if __name__ == "__main__":
    main("close_loop")
