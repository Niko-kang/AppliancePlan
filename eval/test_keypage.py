#!/usr/bin/env python3
"""Classify manual pages and compute binary classification metrics."""

import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from runtime import main, process_images

try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except Exception:  # pragma: no cover
    HAS_MATPLOTLIB = False

__test__ = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def page_label(text):
    """Prefer an explicit decision. Never classify arbitrary substrings as positives."""
    text = " ".join(text.lower().strip().split())
    decision = re.match(r"^(?:answer:\s*)?(yes|no)\b", text)
    if decision:
        return decision[1]
    if re.fullmatch(r"(?:this is )?(?:a )?product overview(?: page)?[.!]?", text):
        return "yes"
    if re.fullmatch(
        r"(?:this is )?(?:not|isn't) (?:a )?product overview(?: page)?[.!]?", text
    ):
        return "no"
    return "invalid"


def classify_result(row):
    """Recompute labels from raw responses when re-scoring old shards."""
    pred = page_label(row.get("generated_text_raw", row.get("prediction", "")))
    gt = page_label(row.get("ground_truth_raw", row.get("ground_truth", "")))
    if gt == "invalid":
        raise ValueError(f"Invalid page reference for {row.get('id')}")
    return dict(row, prediction=pred, ground_truth=gt, correct=pred == gt)


def run_keypage_inference(
    model, processor, data_item: Dict[str, Any], gpu_id: int
) -> Dict[str, Any]:
    """Generate page relevance predictions."""
    try:
        from vllm import SamplingParams

        conversations = data_item.get("conversations", [])
        question = None
        for conv in conversations:
            if conv.get("from") == "human":
                question = conv.get("value", "")
                break

        if not question:
            logger.warning(
                f"No human question found in data item {data_item.get('id', 'unknown')}, using default question"
            )
            question = "Please judge whether this page comprehensively introduces the appliance components. Answer with 'yes' or 'no' only."

        img_paths = data_item.get("image", [])
        if not img_paths:
            logger.warning("No images found in data item")
            return None

        if isinstance(img_paths, str):
            img_paths = [img_paths]
        elif not isinstance(img_paths, list):
            logger.error(f"Invalid image format: {type(img_paths)}")
            return None

        images, _ = process_images(img_paths)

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

        sampling_params = SamplingParams(
            temperature=0.1,
            max_tokens=10,
            stop=["\n", ".", "!", "?"],
        )

        outputs = model.generate([llm_inputs], sampling_params=sampling_params)

        if outputs and len(outputs) > 0:
            generated_text_raw = outputs[0].outputs[0].text

            generated_text = generated_text_raw.strip().lower()

            gt_label_raw = data_item["conversations"][1]["value"]

            result = {
                "id": data_item.get("id", f"item_{int(time.time())}"),
                "image_paths": img_paths,
                "question": question,
                "ground_truth_raw": gt_label_raw,
                "generated_text": generated_text,
                "generated_text_raw": generated_text_raw,
                "gpu_id": gpu_id,
            }

            return classify_result(result)
        else:
            logger.warning("No output generated for data item")
            return None

    except Exception as e:
        raise RuntimeError(f"Key-page inference failed: {e}") from e


def calculate_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute binary metrics with safe handling of empty classes."""
    if not results:
        return {}

    results = [classify_result(row) for row in results]
    y_true = [r["ground_truth"] for r in results]
    y_pred = [r["prediction"] for r in results]

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == "yes" and p == "yes")
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == "no" and p == "no")
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == "no" and p == "yes")
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == "yes" and p != "yes")
    total = len(y_true)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    )
    invalid_no = sum(t == "no" and p == "invalid" for t, p in zip(y_true, y_pred))
    invalid_yes = y_pred.count("invalid") - invalid_no
    cm_list = [[tn, fp, invalid_no], [fn - invalid_yes, tp, invalid_yes]]

    metrics = {
        "invalid": y_pred.count("invalid"),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "confusion_matrix_array": cm_list,
        "total_samples": len(results),
        "correct_predictions": sum(r["correct"] for r in results),
    }

    return metrics


def plot_confusion_matrix(cm, labels, title, save_path):
    """Plot a labeled confusion matrix."""
    if not HAS_MATPLOTLIB:
        logger.warning(
            "matplotlib not available; skip confusion matrix plotting: %s", save_path
        )
        return
    plt.figure(figsize=(8, 6))
    im = plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(labels))
    plt.xticks(np.arange(3), [*labels, "invalid"])
    plt.yticks(tick_marks, labels)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def evaluate_keypage_results(
    results: List[Dict[str, Any]], data_dir: str, model_name: str, result_dir: str
):
    """Report key-page classification results."""
    if not results:
        logger.warning("No results to evaluate")
        return

    logger.info(f"Evaluating {len(results)} keypage results for model {model_name}")

    metrics = calculate_metrics(results)

    if not metrics:
        logger.error("Failed to calculate metrics")
        return

    os.makedirs(result_dir, exist_ok=True)

    model_name_for_file = Path(model_name).name
    cm = np.array(metrics["confusion_matrix_array"])
    labels = ["no", "yes"]
    cm_path = os.path.join(
        result_dir, f"keypage_confusion_matrix_{model_name_for_file}.png"
    )
    plot_confusion_matrix(
        cm, labels, f"Keypage Confusion Matrix - {model_name}", cm_path
    )

    report_file = os.path.join(
        result_dir, f"keypage_summary_report_{model_name_for_file}.txt"
    )
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write(f"Keypage Test Results - {model_name}\n")
        f.write("=" * 80 + "\n")
        f.write(f"Data Directory: {data_dir}\n")
        f.write(f"Total Samples: {metrics['total_samples']}\n")
        f.write(f"Correct Predictions: {metrics['correct_predictions']}\n")
        f.write(f"Invalid responses: {metrics['invalid']}\n")
        f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"Precision: {metrics['precision']:.4f}\n")
        f.write(f"Recall: {metrics['recall']:.4f}\n")
        f.write(f"F1 Score: {metrics['f1_score']:.4f}\n")
        f.write("\n")
        f.write("Confusion Matrix:\n")
        f.write(f"  True Negative:  {metrics['confusion_matrix']['true_negative']}\n")
        f.write(f"  False Positive: {metrics['confusion_matrix']['false_positive']}\n")
        f.write(f"  False Negative: {metrics['confusion_matrix']['false_negative']}\n")
        f.write(f"  True Positive:  {metrics['confusion_matrix']['true_positive']}\n")
        f.write("\n")
        f.write("Matrix columns: no, yes, invalid\n")
        for label, values in zip(labels, cm):
            f.write(f"{label}: {values.tolist()}\n")

    logger.info(f"✓ Keypage evaluation completed for {model_name}")
    logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall: {metrics['recall']:.4f}")
    logger.info(f"  F1 Score: {metrics['f1_score']:.4f}")
    logger.info(f"  Results saved to: {result_dir}")


if __name__ == "__main__":
    main("keypage")
