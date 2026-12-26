#!/usr/bin/env python3
import json
import logging
import math
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from runtime import main, process_images
from tqdm import tqdm

__test__ = False

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("bbox_eval")


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 56 * 56,
    max_pixels: int = 14 * 14 * 4 * 1280,
):
    """Rescales the image so that the following conditions are met:
    1. Both dimensions (height and width) are divisible by 'factor'.
    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].
    3. The aspect ratio of the image is maintained as closely as possible.
    """
    if height < factor or width < factor:
        raise ValueError(
            f"height:{height} or width:{width} must be larger than factor:{factor}"
        )
    elif max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def reverse_convert_to_original_format(
    bbox_new, orig_height, orig_width, new_height, new_width
):
    """Project bounding boxes back to the original image dimensions."""
    scale_w = new_width / orig_width
    scale_h = new_height / orig_height

    x1_new, y1_new, x2_new, y2_new = bbox_new

    x1 = round(x1_new / scale_w)
    y1 = round(y1_new / scale_h)
    x2 = round(x2_new / scale_w)
    y2 = round(y2_new / scale_h)

    x1 = max(0, min(x1, orig_width - 1))
    y1 = max(0, min(y1, orig_height - 1))
    x2 = max(0, min(x2, orig_width - 1))
    y2 = max(0, min(y2, orig_height - 1))

    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    return [x1, y1, x2, y2]


def reverse_convert_points_to_original(
    points, orig_height, orig_width, new_height, new_width
):
    """Project points back to the original image dimensions."""
    if not points:
        return []

    scale_w = new_width / orig_width
    scale_h = new_height / orig_height

    original_points = []
    for point in points:
        x_new, y_new = point
        x = round(x_new / scale_w)
        y = round(y_new / scale_h)

        x = max(0, min(x, orig_width - 1))
        y = max(0, min(y, orig_height - 1))
        original_points.append([x, y])

    return original_points


def parse_coordinates_from_text(text):
    """Extract boxes or points from model output."""
    coordinates = []
    coord_type = None  # 'points' or 'bbox'

    json_bbox_match = re.search(r'\{"bbox_2d":\s*\[([^\]]+)\]\}', text)
    if json_bbox_match:
        coords_str = json_bbox_match.group(1)
        try:
            coords = [float(x.strip()) for x in coords_str.split(",")]
            if len(coords) == 4:
                coordinates.append(coords)
                coord_type = "bbox"
                return coordinates, coord_type
        except Exception:
            pass

    full_list_match = re.search(r"\[((?:\([^)]+\))(?:,\s*\([^)]+\))*)\]", text)
    if full_list_match:
        content = full_list_match.group(1)
        tuple_pattern = r"\(([^)]+)\)"
        tuple_matches = re.findall(tuple_pattern, content)

        for tuple_match in tuple_matches:
            try:
                coords = [float(x.strip()) for x in tuple_match.split(",")]
                if len(coords) == 2:
                    coordinates.append(coords)
                    if coord_type is None:
                        coord_type = "points"
                elif len(coords) == 4:
                    coordinates.append(coords)
                    if coord_type is None:
                        coord_type = "bbox"
            except (ValueError, AttributeError):
                continue

        if coordinates:
            return coordinates, coord_type

    single_list_pattern = r"\[([\d.,\s-]+)\]"
    single_matches = re.findall(single_list_pattern, text)

    for match in single_matches:
        try:
            coords = [float(x.strip()) for x in match.split(",")]
            if len(coords) == 2:
                coordinates.append(coords)
                if coord_type is None:
                    coord_type = "points"
            elif len(coords) == 4:
                coordinates.append(coords)
                if coord_type is None:
                    coord_type = "bbox"
        except ValueError:
            continue

    m = re.search(r"bbox_2d\s*[:=]\s*\[([^\]]+)\]", text)
    if m:
        try:
            nums = [float(x.strip()) for x in m.group(1).split(",")]
            if len(nums) == 4:
                return [nums], "bbox"
        except Exception:
            pass

    if coordinates:
        return coordinates, coord_type
    return None, None


def extract_bbox(text):
    """Read the first box from a grounding response."""
    coords, coord_type = parse_coordinates_from_text(text)
    if coord_type == "bbox" and coords and len(coords) > 0:
        if len(coords) == 1:
            return coords[0]
    return None


def scale_pred_to_original(pred_bbox, orig_w, orig_h):
    """Map predicted box coordinates to the source resolution."""
    if pred_bbox is None:
        return None

    x1, y1, x2, y2 = [float(v) for v in pred_bbox]

    X1 = int(round(x1))
    Y1 = int(round(y1))
    X2 = int(round(x2))
    Y2 = int(round(y2))

    x1o, x2o = sorted((X1, X2))
    y1o, y2o = sorted((Y1, Y2))
    x1o = max(0, min(x1o, orig_w - 1))
    y1o = max(0, min(y1o, orig_h - 1))
    x2o = max(0, min(x2o, orig_w - 1))
    y2o = max(0, min(y2o, orig_h - 1))
    if x2o <= x1o or y2o <= y1o:
        return None
    return [x1o, y1o, x2o, y2o]


def calculate_iou(b1, b2):
    """Compute intersection over union for two xyxy boxes."""
    if not b1 or not b2:
        return 0.0
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def center_distance(boxA, boxB):
    """Return the pixel distance between box centers."""
    cxA = (boxA[0] + boxA[2]) / 2
    cyA = (boxA[1] + boxA[3]) / 2
    cxB = (boxB[0] + boxB[2]) / 2
    cyB = (boxB[1] + boxB[3]) / 2
    return ((cxA - cxB) ** 2 + (cyA - cyB) ** 2) ** 0.5


def point_distance(p1, p2):
    """Return Euclidean distance in pixels."""
    return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5


def calculate_mask_accuracy(pred_points, mask_path, orig_height=None, orig_width=None):
    """Measure the fraction of points inside the foreground mask."""
    if not pred_points or not mask_path:
        return None

    if not os.path.exists(mask_path):
        logger.warning(f"Mask file not found: {mask_path}")
        return None

    try:
        mask_img = Image.open(mask_path)
        mask = np.array(mask_img) / 255.0

        if len(mask.shape) > 2:
            mask = mask[:, :, 0]

        mask_height, mask_width = mask.shape

        is_normalized = False
        if orig_height and orig_width:
            is_normalized = all(0 <= x <= 1 and 0 <= y <= 1 for x, y in pred_points)

        correct_count = 0

        for x, y in pred_points:
            if is_normalized and orig_height and orig_width:
                x = int(round(x * orig_width))
                y = int(round(y * orig_height))
            else:
                x = int(round(x))
                y = int(round(y))

            if 0 <= x < mask_width and 0 <= y < mask_height:
                if mask[y, x] > 0.5:
                    correct_count += 1

        accuracy = correct_count / len(pred_points) if pred_points else 0.0
        return accuracy

    except Exception as e:
        logger.warning(f"Error calculating mask accuracy for {mask_path}: {e}")
        return None


def evaluate_points(
    pred_points,
    gt_points,
    threshold=5.0,
    mask_path=None,
    orig_height=None,
    orig_width=None,
):
    """Compare predicted points to references and an optional mask."""
    result = {
        "avg_distance": None,
        "min_distance": None,
        "hit_rate": 0.0,
        "num_pred": len(pred_points) if pred_points else 0,
        "num_gt": len(gt_points) if gt_points else 0,
        "mask_accuracy": None,
    }

    if not pred_points or not gt_points:
        return result

    distances = []
    for pred_p in pred_points:
        min_dist = float("inf")
        for gt_p in gt_points:
            dist = point_distance(pred_p, gt_p)
            min_dist = min(min_dist, dist)
        distances.append(min_dist)

    gt_hits = []
    for gt_p in gt_points:
        min_dist = float("inf")
        for pred_p in pred_points:
            dist = point_distance(pred_p, gt_p)
            min_dist = min(min_dist, dist)
        gt_hits.append(min_dist <= threshold)

    avg_distance = sum(distances) / len(distances) if distances else None
    min_distance = min(distances) if distances else None
    hit_rate = sum(gt_hits) / len(gt_hits) if gt_hits else 0.0

    result.update(
        {
            "avg_distance": avg_distance,
            "min_distance": min_distance,
            "hit_rate": hit_rate,
            "all_distances": distances,
        }
    )

    if mask_path:
        mask_acc = calculate_mask_accuracy(
            pred_points, mask_path, orig_height, orig_width
        )
        result["mask_accuracy"] = mask_acc

    return result


def draw_and_save(
    img_path, pred_coords, gt_coords, coord_type, metrics, out_dir, base_name
):
    """Overlay predicted and reference geometry on the source image."""
    os.makedirs(out_dir, exist_ok=True)

    try:
        from PIL import ImageOps

        img = Image.open(img_path).convert("RGB")
        img = ImageOps.exif_transpose(img)
    except Exception as e:
        logger.warning(f"Cannot load image {img_path}: {e}")
        return

    draw = ImageDraw.Draw(img)
    w, h = img.size

    def _draw_box(bbox, color, text=None):
        """Draw an xyxy box."""
        if not bbox:
            return
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]

        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        if x2 <= x1 or y2 <= y1:
            return

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        if text:
            ty = max(0, y1 - 15)
            draw.text((x1, ty), text, fill=color)

    def _draw_points(points, color, text=None, radius=3):
        """Mark each point on the image."""
        if not points:
            return
        for i, point in enumerate(points):
            x, y = [int(round(v)) for v in point]

            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))

            draw.ellipse(
                [x - radius, y - radius, x + radius, y + radius],
                fill=color,
                outline=color,
            )

            if text and i == 0:
                ty = max(0, y - 15)
                draw.text((x, ty), text, fill=color)

    if coord_type == "bbox":
        _draw_box(gt_coords[0] if gt_coords else None, (0, 255, 0), "GT")
        pred_label = (
            f"Pred (IoU={metrics.get('iou', 0):.3f})"
            if metrics.get("iou") is not None
            else "Pred"
        )
        _draw_box(pred_coords[0] if pred_coords else None, (255, 0, 0), pred_label)
    elif coord_type == "points":
        _draw_points(gt_coords, (0, 255, 0), "GT", radius=4)
        hit_rate = metrics.get("hit_rate", 0)
        avg_dist = metrics.get("avg_distance", 0)
        if avg_dist is not None:
            pred_label = f"Pred (HR={hit_rate:.2f}, AvgDist={avg_dist:.1f})"
        else:
            pred_label = "Pred"
        _draw_points(pred_coords, (255, 0, 0), pred_label, radius=3)

    out_path = os.path.join(out_dir, f"{base_name}.png")
    img.save(out_path)


def run_bbox_inference(
    llm,
    processor,
    test_data,
    output_file,
    max_new_tokens=512,
    visualize_dir=None,
    gpu_id=0,
):
    """Generate grounding responses and record geometry and metrics."""
    from vllm import SamplingParams

    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=0.001,
        max_tokens=max_new_tokens,
        stop_token_ids=[processor.tokenizer.eos_token_id],
    )

    results = []
    total = 0

    bbox_stats = {"valid": 0, "iou_sum": 0.0, "dist_sum": 0.0, "above_05": 0}
    points_stats = {
        "valid": 0,
        "dist_sum": 0.0,
        "hit_sum": 0.0,
        "mask_accuracy_sum": 0.0,
        "mask_valid": 0,
    }

    sample_id = 0
    for i, sample in enumerate(tqdm(test_data, desc="Coordinate Inference")):
        try:
            question = sample["conversations"][0]["value"]

            gt_text = sample["conversations"][1]["value"]
            gt_coords, gt_coord_type = parse_coordinates_from_text(gt_text)

            if not gt_coords:
                try:
                    gt_json = json.loads(gt_text)
                    if isinstance(gt_json, dict) and "bbox_2d" in gt_json:
                        gt_coords = [gt_json["bbox_2d"]]
                        gt_coord_type = "bbox"
                except Exception:
                    pass

            img_paths = sample.get("image", [])
            if isinstance(img_paths, str):
                img_paths = [img_paths]
            images, _ = process_images(img_paths)

            if not gt_coords:
                raise ValueError(f"Sample {i}: expected a box or point reference")
            mask_path = sample.get("mask_path")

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
            outputs = llm.generate(
                [{"prompt": prompt, "multi_modal_data": multi_modal_data}],
                sampling_params=sampling_params,
            )
            pred_text = outputs[0].outputs[0].text.strip()

            pred_coords, pred_coord_type = parse_coordinates_from_text(pred_text)

            orig_width, orig_height = images[-1].size
            new_height, new_width = smart_resize(orig_height, orig_width)

            reference_coords = gt_coords
            metrics = {}
            coord_type = gt_coord_type or pred_coord_type
            if pred_coords and gt_coords and coord_type:
                if (
                    pred_coord_type
                    and gt_coord_type
                    and pred_coord_type != gt_coord_type
                ):
                    logger.warning(
                        f"Sample {i}: Coord type mismatch (pred: {pred_coord_type}, gt: {gt_coord_type})"
                    )
                    pred_coords = None
                    gt_coords = reference_coords
                else:
                    if pred_coord_type == "bbox":
                        pred_bbox = reverse_convert_to_original_format(
                            pred_coords[0],
                            orig_height,
                            orig_width,
                            new_height,
                            new_width,
                        )
                        gt_bbox = reverse_convert_to_original_format(
                            gt_coords[0], orig_height, orig_width, new_height, new_width
                        )
                        if pred_bbox and gt_bbox:
                            iou = calculate_iou(pred_bbox, gt_bbox)
                            dist = center_distance(gt_bbox, pred_bbox)
                            metrics = {
                                "iou": iou,
                                "center_distance": dist,
                                "type": "bbox",
                            }
                            bbox_stats["valid"] += 1
                            bbox_stats["iou_sum"] += iou
                            bbox_stats["dist_sum"] += dist
                            if iou >= 0.5:
                                bbox_stats["above_05"] += 1
                            pred_coords = [pred_bbox]
                            gt_coords = [gt_bbox]
                        else:
                            pred_coords = None
                            gt_coords = reference_coords
                    elif pred_coord_type == "points":
                        pred_points = reverse_convert_points_to_original(
                            pred_coords, orig_height, orig_width, new_height, new_width
                        )
                        gt_points = reverse_convert_points_to_original(
                            gt_coords, orig_height, orig_width, new_height, new_width
                        )
                        if pred_points and gt_points:
                            point_metrics = evaluate_points(
                                pred_points,
                                gt_points,
                                mask_path=mask_path,
                                orig_height=orig_height,
                                orig_width=orig_width,
                            )
                            metrics = {**point_metrics, "type": "points"}
                            points_stats["valid"] += 1
                            if point_metrics["avg_distance"] is not None:
                                points_stats["dist_sum"] += point_metrics[
                                    "avg_distance"
                                ]
                                points_stats["hit_sum"] += point_metrics["hit_rate"]

                            if point_metrics.get("mask_accuracy") is not None:
                                points_stats["mask_accuracy_sum"] += point_metrics[
                                    "mask_accuracy"
                                ]
                                points_stats["mask_valid"] += 1
                            pred_coords = pred_points
                            gt_coords = gt_points
                        else:
                            pred_coords = None
                            gt_coords = reference_coords

            total += 1

            res = {
                "id": sample.get("id", sample_id),
                "question": question,
                "answer_raw": pred_text,
                "coord_type": gt_coord_type,
                "pred_coords": pred_coords,
                "gt_coords": gt_coords,
                "metrics": metrics,
                "image_paths": img_paths,
                "mask_path": mask_path,
                "orig_size": [orig_width, orig_height],
            }
            results.append(res)

            if visualize_dir:
                base_name = f"{Path(img_paths[-1] if img_paths else 'unknown').stem}_{sample_id}_{gpu_id}"
                draw_and_save(
                    img_paths[-1],
                    pred_coords,
                    gt_coords,
                    coord_type,
                    metrics,
                    out_dir=os.path.join(visualize_dir, "images"),
                    base_name=base_name,
                )
            sample_id += 1

        except Exception as e:
            raise RuntimeError(f"Sample {i} failed: {e}") from e

    with open(output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    txt_file = output_file.replace(".jsonl", ".txt")
    with open(txt_file, "w", encoding="utf-8") as f:
        f.write(f"Total samples: {total}\n\n")

        f.write("=== BBox Evaluation ===\n")
        f.write(f"Valid bbox pairs: {bbox_stats['valid']}\n")
        if bbox_stats["valid"] > 0:
            f.write(f"Average IoU: {bbox_stats['iou_sum']/bbox_stats['valid']:.4f}\n")
            f.write(
                f"Average center distance: {bbox_stats['dist_sum']/bbox_stats['valid']:.2f} px\n"
            )
            f.write(
                f"IoU >= 0.5 ratio: {bbox_stats['above_05']}/{bbox_stats['valid']} ({bbox_stats['above_05']/bbox_stats['valid']:.2%})\n"
            )
        else:
            f.write("No valid bbox pairs\n")

        f.write("\n=== Points Evaluation ===\n")
        f.write(f"Valid points pairs: {points_stats['valid']}\n")
        if points_stats["valid"] > 0:
            f.write(
                f"Average point distance: {points_stats['dist_sum']/points_stats['valid']:.2f} px\n"
            )
            f.write(
                f"Average hit rate: {points_stats['hit_sum']/points_stats['valid']:.2%}\n"
            )

            if points_stats.get("mask_valid", 0) > 0:
                mask_acc = (
                    points_stats["mask_accuracy_sum"] / points_stats["mask_valid"]
                )
                f.write(
                    f"Mask accuracy: {mask_acc:.4f} ({points_stats['mask_valid']}/{points_stats['valid']} samples with mask)\n"
                )
        else:
            f.write("No valid points pairs\n")

    logger.info(f"Saved results to {output_file}")
    if bbox_stats["valid"] > 0:
        logger.info(
            f"BBox - Average IoU: {bbox_stats['iou_sum']/bbox_stats['valid']:.4f}"
        )
    if points_stats["valid"] > 0:
        logger.info(
            f"Points - Average distance: {points_stats['dist_sum']/points_stats['valid']:.2f} px, Hit rate: {points_stats['hit_sum']/points_stats['valid']:.2%}"
        )
        if points_stats.get("mask_valid", 0) > 0:
            mask_acc = points_stats["mask_accuracy_sum"] / points_stats["mask_valid"]
            logger.info(
                f"Points - Mask accuracy: {mask_acc:.4f} ({points_stats['mask_valid']}/{points_stats['valid']} samples)"
            )

    return results


if __name__ == "__main__":
    main("bbox")
