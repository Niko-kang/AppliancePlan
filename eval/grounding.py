"""One target per image/query. Missing predictions stay in the recall denominator."""
import math
from collections import defaultdict
from itertools import groupby
from statistics import mean


def average_precision(detections, targets):
    """Integrate the all-points precision envelope, grouping equal confidence scores."""
    curve = []
    seen = hits = 0
    for _, group in groupby(sorted(detections, reverse=True), key=lambda x: x[0]):
        previous = hits
        for _, is_hit in group:
            seen += 1
            hits += is_hit
        curve.append((hits - previous, hits / seen))
    area = best = 0.0
    for new_hits, precision in reversed(curve):
        best = max(best, precision)
        area += new_hits * best
    return area / targets


def grounding_summary(rows):
    ious, distances, hits, point_distances, masks = [], [], [], [], []
    targets = defaultdict(int)
    detections = defaultdict(list)
    ranked = labeled = True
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
        label = row.get("part_name")
        labeled &= bool(label)
        targets[label] += 1
        iou = metrics.get("iou", row.get("IoU"))
        if (
            iou is None
            or metrics.get("valid_prediction") is False
            or not (row.get("gt_coords") or row.get("gt_bbox"))
        ):
            continue
        if not 0 <= iou <= 1:
            raise ValueError(f"Invalid IoU: {iou}")
        ious.append(iou)
        score = row.get("confidence")
        if score is None or not math.isfinite(score):
            ranked = False
        else:
            detections[label].append((score, iou >= 0.5))
        distance = metrics.get("center_distance", row.get("center_distance"))
        if distance is not None and math.isfinite(distance):
            distances.append(distance)

    count = sum(targets.values())
    lines = [
        "Grounding evaluation",
        f"Total samples: {len(rows)}",
        f"Box samples: {count}",
        f"Valid bbox pairs: {len(ious)}",
        f"Invalid predictions (IoU = 0): {count-len(ious)}",
        f"Point samples: {len(rows)-count}",
    ]
    if count:
        above = sum(iou >= 0.5 for iou in ious)
        lines += [
            f"Average IoU: {sum(ious)/count:.8f}",
            f"IoU >= 0.5 ratio: {above}/{count} ({above/count:.2%})",
        ]
        if ious:
            lines.append(f"Valid-only IoU: {mean(ious):.4f}")
        if ranked and labeled:
            ap = [
                average_precision(detections[label], total)
                for label, total in targets.items()
            ]
            lines.append(f"Diagnostic mAP@0.5 (by part_name): {mean(ap):.6f}")
        else:
            lines.append(
                "Diagnostic mAP@0.5 unavailable: missing part_name or confidence"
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
    return "\n".join(lines) + "\n"
