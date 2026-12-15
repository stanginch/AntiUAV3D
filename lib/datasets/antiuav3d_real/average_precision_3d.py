import numpy as np
from typing import List
from collections import defaultdict


def calculate_center_distance(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute the Euclidean distance between two 3D box centers."""
    center1 = box1[:3]
    center2 = box2[:3]
    return np.linalg.norm(center1 - center2)


def match_boxes_by_distance(pred_boxes: np.ndarray,
                            gt_boxes: np.ndarray,
                            threshold: float) -> np.ndarray:
    """Greedily match boxes from smallest to largest center distance and return index pairs within the threshold."""
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.empty((0, 2), dtype=int)

    distances = np.zeros((len(pred_boxes), len(gt_boxes)))
    for i, pred_box in enumerate(pred_boxes):
        for j, gt_box in enumerate(gt_boxes):
            distances[i, j] = calculate_center_distance(pred_box, gt_box)

    # Consider only pairs within the threshold, starting with the closest centers.
    matches = []
    used_gt = set()
    used_pred = set()

    pred_indices, gt_indices = np.where(distances <= threshold)
    if len(pred_indices) > 0:
        valid_distances = distances[pred_indices, gt_indices]
        sorted_indices = np.argsort(valid_distances)

        for idx in sorted_indices:
            pred_idx = pred_indices[idx]
            gt_idx = gt_indices[idx]

            if pred_idx not in used_pred and gt_idx not in used_gt:
                matches.append([pred_idx, gt_idx])
                used_pred.add(pred_idx)
                used_gt.add(gt_idx)

    return np.array(matches) if matches else np.empty((0, 2), dtype=int)


def calculate_ap_for_recall_points(precisions: np.ndarray,
                                   recalls: np.ndarray,
                                   recall_points: np.ndarray) -> float:
    """Take the maximum achievable precision at each specified recall level and average those values."""
    if len(precisions) == 0:
        return 1, []

    sorted_indices = np.argsort(recalls)
    recalls = recalls[sorted_indices]
    precisions = precisions[sorted_indices]

    interpolated_precisions = []
    for recall_point in recall_points:
        valid_indices = recalls >= recall_point
        if np.any(valid_indices):
            max_precision = np.max(precisions[valid_indices])
            interpolated_precisions.append(max_precision)
        else:
            interpolated_precisions.append(0.0)

    return np.mean(interpolated_precisions), interpolated_precisions


def calculate_object_detection_3dap(pred_boxes: np.ndarray,
                           pred_scores: np.ndarray,
                           pred_frame_id: np.ndarray,
                           gt_boxes: np.ndarray,
                           gt_frame_id: np.ndarray,
                           matching_thresholds: List[float] = [1,2,4],
                           recall_number: int = 40,
                           max_distance: float = 100) -> tuple[float, list[float], list[list[float]]]:
    """Match boxes by 3D center distance per frame and return mean AP, per-threshold AP, and interpolated precision."""

    pred_boxes = np.array(pred_boxes)
    pred_scores = np.array(pred_scores)
    pred_frame_id = np.array(pred_frame_id)
    gt_boxes = np.array(gt_boxes)
    gt_frame_id = np.array(gt_frame_id)

    recall_points = np.linspace(0, 1, recall_number)

    frame_ids = np.unique(np.concatenate([pred_frame_id, gt_frame_id]))

    pred_by_frame = defaultdict(list)
    gt_by_frame = defaultdict(list)

    for i, frame_id in enumerate(pred_frame_id):
        pred_by_frame[frame_id].append(i)

    for i, frame_id in enumerate(gt_frame_id):
        gt_by_frame[frame_id].append(i)

    threshold_aps = []

    precisions_values = []

    for match_threshold in matching_thresholds:
        all_scores = []
        all_matches = []
        total_gt_count = 0

        for frame_id in frame_ids:
            pred_indices = pred_by_frame.get(frame_id, [])
            gt_indices = gt_by_frame.get(frame_id, [])

            if not pred_indices:
                total_gt_count += len(gt_indices)
                continue

            if not gt_indices:
                frame_scores = pred_scores[pred_indices]
                all_scores.extend(frame_scores)
                all_matches.extend([False] * len(frame_scores))
                continue

            frame_pred_boxes = pred_boxes[pred_indices]
            frame_gt_boxes = gt_boxes[gt_indices]
            frame_scores = pred_scores[pred_indices]
            pred_distances = np.linalg.norm(frame_pred_boxes[:, :3], axis=1)
            mask_pred = pred_distances<= max_distance
            frame_pred_boxes = frame_pred_boxes[mask_pred]
            frame_scores = frame_scores[mask_pred]

            gt_distances = np.linalg.norm(frame_gt_boxes[:, :3], axis=1)
            valid_gt_mask = gt_distances <= max_distance
            frame_gt_boxes = frame_gt_boxes[valid_gt_mask]
            total_gt_count += np.sum(valid_gt_mask)

            if len(frame_gt_boxes) == 0:
                all_scores.extend(frame_scores)
                all_matches.extend([False] * len(frame_scores))
                continue

            matches = match_boxes_by_distance(
                frame_pred_boxes, frame_gt_boxes, match_threshold
            )

            is_match = np.zeros(len(frame_pred_boxes), dtype=bool)
            if len(matches) > 0:
                is_match[matches[:, 0]] = True

            all_scores.extend(frame_scores)
            all_matches.extend(is_match)

        if len(all_scores) == 0 or total_gt_count == 0:
            threshold_aps.append(0.0)
            continue

        all_scores = np.array(all_scores)
        all_matches = np.array(all_matches)
        sorted_indices = np.argsort(-all_scores)
        sorted_matches = all_matches[sorted_indices]

        tp_cumsum = np.cumsum(sorted_matches)
        fp_cumsum = np.cumsum(~sorted_matches)

        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
        recalls = tp_cumsum / total_gt_count

        ap, values = calculate_ap_for_recall_points(precisions, recalls, recall_points)


        threshold_aps.append(ap)
        precisions_values.append(values)


    return np.mean(threshold_aps), threshold_aps, precisions_values
