import numpy as np
from typing import List, Tuple


def calculate_iou_2d(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute the IoU of two 2D boxes represented by their corners."""
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])

    if x1_inter >= x2_inter or y1_inter >= y2_inter:
        return 0.0

    intersection = (x2_inter - x1_inter) * (y2_inter - y1_inter)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union == 0:
        return 0.0

    return intersection / union


def match_predictions_to_gt(pred_boxes: np.ndarray,
                            pred_scores: np.ndarray,
                            gt_boxes: np.ndarray,
                            iou_threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """Match predictions in confidence order to unassigned ground truth above the IoU threshold, then return TP and FP masks in input order."""
    num_preds = len(pred_boxes)
    num_gt = len(gt_boxes)

    if num_preds == 0:
        return np.array([]), np.array([])

    if num_gt == 0:
        return np.zeros(num_preds, dtype=bool), np.ones(num_preds, dtype=bool)

    sorted_indices = np.argsort(pred_scores)[::-1]
    sorted_pred_boxes = pred_boxes[sorted_indices]

    iou_matrix = np.zeros((num_preds, num_gt))
    for i in range(num_preds):
        for j in range(num_gt):
            iou_matrix[i, j] = calculate_iou_2d(sorted_pred_boxes[i], gt_boxes[j])

    # In confidence order, choose the unmatched ground-truth box with the highest IoU.
    gt_matched = np.zeros(num_gt, dtype=bool)
    true_positives = np.zeros(num_preds, dtype=bool)
    false_positives = np.zeros(num_preds, dtype=bool)

    for i in range(num_preds):
        best_iou = 0
        best_gt_idx = -1

        for j in range(num_gt):
            if not gt_matched[j] and iou_matrix[i, j] > best_iou:
                best_iou = iou_matrix[i, j]
                best_gt_idx = j

        if best_iou >= iou_threshold and best_gt_idx != -1:
            true_positives[i] = True
            gt_matched[best_gt_idx] = True
        else:
            false_positives[i] = True

    original_order = np.argsort(sorted_indices)
    true_positives = true_positives[original_order]
    false_positives = false_positives[original_order]

    return true_positives, false_positives


def calculate_precision_recall_curve(true_positives: np.ndarray,
                                     false_positives: np.ndarray,
                                     num_ground_truths: int,
                                     pred_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Accumulate true and false positives in confidence order to build the precision-recall curve."""
    if len(true_positives) == 0:
        return np.array([1.0]), np.array([0.0])

    sorted_indices = np.argsort(pred_scores)[::-1]
    tp_sorted = true_positives[sorted_indices]
    fp_sorted = false_positives[sorted_indices]

    tp_cumsum = np.cumsum(tp_sorted)
    fp_cumsum = np.cumsum(fp_sorted)

    precision = tp_cumsum / (tp_cumsum + fp_cumsum)
    recall = tp_cumsum / num_ground_truths if num_ground_truths > 0 else tp_cumsum * 0

    # Start the curve at precision 1 and recall 0.
    precision = np.concatenate([[1.0], precision])
    recall = np.concatenate([[0.0], recall])

    return precision, recall


def interpolate_precision_recall(precision: np.ndarray,
                                 recall: np.ndarray,
                                 recall_points: np.ndarray) -> np.ndarray:
    """For each target recall, take the maximum precision at or above that recall."""
    interpolated_precision = np.zeros(len(recall_points))

    for i, r in enumerate(recall_points):
        mask = recall >= r
        if np.any(mask):
            interpolated_precision[i] = np.max(precision[mask])
        else:
            interpolated_precision[i] = 0.0

    return interpolated_precision


def calculate_ap_single_threshold(pred_boxes: np.ndarray,
                                  pred_scores: np.ndarray,
                                  pred_frame_ids: np.ndarray,
                                  gt_boxes: np.ndarray,
                                  gt_frame_ids: np.ndarray,
                                  iou_threshold: float,
                                  recall_number: int = 41) -> tuple[float, np.ndarray]:
    """Match boxes per frame at the given IoU threshold and return AP and interpolated precision."""
    unique_frames = np.unique(np.concatenate([pred_frame_ids, gt_frame_ids]))

    all_tp = []
    all_fp = []
    all_scores = []
    total_gt = 0

    for frame_id in unique_frames:
        pred_mask = pred_frame_ids == frame_id
        gt_mask = gt_frame_ids == frame_id

        frame_pred_boxes = pred_boxes[pred_mask]
        frame_pred_scores = pred_scores[pred_mask]
        frame_gt_boxes = gt_boxes[gt_mask]

        total_gt += len(frame_gt_boxes)

        if len(frame_pred_boxes) == 0:
            continue

        tp, fp = match_predictions_to_gt(frame_pred_boxes,
                                         frame_pred_scores,
                                         frame_gt_boxes,
                                         iou_threshold)

        all_tp.extend(tp)
        all_fp.extend(fp)
        all_scores.extend(frame_pred_scores)

    if len(all_tp) == 0:
        return 0.0, []

    all_tp = np.array(all_tp)
    all_fp = np.array(all_fp)
    all_scores = np.array(all_scores)

    precision, recall = calculate_precision_recall_curve(all_tp, all_fp, total_gt, all_scores)

    recall_points = np.linspace(0, 1, recall_number)
    interpolated_precision = interpolate_precision_recall(precision, recall, recall_points)

    ap = np.mean(interpolated_precision)

    return ap, interpolated_precision


def calculate_object_detection_2dap(pred_boxes: List[List[float]],
                                  pred_scores: List[float],
                                  pred_frame_ids: List[int],
                                  gt_boxes: List[List[float]],
                                  gt_frame_ids: List[int],
                                  matching_thresholds: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                                  recall_number: int = 41) -> tuple[float, list[float], list[np.ndarray]]:
    """Return mean 2D AP, per-threshold AP, and interpolated precision."""
    pred_boxes = np.array(pred_boxes)
    pred_scores = np.array(pred_scores)
    pred_frame_ids = np.array(pred_frame_ids)
    gt_boxes = np.array(gt_boxes)
    gt_frame_ids = np.array(gt_frame_ids)

    assert len(pred_boxes) == len(pred_scores) == len(pred_frame_ids), \
        "Prediction arrays must have same length"
    assert len(gt_boxes) == len(gt_frame_ids), \
        "Ground truth arrays must have same length"
    assert pred_boxes.shape[1] == 4, "Bounding boxes must have 4 coordinates"
    assert gt_boxes.shape[1] == 4, "Bounding boxes must have 4 coordinates"

    ap_values = []

    detailed_ap_values = []

    for threshold in matching_thresholds:
        ap, all_values = calculate_ap_single_threshold(pred_boxes, pred_scores, pred_frame_ids,
                                           gt_boxes, gt_frame_ids, threshold, recall_number)

        ap_values.append(ap)
        detailed_ap_values.append(all_values)

    mean_ap = np.mean(ap_values)

    return mean_ap, ap_values, detailed_ap_values
