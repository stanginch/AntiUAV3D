import cv2
import numpy as np
import torch

from lib.datasets.antiuav3d_real.image_geometry import affine_transform
from lib.datasets.utils import class2angle
from utils import box_ops


def back_project(points_2d, depth, intrinsic_mat):
    """Back-project pixel coordinates and depth using the original camera intrinsics."""
    points_2d = points_2d.reshape(-1, 1, 2).astype(np.float32)
    points_norm = cv2.undistortPoints(points_2d, intrinsic_mat, None).reshape(-1, 2)
    x_cam = points_norm[:, 0] * depth
    y_cam = points_norm[:, 1] * depth
    return np.stack([x_cam, y_cam, depth], axis=1)


def decode_detections(dets, annos, dataset, info, calibs, threshold):
    """Decode selected queries into image and camera coordinates, keyed by image ID."""
    for i in range(dets.shape[0]):
        pred_box9d, pred_name, confidence, pred_box2d = [], [], [], []
        width, height = info['img_size_net'][i]
        inverse_affine = info['affine_inv'][i]
        intrinsics = calibs[i].cpu().numpy()

        for row in dets[i]:
            class_id = int(row[0])
            score = row[1]
            if class_id == -1 or score < threshold:
                break

            # Map the 2D box from the network input back to the original image.
            center_x, center_y = row[2] * width, row[3] * height
            box_width, box_height = row[4] * width, row[5] * height
            x1 = center_x - box_width / 2
            y1 = center_y - box_height / 2
            x2 = center_x + box_width / 2
            y2 = center_y + box_height / 2
            top_left = affine_transform(np.array([x1, y1], np.float32), inverse_affine)
            bottom_right = affine_transform(np.array([x2, y2], np.float32), inverse_affine)
            bbox = [top_left[0], top_left[1], bottom_right[0], bottom_right[1]]

            # Back-project the box center from image coordinates into camera coordinates.
            u, v = row[82] * width, row[83] * height
            u_raw, v_raw = affine_transform(np.array([u, v], np.float32), inverse_affine)
            location = back_project(
                np.array([float(u_raw), float(v_raw)]), np.array([row[6]]), intrinsics,
            )[0]
            dimensions = row[79:82]
            roll, pitch, yaw = get_all_angle(row[7:79])

            pred_box9d.append(location.tolist() + dimensions.tolist() + [roll, pitch, yaw])
            pred_name.append(class_id)
            pred_box2d.append(bbox)
            confidence.append(score * row[84])

        if pred_box9d:
            prediction = {
                'pred_box9d': np.stack(pred_box9d),
                'pred_name': np.array(pred_name),
                'confidence': np.array(confidence),
                'pred_box2d': np.stack(pred_box2d),
            }
        else:
            prediction = {
                'pred_box9d': np.empty((0, 9)),
                'pred_name': np.empty((0,)),
                'confidence': np.empty((0, 4)),
                'pred_box2d': np.empty((0,)),
            }
        prediction['im_path'] = info['im_path'][i]
        annos[info['img_id'][i]] = prediction


def _safe_gather(params, index):
    """Gather predictions for the selected queries and zero-fill invalid queries."""
    safe_index = index.clamp_min(0)
    gathered = torch.gather(params, 1, safe_index.repeat(1, 1, params.shape[-1]))
    return gathered.masked_fill(index < 0, 0.0)


def extract_dets_from_outputs(outputs, info, max_objs):
    """Select candidate queries and pack the predictions in decoding order."""
    logits = outputs['pred_logits']
    num_classes = logits.shape[-1]

    scores, indices = nms_pytorch(logits.sigmoid(), outputs['pred_boxes'], info, max_objs)
    valid = (torch.isfinite(scores) & (indices >= 0)).unsqueeze(-1)
    queries = (indices // num_classes).unsqueeze(-1)
    labels = (indices % num_classes).unsqueeze(-1)
    scores = scores.unsqueeze(-1)

    boxes = _safe_gather(outputs['pred_boxes'], queries)
    roll = _safe_gather(outputs['pred_roll'], queries)
    pitch = _safe_gather(outputs['pred_pitch'], queries)
    yaw = _safe_gather(outputs['pred_yaw'], queries)
    size_3d = _safe_gather(outputs['pred_3d_dim'], queries)
    depth = _safe_gather(outputs['pred_depth'][:, :, :1], queries)

    # Convert depth uncertainty to a confidence factor and apply it after decoding.
    log_sigma = outputs['pred_depth'][:, :, 1:2]
    depth_confidence = _safe_gather(torch.exp(-torch.exp(log_sigma)), queries)

    boxes_2d = box_ops.box_cxcylrtb_to_xyxy(boxes)
    boxes_2d = box_ops.box_xyxy_to_cxcywh(boxes_2d)
    centers_3d = boxes[:, :, :2]
    labels = labels.masked_fill(~valid, -1)
    scores = scores.masked_fill(~valid, float('-inf'))

    return torch.cat(
        [labels, scores, boxes_2d, depth, roll, pitch, yaw, size_3d, centers_3d, depth_confidence],
        dim=2,
    )


def nms_pytorch(confidence, boxes, info, max_num):
    """Rank queries by classification score and suppress centers within five pixels."""
    device = confidence.device
    batch_size, _, num_classes = confidence.shape
    flat_scores = confidence.view(batch_size, -1)
    top_scores, top_indices = torch.topk(flat_scores, max_num, dim=1)
    top_queries = (top_indices // num_classes).unsqueeze(-1)
    boxes = torch.gather(boxes, 1, top_queries.repeat(1, 1, 6))

    image_size = info['img_size_raw'].to(device).float()
    centers = (boxes[:, :, :2] * image_size.unsqueeze(1)).float()
    out_scores = confidence.new_full((batch_size, max_num), float('-inf'))
    out_indices = torch.full((batch_size, max_num), -1, dtype=torch.long, device=device)

    for batch_index, coords in enumerate(centers):
        selected = []
        suppressed = torch.zeros(max_num, dtype=torch.bool, device=device)
        for i in range(max_num):
            if suppressed[i]:
                continue
            selected.append(i)
            distances = torch.norm(coords[i + 1:] - coords[i], dim=1)
            suppressed[i + 1:] |= distances < 5

        kept_indices = torch.as_tensor(selected, device=device, dtype=torch.long)
        count = kept_indices.numel()
        out_scores[batch_index, :count] = top_scores[batch_index, kept_indices]
        out_indices[batch_index, :count] = top_indices[batch_index, kept_indices]

    return out_scores, out_indices


def get_all_angle(angles):
    """Decode roll, pitch, and yaw using each highest-scoring bin and its residual."""
    roll_bin, roll_res = angles[0:12], angles[12:24]
    pitch_bin, pitch_res = angles[24:36], angles[36:48]
    yaw_bin, yaw_res = angles[48:60], angles[60:72]

    r_cls = np.argmax(roll_bin)
    p_cls = np.argmax(pitch_bin)
    y_cls = np.argmax(yaw_bin)
    roll = class2angle(r_cls, roll_res[r_cls], to_label_format=True)
    pitch = class2angle(p_cls, pitch_res[p_cls], to_label_format=True)
    yaw = class2angle(y_cls, yaw_res[y_cls], to_label_format=True)
    return roll, pitch, yaw
