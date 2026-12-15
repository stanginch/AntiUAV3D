import numpy as np
from scipy.spatial.transform import Rotation as R


def compute_iou(box1, box2):
    """Compute the intersection over union of two 2D boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    if inter_area == 0:
        return 0.0

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    return inter_area / union_area


def match_gt(gt_box9d, pred_boxes9d, gt_box2d, pred_box2d, gt_name, pred_name, match_iou=0.1):
    """Match predictions to ground truth by projected 2D IoU for computing 3D errors."""
    matched_gt = []
    matched_pred = []
    matched_gt_name = []
    matched_pred_name = []
    used_preds = set()

    for i, gt_box in enumerate(gt_box2d):
        best_iou = 0
        best_j = -1
        for j, pred_box in enumerate(pred_box2d):
            if j in used_preds:
                continue
            iou = compute_iou(gt_box, pred_box)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= match_iou and best_j != -1:
            matched_gt.append(gt_box9d[i])
            matched_pred.append(pred_boxes9d[best_j])

            matched_gt_name.append(gt_name[i])
            matched_pred_name.append(pred_name[best_j])

            used_preds.add(best_j)

    if matched_gt:
        return np.stack(matched_gt), np.stack(matched_pred), np.array(matched_gt_name), np.array(matched_pred_name)
    else:
        return np.zeros((0, 9)), np.zeros((0, 9)), np.zeros((0, )), np.zeros((0, ))


def eval_box6d_error(annos, max_dis = 8):

    all_orin_error = []

    all_pos_error = []

    all_size_error = []

    all_x_error = []

    all_y_error = []

    all_z_error = []

    all_att_error = []

    gt_all = 0.001
    tp = 0.

    for each_anno in annos:
        orin_gt_box9d = each_anno['gt_box9d']
        orin_gt_box2d = each_anno['gt_box2d']
        orin_gt_name = each_anno['gt_name']

        orin_pred_boxes9d = each_anno['pred_box9d_uds']
        orin_pred_name = each_anno['pred_name_uds']
        orin_pred_box2d = each_anno['pred_box2d_uds']

        gt_all+=len(orin_gt_box2d)

        if len(orin_gt_box9d)==0 or len(orin_pred_boxes9d)==0:
            continue

        gt_box9d, pred_boxes9d, gt_name, pred_name = match_gt(orin_gt_box9d, orin_pred_boxes9d, orin_gt_box2d, orin_pred_box2d, orin_gt_name, orin_pred_name)

        if len(gt_box9d)==0 or len(pred_boxes9d)==0:
            continue

        att_error = np.mean(gt_name != pred_name)
        tp += len(gt_box9d)

        pred_xyz = pred_boxes9d[:, 0:3]

        gt_xyz = gt_box9d[:, 0:3]

        pred_angle = pred_boxes9d[:, 6:9]
        gt_angle = gt_box9d[:, 6:9]

        dis_error = np.linalg.norm(pred_xyz-gt_xyz, axis=-1)

        x_error = np.abs(pred_xyz[:, 0] - gt_xyz[:, 0])
        y_error = np.abs(pred_xyz[:, 1] - gt_xyz[:, 1])
        z_error = np.abs(pred_xyz[:, 2] - gt_xyz[:, 2])

        dis_error[dis_error>max_dis]=max_dis

        angle_error = val_rotation_enler(pred_angle, gt_angle)

        size_error = np.mean(np.abs(pred_boxes9d[:, 3:6]-gt_box9d[:, 3:6]), axis=-1)

        all_orin_error.append(angle_error)
        all_pos_error.append(dis_error)
        all_size_error.append(size_error)
        all_x_error.append(x_error)
        all_y_error.append(y_error)
        all_z_error.append(z_error)
        all_att_error.append(att_error)

    if len(all_orin_error)>0 and len(all_pos_error)>0 and len(all_size_error)>0:

        all_orin_error = np.concatenate(all_orin_error)
        all_pos_error = np.concatenate(all_pos_error)
        all_size_error = np.concatenate(all_size_error)
        all_x_error = np.concatenate(all_x_error)
        all_y_error = np.concatenate(all_y_error)
        all_z_error = np.concatenate(all_z_error)
        all_att_error = np.array(all_att_error)
    else:
        all_orin_error=np.array([0])
        all_pos_error=np.array([0])
        all_size_error = np.array([0])
        all_x_error = np.array([0])
        all_y_error = np.array([0])
        all_z_error = np.array([0])
        all_att_error = np.array([0])

    recall = tp / gt_all if gt_all > 0 else 0

    return all_orin_error, all_pos_error, all_size_error, all_x_error, all_y_error, all_z_error, all_att_error, recall

def val_rotation(pred_q, gt_q):
    """Compute the angular error between predicted and ground-truth rotations."""
    d = np.abs(np.dot(gt_q, pred_q))
    d = np.minimum(1.0, np.maximum(-1.0, d))
    error = 2 * np.arccos(d) * 180 / np.pi

    return error

def val_rotation_enler(pred_q, gt_q):
    rotation_pred = R.from_euler('xyz', pred_q, degrees=False)
    rotation_gt = R.from_euler('xyz', gt_q, degrees=False)

    rotation_pred = rotation_pred.as_quat()
    rotation_gt = rotation_gt.as_quat()

    all_error = [val_rotation(p,q) for p,q in zip(rotation_pred,rotation_gt)]

    all_error = np.array(all_error)

    all_error[all_error>90] = 180 - all_error[all_error>90]

    return all_error


def eval_6d_pose(annos, max_dis = 100):

    orin_error, pos_error, size_error, all_x_error, all_y_error, all_z_error, att_error, recall = eval_box6d_error(annos, max_dis)

    return orin_error, pos_error, size_error, all_x_error, all_y_error, all_z_error, att_error, recall
