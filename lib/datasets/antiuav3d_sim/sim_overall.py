from ..antiuav3d_real.average_precision_3d import calculate_object_detection_3dap
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ..antiuav3d_real.pose_error import eval_6d_pose
import copy
from scipy.spatial.transform import Rotation as R
from ..antiuav3d_real.average_precision_2d import calculate_object_detection_2dap
import cv2


class SimOverallDetectionScore:
    def __init__(self, eval_config, classes, metric_save_path):

        self.classes = eval_config.get('writelist', classes)
        self.dis_max = eval_config.DisMax
        self.dis_min = eval_config.DisMin
        self.ap2d_iou_thresholds = eval_config.AP2D.IoUThresh
        self.ap2d_recall_num = eval_config.AP2D.RecallNum
        self.ap3d_dis_threshold = eval_config.AP3D.DisThresh
        self.ap3d_recall_num = eval_config.AP3D.RecallNum
        self.dof6_dis_norm_max = eval_config.Dof6.DisNormMax
        self.dof6_ori_norm_max = eval_config.Dof6.OriNormMax
        self.dof6_size_norm_max = eval_config.Dof6.SizeNormMax
        self.min_pixel = eval_config.MinPixel

        self.metric_save_root_path = metric_save_path

    def box9d_to_2d(self, boxes9d, img_width=1280., img_height=720., intrinsic_mat=None, extrinsic_mat=None,
                    distortion_matrix=None):

        if intrinsic_mat is None:
            intrinsic_mat = np.array([[img_width, 0, img_width / 2],
                                      [0, img_height, img_height / 2],
                                      [0, 0, 1]], dtype=np.float32)

        if extrinsic_mat is None:
            extrinsic_mat = np.eye(4)

        if distortion_matrix is None:
            distortion_matrix = np.zeros(5, dtype=np.float32)
        else:
            distortion_matrix = np.asarray(distortion_matrix, dtype=np.float64)

        corners_local = np.array([
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5]
        ], dtype=np.float32)

        boxes2d = []
        size = []

        for box in boxes9d:
            x, y, z, l, w, h, angle1, angle2, angle3 = box

            corners = corners_local * np.array([l, w, h])
            rotation_matrix = R.from_euler('xyz', [angle1, angle2, angle3], degrees=False).as_matrix()
            corners = np.dot(corners, rotation_matrix.T)
            corners += np.array([x, y, z])

            rvec, _ = cv2.Rodrigues(extrinsic_mat[:3, :3])
            tvec = extrinsic_mat[:3, 3]

            corners_2d, _ = cv2.projectPoints(corners, rvec, tvec, intrinsic_mat, distortion_matrix)
            corners_2d = corners_2d.reshape(-1, 2).astype(int)

            x1, y1 = corners_2d.min(axis=0)
            x2, y2 = corners_2d.max(axis=0)
            boxes2d.append([x1, y1, x2, y2])
            size.append(max(abs(x2 - x1), abs(y2 - y1)))

        return np.array(boxes2d), np.array(size)

    def evaluation_6dof_by_name(self, annos,
                                metric_root_path,
                                cls_name,
                                max_ass_dis,
                                dof6_dis_norm_max,
                                dof6_ori_norm_max,
                                dof6_size_norm_max):

        orin_error, pos_error, size_error, all_x_error, all_y_error, all_z_error, att_error, recall = eval_6d_pose(annos, max_dis=max_ass_dis)

        plt.scatter(np.arange(0, len(pos_error)), pos_error)
        plt.savefig(os.path.join(metric_root_path, cls_name + '_pos_error.png'))

        orin_error_mean = orin_error.mean()
        pos_error_mean = pos_error.mean()
        size_error_mean = size_error.mean()
        att_error_mean = att_error.mean()

        x_error_mean = all_x_error.mean()
        y_error_mean = all_y_error.mean()
        z_error_mean = all_z_error.mean()

        orin_error_median = np.median(orin_error)
        pose_error_median = np.median(pos_error)
        size_error_median = np.median(size_error)

        recall = recall*100

        orin_error_new = orin_error.copy()

        if len(orin_error_new) <= 1:
            orin_acc = 0
            pos_acc = 0
            size_acc = 0
            att_acc = 0
        else:

            orin_acc = (1 - min(1, orin_error_mean/dof6_ori_norm_max)) * 100
            pos_acc = (1 - min(1, pos_error_mean/dof6_dis_norm_max)) * 100
            size_acc = (1 - min(1, size_error_mean/dof6_size_norm_max)) * 100
            att_acc = (1 - att_error_mean) * 100

        return_str = '\n\n' + cls_name + ':\n6dof error:\n    AOE(degree)： ' + str(orin_error_mean) + '\n' \
                     + '    ATE(m): ' + str(pos_error_mean) + '\n' \
                     + '    ASE(cm): ' + str(size_error_mean * 100) + '\n' \
                     + '    DR(%): ' + str(recall) + '\n' \
                     + '    ATEx(m): ' + str(x_error_mean) + '\n' \
                     + '    ATEy(m): ' + str(y_error_mean) + '\n' \
                     + '    ATEz(m): ' + str(z_error_mean) + '\n' \
                     + '    AAE(100-acc(%)): ' + str(att_error_mean * 100) + '\n' \
                     + '    orin_error_median(degree): ' + str(orin_error_median) + '\n' \
                     + '    pos_error_median(m): ' + str(pose_error_median) + '\n' \
                     + '    size_error_median(m): ' + str(size_error_median) + '\n' \
                     + '    AOA(%): ' + str(orin_acc) + '\n' \
                     + '    ATA(%): ' + str(pos_acc) + '\n' \
                     + '    ASA(%): ' + str(size_acc) + '\n' \
                     + '    AAA(%): ' + str(att_acc)


        orin_error_out_path = os.path.join(str(metric_root_path), cls_name + '_orin_error.csv')
        orin_error_pd = pd.DataFrame({cls_name + '_orin_error': orin_error.tolist()})
        orin_error_pd.to_csv(orin_error_out_path)

        pos_error_out_path = os.path.join(str(metric_root_path), cls_name + '_pos_error.csv')
        pos_error_pd = pd.DataFrame({cls_name + '_pos_error': pos_error.tolist()})
        pos_error_pd.to_csv(pos_error_out_path)

        size_error_out_path = os.path.join(str(metric_root_path), cls_name + '_size_error.csv')
        size_error_pd = pd.DataFrame({cls_name + '_size_error': size_error.tolist()})
        size_error_pd.to_csv(size_error_out_path)

        mean_error_out_path = os.path.join(str(metric_root_path), cls_name + '_mean_median_error.csv')
        mean_error_pd = pd.DataFrame({cls_name + '_orin_error_mean': [orin_error_mean],
                                      cls_name + '_pose_error_mean': [pos_error_mean],
                                      cls_name + '_x_error_mean': [x_error_mean],
                                      cls_name + '_y_error_mean': [y_error_mean],
                                      cls_name + '_z_error_mean': [z_error_mean],
                                      cls_name + '_size_error_mean': [size_error_mean],
                                      cls_name + '_orin_error_median': [orin_error_median],
                                      cls_name + '_pose_error_median': [pose_error_median],
                                      cls_name + '_size_error_median': [size_error_median],
                                      cls_name + '_orin_accuracy': [orin_acc],
                                      cls_name + '_pose_accuracy': [pos_acc],
                                      cls_name + '_size_accuracy': [size_acc],
                                      })

        mean_error_pd.to_csv(mean_error_out_path)

        return return_str, orin_acc, pos_acc, size_acc, att_acc, orin_error_mean, pos_error_mean, size_error_mean, att_error_mean, recall

    def evaluation_3dAP_by_name(self, annos, metric_root_path, cls_name, match_threshold, recall_num=41, max_dis=100, datadict = {}):

        cls_pred_boxes = []
        cls_pred_scores = []
        cls_pred_frame_id = []
        cls_gt_boxes = []
        cls_gt_frame_id = []

        for each_anno in annos:
            pred_box9d = each_anno['pred_box9d']
            pred_score = each_anno['pred_score']
            pred_frame_id = each_anno['pred_frame_id']
            gt_box9d = each_anno['gt_box9d']
            gt_frame_id = each_anno['gt_frame_id']

            cls_gt_boxes.append(gt_box9d)
            cls_gt_frame_id.append(gt_frame_id)
            cls_pred_scores.append(pred_score)
            cls_pred_boxes.append(pred_box9d)
            cls_pred_frame_id.append(pred_frame_id)

        cls_pred_boxes = np.concatenate(cls_pred_boxes) if annos else np.empty((0, 9))
        cls_pred_scores = np.concatenate(cls_pred_scores) if annos else np.empty(0)
        cls_pred_frame_id = np.concatenate(cls_pred_frame_id) if annos else np.empty(0)
        cls_gt_boxes = np.concatenate(cls_gt_boxes) if annos else np.empty((0, 9))
        cls_gt_frame_id = np.concatenate(cls_gt_frame_id) if annos else np.empty(0)

        AP3d, AP_under_thresholds, AP_detailed_results = calculate_object_detection_3dap(cls_pred_boxes,
                                                                                         cls_pred_scores,
                                                                                         cls_pred_frame_id,
                                                                                         cls_gt_boxes,
                                                                                         cls_gt_frame_id,
                                                                                         matching_thresholds=match_threshold,
                                                                                         recall_number=recall_num,
                                                                                         max_distance=max_dis)

        return_str = '\ndetection 3D AP:\n'

        detection_distance = [max_dis]

        return_str += ('    AP_R40_' + 'eval_distance_' + str(max_dis) + '(%): ' + str(AP3d * 100))

        dif_ap_value = AP_detailed_results

        for j, dis_precision_list in enumerate(dif_ap_value):

            datadict[cls_name+str(match_threshold[j])] = ["{:.2f}".format(AP_under_thresholds[j] * 100)]

            return_str += ('\n    AP_R40_' + 'matching_distance_threshold_' + str(match_threshold[j]) + '(%): ' + str(
                AP_under_thresholds[j] * 100))

            save_path_csv = os.path.join(metric_root_path, cls_name + '_AP_R40_' + 'eval_distance_' + str(
                detection_distance[0]) + '_matching_thresh_' + str(match_threshold[j]) + '.csv')

            if len(dis_precision_list) == 0:
                dis_precision_list = [0] * recall_num

            pos_error_pd = pd.DataFrame({'recall_position': np.arange(0, 1, step=1 / recall_num) * 100,
                                         'precision': np.array(dis_precision_list) * 100})

            pos_error_pd.to_csv(save_path_csv)

        datadict[cls_name + 'mAP'] = ["{:.2f}".format(AP3d * 100)]

        return return_str, AP3d * 100

    def evaluation_2dAP_by_name(self, annos, metric_root_path, cls_name, match_threshold, recall_num=41, max_dis=100):

        cls_pred_boxes_2d = []
        cls_pred_scores = []
        cls_pred_frame_id = []
        cls_gt_boxes_2d = []
        cls_gt_frame_id = []

        for each_anno in annos:
            pred_box2d = each_anno['pred_box2d']
            pred_score = each_anno['pred_score']
            pred_frame_id = each_anno['pred_frame_id']
            gt_box2d = each_anno['gt_box2d']
            gt_frame_id = each_anno['gt_frame_id']

            cls_gt_boxes_2d.append(gt_box2d)
            cls_gt_frame_id.append(gt_frame_id)
            cls_pred_scores.append(pred_score)
            cls_pred_boxes_2d.append(pred_box2d)
            cls_pred_frame_id.append(pred_frame_id)

        cls_pred_boxes_2d = np.concatenate(cls_pred_boxes_2d) if annos else np.empty((0, 4))
        cls_pred_scores = np.concatenate(cls_pred_scores) if annos else np.empty(0)
        cls_pred_frame_id = np.concatenate(cls_pred_frame_id) if annos else np.empty(0)
        cls_gt_boxes_2d = np.concatenate(cls_gt_boxes_2d) if annos else np.empty((0, 4))
        cls_gt_frame_id = np.concatenate(cls_gt_frame_id) if annos else np.empty(0)

        ap2d, AP_under_thresholds, detailed_values = calculate_object_detection_2dap(cls_pred_boxes_2d,
                                                                                     cls_pred_scores,
                                                                                     cls_pred_frame_id,
                                                                                     cls_gt_boxes_2d,
                                                                                     cls_gt_frame_id,
                                                                                     matching_thresholds=match_threshold,
                                                                                     recall_number=recall_num)

        return_str = '\ndetection 2D AP: \n'
        return_str += ('    AP_R40_' + 'eval_distance_' + str(max_dis) + '(%): ' + str(ap2d * 100))

        precs = detailed_values[0]
        overall_precision = 0
        recall = 0
        for p_i in range(len(precs)):
            if precs[len(precs) - p_i - 1] > 0:
                overall_precision = precs[len(precs) - p_i - 1]
                recall = (len(precs) - p_i) * (1 / recall_num)
                break

        return_str += ('\n    Precision_' + 'eval_distance_' + str(max_dis) + '(%): ' + str(overall_precision))
        return_str += ('\n    Recall_' + 'eval_distance_' + str(max_dis) + '(%): ' + str(recall))

        for j, iou_precision_list in enumerate(detailed_values):

            return_str += ('\n    AP_R40_' + 'matching_IoU_threshold_' + str(match_threshold[j]) + '(%): ' + str(
                AP_under_thresholds[j] * 100))

            save_path_csv = os.path.join(metric_root_path, cls_name + '_AP_R40_' + 'eval_distance_' + str(
                max_dis) + '_matching_thresh_' + str(match_threshold[j]) + '.csv')

            if len(iou_precision_list) == 0:
                iou_precision_list = np.array([0] * recall_num)

            pos_error_pd = pd.DataFrame({'recall_position': np.arange(0, 1, step=1 / recall_num) * 100,
                                         'precision': iou_precision_list * 100})

            pos_error_pd.to_csv(save_path_csv)

        return return_str, ap2d * 100

    def eval_mAP(self, annos):
        """Compute and write the overall detection metrics for simulated data."""

        path_6dof = os.path.join(self.metric_save_root_path, 'dof6_evaluation_results')
        path_3dap = os.path.join(self.metric_save_root_path, 'ap3d_evaluation_results')
        path_2dap = os.path.join(self.metric_save_root_path, 'ap2d_evaluation_results')

        path_overall = os.path.join(self.metric_save_root_path, 'overall')

        os.makedirs(path_6dof, exist_ok=True)
        os.makedirs(path_3dap, exist_ok=True)
        os.makedirs(path_2dap, exist_ok=True)
        os.makedirs(path_overall, exist_ok=True)

        out_put_data_dict = {}

        data_each_3D_AP = {}

        all_AP3D = 0

        all_orin_acc, all_pos_acc, all_size_acc, all_att_acc, all_orin_error_mean, all_pos_error_mean, all_size_error_mean, all_att_error_mean = 0,0,0,0,0,0,0,0

        all_recall = 0

        final_str = ''


        for cls_n in self.classes:
            print('##' * 15)
            print('computing metrics for class ', cls_n, '!!!')
            this_annos_pred = copy.deepcopy(annos)

            cls_max_dis = self.dis_max[cls_n]
            cls_min_dis = self.dis_min[cls_n]

            ap2d_iou_thresholds = self.ap2d_iou_thresholds[cls_n]
            ap2d_recall_num = self.ap2d_recall_num
            ap3d_dis_threshold = self.ap3d_dis_threshold[cls_n]
            ap3d_recall_num = self.ap3d_recall_num
            dof6_dis_norm_max = self.dof6_dis_norm_max[cls_n]
            dof6_ori_norm_max = self.dof6_ori_norm_max[cls_n]
            dof6_size_norm_max = self.dof6_size_norm_max[cls_n]
            new_annos = []
            for k, each_anno in enumerate(this_annos_pred):

                new_anno = {}
                gt_name = each_anno['gt_name']
                gt_box = each_anno['gt_box9d'][:, 0:9]
                pred_name = each_anno['pred_name']
                pre_box = each_anno['pred_box9d'][:, 0:9]
                pre_score = each_anno['confidence']

                intrinsic = each_anno['intrinsic']
                extrinsic = each_anno['extrinsic']
                distortion = each_anno['distortion']

                z = gt_box.__len__() - 1

                while z > 0 and gt_box[z].sum() == 0:
                    z -= 1

                gt_box = gt_box[:z + 1]

                name_mask = gt_name == cls_n
                dis_mask = np.linalg.norm(gt_box[:, 0:3], axis=-1) < cls_max_dis
                dis_mask_min = cls_min_dis < np.linalg.norm(gt_box[:, 0:3], axis=-1)
                if len(gt_box) > 0:
                    gt_box2d, size = self.box9d_to_2d(gt_box, intrinsic_mat=intrinsic, extrinsic_mat=extrinsic,
                                                      distortion_matrix=distortion)
                    size_m = size >= self.min_pixel
                    mask = name_mask * dis_mask * dis_mask_min * size_m
                    new_gt_box9d = gt_box[mask]
                    gt_box2d = gt_box2d[mask]
                    gt_frame_id = np.ones((gt_box2d.shape[0])) * k
                    this_gt_name = gt_name[mask]
                    if len(new_gt_box9d) == 0:
                        gt_box2d = np.empty((0, 4))
                        new_gt_box9d = np.empty((0, 9))
                        gt_frame_id = np.empty((0,))
                        this_gt_name = np.empty((0,))
                else:
                    gt_box2d = np.empty((0, 4))
                    new_gt_box9d = np.empty((0, 9))
                    gt_frame_id = np.empty((0,))
                    this_gt_name = np.empty((0,))

                new_anno['gt_box9d'] = new_gt_box9d
                new_anno['gt_frame_id'] = gt_frame_id
                new_anno['gt_box2d'] = gt_box2d
                new_anno['gt_name'] = this_gt_name


                if len(pre_box) > 0:

                    new_pre_box = copy.deepcopy(pre_box)
                    new_pred_name = copy.deepcopy(pred_name)

                    dis_mask2 = np.linalg.norm(new_pre_box[:, 0:3], axis=-1) < cls_max_dis
                    dis_mask2_min = cls_min_dis < np.linalg.norm(new_pre_box[:, 0:3], axis=-1)

                    new_pred_box2d, new_size2 = self.box9d_to_2d(new_pre_box, intrinsic_mat=intrinsic, extrinsic_mat=extrinsic,
                                                         distortion_matrix=distortion)
                    mask_s2 = new_size2 >= self.min_pixel

                    mask2 = dis_mask2 * dis_mask2_min * mask_s2
                    new_pred_box9d_uds = new_pre_box[mask2]
                    pred_box2d_uds = new_pred_box2d[mask2]
                    this_pred_name_uds = new_pred_name[mask2]
                    if len(new_pred_box9d_uds) == 0:
                        pred_box2d_uds = np.empty((0, 4))
                        new_pred_box9d_uds = np.empty((0, 9))
                        this_pred_name_uds = np.empty((0,))
                else:
                    pred_box2d_uds = np.empty((0, 4))
                    new_pred_box9d_uds = np.empty((0, 9))
                    this_pred_name_uds = np.empty((0,))

                new_anno['pred_box9d_uds'] = new_pred_box9d_uds
                new_anno['pred_box2d_uds'] = pred_box2d_uds
                new_anno['pred_name_uds'] = this_pred_name_uds


                name_mask2 = pred_name == cls_n
                dis_mask2 = np.linalg.norm(pre_box[:, 0:3], axis=-1) < cls_max_dis
                dis_mask2_min = cls_min_dis < np.linalg.norm(pre_box[:, 0:3], axis=-1)

                if len(pre_box) > 0:
                    pred_box2d, size2 = self.box9d_to_2d(pre_box, intrinsic_mat=intrinsic, extrinsic_mat=extrinsic,
                                                         distortion_matrix=distortion)
                    mask_s2 = size2 >= self.min_pixel

                    mask2 = name_mask2 * dis_mask2 * dis_mask2_min * mask_s2
                    new_pred_box9d = pre_box[mask2]
                    new_pred_score = pre_score[mask2]
                    pred_box2d = pred_box2d[mask2]
                    pred_frame_id = np.ones_like(new_pred_score) * k
                    this_pred_name = pred_name[mask2]
                    if len(new_pred_box9d) == 0:
                        pred_box2d = np.empty((0, 4))
                        new_pred_box9d = np.empty((0, 9))
                        new_pred_score = np.empty((0,))
                        pred_frame_id = np.empty((0,))
                        this_pred_name = np.empty((0,))
                else:
                    pred_box2d = np.empty((0, 4))
                    new_pred_box9d = np.empty((0, 9))
                    new_pred_score = np.empty((0,))
                    pred_frame_id = np.empty((0,))
                    this_pred_name = np.empty((0,))

                new_anno['pred_box9d'] = new_pred_box9d
                new_anno['pred_score'] = new_pred_score
                new_anno['pred_box2d'] = pred_box2d
                new_anno['pred_frame_id'] = pred_frame_id
                new_anno['pred_name'] = this_pred_name


                new_annos.append(new_anno)

            print('computing pose metric !!!')
            return_str, orin_acc, pos_acc, size_acc, att_acc, orin_error_mean, pos_error_mean, size_error_mean, att_error_mean, recall = self.evaluation_6dof_by_name(new_annos,
                                                                                     path_6dof,
                                                                                     cls_name=cls_n,
                                                                                     max_ass_dis=cls_max_dis,
                                                                                     dof6_dis_norm_max=dof6_dis_norm_max,
                                                                                     dof6_ori_norm_max=dof6_ori_norm_max,
                                                                                     dof6_size_norm_max=dof6_size_norm_max
                                                                                     )

            print('computing 3D AP metric !!!')
            ap3d_str, ap3d = self.evaluation_3dAP_by_name(new_annos,
                                                          path_3dap,
                                                          cls_name=cls_n,
                                                          match_threshold=ap3d_dis_threshold,
                                                          recall_num=ap3d_recall_num,
                                                          max_dis=cls_max_dis,
                                                          datadict=data_each_3D_AP)

            print('computing 2D AP metric !!!')
            ap2d_str, _ = self.evaluation_2dAP_by_name(new_annos,
                                                          path_2dap,
                                                          cls_name=cls_n,
                                                          match_threshold=ap2d_iou_thresholds,
                                                          recall_num=ap2d_recall_num,
                                                          max_dis=cls_max_dis)

            out_put_data_dict[cls_n+'orin_error_mean'] = ["{:.2f}".format(orin_error_mean)]
            out_put_data_dict[cls_n+'pos_error_mean'] = ["{:.2f}".format(pos_error_mean)]
            out_put_data_dict[cls_n+'size_error_mean'] = ["{:.2f}".format(size_error_mean*100)]
            out_put_data_dict[cls_n+'recall'] = ["{:.2f}".format(recall)]
            out_put_data_dict[cls_n+'ap3d'] = ["{:.2f}".format(ap3d)]

            all_AP3D += ap3d

            all_orin_acc+=orin_acc
            all_pos_acc+=pos_acc
            all_size_acc+=size_acc
            all_att_acc+=att_acc
            all_orin_error_mean+=orin_error_mean
            all_pos_error_mean+=pos_error_mean
            all_size_error_mean+=size_error_mean
            all_att_error_mean+=att_error_mean
            all_recall+=recall
            final_str = final_str + return_str + ap3d_str + ap2d_str

        cls_num = (len(self.classes))

        mAP = all_AP3D / cls_num

        mAOA = all_orin_acc / cls_num

        mATA = all_pos_acc / cls_num

        mASA = all_size_acc / cls_num

        mAAA = all_att_acc / cls_num

        mAOE = all_orin_error_mean / cls_num

        mATE = all_pos_error_mean / cls_num

        mASE = all_size_error_mean / cls_num

        mAAE = all_att_error_mean / cls_num

        mDR = all_recall/ cls_num

        UDS = (4*mAP+mAOA+mATA+mASA+mDR)/8


        final_str += '\n\nfinal_mAOA: '+str(mAOA)
        final_str += '\nfinal_mATA: '+str(mATA)
        final_str += '\nfinal_mASA: '+str(mASA)
        final_str += '\nfinal_mAAA: '+str(mAAA)
        final_str += '\nfinal_mAAE: '+str(mAAE*100) + '\n'

        final_str += '\nfinal_mAOE: '+str(mAOE)
        final_str += '\nfinal_mATE: '+str(mATE)
        final_str += '\nfinal_mASE: '+str(mASE*100)
        final_str += '\nfinal_mDR: '+str(mDR) + '\n'

        final_str += '\nfinal_mAP: '+str(mAP)
        final_str += '\nfinal_UDS: '+str(UDS) + '\n'


        out_put_data_dict['mAOE'] = ["{:.2f}".format(mAOE)]
        out_put_data_dict['mATE'] = ["{:.2f}".format(mATE)]
        out_put_data_dict['mASE'] = ["{:.2f}".format(mASE*100)]
        out_put_data_dict['mDR'] = ["{:.2f}".format(mDR)]
        out_put_data_dict['mAP'] = ["{:.2f}".format(mAP)]
        out_put_data_dict['UDS'] = ["{:.2f}".format(UDS)]

        out_put_data_dict.update(data_each_3D_AP)

        data_frame = pd.DataFrame(out_put_data_dict)
        data_frame.to_csv(path_overall+'/overall_metric.csv')

        return final_str, UDS

    def eval(self, annos):


        final_str, UDS = self.eval_mAP(copy.deepcopy(annos))

        return final_str, UDS
