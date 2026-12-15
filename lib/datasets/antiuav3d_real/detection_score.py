from .average_precision_3d import calculate_object_detection_3dap
import os
import numpy as np
import pandas as pd
from .pose_error import eval_6d_pose
import copy
from .image_geometry import project_boxes_to_image


class UAVDetectionScore:
    """Compute the overall and per-distance UAV Detection Score for real data."""

    def __init__(self, eval_config, classes, metric_save_path):
        self.eval_config = eval_config

        self.classes = eval_config.get('writelist', classes)
        self.dis_max = eval_config.DisMax
        self.dis_min = eval_config.DisMin
        self.ap3d_dis_threshold = eval_config.AP3D.DisThresh
        self.ap3d_recall_num = eval_config.AP3D.RecallNum
        self.dof6_dis_norm_max = eval_config.Dof6.DisNormMax
        self.dof6_ori_norm_max = eval_config.Dof6.OriNormMax
        self.dof6_size_norm_max = eval_config.Dof6.SizeNormMax
        self.min_pixel = eval_config.MinPixel

        self.metric_save_root_path = metric_save_path

    @staticmethod
    def _safe_concat(items, shape):
        valid = [x for x in items if len(x) > 0]
        if len(valid) == 0:
            return np.empty(shape)
        return np.concatenate(valid)

    @staticmethod
    def _distance_mask(boxes, min_dis=None, max_dis=None):
        if len(boxes) == 0:
            return np.zeros((0,), dtype=bool)
        distances = np.linalg.norm(np.asarray(boxes)[:, 0:3], axis=-1)
        mask = np.ones((len(boxes),), dtype=bool)
        if min_dis is not None:
            mask &= distances >= float(min_dis)
        if max_dis is not None:
            mask &= distances < float(max_dis)
        return mask

    @staticmethod
    def _error_to_score(error, norm):
        if not np.isfinite(error) or not np.isfinite(norm) or norm <= 0:
            return 0.0
        return (1.0 - min(1.0, max(0.0, float(error)) / float(norm))) * 100.0

    def _build_class_range_annos(self, annos, cls_name, cls_min_dis, cls_max_dis, bin_min, bin_max):
        new_annos = []
        for frame_idx, each_anno in enumerate(copy.deepcopy(annos)):
            new_anno = {}
            gt_name = np.asarray(each_anno['gt_name'])
            gt_box = np.asarray(each_anno['gt_box9d'][:, 0:9])
            pred_name = np.asarray(each_anno['pred_name'])
            pred_box = np.asarray(each_anno['pred_box9d'][:, 0:9])
            pred_score = np.asarray(each_anno['confidence'])

            intrinsic = each_anno['intrinsic']
            distortion = each_anno['distortion']

            if len(gt_box) > 0:
                last_valid = len(gt_box) - 1
                while last_valid > 0 and gt_box[last_valid].sum() == 0:
                    last_valid -= 1
                gt_box = gt_box[:last_valid + 1]
                gt_name = gt_name[:last_valid + 1]

            if len(gt_box) > 0:
                gt_box2d, gt_size2d = project_boxes_to_image(
                    gt_box,
                    intrinsic_mat=intrinsic,
                    distortion_matrix=distortion,
                )
                gt_mask = (
                    (gt_name == cls_name)
                    & self._distance_mask(gt_box, cls_min_dis, cls_max_dis)
                    & self._distance_mask(gt_box, bin_min, bin_max)
                    & (gt_size2d >= self.min_pixel)
                )
                new_gt_box9d = gt_box[gt_mask]
                gt_box2d = gt_box2d[gt_mask]
                gt_frame_id = np.ones((len(new_gt_box9d),), dtype=np.float64) * frame_idx
                this_gt_name = gt_name[gt_mask]
            else:
                new_gt_box9d = np.empty((0, 9))
                gt_box2d = np.empty((0, 4))
                gt_frame_id = np.empty((0,))
                this_gt_name = np.empty((0,))

            if len(pred_box) > 0:
                pred_box2d, pred_size2d = project_boxes_to_image(
                    pred_box,
                    intrinsic_mat=intrinsic,
                    distortion_matrix=distortion,
                )
                pred_mask = (
                    (pred_name == cls_name)
                    & self._distance_mask(pred_box, cls_min_dis, cls_max_dis)
                    & self._distance_mask(pred_box, bin_min, bin_max)
                    & (pred_size2d >= self.min_pixel)
                )
                new_pred_box9d = pred_box[pred_mask]
                new_pred_score = pred_score[pred_mask]
                pred_box2d = pred_box2d[pred_mask]
                pred_frame_id = np.ones_like(new_pred_score, dtype=np.float64) * frame_idx
                this_pred_name = pred_name[pred_mask]
            else:
                new_pred_box9d = np.empty((0, 9))
                new_pred_score = np.empty((0,))
                pred_box2d = np.empty((0, 4))
                pred_frame_id = np.empty((0,))
                this_pred_name = np.empty((0,))

            new_anno['gt_box9d'] = new_gt_box9d
            new_anno['gt_frame_id'] = gt_frame_id
            new_anno['gt_box2d'] = gt_box2d
            new_anno['gt_name'] = this_gt_name
            new_anno['pred_box9d'] = new_pred_box9d
            new_anno['pred_score'] = new_pred_score
            new_anno['pred_box2d'] = pred_box2d
            new_anno['pred_frame_id'] = pred_frame_id
            new_anno['pred_name'] = this_pred_name

            # Pose evaluation and AP use the same filtered predictions within each distance interval.
            new_anno['pred_box9d_uds'] = new_pred_box9d
            new_anno['pred_box2d_uds'] = pred_box2d
            new_anno['pred_name_uds'] = this_pred_name

            new_annos.append(new_anno)

        return new_annos

    def _range_3dap(self, annos, match_threshold, recall_num, max_dis):
        pred_boxes, pred_scores, pred_frame_id = [], [], []
        gt_boxes, gt_frame_id = [], []

        for each_anno in annos:
            pred_boxes.append(each_anno['pred_box9d'])
            pred_scores.append(each_anno['pred_score'])
            pred_frame_id.append(each_anno['pred_frame_id'])
            gt_boxes.append(each_anno['gt_box9d'])
            gt_frame_id.append(each_anno['gt_frame_id'])

        pred_boxes = self._safe_concat(pred_boxes, (0, 9))
        pred_scores = self._safe_concat(pred_scores, (0,))
        pred_frame_id = self._safe_concat(pred_frame_id, (0,))
        gt_boxes = self._safe_concat(gt_boxes, (0, 9))
        gt_frame_id = self._safe_concat(gt_frame_id, (0,))

        ap3d, _, _ = calculate_object_detection_3dap(
            pred_boxes,
            pred_scores,
            pred_frame_id,
            gt_boxes,
            gt_frame_id,
            matching_thresholds=match_threshold,
            recall_number=recall_num,
            max_distance=max_dis,
        )
        return ap3d * 100.0

    def _range_uds(self, annos, ap3d, max_dis, dis_norm_max, ori_norm_max, size_norm_max):
        gt_count = int(sum(len(each_anno['gt_box9d']) for each_anno in annos))
        if gt_count == 0:
            return 0.0

        orin_error, pos_error, size_error, _, _, _, _, recall = eval_6d_pose(annos, max_dis=max_dis)
        recall = float(recall) * 100.0

        if recall <= 0:
            aoe_score = 0.0
            ate_score = 0.0
            ase_score = 0.0
        else:
            aoe_score = self._error_to_score(float(np.mean(orin_error)), ori_norm_max)
            ate_score = self._error_to_score(float(np.mean(pos_error)), dis_norm_max)
            ase_score = self._error_to_score(float(np.mean(size_error)), size_norm_max)

        return (4.0 * ap3d + aoe_score + ate_score + ase_score + recall) / 8.0

    @staticmethod
    def _range_pose_errors(annos, max_dis):
        """Compute pose errors for true positives after filtering by class and distance."""
        gt_count = int(sum(len(each_anno['gt_box9d']) for each_anno in annos))
        empty_result = {
            'num_gt': gt_count,
            'num_matched': 0,
            'DR': 0.0,
            'AOE': np.nan,
            'ATE': np.nan,
            'ASE': np.nan,
        }
        if gt_count == 0:
            return empty_result

        orin_error, pos_error, size_error, _, _, _, _, recall = eval_6d_pose(
            annos,
            max_dis=max_dis,
        )
        if float(recall) <= 0:
            return empty_result

        # Weight errors by the actual number of matched true positives, excluding the stabilizing term in the recall denominator.
        matched_count = int(len(orin_error))
        return {
            'num_gt': gt_count,
            'num_matched': matched_count,
            'DR': matched_count / gt_count * 100.0,
            'AOE': float(np.mean(orin_error)),
            'ATE': float(np.mean(pos_error)),
            'ASE': float(np.mean(size_error)) * 100.0,
        }

    def _eval_cumulative_pose_metrics(self, annos, output_path):
        """Summarize orientation, position, and size errors within 100, 200, and 300 meters."""
        cumulative_ranges = (
            ('0-100', 100.0),
            ('0-200', 200.0),
            ('0-300', 300.0),
        )
        per_class_rows = []

        for cls_name in self.classes:
            cls_min_dis = float(self.dis_min[cls_name])
            cls_max_dis = float(self.dis_max[cls_name])

            for range_name, distance_upper_m in cumulative_ranges:
                effective_upper_m = min(distance_upper_m, cls_max_dis)
                eval_annos = self._build_class_range_annos(
                    annos,
                    cls_name=cls_name,
                    cls_min_dis=cls_min_dis,
                    cls_max_dis=cls_max_dis,
                    bin_min=0.0,
                    bin_max=distance_upper_m,
                )
                metrics = self._range_pose_errors(eval_annos, max_dis=effective_upper_m)
                per_class_rows.append({
                    'class': cls_name,
                    'range': range_name,
                    'distance_upper_m': distance_upper_m,
                    'effective_distance_upper_m': effective_upper_m,
                    'num_gt': metrics['num_gt'],
                    'num_matched': metrics['num_matched'],
                    'DR_percent': metrics['DR'],
                    'AOE_degree': metrics['AOE'],
                    'ATE_m': metrics['ATE'],
                    'ASE_cm': metrics['ASE'],
                })

        overall_rows = []
        for range_name, distance_upper_m in cumulative_ranges:
            range_rows = [row for row in per_class_rows if row['range'] == range_name]
            num_gt = int(sum(row['num_gt'] for row in range_rows))
            num_matched = int(sum(row['num_matched'] for row in range_rows))

            # Weight class averages by their match counts to obtain the mean error across all true positives.
            if num_matched > 0:
                def matched_weighted_mean(metric_name):
                    return float(sum(
                        row[metric_name] * row['num_matched']
                        for row in range_rows
                        if row['num_matched'] > 0
                    ) / num_matched)

                aoe = matched_weighted_mean('AOE_degree')
                ate = matched_weighted_mean('ATE_m')
                ase = matched_weighted_mean('ASE_cm')
            else:
                aoe = np.nan
                ate = np.nan
                ase = np.nan

            overall_rows.append({
                'range': range_name,
                'distance_upper_m': distance_upper_m,
                'num_gt': num_gt,
                'num_matched': num_matched,
                'DR_percent': num_matched / num_gt * 100.0 if num_gt > 0 else 0.0,
                'AOE_degree': aoe,
                'ATE_m': ate,
                'ASE_cm': ase,
            })

        pd.DataFrame(per_class_rows).to_csv(
            os.path.join(output_path, 'per_class_cumulative_pose_metric.csv'),
            index=False,
        )
        pd.DataFrame(overall_rows).to_csv(
            os.path.join(output_path, 'overall_cumulative_pose_metric.csv'),
            index=False,
        )

        def format_error(value):
            return 'N/A' if not np.isfinite(value) else f'{value:.6f}'

        return_str = '\ncumulative pose error (GT center distance, [0, R)):\n'
        for row in overall_rows:
            return_str += (
                f"    within {int(row['distance_upper_m'])}m: "
                f"AOE(degree): {format_error(row['AOE_degree'])}, "
                f"ATE(m): {format_error(row['ATE_m'])}, "
                f"ASE(cm): {format_error(row['ASE_cm'])}\n"
            )
        return return_str

    def _eval_range_mAP(self, annos):
        path_overall = os.path.join(self.metric_save_root_path, 'range_overall')
        os.makedirs(path_overall, exist_ok=True)

        range_bins = [
            ('All', None, None),
            ('0-100', 0, 100),
            ('100-200', 100, 200),
            ('200-300', 200, 300),
        ]
        range_results = {range_name: {'ap3d': [], 'uds': []} for range_name, _, _ in range_bins}
        csv_rows = []

        for cls_name in self.classes:
            cls_min_dis = self.dis_min[cls_name]
            cls_max_dis = self.dis_max[cls_name]
            ap3d_thresholds = self.ap3d_dis_threshold[cls_name]
            dis_norm_max = self.dof6_dis_norm_max[cls_name]
            ori_norm_max = self.dof6_ori_norm_max[cls_name]
            size_norm_max = self.dof6_size_norm_max[cls_name]

            for range_name, bin_min, bin_max in range_bins:
                eval_max_dis = cls_max_dis if bin_max is None else min(float(bin_max), float(cls_max_dis))
                eval_annos = self._build_class_range_annos(
                    annos,
                    cls_name=cls_name,
                    cls_min_dis=cls_min_dis,
                    cls_max_dis=cls_max_dis,
                    bin_min=bin_min,
                    bin_max=bin_max,
                )
                ap3d = self._range_3dap(
                    eval_annos,
                    match_threshold=ap3d_thresholds,
                    recall_num=self.ap3d_recall_num,
                    max_dis=eval_max_dis,
                )
                uds = self._range_uds(
                    eval_annos,
                    ap3d=ap3d,
                    max_dis=eval_max_dis,
                    dis_norm_max=dis_norm_max,
                    ori_norm_max=ori_norm_max,
                    size_norm_max=size_norm_max,
                )
                range_results[range_name]['ap3d'].append(ap3d)
                range_results[range_name]['uds'].append(uds)
                csv_rows.append({
                    'class': cls_name,
                    'range': range_name,
                    'AP3D': ap3d,
                    'UDS': uds,
                })

        final_ap = {}
        final_uds = {}
        for range_name, _, _ in range_bins:
            final_ap[range_name] = float(np.mean(range_results[range_name]['ap3d']))
            final_uds[range_name] = float(np.mean(range_results[range_name]['uds']))

        final_str = '\ndistance 3D AP:\n'
        for range_name, _, _ in range_bins:
            final_str += '    ' + range_name + '(%): ' + str(final_ap[range_name]) + '\n'

        final_str += '\ndistance UDS:\n'
        for range_name, _, _ in range_bins:
            final_str += '    ' + range_name + '(%): ' + str(final_uds[range_name]) + '\n'

        summary_row = {'class': 'mean'}
        for range_name, _, _ in range_bins:
            summary_row[range_name + '_AP3D'] = final_ap[range_name]
            summary_row[range_name + '_UDS'] = final_uds[range_name]

        pd.DataFrame(csv_rows).to_csv(os.path.join(path_overall, 'per_class_range_metric.csv'), index=False)
        pd.DataFrame([summary_row]).to_csv(os.path.join(path_overall, 'overall_range_metric.csv'), index=False)

        final_str += self._eval_cumulative_pose_metrics(annos, path_overall)

        return final_str

    def eval_mAP(self, annos):
        os.environ.setdefault('MPLCONFIGDIR', os.path.join('/tmp', 'matplotlib-antiuav3d-metric'))
        from .real_overall import RealOverallDetectionScore

        full_metric = RealOverallDetectionScore(
            eval_config=self.eval_config,
            classes=self.classes,
            metric_save_path=self.metric_save_root_path,
        )
        full_str, full_uds = full_metric.eval_mAP(copy.deepcopy(annos))

        range_str = self._eval_range_mAP(annos)
        final_str = full_str + '\n' + range_str

        return final_str, full_uds

    def eval(self, annos):


        final_str, UDS = self.eval_mAP(copy.deepcopy(annos))

        return final_str, UDS
