"""Data loading, augmentation, and evaluation annotations for AntiUAV3D-real."""

import copy
import os
import pickle as pkl

import cv2
import numpy as np
import torch.utils.data as data
from easydict import EasyDict
from PIL import Image, ImageFile

from .detection_score import UAVDetectionScore

from ..utils import angle2class
from .image_geometry import affine_transform, get_affine_transform
from .photometric import PhotometricDistort

ImageFile.LOAD_TRUNCATED_IMAGES = True


class AntiUAV3DRealDataset(data.Dataset):
    """Load real images, camera calibration, and oriented 3D boxes."""

    def __init__(self, split, cfg):

        self.cfg = cfg
        self.root_dir = cfg.get('root_dir')
        self.split = split
        self.max_objs = cfg.get('max_objs', 150)
        self.class_name = ['MAV', 'EVTOL', 'Helicopter']
        self.cls2id = {'MAV': 0, 'EVTOL': 1, 'Helicopter': 2}
        self.resolution = np.array(cfg['IM_RESIZE'])  # Width, height.

        self.data_augmentation = split in {'train', 'trainval'}

        configured_split = cfg.get('DATA_SPLIT', {}).get(self.split, self.split)
        self.split_data = self._resolve_split_data(configured_split)
        self.interval = self._resolve_sample_interval(cfg.get('SAMPLED_INTERVAL', {}))
        self.diff = cfg['DiffLevel']

        with open(self._resolve_info_path(self.split_data), 'rb') as f:
            records = pkl.load(f)
        self.data_info = [records[index] for index in range(0, len(records), self.interval)]

        self.aug_pd = cfg.get('aug_pd', True)
        self.aug_crop = cfg.get('aug_crop', False)

        self.random_mixup3d = cfg.get('random_mixup3d', 0.5)
        self.random_flip = cfg.get('random_flip', 0.0)
        self.random_crop = cfg.get('random_crop', 0.5)
        self.scale = cfg.get('scale', 0.05)
        self.shift = cfg.get('shift', 0.05)

        # Mean and standard deviation for image normalization.
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        self.dist_mat = np.array([0, 0, 0, 0, 0])

        self.pd = PhotometricDistort()
        self.gt_box2d, self.gt_box3d, self.gt_class_name = {}, {}, {}

        print('========= AntiUAV3DRealDataset ==========')

    def _resolve_sample_interval(self, sampled_interval):
        for key in [self.split, self.split_data]:
            if key in sampled_interval:
                return sampled_interval[key]
        if self.data_augmentation and 'train' in sampled_interval:
            return sampled_interval['train']
        for key in ['val', 'test']:
            if key in sampled_interval:
                return sampled_interval[key]
        return 1

    def _resolve_split_data(self, configured_split):
        candidates = [configured_split]
        if self.split not in candidates:
            candidates.append(self.split)

        for split_name in candidates:
            split_dir = os.path.join(self.root_dir, split_name)
            split_info = os.path.join(self.root_dir, split_name + '_info.pkl')
            if os.path.isdir(split_dir) or os.path.exists(split_info):
                return split_name

        return configured_split

    def _resolve_info_path(self, split_name):
        candidates = [
            os.path.join(self.root_dir, split_name + '_info.pkl'),
            os.path.join(self.root_dir, split_name, 'data_info.pkl'),
        ]
        if split_name != self.split:
            candidates.extend([
                os.path.join(self.root_dir, self.split + '_info.pkl'),
                os.path.join(self.root_dir, self.split, 'data_info.pkl'),
            ])

        for info_path in candidates:
            if os.path.exists(info_path):
                return info_path

        raise FileNotFoundError('AntiUAV3D data_info not found. Tried: {}'.format(candidates))

    def _get_image_path(self, info, split_name=None):
        split_name = split_name or self.split_data
        frame_id = str(info['frame_id'])
        seq_id = str(info['seq_id'])
        if os.path.isabs(frame_id):
            return frame_id

        candidate_splits = []
        image_split = self.cfg.get('IMAGE_SPLIT', {})
        for key in [self.split, split_name]:
            name = image_split.get(key)
            if name and name not in candidate_splits:
                candidate_splits.append(name)

        # Also support layouts where images and annotations share the same split directory.
        for name in [split_name, self.split]:
            if name and name not in candidate_splits:
                candidate_splits.append(name)
        for name in self.cfg.get('DATA_SPLIT', {}).values():
            if name and name not in candidate_splits:
                candidate_splits.append(name)

        candidates = [
            os.path.join(self.root_dir, name, 'images', seq_id, frame_id)
            for name in candidate_splits
        ]
        candidates.append(os.path.join(self.root_dir, 'images', seq_id, frame_id))

        for im_path in candidates:
            if os.path.exists(im_path):
                return im_path

        raise FileNotFoundError('AntiUAV3D image not found. Tried: {}'.format(candidates))

    def _load_annotations(self, annos):
        boxes9d = np.asarray(annos.get('box', []), dtype=np.float32).reshape(-1, 9)
        boxes_2d = np.asarray(annos.get('box2d', []), dtype=np.float32).reshape(-1, 4)
        coarse_class = np.asarray(annos.get('coarse_class', []), dtype=object).reshape(-1)

        if len(boxes9d) == 0:
            boxes9d = np.empty((0, 9), dtype=np.float32)
            boxes_2d = np.empty((0, 4), dtype=np.float32)
            coarse_class = np.empty((0,), dtype=object)
        else:
            boxes9d = self._convert_angles(boxes9d)

        return boxes9d, boxes_2d, coarse_class

    @staticmethod
    def _convert_angles(boxes9d):
        """Convert annotated roll, pitch, and yaw angles from degrees to radians."""
        boxes9d = boxes9d.astype(np.float32, copy=True)
        if boxes9d.size == 0:
            return boxes9d

        # All three angles in the real subset are stored in degrees, even when their values are small.
        angles = np.deg2rad(boxes9d[:, 6:9])
        boxes9d[:, 6:9] = (angles + np.pi) % (2 * np.pi) - np.pi
        return boxes9d

    @staticmethod
    def get_rotated_vertical_height(length, width, height, roll, pitch):
        """Compute the vertical extent of a 3D box in camera coordinates using its yaw, pitch, and roll."""
        return float(
            length * abs(np.sin(pitch))
            + width * abs(np.cos(pitch) * np.sin(roll))
            + height * abs(np.cos(pitch) * np.cos(roll))
        )

    @staticmethod
    def _as_intrinsic(image_info):
        return np.asarray(image_info['intrinsic'], dtype=np.float32).copy()

    @staticmethod
    def _as_extrinsic(image_info):
        return np.asarray(image_info['extrinsic'], dtype=np.float32).copy()

    def __len__(self):
        return len(self.data_info)

    def projectPoints(self, points_cam, intrinsic_mat):
        """
            Project points from camera coordinates into image coordinates.
        """
        rvec = np.zeros(3)
        tvec = np.zeros(3)
        camera_matrix = intrinsic_mat
        dist_coeffs = None

        points_2d, _ = cv2.projectPoints(points_cam, rvec, tvec, camera_matrix, dist_coeffs)
        points_2d = points_2d.reshape(-1, 2)
        depth = points_cam[:, 2]
        return points_2d, depth


    def __getitem__(self, item):

        info = copy.deepcopy(self.data_info[item])

        relative_im_path = self._get_image_path(info)

        annos = info['annos']

        boxes9d, boxes_2d, coarse_class = self._load_annotations(annos)

        image_info = info['image_info']
        intrinsic = self._as_intrinsic(image_info)

        raw_fy = intrinsic[1, 1].copy()

        if len(boxes9d) == 0:
            boxes9d = np.empty(shape=(0, 9))
            coarse_class = np.empty(shape=(0,))
            boxes_2d = np.empty(shape=(0, 4))

        if not self.data_augmentation:
            self.gt_box3d[item] = boxes9d.copy()
            self.gt_box2d[item] = boxes_2d.copy()
            self.gt_class_name[item] = coarse_class.copy()

        img = Image.open(relative_im_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img_size = np.array(img.size)


        # Apply color jitter, horizontal flipping, and cropping to the input image.
        center = np.array(img_size) / 2
        crop_size = img_size
        random_flip_flag = False
        random_mix_flag = False

        if self.data_augmentation:

            if np.random.random() < self.random_mixup3d:
                random_mix_flag = True

            if self.aug_pd:
                img = np.array(img).astype(np.float32)
                img = self.pd(img).astype(np.uint8)
                img = Image.fromarray(img)

            if np.random.random() < self.random_flip:
                random_flip_flag = True
                img = img.transpose(Image.FLIP_LEFT_RIGHT)

            if self.aug_crop:
                if np.random.random() < self.random_crop:
                    crop_scale = np.clip(np.random.randn() * self.scale + 1, 1 - self.scale, 1 + self.scale)
                    crop_size = img_size * crop_scale
                    center[0] += img_size[0] * np.clip(np.random.randn() * self.shift, -2 * self.shift, 2 * self.shift)
                    center[1] += img_size[1] * np.clip(np.random.randn() * self.shift, -2 * self.shift, 2 * self.shift)

        boxes9d_temp = None
        boxes_2d_temp = None
        coarse_class_temp = None
        annos_temp = None
        diff_temp = None
        if random_mix_flag:
            count_num = 0
            random_mix_flag = False
            while count_num < 50:
                count_num += 1
                random_index = np.random.randint(0, len(self.data_info) - 1)
                if random_index == item:
                    random_index += 1

                info_temp = copy.deepcopy(self.data_info[random_index])

                intrinsic_temp = self._as_intrinsic(info_temp['image_info'])

                if np.allclose(intrinsic_temp, intrinsic):

                    relative_im_path_temp = self._get_image_path(info_temp)

                    img_temp = Image.open(relative_im_path_temp)
                    if img_temp.mode != 'RGB':
                        img_temp = img_temp.convert('RGB')
                    img_size_temp = np.array(img_temp.size)

                    if np.array_equal(img_size_temp, img_size):
                        annos_temp = info_temp['annos']
                        boxes9d_temp, boxes_2d_temp, coarse_class_temp = self._load_annotations(annos_temp)
                        diff_temp = np.asarray(annos_temp.get('diff', np.zeros(len(boxes9d_temp))), dtype=np.float32)
                        keep_temp = diff_temp < self.diff
                        boxes9d_temp = boxes9d_temp[keep_temp]
                        boxes_2d_temp = boxes_2d_temp[keep_temp]
                        coarse_class_temp = coarse_class_temp[keep_temp]

                        if len(boxes9d) + len(boxes9d_temp) < self.max_objs:
                            random_mix_flag = True
                            if random_flip_flag:
                                img_temp = img_temp.transpose(Image.FLIP_LEFT_RIGHT)
                            img_blend = Image.blend(img, img_temp, alpha=0.5)
                            img = img_blend
                            break

        trans, trans_inv = get_affine_transform(center, crop_size, self.resolution)

        img = img.transform(tuple(self.resolution.tolist()),
                            method=Image.AFFINE,
                            data=tuple(trans_inv.reshape(-1).tolist()),
                            resample=Image.BILINEAR)

        img = np.array(img).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = img.transpose(2, 0, 1)

        # Apply the corresponding image transforms to the annotations.
        if random_flip_flag:
            # Mirror the left and right edges of the 2D boxes.
            for i, box2d in enumerate(boxes_2d):
                x1, _, x2, _ = box2d
                boxes_2d[i][0], boxes_2d[i][2] = img_size[0] - x2, img_size[0] - x1

            # Adjust the roll and yaw of the 3D boxes.
            for i, box3d in enumerate(boxes9d):
                x, y, z, l, w, h, angle_x, angle_y, angle_z = box3d
                angle_x = -angle_x
                angle_z = np.pi - angle_z
                if angle_z > np.pi:
                    angle_z -= 2 * np.pi
                if angle_z < -np.pi:
                    angle_z += 2 * np.pi
                boxes9d[i] = [x, y, z, l, w, h, angle_x, angle_y, angle_z]

        # Allocate target labels and a valid-object mask for this image.
        labels = np.full(self.max_objs, -1, dtype=np.int8)
        depth = np.zeros((self.max_objs, 1), dtype=np.float32)
        mask_2d = np.zeros(self.max_objs, dtype=bool)
        size_3d = np.zeros((self.max_objs, 3), dtype=np.float32)
        boxes = np.zeros((self.max_objs, 4), dtype=np.float32)
        boxes_3d = np.zeros((self.max_objs, 6), dtype=np.float32)

        # Allocate supervision targets for rotated height and geometric depth.
        H_rot = np.zeros((self.max_objs), dtype=np.float32)
        z_geo = np.zeros((self.max_objs, 1), dtype=np.float32)

        roll_bin = np.zeros((self.max_objs, 1), dtype=np.int64)
        roll_res = np.zeros((self.max_objs, 1), dtype=np.float32)
        pitch_bin = np.zeros((self.max_objs, 1), dtype=np.int64)
        pitch_res = np.zeros((self.max_objs, 1), dtype=np.float32)
        yaw_bin = np.zeros((self.max_objs, 1), dtype=np.int64)
        yaw_res = np.zeros((self.max_objs, 1), dtype=np.float32)

        obj_region = np.zeros((img.shape[1], img.shape[2]), dtype=bool)

        object_num = len(boxes9d) if len(boxes9d) < self.max_objs else self.max_objs
        mask_obj = np.ones(object_num, dtype=bool)

        for i in range(object_num):
            # Compute the augmented 2D box and its center.
            bbox_2d = boxes_2d[i].copy()

            bbox_2d[:2] = affine_transform(bbox_2d[:2], trans)
            bbox_2d[2:] = affine_transform(bbox_2d[2:], trans)

            bbox_2d[0] = np.clip(bbox_2d[0], 0, img.shape[2] - 1)
            bbox_2d[1] = np.clip(bbox_2d[1], 0, img.shape[1] - 1)
            bbox_2d[2] = np.clip(bbox_2d[2], 0, img.shape[2] - 1)
            bbox_2d[3] = np.clip(bbox_2d[3], 0, img.shape[1] - 1)

            center_2d = np.array([(bbox_2d[0] + bbox_2d[2]) / 2, (bbox_2d[1] + bbox_2d[3]) / 2],
                                 dtype=np.float32)

            ymin, ymax = int(max(bbox_2d[1], 0)), int(min(bbox_2d[3], img.shape[1]))
            xmin, xmax = int(max(bbox_2d[0], 0)), int(min(bbox_2d[2], img.shape[2]))
            if ymin > ymax or xmin > xmax:
                mask_2d[i] = 0
                mask_obj[i] = 0
                continue

            obj_region[ymin:ymax, xmin:xmax] = 1

            corner_2d = bbox_2d.copy()
            center_3d = boxes9d[i][:3].copy()
            center_3d = center_3d.reshape(-1, 3)

            center_3d, rect_depth = self.projectPoints(center_3d, intrinsic)
            center_3d = center_3d[0]

            if random_flip_flag:
                center_3d[0] = img_size[0] - center_3d[0]
            center_3d = affine_transform(center_3d.reshape(-1), trans)

            proj_inside_img = True
            if center_3d[0] < 0 or center_3d[0] >= self.resolution[0]:
                proj_inside_img = False
            if center_3d[1] < 0 or center_3d[1] >= self.resolution[1]:
                proj_inside_img = False

            if not proj_inside_img:
                mask_obj[i] = 0
                continue

            cls_id = self.cls2id[coarse_class[i]]
            labels[i] = cls_id

            # Encode the 2D box and projected 3D center in normalized coordinates.
            w, h = bbox_2d[2] - bbox_2d[0], bbox_2d[3] - bbox_2d[1]

            center_2d_norm = center_2d / self.resolution
            size_2d_norm = np.array([w, h], dtype=np.float32) / self.resolution

            corner_2d_norm = corner_2d.astype(np.float32).copy()
            corner_2d_norm[0: 2] = corner_2d[0: 2] / self.resolution
            corner_2d_norm[2: 4] = corner_2d[2: 4] / self.resolution
            center_3d_norm = center_3d / self.resolution

            l_, r = center_3d_norm[0] - corner_2d_norm[0], corner_2d_norm[2] - center_3d_norm[0]
            t, b = center_3d_norm[1] - corner_2d_norm[1], corner_2d_norm[3] - center_3d_norm[1]

            if l_ < 0 or r < 0 or t < 0 or b < 0:
                mask_obj[i] = 0
                continue

            boxes[i] = center_2d_norm[0], center_2d_norm[1], size_2d_norm[0], size_2d_norm[1]
            boxes_3d[i] = center_3d_norm[0], center_3d_norm[1], l_, r, t, b

            depth[i] = rect_depth

            # Encode each orientation angle as a bin and an offset.
            roll, pitch, yaw = boxes9d[i][6:9]
            if roll > np.pi:  roll -= 2 * np.pi
            if roll < -np.pi: roll += 2 * np.pi
            roll_bin[i], roll_res[i] = angle2class(roll)

            if pitch > np.pi:  pitch -= 2 * np.pi
            if pitch < -np.pi: pitch += 2 * np.pi
            pitch_bin[i], pitch_res[i] = angle2class(pitch)

            if yaw > np.pi:  yaw -= 2 * np.pi
            if yaw < -np.pi: yaw += 2 * np.pi
            yaw_bin[i], yaw_res[i] = angle2class(yaw)

            # Physical box dimensions.
            size_3d[i] = boxes9d[i][3:6]

            if np.all(size_3d[i] != 0):
                mask_2d[i] = 1

            # Compute the geometric depth target from the rotated height and the 2D box height in the original image.
            L_val = boxes9d[i][3]
            H_val = boxes9d[i][5]

            H_rot[i] = self.get_rotated_vertical_height(
                L_val, boxes9d[i][4], H_val, roll, pitch
            )
            raw_box_height = max(
                float(boxes_2d[i][3] - boxes_2d[i][1]), 1.0
            )
            z_geo[i, 0] = raw_fy * H_rot[i] / raw_box_height


        if not self.data_augmentation:
            self.gt_box3d[item] = self.gt_box3d[item][mask_obj]
            self.gt_box2d[item] = self.gt_box2d[item][mask_obj]
            self.gt_class_name[item] = self.gt_class_name[item][mask_obj]

        if random_mix_flag:
            boxes9d_temp = boxes9d_temp.copy()
            boxes_2d_temp = boxes_2d_temp.copy()
            coarse_class_temp = coarse_class_temp.copy()

            if random_flip_flag:
                for i, box2d in enumerate(boxes_2d_temp):
                    x1, _, x2, _ = box2d
                    boxes_2d_temp[i][0], boxes_2d_temp[i][2] = img_size[0] - x2, img_size[0] - x1

                for i, box3d in enumerate(boxes9d_temp):
                    x, y, z, l, w, h, angle_x, angle_y, angle_z = box3d
                    angle_x = -angle_x
                    angle_z = np.pi - angle_z
                    if angle_z > np.pi:
                        angle_z -= 2 * np.pi
                    if angle_z < -np.pi:
                        angle_z += 2 * np.pi
                    boxes9d_temp[i] = [x, y, z, l, w, h, angle_x, angle_y, angle_z]

            object_num_temp = len(boxes9d_temp) if len(boxes9d_temp) < (self.max_objs - object_num) else (
                    self.max_objs - object_num)
            for i in range(object_num_temp):
                bbox_2d_temp = boxes_2d_temp[i].copy()
                bbox_2d_temp[:2] = affine_transform(bbox_2d_temp[:2], trans)
                bbox_2d_temp[2:] = affine_transform(bbox_2d_temp[2:], trans)

                bbox_2d_temp[0] = np.clip(bbox_2d_temp[0], 0, img.shape[2] - 1)
                bbox_2d_temp[1] = np.clip(bbox_2d_temp[1], 0, img.shape[1] - 1)
                bbox_2d_temp[2] = np.clip(bbox_2d_temp[2], 0, img.shape[2] - 1)
                bbox_2d_temp[3] = np.clip(bbox_2d_temp[3], 0, img.shape[1] - 1)

                center_2d_temp = np.array(
                    [(bbox_2d_temp[0] + bbox_2d_temp[2]) / 2, (bbox_2d_temp[1] + bbox_2d_temp[3]) / 2],
                    dtype=np.float32)

                ymin, ymax = int(max(bbox_2d_temp[1], 0)), int(min(bbox_2d_temp[3], img.shape[1]))
                xmin, xmax = int(max(bbox_2d_temp[0], 0)), int(min(bbox_2d_temp[2], img.shape[2]))
                if ymin > ymax or xmin > xmax:
                    mask_2d[i + object_num] = 0
                    continue

                obj_region[ymin:ymax, xmin:xmax] = 1

                corner_2d = bbox_2d_temp.copy()
                center_3d = boxes9d_temp[i][:3].copy()
                center_3d = center_3d.reshape(-1, 3)

                center_3d, rect_depth = self.projectPoints(center_3d, intrinsic)
                center_3d = center_3d[0]

                if random_flip_flag:
                    center_3d[0] = img_size[0] - center_3d[0]
                center_3d = affine_transform(center_3d.reshape(-1), trans)

                proj_inside_img = True
                if center_3d[0] < 0 or center_3d[0] >= self.resolution[0]:
                    proj_inside_img = False
                if center_3d[1] < 0 or center_3d[1] >= self.resolution[1]:
                    proj_inside_img = False

                if not proj_inside_img:
                    continue

                cls_id = self.cls2id[coarse_class_temp[i]]
                labels[i + object_num] = cls_id

                w, h = bbox_2d_temp[2] - bbox_2d_temp[0], bbox_2d_temp[3] - bbox_2d_temp[1]

                center_2d_norm = center_2d_temp / self.resolution
                size_2d_norm = np.array([w, h], dtype=np.float32) / self.resolution

                corner_2d_norm = corner_2d.astype(np.float32).copy()
                corner_2d_norm[0: 2] = corner_2d[0: 2] / self.resolution
                corner_2d_norm[2: 4] = corner_2d[2: 4] / self.resolution
                center_3d_norm = center_3d / self.resolution

                l_, r = center_3d_norm[0] - corner_2d_norm[0], corner_2d_norm[2] - center_3d_norm[0]
                t, b = center_3d_norm[1] - corner_2d_norm[1], corner_2d_norm[3] - center_3d_norm[1]

                if l_ < 0 or r < 0 or t < 0 or b < 0:
                    continue

                boxes[i + object_num] = center_2d_norm[0], center_2d_norm[1], size_2d_norm[0], size_2d_norm[1]
                boxes_3d[i + object_num] = center_3d_norm[0], center_3d_norm[1], l_, r, t, b

                depth[i + object_num] = rect_depth

                roll, pitch, yaw = boxes9d_temp[i][6:9]
                if roll > np.pi:  roll -= 2 * np.pi
                if roll < -np.pi: roll += 2 * np.pi
                roll_bin[i + object_num], roll_res[i + object_num] = angle2class(roll)

                if pitch > np.pi:  pitch -= 2 * np.pi
                if pitch < -np.pi: pitch += 2 * np.pi
                pitch_bin[i + object_num], pitch_res[i + object_num] = angle2class(pitch)

                if yaw > np.pi:  yaw -= 2 * np.pi
                if yaw < -np.pi: yaw += 2 * np.pi
                yaw_bin[i + object_num], yaw_res[i + object_num] = angle2class(yaw)

                size_3d[i + object_num] = boxes9d_temp[i][3:6]

                if np.all(size_3d[i + object_num] != 0):
                    mask_2d[i + object_num] = 1

                # Compute the geometric depth target from the rotated height and the 2D box height in the original image.
                L_val = boxes9d_temp[i][3]
                H_val = boxes9d_temp[i][5]

                idx = i + object_num
                H_rot[idx] = self.get_rotated_vertical_height(
                    L_val, boxes9d_temp[i][4], H_val, roll, pitch
                )
                raw_box_height = max(
                    float(boxes_2d_temp[i][3] - boxes_2d_temp[i][1]), 1.0
                )
                z_geo[idx, 0] = raw_fy * H_rot[idx] / raw_box_height


        inputs = img
        targets = {
            'img_size': img_size,
            'labels': labels,
            'boxes': boxes,
            'boxes_3d': boxes_3d,
            'depth': depth,
            'size_3d': size_3d,
            'roll_bin': roll_bin,
            'roll_res': roll_res,
            'pitch_bin': pitch_bin,
            'pitch_res': pitch_res,
            'yaw_bin': yaw_bin,
            'yaw_res': yaw_res,
            'mask_2d': mask_2d,
            'obj_region': obj_region,
            'H_rot': H_rot,
            'z_geo': z_geo,
        }

        info = {'img_id': item,
                'im_path': relative_im_path,
                'img_size_raw': img_size.copy(),
                'img_size_net': self.resolution.copy(),
                'affine_inv': trans_inv.copy()}

        return inputs, intrinsic, trans_inv, targets, info


    def match_pred_gt(self, results):
        """Collect real-data predictions and ground truth into per-frame evaluation records."""

        det_annos = []
        for img_id, pred_dict in results.items():
            img_id = int(img_id)
            pred_boxes9d = pred_dict['pred_box9d']
            confidence = pred_dict['confidence']
            pred_box2d = pred_dict['pred_box2d']
            pred_im_path = pred_dict['im_path']
            pred_name = np.array([self.class_name[int(x)] for x in pred_dict['pred_name']])

            info = copy.deepcopy(self.data_info[img_id])
            gt_im_path = self._get_image_path(info)

            if pred_im_path != gt_im_path:
                raise ValueError(
                    f"Image path mismatch: pred_im_path={pred_im_path} "
                    f"vs gt_im_path={gt_im_path} for img_id {img_id}"
                )

            seq_id = info['seq_id']
            frame_id = info['frame_id']

            gt_box2d, gt_box9d, gt_name = self.gt_box2d[img_id], self.gt_box3d[img_id], self.gt_class_name[img_id]

            if len(pred_name) == 0:
                print('no prediction for ', pred_im_path)
                pred_boxes9d = np.zeros((0, *gt_box9d.shape[1:])) if len(gt_box9d) > 0 else np.zeros((0, 9))
                confidence = np.zeros(0)
                pred_box2d = np.zeros((0, *gt_box2d.shape[1:])) if len(gt_box2d) > 0 else np.zeros((0, 4))
                pred_box2d_size = np.zeros(0)
            else:
                pred_box2d_size = np.array([
                    min(pred_box2d[i, 2] - pred_box2d[i, 0], pred_box2d[i, 3] - pred_box2d[i, 1])
                    for i in range(len(pred_box2d))
                ])

            if len(gt_name) == 0:
                print('no gt obj for ', gt_im_path)
                gt_box2d = np.zeros((0, 4))
                gt_box9d = np.zeros((0, 9))
                gt_name = np.array([])
                gt_box2d_size = np.zeros(0)
            else:
                gt_box2d_size = np.array([
                    min(gt_box2d[i, 2] - gt_box2d[i, 0], gt_box2d[i, 3] - gt_box2d[i, 1])
                    for i in range(len(gt_box2d))
                ])

            im_path = gt_im_path

            image_info = info['image_info']
            intrinsic = self._as_intrinsic(image_info)
            extrinsic = self._as_extrinsic(image_info)
            frame_dict = {
                'seq_id': seq_id,
                'frame_id': frame_id,
                'gt_box9d': gt_box9d,
                'gt_box2d': gt_box2d,
                'gt_name': gt_name,
                'gt_box2d_size': gt_box2d_size,
                'confidence': confidence,
                'pred_box9d': pred_boxes9d,
                'pred_box2d': pred_box2d,
                'pred_name': pred_name,
                'pred_box2d_size': pred_box2d_size,
                'im_path': im_path,
                'intrinsic': intrinsic,
                'extrinsic': extrinsic,
                'distortion': self.dist_mat,
                'pred_im_path': pred_im_path
            }

            det_annos.append(frame_dict)

        return det_annos

    def evaluate(self, annos, results_dir, logger):
        out_path = os.path.join(results_dir, 'result.pkl')
        with open(out_path, 'wb') as f:
            pkl.dump(annos, f)
        logger.info('==> Evaluating ...')
        metric = UAVDetectionScore(
            eval_config=EasyDict(self.cfg['UDS_METRIC']),
            classes=self.class_name,
            metric_save_path=results_dir,
        )
        return metric.eval(annos)
