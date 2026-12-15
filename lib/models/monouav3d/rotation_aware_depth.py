"""Rotation-aware depth module (RAD) for MonoUAV3D."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import roi_align


class RotationAwareDepthNet(nn.Module):
    def __init__(self, d_model=256, num_angle_bins=12, angle_temperature=1.0):
        super().__init__()
        self.num_angle_bins = int(num_angle_bins)
        self.angle_temperature = float(angle_temperature)

        self.roi_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
        )
        self.geometry_uncertainty_head = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            # Predict log standard deviations for the rotated height in centimeters and geometric depth in meters.
            nn.Linear(64, 2),
        )
        self.residual_head = nn.Sequential(
            # Use the query features, local image features, geometric depth, and its uncertainty.
            nn.Linear(d_model * 2 + 2, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            # Predict the depth residual in meters and its log standard deviation.
            nn.Linear(64, 2),
        )

        nn.init.normal_(self.geometry_uncertainty_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.geometry_uncertainty_head[-1].bias)
        nn.init.normal_(self.residual_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.residual_head[-1].bias)
        # Initialize the standard deviation of the rotated height to 100 centimeters.
        with torch.no_grad():
            self.geometry_uncertainty_head[-1].bias[0] = math.log(100.0)

    def _expected_abs_trig(self, angle_prediction):
        """Compute differentiable expectations of absolute sine and cosine after applying angle-bin residuals."""
        if angle_prediction.shape[-1] != self.num_angle_bins * 2:
            raise ValueError(
                "Expected angle prediction dimension {}, got {}".format(
                    self.num_angle_bins * 2, angle_prediction.shape[-1]
                )
            )

        logits = angle_prediction[..., : self.num_angle_bins]
        residuals = angle_prediction[..., self.num_angle_bins :]
        centers = torch.arange(
            self.num_angle_bins,
            device=angle_prediction.device,
            dtype=angle_prediction.dtype,
        )
        centers = centers * (2.0 * math.pi / self.num_angle_bins)
        angles = centers + residuals
        probabilities = torch.softmax(
            logits / max(self.angle_temperature, 1e-6), dim=-1
        )
        abs_sin = (probabilities * torch.sin(angles).abs()).sum(
            dim=-1, keepdim=True
        )
        abs_cos = (probabilities * torch.cos(angles).abs()).sum(
            dim=-1, keepdim=True
        )
        return abs_sin, abs_cos

    def compute_H_rot(self, sizes3d, angle):
        """Compute the camera-vertical extent in centimeters from the 3D size, roll, and pitch."""
        if sizes3d.shape[-1] != 3:
            raise ValueError("sizes3d must have last dimension (l, w, h)")
        if not isinstance(angle, (tuple, list)) or len(angle) != 3:
            raise ValueError("angle must be (roll_prediction, pitch_prediction, yaw_prediction)")

        roll_prediction, pitch_prediction, _ = angle
        roll_abs_sin, roll_abs_cos = self._expected_abs_trig(roll_prediction)
        pitch_abs_sin, pitch_abs_cos = self._expected_abs_trig(pitch_prediction)

        length = sizes3d[..., 0:1].clamp_min(1e-3)
        width = sizes3d[..., 1:2].clamp_min(1e-3)
        height = sizes3d[..., 2:3].clamp_min(1e-3)
        H_rot_m = (
            length * pitch_abs_sin
            + width * pitch_abs_cos * roll_abs_sin
            + height * pitch_abs_cos * roll_abs_cos
        )
        return H_rot_m.clamp_min(1e-3) * 100.0

    def forward(self, hs, bbox_height_2d, roi_vec, fys, sizes3d, angle):
        bbox_height_2d = bbox_height_2d.clamp_min(1.0)
        fys = fys.clamp_min(1e-6)
        H_rot = self.compute_H_rot(sizes3d, angle)
        H_rot_m = H_rot * 0.01
        z_geo = fys * H_rot_m / bbox_height_2d

        roi_emb = self.roi_proj(roi_vec)
        geometry_input = torch.cat([hs, roi_emb], dim=-1)
        geometry_uncertainty = self.geometry_uncertainty_head(geometry_input)

        # The Laplace loss uses log standard deviations.
        log_sigma_H_rot = geometry_uncertainty[..., 0:1].clamp(-7.0, 7.0)
        log_sigma_geo_bias = geometry_uncertainty[..., 1:2].clamp(-7.0, 7.0)

        # Combine rotated-height uncertainty and learned projection uncertainty in log space.
        log_sigma_geo_depth = 0.5 * torch.logsumexp(
            torch.cat(
                [2.0 * log_sigma_H_rot, 2.0 * log_sigma_geo_bias], dim=-1
            ),
            dim=-1,
            keepdim=True,
        )

        # Condition the residual prediction on geometric depth and its calibrated uncertainty.
        residual_input = torch.cat(
            [hs, roi_emb, z_geo, log_sigma_geo_depth], dim=-1
        )
        residual_output = self.residual_head(residual_input)
        z_delta = residual_output[..., 0:1]
        log_sigma_delta_depth = residual_output[..., 1:2].clamp(-7.0, 7.0)

        # Combine the uncertainties of geometric depth and the residual under the independence assumption.
        log_sigma_depth = 0.5 * torch.logsumexp(
            torch.cat(
                [2.0 * log_sigma_geo_depth,
                 2.0 * log_sigma_delta_depth],
                dim=-1,
            ),
            dim=-1,
            keepdim=True,
        )
        z_pred = (z_geo + z_delta).clamp_min(1e-3)

        return z_pred.squeeze(-1), {
            "log_sigma_depth": log_sigma_depth.squeeze(-1),
            "log_sigma_H_rot": log_sigma_H_rot.squeeze(-1),
            "log_sigma_geo_depth": log_sigma_geo_depth.squeeze(-1),
            "log_sigma_delta_depth": log_sigma_delta_depth.squeeze(-1),
            "H_rot": H_rot,
            "z_geo": z_geo,
            "z_delta": z_delta,
        }


class RotationAwareDepthHead(nn.Module):
    def __init__(self, d_model=256, num_angle_bins=12, angle_temperature=1.0):
        super().__init__()
        self.core = RotationAwareDepthNet(
            d_model=d_model,
            num_angle_bins=num_angle_bins,
            angle_temperature=angle_temperature,
        )

    @staticmethod
    def _build_geometry_from_det(outputs_coord, img_sizes, calibs):
        """Recover pixel coordinates, box height, and vertical focal length from a normalized prediction."""
        batch_size, num_queries, _ = outputs_coord.shape
        device = outputs_coord.device
        dtype = outputs_coord.dtype

        image_width = img_sizes[:, 0:1].unsqueeze(1).to(device=device, dtype=dtype)
        image_height = img_sizes[:, 1:2].unsqueeze(1).to(device=device, dtype=dtype)

        center_x = outputs_coord[..., 0:1] * image_width
        center_y = outputs_coord[..., 1:2] * image_height
        left = outputs_coord[..., 2:3] * image_width
        right = outputs_coord[..., 3:4] * image_width
        top = outputs_coord[..., 4:5] * image_height
        bottom = outputs_coord[..., 5:6] * image_height

        x1 = center_x - left
        y1 = center_y - top
        x2 = center_x + right
        y2 = center_y + bottom
        boxes_xyxy = torch.cat([x1, y1, x2, y2], dim=-1)
        bbox_height_2d = (y2 - y1).clamp_min(1.0)

        fys = calibs[:, 1, 1].reshape(batch_size, 1, 1)
        fys = fys.expand(batch_size, num_queries, 1).to(device=device, dtype=dtype)
        return bbox_height_2d, fys, boxes_xyxy

    @staticmethod
    def _roi_vectors_from_fused(
        fused_top,
        region_prob_map,
        boxes_pixel_xyxy,
        img_sizes,
        pool_size=7,
    ):
        batch_size, channels, feature_height, feature_width = fused_top.shape
        device = fused_top.device
        dtype = fused_top.dtype

        if region_prob_map.shape[-2:] != fused_top.shape[-2:]:
            region_prob_map = F.interpolate(
                region_prob_map,
                size=fused_top.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        fused_weighted = fused_top * region_prob_map.clamp(0.0, 1.0)

        raw_width = img_sizes[:, 0:1].unsqueeze(1).to(device=device, dtype=dtype)
        raw_height = img_sizes[:, 1:2].unsqueeze(1).to(device=device, dtype=dtype)
        scale_x = feature_width / raw_width
        scale_y = feature_height / raw_height

        boxes_feature = boxes_pixel_xyxy.to(device=device, dtype=dtype).clone()
        boxes_feature[..., 0] *= scale_x.squeeze(1)
        boxes_feature[..., 2] *= scale_x.squeeze(1)
        boxes_feature[..., 1] *= scale_y.squeeze(1)
        boxes_feature[..., 3] *= scale_y.squeeze(1)

        box_width = (boxes_feature[..., 2] - boxes_feature[..., 0]).clamp_min(1.0)
        box_height = (boxes_feature[..., 3] - boxes_feature[..., 1]).clamp_min(1.0)
        boxes_feature[..., 2] = boxes_feature[..., 0] + box_width
        boxes_feature[..., 3] = boxes_feature[..., 1] + box_height

        rois = []
        for batch_index in range(batch_size):
            indices = torch.full(
                (boxes_feature.shape[1], 1),
                batch_index,
                device=device,
                dtype=dtype,
            )
            rois.append(torch.cat([indices, boxes_feature[batch_index]], dim=-1))
        rois = torch.cat(rois, dim=0)

        pooled = roi_align(
            fused_weighted,
            rois,
            output_size=(pool_size, pool_size),
            spatial_scale=1.0,
            sampling_ratio=-1,
            aligned=True,
        )
        return pooled.mean(dim=(-1, -2)).view(batch_size, -1, channels)

    def forward(self, hs, bbox_height_2d, roi_vec, fys, sizes3d, angle):
        depth, extras = self.core(
            hs, bbox_height_2d, roi_vec, fys, sizes3d, angle
        )
        depth_pair = torch.stack(
            [depth, extras["log_sigma_depth"]], dim=-1
        )
        return depth_pair, extras

    def forward_from_det(
        self,
        hs,
        outputs_coord,
        sizes3d,
        img_sizes,
        calibs,
        fused_top,
        region_prob_top,
        angle,
    ):
        bbox_height_2d, fys, boxes_xyxy = self._build_geometry_from_det(
            outputs_coord, img_sizes, calibs
        )
        roi_vec = self._roi_vectors_from_fused(
            fused_top=fused_top,
            region_prob_map=region_prob_top,
            boxes_pixel_xyxy=boxes_xyxy,
            img_sizes=img_sizes,
            pool_size=7,
        )
        return self.forward(
            hs, bbox_height_2d, roi_vec, fys, sizes3d, angle
        )
