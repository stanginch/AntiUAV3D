import torch
import torch.nn as nn

from .balancer import Balancer
from .focalloss import FocalLoss

# Based on the following upstream implementation.
# Upstream source at https://github.com/TRAILab/CaDDN/blob/master/pcdet/models/backbones_3d/ffe/ddn_loss/ddn_loss.py.


class DDNLoss(nn.Module):

    def __init__(self,
                 alpha=0.25,
                 gamma=2.0,
                 fg_weight=13,
                 bg_weight=1,
                 downsample_factor=1,
                 depth_max=60,
                 num_bins=80
                 ):
        """Configure the depth classification loss and the foreground and background weights."""
        super().__init__()
        self.balancer = Balancer(
            downsample_factor=downsample_factor,
            fg_weight=fg_weight,
            bg_weight=bg_weight)

        self.num_bins = num_bins
        self.depth_max = depth_max


        self.loss_func = FocalLoss(alpha=alpha, gamma=gamma, reduction="none")

    def build_target_depth_from_3dcenter(self, depth_logits, gt_boxes2d, gt_center_depth, num_gt_per_img):
        B, _, H, W = depth_logits.shape
        depth_maps = torch.zeros((B, H, W), device=depth_logits.device, dtype=depth_logits.dtype)

        # Round the box coordinates outward to pixel boundaries.
        gt_boxes2d[:, :2] = torch.floor(gt_boxes2d[:, :2])
        gt_boxes2d[:, 2:] = torch.ceil(gt_boxes2d[:, 2:])
        gt_boxes2d = gt_boxes2d.long()

        # Mark the pixels inside each box.
        gt_boxes2d = gt_boxes2d.split(num_gt_per_img, dim=0)
        gt_center_depth = gt_center_depth.split(num_gt_per_img, dim=0)
        B = len(gt_boxes2d)
        for b in range(B):
            center_depth_per_batch = gt_center_depth[b]
            center_depth_per_batch, sorted_idx = torch.sort(center_depth_per_batch, dim=0, descending=True)
            gt_boxes_per_batch = gt_boxes2d[b][sorted_idx]
            for n in range(gt_boxes_per_batch.shape[0]):
                u1, v1, u2, v2 = gt_boxes_per_batch[n]
                depth_maps[b, v1:v2, u1:u2] = center_depth_per_batch[n]

        return depth_maps


    def bin_depths(self, depth_map, depth_min=1e-3):
        """Convert depths into class labels using linearly increasing bins."""
        bin_size = 2 * (self.depth_max - depth_min) / (self.num_bins * (1 + self.num_bins))
        indices = -0.5 + 0.5 * torch.sqrt(1 + 8 * (depth_map - depth_min) / bin_size)
        mask = (indices < 0) | (indices > self.num_bins) | (~torch.isfinite(indices))
        indices[mask] = self.num_bins
        return indices.type(torch.int64)

    def forward(self, depth_logits, gt_boxes2d, num_gt_per_img, gt_center_depth):
        """Create class labels from the object center depths and apply foreground and background loss weights."""

        # Discretize the ground-truth depth map to obtain class labels.
        depth_maps = self.build_target_depth_from_3dcenter(depth_logits, gt_boxes2d, gt_center_depth, num_gt_per_img)
        depth_target = self.bin_depths(depth_maps)

        cls_loss = self.loss_func(depth_logits, depth_target)
        cls_loss = self.balancer(loss=cls_loss, gt_boxes2d=gt_boxes2d, num_gt_per_img=num_gt_per_img)

        loss = cls_loss

        return loss
