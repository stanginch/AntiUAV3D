import torch
import torch.nn as nn
# Based on the following upstream implementation.
# Upstream source at https://github.com/TRAILab/CaDDN/blob/master/pcdet/models/backbones_3d/ffe/ddn_loss/balancer.py.


class Balancer(nn.Module):
    def __init__(self, fg_weight, bg_weight, downsample_factor=1):
        """Set fixed foreground and background loss weights."""
        super().__init__()
        self.fg_weight = fg_weight
        self.bg_weight = bg_weight
        self.downsample_factor = downsample_factor

    def forward(self, loss, gt_boxes2d, num_gt_per_img):
        """Build a mask from the ground-truth boxes and weight foreground and background losses separately."""
        # Build foreground and background masks from the 2D ground-truth boxes.
        fg_mask = compute_fg_mask(gt_boxes2d=gt_boxes2d,
                                  shape=loss.shape,
                                  num_gt_per_img=num_gt_per_img,
                                  downsample_factor=self.downsample_factor,
                                  device=loss.device)
        bg_mask = ~fg_mask

        # Assign separate weights to foreground and background pixels.
        weights = self.fg_weight * fg_mask + self.bg_weight * bg_mask
        num_pixels = fg_mask.sum() + bg_mask.sum()

        loss *= weights
        fg_loss = loss[fg_mask].sum() / num_pixels
        bg_loss = loss[bg_mask].sum() / num_pixels

        loss = fg_loss + bg_loss
        return loss


def compute_fg_mask(gt_boxes2d, shape, num_gt_per_img, downsample_factor=1, device=torch.device("cpu")):
    """Mark pixels covered by the 2D ground-truth boxes as foreground."""
    fg_mask = torch.zeros(shape, dtype=torch.bool, device=device)

    # Round the box coordinates outward to pixel boundaries.
    gt_boxes2d /= downsample_factor
    gt_boxes2d[:, :2] = torch.floor(gt_boxes2d[:, :2])
    gt_boxes2d[:, 2:] = torch.ceil(gt_boxes2d[:, 2:])
    gt_boxes2d = gt_boxes2d.long()

    # Mark the pixels inside each box.
    gt_boxes2d = gt_boxes2d.split(num_gt_per_img, dim=0)
    B = len(gt_boxes2d)
    for b in range(B):
        for n in range(gt_boxes2d[b].shape[0]):
            u1, v1, u2, v2 = gt_boxes2d[b][n]
            fg_mask[b, v1:v2, u1:u2] = True

    return fg_mask
