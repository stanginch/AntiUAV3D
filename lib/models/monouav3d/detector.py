import torch
import torch.nn.functional as F
from torch import nn
import math
import copy

from utils import box_ops
from utils.misc import (
    NestedTensor, accuracy, get_world_size, inverse_sigmoid,
    is_dist_avail_and_initialized,
)

from .backbone import build_backbone
from .matcher import build_matcher
from .det2d_transformer import build_det2d_transformer
from .det3d_transformer import build_det3d_transformer

from .region_segmentation import RegionSegmentationHead
from .depth_predictor import DepthPredictor
from .depth_predictor.ddn_loss import DDNLoss
from lib.losses.focal_loss import sigmoid_focal_loss
from utils import misc
from .rotation_aware_depth import RotationAwareDepthHead


def outputs_coord_to_orig_norm(outputs_coord_net_norm,  # Shape [B, Q, 6] in normalized network-input coordinates.
                               trans_inv,  # Shape [B, 2, 3].
                               orig_sizes,  # Shape [B, 2], storing the original width and height.
                               input_sizes):  # Shape [B, 2], storing the network input width and height.
    B, Q, _ = outputs_coord_net_norm.shape
    device = outputs_coord_net_norm.device
    dtype = outputs_coord_net_norm.dtype

    Win = input_sizes[:, 0:1].unsqueeze(1).to(device=device, dtype=dtype)
    Hin = input_sizes[:, 1:2].unsqueeze(1).to(device=device, dtype=dtype)
    W0 = orig_sizes[:, 0:1].unsqueeze(1).to(device=device, dtype=dtype)
    H0 = orig_sizes[:, 1:2].unsqueeze(1).to(device=device, dtype=dtype)

    # 1) Convert normalized coordinates to network-input pixels.
    cxp = outputs_coord_net_norm[..., 0:1] * Win
    cyp = outputs_coord_net_norm[..., 1:2] * Hin
    lp = outputs_coord_net_norm[..., 2:3] * Win
    rp = outputs_coord_net_norm[..., 3:4] * Win
    tp = outputs_coord_net_norm[..., 4:5] * Hin
    bp = outputs_coord_net_norm[..., 5:6] * Hin

    x1p = cxp - lp
    x2p = cxp + rp
    y1p = cyp - tp
    y2p = cyp + bp
    pts_net = torch.cat([
        torch.cat([x1p, y1p], -1).unsqueeze(2),
        torch.cat([x2p, y1p], -1).unsqueeze(2),
        torch.cat([x1p, y2p], -1).unsqueeze(2),
        torch.cat([x2p, y2p], -1).unsqueeze(2),
    ], dim=2)

    # 2) Apply the inverse transform to recover original-image coordinates.
    if not isinstance(trans_inv, torch.Tensor):
        trans_inv = torch.as_tensor(trans_inv)
    A = trans_inv.to(device=device, dtype=dtype).transpose(1, 2)

    ones4 = torch.ones(B, Q, 4, 1, device=device, dtype=dtype)
    pts_h = torch.cat([pts_net, ones4], dim=-1)
    pts_org = torch.einsum('bqnk,bkj->bqnj', pts_h, A)

    ones1 = torch.ones_like(cxp)
    center_h = torch.cat([cxp, cyp, ones1], dim=-1)
    center_org = torch.einsum('bqk,bkj->bqj', center_h, A)
    cxo = center_org[..., 0:1]
    cyo = center_org[..., 1:2]

    # 3) Fit an axis-aligned box and measure each side from its center.
    x_all, y_all = pts_org[..., 0], pts_org[..., 1]
    x_min = x_all.min(dim=-1, keepdim=True).values
    x_max = x_all.max(dim=-1, keepdim=True).values
    y_min = y_all.min(dim=-1, keepdim=True).values
    y_max = y_all.max(dim=-1, keepdim=True).values

    l = (cxo - x_min).clamp_min(0.)
    r = (x_max - cxo).clamp_min(0.)
    t = (cyo - y_min).clamp_min(0.)
    b = (y_max - cyo).clamp_min(0.)

    # 4) Normalize to the original image dimensions.
    cxn = (cxo / W0).clamp(0., 1.)
    cyn = (cyo / H0).clamp(0., 1.)
    ln = l / W0
    rn = r / W0
    tn = t / H0
    bn = b / H0

    outputs_coord_org = torch.cat([cxn, cyn, ln, rn, tn, bn], dim=-1)
    return outputs_coord_org


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class MonoUAV3D(nn.Module):
    """Monocular 3D detector for UAVs."""

    def __init__(self, backbone, depth_predictor, det2d_transformer, det3d_transformer,
                 num_classes, num_queries, num_feature_levels,
                 group_num=11, loss_fn=None):
        super().__init__()
        self.detr_loss = loss_fn

        self.num_queries = num_queries
        self.det2d_transformer = det2d_transformer
        self.det3d_transformer = det3d_transformer
        self.depth_predictor = depth_predictor
        hidden_dim = det2d_transformer.d_model
        self.hidden_dim = hidden_dim

        self.region_head = RegionSegmentationHead(d_model=hidden_dim)

        self.num_feature_levels = num_feature_levels
        num_pred = det3d_transformer.decoder.num_layers + 1

        # Initialize the detection heads.
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(num_classes) * bias_value

        self.bbox_embed = MLP(hidden_dim, hidden_dim, 6, 3)
        self.dim_embed_3d = MLP(hidden_dim, hidden_dim, 3, 2)

        self.roll_embed = MLP(hidden_dim, hidden_dim, 24, 2)
        self.pitch_embed = MLP(hidden_dim, hidden_dim, 24, 2)
        self.yaw_embed = MLP(hidden_dim, hidden_dim, 24, 2)

        # Keep the depth head attribute name for checkpoint compatibility.
        self.depth_head = RotationAwareDepthHead()

        self.query_embed = nn.Embedding(num_queries * group_num, hidden_dim * 2)

        num_backbone_outs = len(backbone.strides)
        input_proj_list = []
        for _ in range(num_backbone_outs):
            in_channels = backbone.num_channels[_]
            input_proj_list.append(nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                nn.GroupNorm(32, hidden_dim),
            ))
        for _ in range(num_feature_levels - num_backbone_outs):
            input_proj_list.append(nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(32, hidden_dim),
            ))
            in_channels = hidden_dim
        self.input_proj = nn.ModuleList(input_proj_list)

        self.backbone = backbone

        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        self.class_embed = _get_clones(self.class_embed, num_pred)
        self.bbox_embed = _get_clones(self.bbox_embed, num_pred)
        nn.init.constant_(self.bbox_embed[0].layers[-1].bias.data[2:], -2.0)

        # Both decoders share the box heads used for iterative refinement.
        self.det2d_transformer.decoder.bbox_embed = self.bbox_embed
        self.det3d_transformer.decoder.bbox_embed = self.bbox_embed
        self.dim_embed_3d = _get_clones(self.dim_embed_3d, num_pred)

        self.roll_embed = _get_clones(self.roll_embed, num_pred)
        self.pitch_embed = _get_clones(self.pitch_embed, num_pred)
        self.yaw_embed = _get_clones(self.yaw_embed, num_pred)


    def forward(self, images, calibs, trans_inv, targets, img_sizes,
                dynamic_loss_weights=None, return_loss_dict=False):
        features, pos = self.backbone(images)
        srcs, masks = [], []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[l](src))
            masks.append(mask)
            assert mask is not None

        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                m = torch.zeros(src.shape[0], src.shape[2], src.shape[3]).to(torch.bool).to(src.device)
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                pos.append(pos_l)

        enhanced_srcs, region_probs, seg_embed, fused_top = self.region_head(srcs)
        query_embeds = self.query_embed.weight if self.training else self.query_embed.weight[:self.num_queries]
        pred_depth_map_logits, depth_pos_embed = self.depth_predictor(enhanced_srcs, masks[1], seg_embed[1] + pos[1])

        # 2D detection decoder.
        intermediate_output = self.det2d_transformer(enhanced_srcs, masks, pos, query_embeds)
        hs_2d = intermediate_output['hs']
        init_reference_2d = intermediate_output['init_reference_out']
        inter_references_2d = intermediate_output['inter_references_out']

        inter_coords, inter_classes = [], []
        for lvl in range(hs_2d.shape[0]):
            reference = init_reference_2d if lvl == 0 else inter_references_2d[lvl - 1]
            reference = inverse_sigmoid(reference)
            tmp = self.bbox_embed[lvl](hs_2d[lvl])
            if reference.shape[-1] == 6:
                tmp += reference
            else:
                assert reference.shape[-1] == 2
                tmp[..., :2] += reference
            inter_coord = tmp.sigmoid()
            inter_coords.append(inter_coord)
            inter_class = self.class_embed[lvl](hs_2d[lvl])
            inter_classes.append(inter_class)

        inter_coord = torch.stack(inter_coords)
        inter_class = torch.stack(inter_classes)

        # 3D detection decoder.
        query_embeds = hs_2d[-1]
        hs, init_reference, inter_references = self.det3d_transformer(intermediate_output, query_embeds, depth_pos_embed)

        outputs_coords, outputs_classes = [], []
        outputs_3d_dims = []
        outputs_roll = []
        outputs_pitch = []
        outputs_yaw = []
        outputs_depths = []
        outputs_z_geo_pairs = []
        outputs_z_delta_pairs = []
        outputs_H_rots = []
        outputs_H_rot_log_sigmas = []

        B, _, Hin, Win = images.shape
        input_sizes = images.new_tensor([[Win, Hin]]).repeat(img_sizes.size(0), 1)

        for lvl in range(hs.shape[0]):
            reference = init_reference if lvl == 0 else inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)

            tmp = self.bbox_embed[lvl](hs[lvl])
            if reference.shape[-1] == 6:
                tmp += reference
            else:
                assert reference.shape[-1] == 2
                tmp[..., :2] += reference

            outputs_coord = tmp.sigmoid()
            outputs_coords.append(outputs_coord)

            outputs_class = self.class_embed[lvl](hs[lvl])
            outputs_classes.append(outputs_class)

            size3d = self.dim_embed_3d[lvl](hs[lvl])
            size3d_pos = F.softplus(size3d) + 1e-3
            outputs_3d_dims.append(size3d_pos)

            # Predict the three Euler angles.
            output_roll = self.roll_embed[lvl](hs[lvl])
            output_pitch = self.pitch_embed[lvl](hs[lvl])
            output_yaw = self.yaw_embed[lvl](hs[lvl])
            outputs_roll.append(output_roll)
            outputs_pitch.append(output_pitch)
            outputs_yaw.append(output_yaw)

            outputs_coord_orig_norm = outputs_coord_to_orig_norm(
                outputs_coord_net_norm=outputs_coord,
                trans_inv=trans_inv,
                orig_sizes=img_sizes,
                input_sizes=input_sizes,
            )

            depth_pair, depth_extras = self.depth_head.forward_from_det(
                hs=hs[lvl],
                outputs_coord=outputs_coord_orig_norm,
                sizes3d=size3d_pos,
                img_sizes=img_sizes,
                calibs=calibs,
                fused_top=fused_top,
                region_prob_top=region_probs[0],
                angle=(output_roll, output_pitch, output_yaw)
            )

            outputs_depths.append(depth_pair)
            outputs_z_geo_pairs.append(torch.stack(
                [depth_extras['z_geo'].squeeze(-1),
                 depth_extras['log_sigma_geo_depth']],
                dim=-1,
            ))
            outputs_z_delta_pairs.append(torch.stack(
                [depth_extras['z_delta'].squeeze(-1),
                 depth_extras['log_sigma_delta_depth']],
                dim=-1,
            ))
            outputs_H_rots.append(depth_extras['H_rot'])
            outputs_H_rot_log_sigmas.append(
                depth_extras['log_sigma_H_rot']
            )

        outputs_coord = torch.stack(outputs_coords)
        outputs_class = torch.stack(outputs_classes)
        outputs_3d_dim = torch.stack(outputs_3d_dims)
        outputs_depth = torch.stack(outputs_depths)
        outputs_z_geo = torch.stack(outputs_z_geo_pairs)
        outputs_z_delta = torch.stack(outputs_z_delta_pairs)
        outputs_H_rot = torch.stack(outputs_H_rots)
        outputs_H_rot_log_sigma = torch.stack(outputs_H_rot_log_sigmas)
        output_roll = torch.stack(outputs_roll)
        output_pitch = torch.stack(outputs_pitch)
        output_yaw = torch.stack(outputs_yaw)

        out = dict()
        out['pred_logits'] = outputs_class[-1]
        out['pred_boxes'] = outputs_coord[-1]
        out['pred_3d_dim'] = outputs_3d_dim[-1]
        out['pred_depth'] = outputs_depth[-1]
        out['pred_z_geo'] = outputs_z_geo[-1]
        out['pred_z_delta'] = outputs_z_delta[-1]
        out['pred_H_rot'] = outputs_H_rot[-1]
        out['pred_H_rot_log_sigma'] = outputs_H_rot_log_sigma[-1]

        out['pred_roll'] = output_roll[-1]
        out['pred_pitch'] = output_pitch[-1]
        out['pred_yaw'] = output_yaw[-1]

        out['pred_depth_map_logits'] = pred_depth_map_logits
        out['pred_region_prob'] = region_probs

        out['inter_outputs'] = self._set_inter_loss(inter_class, inter_coord)

        out['aux_outputs'] = self._set_aux_loss(
            outputs_class, outputs_coord, outputs_3d_dim, output_roll,
            output_pitch, output_yaw, outputs_depth, outputs_z_geo,
            outputs_z_delta, outputs_H_rot, outputs_H_rot_log_sigma
        )

        # Compute the detection losses during training.
        if self.training:
            detr_losses_dict = self.detr_loss(out, targets)

            weight_dict = self.detr_loss.weight_dict
            dynamic_loss_weights = dynamic_loss_weights or {}
            detr_losses_dict_weighted = [
                detr_losses_dict[k] * weight_dict[k] * dynamic_loss_weights.get(k, 1.0)
                for k in detr_losses_dict.keys() if k in weight_dict
            ]
            detr_losses = sum(detr_losses_dict_weighted)

            detr_losses_dict = misc.reduce_dict(detr_losses_dict)
            detr_losses_dict_log = {}
            detr_losses_log = 0
            for k in detr_losses_dict.keys():
                if k in weight_dict:
                    detr_losses_dict_log[k] = (
                        detr_losses_dict[k]
                        * weight_dict[k]
                        * dynamic_loss_weights.get(k, 1.0)
                    ).item()
                    detr_losses_log += detr_losses_dict_log[k]

            detr_losses_dict_log["loss_detr"] = detr_losses_log

            if return_loss_dict:
                return detr_losses, detr_losses_dict_log, {
                    key: value.detach() for key, value in detr_losses_dict.items()
                }
            return detr_losses, detr_losses_dict_log
        else:
            return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord, outputs_3d_dim,
                      output_roll, output_pitch, output_yaw, outputs_depth,
                      outputs_z_geo, outputs_z_delta, outputs_H_rot,
                      outputs_H_rot_log_sigma):
        return [{'pred_logits': a, 'pred_boxes': b,
                 'pred_3d_dim': c, 'pred_roll': d, 'pred_pitch': e,
                 'pred_yaw': f, 'pred_depth': g,
                 'pred_z_geo': z_geo, 'pred_z_delta': z_delta,
                 'pred_H_rot': H,
                 'pred_H_rot_log_sigma': H_sigma}
                for a, b, c, d, e, f, g, z_geo, z_delta, H, H_sigma in zip(
                    outputs_class[:-1], outputs_coord[:-1], outputs_3d_dim[:-1],
                    output_roll[:-1], output_pitch[:-1], output_yaw[:-1],
                    outputs_depth[:-1], outputs_z_geo[:-1],
                    outputs_z_delta[:-1], outputs_H_rot[:-1],
                    outputs_H_rot_log_sigma[:-1])]

    @torch.jit.unused
    def _set_inter_loss(self, outputs_class, outputs_coord):
        return [{'pred_logits': a, 'pred_boxes': b}
                for a, b in zip(outputs_class, outputs_coord)]


class SetCriterion(nn.Module):
    """Compute the detection and depth supervision losses for MonoUAV3D."""

    def __init__(self, num_classes, matcher, weight_dict, focal_alpha, losses, inter_losses, group_num=11,
                 depth_max=60, num_depth_bins=80,
                 region_supervision_levels=2, region_dice_weight=1.0,
                 region_focal_weight=1.0, region_focal_alpha=0.75,
                 region_focal_gamma=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.inter_losses = inter_losses
        self.focal_alpha = focal_alpha
        self.ddn_loss = DDNLoss(depth_max=depth_max, num_bins=num_depth_bins)
        self.bce = nn.BCELoss()
        self.bce_noReduce = nn.BCELoss(reduction='none')
        self.group_num = group_num
        self.region_supervision_levels = int(region_supervision_levels)
        self.region_dice_weight = float(region_dice_weight)
        self.region_focal_weight = float(region_focal_weight)
        self.region_focal_alpha = float(region_focal_alpha)
        self.region_focal_gamma = float(region_focal_gamma)


    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o.squeeze().long()

        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1],
                                            dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
        target_classes_onehot = target_classes_onehot[:, :, :-1]
        loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2) * \
                  src_logits.shape[1]
        losses = {'loss_ce': loss_ce}

        if log:
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        pred_logits = outputs['pred_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        return {'cardinality_error': card_err}

    def loss_3dcenter(self, outputs, targets, indices, num_boxes):
        idx = self._get_src_permutation_idx(indices)
        src_3dcenter = outputs['pred_boxes'][:, :, 0: 2][idx]
        target_3dcenter = torch.cat([t['boxes_3d'][:, 0: 2][i] for t, (_, i) in zip(targets, indices)], dim=0)
        loss_3dcenter = F.l1_loss(src_3dcenter, target_3dcenter, reduction='none')
        return {'loss_center': loss_3dcenter.sum() / num_boxes}

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_2dboxes = outputs['pred_boxes'][:, :, 2: 6][idx]
        target_2dboxes = torch.cat([t['boxes_3d'][:, 2: 6][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_2dboxes, target_2dboxes, reduction='none')
        losses = {'loss_bbox': loss_bbox.sum() / num_boxes}

        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes_3d'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcylrtb_to_xyxy(src_boxes),
            box_ops.box_cxcylrtb_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        return losses

    def loss_depths(self, outputs, targets, indices, num_boxes):
        idx = self._get_src_permutation_idx(indices)
        src_depths = outputs['pred_depth'][idx]
        target_depths = torch.cat(
            [t['depth'][i] for t, (_, i) in zip(targets, indices)], dim=0
        ).reshape(-1)
        depth_input, depth_log_sigma = src_depths[:, 0], src_depths[:, 1]
        depth_loss = 1.4142 * torch.exp(-depth_log_sigma) * torch.abs(
            depth_input - target_depths) + depth_log_sigma
        return {'loss_depth': depth_loss.sum() / num_boxes}

    def loss_z_geo(self, outputs, targets, indices, num_boxes):
        """Compute the Laplace negative log-likelihood for geometric depth."""
        if 'pred_z_geo' not in outputs:
            raise KeyError("pred_z_geo is required for geometric depth loss")

        idx = self._get_src_permutation_idx(indices)
        src_z_geo = outputs['pred_z_geo'][idx]
        target_z_geo = torch.cat(
            [t['z_geo'][i] for t, (_, i) in zip(targets, indices)], dim=0
        ).reshape(-1)

        z_geo, log_sigma_geo_depth = src_z_geo[:, 0], src_z_geo[:, 1]
        valid = (
            torch.isfinite(z_geo)
            & torch.isfinite(log_sigma_geo_depth)
            & torch.isfinite(target_z_geo)
            & (target_z_geo > 0)
        )
        if not torch.any(valid):
            return {'loss_z_geo': z_geo.sum() * 0.0}

        loss = (
            1.4142 * torch.exp(-log_sigma_geo_depth[valid])
            * torch.abs(z_geo[valid] - target_z_geo[valid])
            + log_sigma_geo_depth[valid]
        )
        return {'loss_z_geo': loss.sum() / num_boxes}


    def loss_H_rot(self, outputs, targets, indices, num_boxes):
        """Compute the Laplace negative log-likelihood for the camera-vertical extent in centimeters."""
        required = ('pred_H_rot', 'pred_H_rot_log_sigma')
        missing = [key for key in required if key not in outputs]
        if missing:
            raise KeyError("Missing H_rot outputs: {}".format(missing))

        idx = self._get_src_permutation_idx(indices)
        pred_H_rot = outputs['pred_H_rot'][idx].reshape(-1)
        pred_log_sigma = outputs['pred_H_rot_log_sigma'][idx].reshape(-1)
        target_H_rot = torch.cat(
            [target['H_rot'][target_indices]
             for target, (_, target_indices) in zip(targets, indices)],
            dim=0,
        ).reshape(-1).to(dtype=pred_H_rot.dtype) * 100.0

        valid = (
            torch.isfinite(target_H_rot)
            & torch.isfinite(pred_H_rot)
            & torch.isfinite(pred_log_sigma)
            & (target_H_rot > 0)
        )
        if not torch.any(valid):
            return {'loss_H_rot': pred_H_rot.sum() * 0.0}

        error = torch.abs(pred_H_rot[valid] - target_H_rot[valid])
        loss = (
            1.4142 * torch.exp(-pred_log_sigma[valid]) * error
            + pred_log_sigma[valid]
        )
        return {'loss_H_rot': loss.sum() / num_boxes}


    def loss_angles(self, outputs, targets, indices, num_boxes):
        idx = self._get_src_permutation_idx(indices)

        angle_names = ['yaw', 'pitch', 'roll']
        total_angle_loss = 0.0

        for angle in angle_names:
            # Gather predictions for this angle.
            angle_input = outputs[f'pred_{angle}'][idx]  # Shape [num_matches, 24].
            angle_input = angle_input.view(-1, 24)

            # Gather ground-truth bins and residuals.
            target_cls = torch.cat([t[f'{angle}_bin'][i] for t, (_, i) in zip(targets, indices)], dim=0).view(-1).long()
            target_res = torch.cat([t[f'{angle}_res'][i] for t, (_, i) in zip(targets, indices)], dim=0).view(-1)

            # Classification loss.
            angle_input_cls = angle_input[:, :12]  # The first 12 values are bin logits.
            cls_loss = F.cross_entropy(angle_input_cls, target_cls, reduction='none')

            # Regression loss.
            angle_input_res = angle_input[:, 12:]  # The last 12 values are bin residuals.
            cls_onehot = torch.zeros(target_cls.shape[0], 12, device=angle_input.device).scatter_(1, target_cls.view(-1, 1), value=1)
            pred_res = torch.sum(angle_input_res * cls_onehot, dim=1)  # Select the residual for the ground-truth bin.
            reg_loss = F.l1_loss(pred_res, target_res, reduction='none')

            # Combine classification and regression losses.
            angle_loss = cls_loss + reg_loss
            total_angle_loss += angle_loss.sum() / num_boxes

        losses = {'loss_angle': total_angle_loss / len(angle_names)}

        return losses

    def loss_dims(self, outputs, targets, indices, num_boxes):

        idx = self._get_src_permutation_idx(indices)
        src_dims = outputs['pred_3d_dim'][idx]
        target_dims = torch.cat([t['size_3d'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        dim_loss = F.l1_loss(src_dims, target_dims, reduction='none')

        losses = {}
        losses['loss_dim'] = dim_loss.sum() / num_boxes
        return losses

    def loss_depth_map(self, outputs, targets, indices, num_boxes):
        depth_map_logits = outputs['pred_depth_map_logits']
        _, _, depth_h, depth_w = depth_map_logits.shape
        num_gt_per_img = [len(t['boxes']) for t in targets]
        gt_boxes2d = torch.cat([t['boxes'] for t in targets], dim=0) * torch.tensor(
            [depth_w, depth_h, depth_w, depth_h],
            device=depth_map_logits.device,
            dtype=depth_map_logits.dtype)
        gt_boxes2d = box_ops.box_cxcywh_to_xyxy(gt_boxes2d)
        gt_center_depth = torch.cat([t['depth'] for t in targets], dim=0).squeeze(dim=1)
        return {"loss_depth_map": self.ddn_loss(depth_map_logits, gt_boxes2d, num_gt_per_img, gt_center_depth)}

    def loss_region(self, outputs, targets, indices, num_boxes):
        region_probs = outputs['pred_region_prob']
        gt_region = torch.stack([t['obj_region'].float() for t in targets], dim=0).unsqueeze(1)
        supervised_probs = region_probs[:min(self.region_supervision_levels, len(region_probs))]
        if len(supervised_probs) == 0:
            return {'loss_region': gt_region.sum() * 0.0}

        level_losses = []
        eps = 1e-6
        for region_prob in supervised_probs:
            # Use area interpolation to preserve small-object coverage during downsampling.
            gt_resized = F.interpolate(gt_region, size=region_prob.shape[-2:], mode='area')
            prob = region_prob.clamp(min=1e-5, max=1.0 - 1e-5)

            prob_flat = prob.flatten(1)
            gt_flat = gt_resized.flatten(1)

            # Compute soft Dice loss per image with a sum-of-squares denominator.
            intersection = (prob_flat * gt_flat).sum(dim=1)
            denominator = prob_flat.square().sum(dim=1) + gt_flat.square().sum(dim=1)
            dice_loss = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)

            # Normalize foreground and background focal losses independently to account for sparse foreground pixels.
            bce = F.binary_cross_entropy(prob_flat, gt_flat, reduction='none')
            p_t = prob_flat * gt_flat + (1.0 - prob_flat) * (1.0 - gt_flat)
            focal_map = bce * (1.0 - p_t).pow(self.region_focal_gamma)

            pos_mass = gt_flat.sum(dim=1)
            neg_mass = (1.0 - gt_flat).sum(dim=1)
            pos_loss = (focal_map * gt_flat).sum(dim=1) / pos_mass.clamp_min(eps)
            neg_loss = (focal_map * (1.0 - gt_flat)).sum(dim=1) / neg_mass.clamp_min(eps)
            focal_loss = self.region_focal_alpha * pos_loss + (
                1.0 - self.region_focal_alpha) * neg_loss
            focal_loss = torch.where(pos_mass > eps, focal_loss, neg_loss)

            level_loss = (self.region_dice_weight * dice_loss.mean()
                          + self.region_focal_weight * focal_loss.mean())
            level_losses.append(level_loss)

        return {'loss_region': torch.stack(level_losses).mean()}


    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx


    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
            'depths': self.loss_depths,
            'z_geo': self.loss_z_geo,
            'H_rot': self.loss_H_rot,
            'dims': self.loss_dims,
            'angles': self.loss_angles,
            'center': self.loss_3dcenter,
            'depth_map': self.loss_depth_map,
            'region': self.loss_region,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        group_num = self.group_num if self.training else 1

        # Normalize losses by the average target count across processes.
        num_boxes = sum(len(t["labels"]) for t in targets) * group_num
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()
        losses = {}

        for i, inter_outputs in enumerate(outputs['inter_outputs']):
            indices = self.matcher(inter_outputs, targets, group_num=group_num)
            for loss in self.inter_losses:
                l_dict = self.get_loss(loss, inter_outputs, targets, indices, num_boxes)
                l_dict = {k + f'_inter_{i}': v for k, v in l_dict.items()}
                losses.update(l_dict)

        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs' and k != 'inter_outputs'}
        indices = self.matcher(outputs_without_aux, targets, group_num=group_num)
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets, group_num=group_num)
                for loss in self.losses:
                    if loss in ['depth_map', 'region']:
                        continue
                    kwargs = {}
                    if loss == 'labels':
                        kwargs = {'log': False}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)
        return losses


class MLP(nn.Module):
    """Multilayer perceptron for the detection heads."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def build_monouav3d(config):
    cfg = config['model']

    matcher = build_matcher(cfg)

    weight_dict = {
        'loss_ce': cfg['cls_loss_coef'],
        'loss_bbox': cfg['bbox_loss_coef'],
        'loss_giou': cfg['giou_loss_coef'],
        'loss_dim': cfg['dim_loss_coef'],
        'loss_angle': cfg['angle_loss_coef'],
        'loss_depth': cfg['depth_loss_coef'],
        'loss_z_geo': cfg.get('z_geo_loss_coef', 1.0),
        'loss_center': cfg['3dcenter_loss_coef'],
        'loss_depth_map': cfg['depth_map_loss_coef'],
        'loss_region': cfg['region_loss_coef'],
        'loss_H_rot': cfg.get('H_rot_loss_coef', 1.0),

    }

    aux_weight_dict = {}
    for i in range(cfg['dec_layers'] - 1):
        aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
    weight_dict.update(aux_weight_dict)

    inter_weight_dict = {}
    inter_keys = ['loss_ce', 'loss_bbox', 'loss_center', 'loss_giou']
    layers = cfg['dec_layers']
    for i in range(layers):
        inter_weight_dict.update({k + f'_inter_{i}': v for k, v in weight_dict.items() if k in inter_keys})
    weight_dict.update(inter_weight_dict)

    inter_losses = ['labels', 'boxes', 'center']
    losses = ['labels', 'boxes', 'cardinality', 'depths', 'z_geo',
              'H_rot', 'dims', 'angles', 'center',
              'depth_map', 'region']

    criterion = SetCriterion(
        cfg['num_classes'],
        matcher=matcher,
        weight_dict=weight_dict,
        focal_alpha=cfg['focal_alpha'],
        losses=losses,
        inter_losses=inter_losses,
        group_num=cfg['group_num'],
        depth_max=cfg['depth_max'],
        num_depth_bins=cfg['num_depth_bins'],
        region_supervision_levels=cfg.get('region_supervision_levels', 2),
        region_dice_weight=cfg.get('region_dice_weight', 1.0),
        region_focal_weight=cfg.get('region_focal_weight', 1.0),
        region_focal_alpha=cfg.get('region_focal_alpha', 0.75),
        region_focal_gamma=cfg.get('region_focal_gamma', 2.0),
        )

    backbone = build_backbone(cfg)

    det2d_transformer = build_det2d_transformer(cfg)
    det3d_transformer = build_det3d_transformer(cfg)

    depth_predictor = DepthPredictor(cfg)

    model = MonoUAV3D(
        backbone = backbone,
        depth_predictor = depth_predictor,
        det2d_transformer = det2d_transformer,
        det3d_transformer = det3d_transformer,
        num_classes=cfg['num_classes'],
        num_queries=cfg['num_queries'],
        num_feature_levels=cfg['num_feature_levels'],
        group_num=cfg['group_num'],
        loss_fn=criterion,
    )

    return model
