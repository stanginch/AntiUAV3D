import copy

import torch
import torch.nn.functional as F
from torch import nn


from utils.misc import inverse_sigmoid
from .ops.modules import MSDeformAttn


class Det3DTransformer(nn.Module):
    def __init__(
            self,
            d_model=256,
            nhead=8,
            num_decoder_layers=6,
            dim_feedforward=1024,
            dropout=0.1,
            num_feature_levels=4,
            dec_n_points=4,
            group_num=1):

        super().__init__()

        self.d_model = d_model

        decoder_layer = DepthAwareDecoderLayer(
            d_model, dim_feedforward, dropout, num_feature_levels, nhead, dec_n_points, group_num=group_num)
        self.decoder = DepthAwareDecoder(decoder_layer, num_decoder_layers)

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()


    def forward(self, intermediate_output, query_embeds, depth_pos_embed):

        # Prepare the decoder queries and reference points.
        memory = intermediate_output['memory']
        reference_points = intermediate_output['reference_points']
        spatial_shapes = intermediate_output['spatial_shapes']
        level_start_index = intermediate_output['level_start_index']
        valid_ratios = intermediate_output['valid_ratios']
        mask_flatten = intermediate_output['mask_flatten']

        tgt = query_embeds
        init_reference_out = reference_points

        depth_pos_embed = depth_pos_embed.flatten(2).permute(2, 0, 1)

        # Refine queries at each decoder layer.
        hs, inter_references = self.decoder(
            tgt,
            reference_points,
            memory,
            spatial_shapes,
            level_start_index,
            valid_ratios,
            mask_flatten,
            depth_pos_embed)

        inter_references_out = inter_references

        return hs, init_reference_out, inter_references_out


class DepthAwareDecoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024,
                 dropout=0.1,
                 n_levels=4, n_heads=8, n_points=4, group_num=1):
        super().__init__()

        # Visual cross-attention.
        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Depth cross-attention.
        self.cross_attn_depth = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout_depth = nn.Dropout(dropout)
        self.norm_depth = nn.LayerNorm(d_model)

        # Self-attention.
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # Feed-forward network.
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

        self.group_num = group_num


    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(F.relu(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward(self,
                tgt,
                reference_points,
                src,
                src_spatial_shapes,
                level_start_index,
                src_padding_mask,
                depth_pos_embed,
                bs):

        # Depth cross-attention.
        tgt2 = self.cross_attn_depth(tgt.transpose(0, 1),
                                     depth_pos_embed,
                                     depth_pos_embed)[0].transpose(0, 1)

        tgt = tgt + self.dropout_depth(tgt2)
        tgt = self.norm_depth(tgt)

        # Self-attention.
        q = k = tgt

        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = tgt.transpose(0, 1)
        if self.training:
            # Apply self-attention independently to each training query group.
            queries_per_group = q.shape[0] // self.group_num
            q = torch.cat(q.split(queries_per_group, dim=0), dim=1)
            k = torch.cat(k.split(queries_per_group, dim=0), dim=1)
            v = torch.cat(v.split(queries_per_group, dim=0), dim=1)

        tgt2 = self.self_attn(q, k, v)[0]
        if self.training:
            tgt2 = torch.cat(tgt2.split(bs, dim=1), dim=0).transpose(0, 1)

        else:
            tgt2 = tgt2.transpose(0, 1)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)


        tgt2 = self.cross_attn(tgt,
                               reference_points,
                               src, src_spatial_shapes, level_start_index, src_padding_mask)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # Feed-forward network.
        tgt = self.forward_ffn(tgt)

        return tgt


class DepthAwareDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        # The detector attaches the box prediction head for iterative refinement during initialization.
        self.bbox_embed = None

    def forward(self, tgt, reference_points, src, src_spatial_shapes, src_level_start_index, src_valid_ratios,
                src_padding_mask, depth_pos_embed):
        output = tgt

        intermediate = []
        intermediate_reference_points = []
        bs = src.shape[0]

        for lid, layer in enumerate(self.layers):

            if reference_points.shape[-1] == 6:
                reference_points_input = reference_points[:, :, None] * torch.cat([src_valid_ratios, src_valid_ratios, src_valid_ratios], -1)[:, None]
            else:
                assert reference_points.shape[-1] == 2
                reference_points_input = reference_points[:, :, None] * src_valid_ratios[:, None]

            output = layer(output,
                                      reference_points_input,
                           src,
                           src_spatial_shapes,
                           src_level_start_index,
                           src_padding_mask,
                           depth_pos_embed,
                                      bs)

            tmp = self.bbox_embed[lid](output)
            if reference_points.shape[-1] == 6:
                new_reference_points = tmp + inverse_sigmoid(reference_points)
                new_reference_points = new_reference_points.sigmoid()
            else:
                assert reference_points.shape[-1] == 2
                new_reference_points = tmp
                new_reference_points[..., :2] = tmp[..., :2] + inverse_sigmoid(reference_points)
                new_reference_points = new_reference_points.sigmoid()
            reference_points = new_reference_points.detach()

            intermediate.append(output)
            intermediate_reference_points.append(reference_points)

        return torch.stack(intermediate), torch.stack(intermediate_reference_points)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_det3d_transformer(cfg):
    return Det3DTransformer(
        d_model=cfg['hidden_dim'],
        dropout=cfg['dropout'],
        nhead=cfg['nheads'],
        dim_feedforward=cfg['dim_feedforward'],
        num_decoder_layers=cfg['dec_layers'],
        num_feature_levels=cfg['num_feature_levels'],
        dec_n_points=cfg['dec_n_points'])
