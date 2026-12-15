# Based on Deformable DETR.
# Copyright (c) 2020 SenseTime. All rights reserved.
# Licensed under Apache 2.0. See third_party/Apache-2.0.txt.
# Adapted from DETR (https://github.com/facebookresearch/detr).
# Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.

"""ResNet-50 visual backbone."""
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn
from typing import List

from utils.misc import NestedTensor

from .position_encoding import build_position_encoding


class ConvNormLayer(nn.Module):
    def __init__(
        self, ch_in, ch_out, kernel_size, stride, act=False
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            padding=(kernel_size - 1) // 2,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class FrozenBatchNorm2d(nn.Module):
    """Freeze the batch normalization statistics and affine parameters, and add a stability term before taking the square root. Adapted from DETR and torchvision."""

    def __init__(self, num_features, eps=1e-5):
        super(FrozenBatchNorm2d, self).__init__()
        n = num_features
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))
        self.eps = eps
        self.num_features = n

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        num_batches_tracked_key = prefix + "num_batches_tracked"
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, x):
        # Reshape the buffers first to make operator fusion easier.
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        scale = w * (rv + self.eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias

    def extra_repr(self):
        return "{num_features}, eps={eps}".format(**self.__dict__)


RESNET50_WEIGHTS = (
    "https://github.com/lyuwenyu/storage/releases/download/v0.1/"
    "ResNet50_vd_ssld_v2_pretrained_from_paddle.pth"
)


class BottleNeck(nn.Module):
    expansion = 4

    def __init__(self, ch_in, ch_out, stride, shortcut):
        super().__init__()

        self.branch2a = ConvNormLayer(ch_in, ch_out, 1, 1, act=True)
        self.branch2b = ConvNormLayer(ch_out, ch_out, 3, stride, act=True)
        self.branch2c = ConvNormLayer(ch_out, ch_out * self.expansion, 1, 1)

        self.shortcut = shortcut
        if not shortcut:
            if stride == 2:
                self.short = nn.Sequential(
                    OrderedDict(
                        [
                            ("pool", nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                            (
                                "conv",
                                ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1),
                            ),
                        ]
                    )
                )
            else:
                self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride)

        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        out = self.branch2c(out)

        if self.shortcut:
            short = x
        else:
            short = self.short(x)

        out = out + short
        out = self.act(out)

        return out


class Blocks(nn.Module):
    def __init__(self, ch_in, ch_out, count, downsample):
        super().__init__()

        self.blocks = nn.ModuleList()
        for i in range(count):
            self.blocks.append(
                BottleNeck(
                    ch_in,
                    ch_out,
                    stride=2 if i == 0 and downsample else 1,
                    shortcut=i != 0,
                )
            )

            if i == 0:
                ch_in = ch_out * BottleNeck.expansion

    def forward(self, x):
        out = x
        for block in self.blocks:
            out = block(out)
        return out


class Backbone(nn.Module):
    def __init__(self, freeze_norm=True, pretrained=True):
        super().__init__()
        ch_in = 64
        self.conv1 = nn.Sequential(OrderedDict([
            ("conv1_1", ConvNormLayer(3, 32, 3, 2, act=True)),
            ("conv1_2", ConvNormLayer(32, 32, 3, 1, act=True)),
            ("conv1_3", ConvNormLayer(32, 64, 3, 1, act=True)),
        ]))

        channels = [64, 128, 256, 512]
        self.res_layers = nn.ModuleList()
        for index, (ch_out, count) in enumerate(zip(channels, (3, 4, 6, 3))):
            self.res_layers.append(Blocks(ch_in, ch_out, count, downsample=index != 0))
            ch_in = ch_out * BottleNeck.expansion

        self.out_channels = [ch * BottleNeck.expansion for ch in channels[1:]]
        self.out_strides = [8, 16, 32]

        self._freeze_parameters(self.conv1)
        self._freeze_parameters(self.res_layers[0])
        if freeze_norm:
            self._freeze_norm(self)
        if pretrained:
            state = torch.hub.load_state_dict_from_url(RESNET50_WEIGHTS)
            self.load_state_dict(state)

    def _freeze_parameters(self, m: nn.Module):
        for p in m.parameters():
            p.requires_grad = False

    def _freeze_norm(self, m: nn.Module):
        if isinstance(m, nn.BatchNorm2d):
            m = FrozenBatchNorm2d(m.num_features)
        else:
            for name, child in m.named_children():
                _child = self._freeze_norm(child)
                if _child is not child:
                    setattr(m, name, _child)
        return m

    def forward(self, x):
        conv1 = self.conv1(x)
        x = F.max_pool2d(conv1, kernel_size=3, stride=2, padding=1)
        outs = []
        for idx, stage in enumerate(self.res_layers):
            x = stage(x)
            if idx > 0:
                outs.append(x)
        return outs


class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)
        self.strides = backbone.out_strides
        self.num_channels = backbone.out_channels

    def forward(self, images):
        xs = self[0](images)
        out: List[NestedTensor] = []
        pos = []

        for x in xs:
            mask = torch.zeros(
                x.shape[0], x.shape[2], x.shape[3], dtype=torch.bool, device=x.device
            )
            out.append(NestedTensor(x, mask))

        for x in out:
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos


def build_backbone(cfg):
    position_embedding = build_position_encoding(cfg)
    backbone = Backbone(
        freeze_norm=cfg.get("freeze_norm", True),
        pretrained=cfg.get("pretrained", True),
    )
    if not cfg["train_backbone"]:
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)

    model = Joiner(backbone, position_embedding)
    return model
