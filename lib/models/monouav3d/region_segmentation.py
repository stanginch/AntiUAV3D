import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    def __init__(self, channel: int, reduction: int = 16):
        super().__init__()
        assert channel % reduction == 0, "SEBlock: channel must be divisible by reduction"
        self.fc1 = nn.Conv2d(channel, channel // reduction, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(channel // reduction, channel, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Global channel attention.
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return x * w


class RegionSegmentationHead(nn.Module):
    """Fuse multiscale features and return gated features, foreground probabilities, binary masks, and the highest-resolution fused feature map."""
    def __init__(self, n_levels: int = 4, d_model: int = 256, num_classes: int = 1):
        super().__init__()
        self.n_levels = n_levels

        input_proj_list = []
        pred_list = []
        attn_list = []

        for _ in range(n_levels):
            input_proj_list.append(nn.Sequential(
                nn.Conv2d(d_model, d_model, kernel_size=1, bias=True),
                nn.GroupNorm(32, d_model),
            ))
            pred_list.append(nn.Sequential(
                nn.Conv2d(d_model, d_model, kernel_size=3, stride=1, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(d_model, num_classes, kernel_size=3, stride=1, padding=1, bias=True),
            ))
            attn_list.append(SEBlock(d_model))

        self.input_proj = nn.ModuleList(input_proj_list)
        self.pred = nn.ModuleList(pred_list)
        self.attention = nn.ModuleList(attn_list)

        # Upsampling for top-down feature fusion.
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)


    def forward(self, features):
        """Accept multiscale feature maps ordered from highest to lowest resolution."""
        L = len(features)
        assert L == self.n_levels, f"RegionSegmentationHead: expect {self.n_levels} levels, got {L}"

        # 1) Fuse features from coarse to fine as in a feature pyramid.
        fused_features = [None] * L
        fused_features[-1] = self.input_proj[-1](features[-1])
        for i in range(L - 2, -1, -1):
            fused_features[i] = self.input_proj[i](features[i]) + self.upsample(fused_features[i + 1])

        # 2) Apply channel attention and predict foreground probabilities.
        region_probs = []
        for i in range(L):
            fused_features[i] = self.attention[i](fused_features[i])  # Channel attention.
            prob = torch.sigmoid(self.pred[i](fused_features[i]))
            prob = torch.clamp(prob, 1e-5, 1 - 1e-5)
            region_probs.append(prob)

        # 3) Gate the multiscale features with foreground probabilities.
        enhanced_features = [feat * prob for feat, prob in zip(fused_features, region_probs)]

        # 4) Threshold the probabilities to obtain binary embeddings.
        seg_embed = [(prob > 0.5).float() for prob in region_probs]

        # 5) Return the highest-resolution fused features before foreground gating.
        fused_top = fused_features[0]

        return enhanced_features, region_probs, seg_embed, fused_top
