"""MobileMetricDepthNet (~4.9M deploy params) for general focal-free metric depth.

Architecture:
- Encoder: EfficientNet-B0 (torchvision ImageNet1K_V1 pretrained, 4.01M params)
- Context Neck: LiteASPP (dilated depthwise-separable + global pooling, 128 ch)
- Decoder: LiteFPN with bilinear resize matching skip shapes (works for ANY HxW!)
- Decoupled Heads:
    * rel_depth_head: zero-centered relative log-depth map
    * scale_head: global scalar log-scale from stride-32 pooled features
    * mask_head: valid-region / sky probability logits
    * [train-only] normal_head: dense surface normal supervision
    * [train-only] fov_head: global log(tan(fov_x / 2)) auxiliary cue
"""
import copy
import math
from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from config import D_MAX, D_MIN, IMAGENET_MEAN, IMAGENET_STD, LOG_D_MAX, LOG_D_MIN


class ConvBNSiLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, k: int = 1, s: int = 1, p: int = 0, groups: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )


class DWSepBlock(nn.Module):
    """Depthwise-separable conv block with optional residual connection."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1, residual: bool = True):
        super().__init__()
        self.use_res = residual and (in_ch == out_ch)
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=in_ch,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act1 = nn.SiLU(inplace=True)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.dw(x)))
        out = self.bn2(self.pw(out))
        if self.use_res:
            out = out + x
        return self.act2(out)


class LiteASPP(nn.Module):
    """Lightweight mobile ASPP neck on stride-32 features."""

    def __init__(self, in_ch: int = 320, out_ch: int = 128):
        super().__init__()
        b_ch = out_ch // 2  # 64 per branch
        self.b0 = ConvBNSiLU(in_ch, b_ch, k=1)
        self.b1 = DWSepBlock(in_ch, b_ch, dilation=2, residual=False)
        self.b2 = DWSepBlock(in_ch, b_ch, dilation=4, residual=False)
        self.b_pool_conv = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, b_ch, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
        )
        self.fuse = ConvBNSiLU(b_ch * 4, out_ch, k=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        y0 = self.b0(x)
        y1 = self.b1(x)
        y2 = self.b2(x)
        yp = F.interpolate(self.b_pool_conv(x), size=(h, w), mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([y0, y1, y2, yp], dim=1))


class FPNStage(nn.Module):
    """Top-down FPN fusion stage matching arbitrary skip spatial sizes."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.lat = ConvBNSiLU(skip_ch, out_ch, k=1)
        self.proj = ConvBNSiLU(in_ch, out_ch, k=1) if in_ch != out_ch else nn.Identity()
        self.refine1 = DWSepBlock(out_ch, out_ch, residual=True)
        self.refine2 = DWSepBlock(out_ch, out_ch, residual=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(self.proj(x), size=skip.shape[-2:], mode="bilinear", align_corners=False)
        out = x_up + self.lat(skip)
        out = self.refine2(self.refine1(out))
        return out


class MobileMetricDepthNet(nn.Module):
    def __init__(self, pretrained: bool = True, deploy_mode: bool = False):
        super().__init__()
        self.deploy_mode = deploy_mode

        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tvm.efficientnet_b0(weights=weights)
        self.encoder = backbone.features  # stages 0..8

        # Embedded ImageNet normalization so deployment takes raw [0, 1] RGB tensors
        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

        # Context neck on stage 7 (320 ch, stride 32)
        self.neck = LiteASPP(in_ch=320, out_ch=128)

        # Top-down LiteFPN decoder
        # skips: s16(112), s8(40), s4(24), s2(16)
        self.fpn16 = FPNStage(in_ch=128, skip_ch=112, out_ch=96)
        self.fpn8 = FPNStage(in_ch=96, skip_ch=40, out_ch=64)
        self.fpn4 = FPNStage(in_ch=64, skip_ch=24, out_ch=48)
        self.fpn2 = FPNStage(in_ch=48, skip_ch=16, out_ch=32)

        # Deployable heads
        self.rel_depth_head = nn.Sequential(
            DWSepBlock(32, 32, residual=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.scale_head = nn.Sequential(
            nn.Linear(1280, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )
        # Clean epoch-0 global scale init around 2.5m
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(2.5))

        self.mask_head = nn.Sequential(
            DWSepBlock(32, 16, residual=False),
            nn.Conv2d(16, 1, kernel_size=1),
        )

        # Training-only auxiliary heads (stripped in to_deploy())
        if not deploy_mode:
            self.normal_head = nn.Sequential(
                DWSepBlock(32, 32, residual=True),
                nn.Conv2d(32, 3, kernel_size=1),
            )
            self.fov_head = nn.Sequential(
                nn.Linear(1280, 64),
                nn.SiLU(inplace=True),
                nn.Linear(64, 1),
            )
            # Init fov around ~60 deg horizontal FoV -> log(tan(30 deg))
            nn.init.zeros_(self.fov_head[-1].weight)
            nn.init.constant_(self.fov_head[-1].bias, math.log(math.tan(math.radians(30.0))))
        else:
            self.normal_head = None
            self.fov_head = None

    def _encode(self, x: torch.Tensor):
        s2 = s4 = s8 = s16 = s32 = s32_g = None
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if i == 1:
                s2 = x
            elif i == 2:
                s4 = x
            elif i == 3:
                s8 = x
            elif i == 5:
                s16 = x
            elif i == 7:
                s32 = x
            elif i == 8:
                s32_g = x
        return s2, s4, s8, s16, s32, s32_g

    def forward(self, rgb_01: torch.Tensor) -> Union[Tuple[torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]]:
        """Input: rgb_01 float tensor (B, 3, H, W) in [0, 1]."""
        h, w = rgb_01.shape[-2], rgb_01.shape[-1]
        x = (rgb_01 - self.img_mean) / self.img_std

        s2, s4, s8, s16, s32, s32_g = self._encode(x)

        p32 = self.neck(s32)
        p16 = self.fpn16(p32, s16)
        p8 = self.fpn8(p16, s8)
        p4 = self.fpn4(p8, s4)
        p2 = self.fpn2(p4, s2)

        # Global pooled semantic vector for scale (and aux FoV)
        g = F.adaptive_avg_pool2d(s32_g, 1).flatten(1)  # (B, 1280)
        log_scale = self.scale_head(g).view(-1, 1, 1, 1)  # (B, 1, 1, 1)

        # Relative log-depth head (zero-centered per image to decouple scale & shape)
        rel_low = self.rel_depth_head(p2)
        rel = F.interpolate(rel_low, size=(h, w), mode="bilinear", align_corners=False)
        rel = rel - rel.mean(dim=(-2, -1), keepdim=True)

        log_depth = torch.clamp(rel + log_scale, min=LOG_D_MIN, max=LOG_D_MAX)
        depth = torch.exp(log_depth)

        mask_logits = F.interpolate(self.mask_head(p2), size=(h, w), mode="bilinear", align_corners=False)

        if self.deploy_mode:
            return depth, torch.sigmoid(mask_logits)

        out = {
            "depth": depth,
            "log_depth": log_depth,
            "log_scale": log_scale,
            "mask_logits": mask_logits,
        }
        if self.normal_head is not None:
            n = F.interpolate(self.normal_head(p2), size=(h, w), mode="bilinear", align_corners=False)
            out["normal"] = F.normalize(n, dim=1, eps=1e-6)
        if self.fov_head is not None:
            out["log_tan_fov"] = self.fov_head(g).squeeze(1)
        return out

    def to_deploy(self) -> "MobileMetricDepthNet":
        """Return a clean deploy-only copy with training auxiliary heads removed."""
        m = MobileMetricDepthNet(pretrained=False, deploy_mode=True)
        sd = self.state_dict()
        # Keep only keys that exist in deploy_mode
        target_keys = set(m.state_dict().keys())
        filtered = {k: v.detach().clone() for k, v in sd.items() if k in target_keys}
        m.load_state_dict(filtered, strict=True)
        m.eval()
        return m


def count_params_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


if __name__ == "__main__":
    m = MobileMetricDepthNet(pretrained=False, deploy_mode=False)
    d = m.to_deploy()
    print(f"Train params : {count_params_m(m):.3f} M")
    print(f"Deploy params: {count_params_m(d):.3f} M")
    for (h, w) in [(160, 224), (256, 320), (270, 480), (384, 256)]:
        x = torch.rand(1, 3, h, w)
        depth, mask = d(x)
        print(f"  ({h},{w}) -> depth={tuple(depth.shape)}, mask={tuple(mask.shape)}, "
              f"range=[{depth.min():.2f}, {depth.max():.2f}] (bounds [{D_MIN}, {D_MAX}])")
