"""Multi-task geometric distillation losses for metric depth."""
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(-2, -1))
    denom = probs.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    dice = (2.0 * inter + eps) / (denom + eps)
    return (1.0 - dice).mean()


def masked_smooth_l1(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    diff = F.smooth_l1_loss(pred, gt, reduction="none", beta=beta)
    denom = mask.sum().clamp_min(1.0)
    return (diff * mask).sum() / denom


def silog_loss(pred_log: torch.Tensor, gt_log: torch.Tensor, mask: torch.Tensor, lam: float = 0.85) -> torch.Tensor:
    """Scale-invariant log loss computed per image over valid pixels."""
    b = pred_log.shape[0]
    p = pred_log.view(b, -1)
    g = gt_log.view(b, -1)
    m = mask.view(b, -1)
    cnt = m.sum(dim=1)
    valid_imgs = cnt > 32.0
    if not valid_imgs.any():
        return pred_log.sum() * 0.0
    d = (p[valid_imgs] - g[valid_imgs]) * m[valid_imgs]
    c = cnt[valid_imgs]
    mean_d = d.sum(dim=1) / c
    mean_d2 = (d * d).sum(dim=1) / c
    var = (mean_d2 - lam * mean_d * mean_d).clamp_min(1e-6)
    return torch.sqrt(var).mean()


def multiscale_grad_loss(pred_log: torch.Tensor, gt_log: torch.Tensor, mask: torch.Tensor, scales: int = 4) -> torch.Tensor:
    """Multi-scale spatial gradient L1 loss on log-depth over valid pixel pairs."""
    total = pred_log.sum() * 0.0
    p, g, m = pred_log, gt_log, mask
    for s in range(scales):
        if s > 0:
            if p.shape[-2] < 8 or p.shape[-1] < 8:
                break
            p = F.avg_pool2d(p, kernel_size=2, stride=2)
            g = F.avg_pool2d(g, kernel_size=2, stride=2)
            m = (F.avg_pool2d(m, kernel_size=2, stride=2) > 0.99).float()
        # Horizontal gradient
        mx = m[..., :, 1:] * m[..., :, :-1]
        gx_diff = torch.abs((p[..., :, 1:] - p[..., :, :-1]) - (g[..., :, 1:] - g[..., :, :-1]))
        lx = (gx_diff * mx).sum() / mx.sum().clamp_min(1.0)
        # Vertical gradient
        my = m[..., 1:, :] * m[..., :-1, :]
        gy_diff = torch.abs((p[..., 1:, :] - p[..., :-1, :]) - (g[..., 1:, :] - g[..., :-1, :]))
        ly = (gy_diff * my).sum() / my.sum().clamp_min(1.0)
        total = total + (lx + ly)
    return total / float(scales)


def depth_to_virtual_normals(
    depth: torch.Tensor,
    fx: torch.Tensor,
    fy: torch.Tensor,
    normal_z_sign: float = -1.0,
) -> torch.Tensor:
    """Compute surface normals from metric depth map and normalized intrinsics (fx, fy).

    Uses normalized image plane coords u, v in [0, 1] with principal point (0.5, 0.5):
        X = (u - 0.5) / fx * Z
        Y = (v - 0.5) / fy * Z
        Z = depth
    Matches MoGe-2 camera-facing sign convention via `normal_z_sign`.
    Returns tensor of shape (B, 3, H-1, W-1).
    """
    b, _, h, w = depth.shape
    device = depth.device
    dtype = depth.dtype

    u = (torch.arange(w, device=device, dtype=dtype) + 0.5) / float(w)
    v = (torch.arange(h, device=device, dtype=dtype) + 0.5) / float(h)
    uu = u.view(1, 1, 1, w).expand(b, 1, h, w)
    vv = v.view(1, 1, h, 1).expand(b, 1, h, w)

    fx_ = fx.view(b, 1, 1, 1).clamp_min(0.1)
    fy_ = fy.view(b, 1, 1, 1).clamp_min(0.1)

    X = (uu - 0.5) / fx_ * depth
    Y = (vv - 0.5) / fy_ * depth
    Z = depth

    pts = torch.cat([X, Y, Z], dim=1)  # (B, 3, H, W)
    # Finite differences over (H-1, W-1)
    du = pts[:, :, :-1, 1:] - pts[:, :, :-1, :-1]  # right vector (+X)
    dv = pts[:, :, 1:, :-1] - pts[:, :, :-1, :-1]  # down vector (+Y)
    # cross(du, dv) has z > 0 in OpenCV coords (+X right, +Y down, +Z forward)
    n = torch.cross(du, dv, dim=1)
    if normal_z_sign < 0:
        n = -n
    n = F.normalize(n, dim=1, eps=1e-6)
    return n


class DistillationLoss(nn.Module):
    def __init__(
        self,
        w_abs: float = 1.0,
        w_si: float = 0.5,
        w_grad: float = 0.5,
        w_aux_normal: float = 0.25,
        w_virt_normal: float = 0.25,
        w_mask: float = 0.2,
        w_fov: float = 0.1,
        normal_z_sign: float = -1.0,
    ):
        super().__init__()
        self.w_abs = w_abs
        self.w_si = w_si
        self.w_grad = w_grad
        self.w_aux_normal = w_aux_normal
        self.w_virt_normal = w_virt_normal
        self.w_mask = w_mask
        self.w_fov = w_fov
        self.normal_z_sign = normal_z_sign

    def forward(self, pred: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Force FP32 for numerical stability in log/normal losses
        pred_log = pred["log_depth"].float()
        pred_depth = pred["depth"].float()
        pred_mask_logits = pred["mask_logits"].float()

        gt_log = batch["log_depth"].float()
        gt_mask = batch["mask"].float()
        gt_normal = batch["normal"].float()  # (B, 3, H, W)
        fx = batch["fx"].float()
        fy = batch["fy"].float()
        fov_x = batch["fov_x"].float()

        valid = (gt_mask > 0.5).float()

        l_abs = masked_smooth_l1(pred_log, gt_log, valid, beta=0.1)
        l_si = silog_loss(pred_log, gt_log, valid, lam=0.85)
        l_grad = multiscale_grad_loss(pred_log, gt_log, valid, scales=4)

        l_mask = F.binary_cross_entropy_with_logits(pred_mask_logits, valid) + soft_dice_loss(pred_mask_logits, valid)

        # Auxiliary normal head loss (training-only)
        if "normal" in pred and self.w_aux_normal > 0:
            pred_n = pred["normal"].float()
            gt_n_norm = torch.norm(gt_normal, dim=1, keepdim=True)
            n_valid = valid * (gt_n_norm > 0.5).float()
            cos = (pred_n * gt_normal).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
            l_aux_n = ((1.0 - cos) * n_valid).sum() / n_valid.sum().clamp_min(1.0)
        else:
            l_aux_n = pred_log.sum() * 0.0

        # Virtual normal loss from predicted metric depth (ignores occlusion edges!)
        if self.w_virt_normal > 0:
            vn = depth_to_virtual_normals(pred_depth, fx, fy, normal_z_sign=self.normal_z_sign)
            gt_n_crop = gt_normal[:, :, :-1, :-1]
            gt_n_norm = torch.norm(gt_n_crop, dim=1, keepdim=True)
            m00 = valid[:, :, :-1, :-1]
            m01 = valid[:, :, :-1, 1:]
            m10 = valid[:, :, 1:, :-1]
            edge_u = (torch.abs(gt_log[:, :, :-1, 1:] - gt_log[:, :, :-1, :-1]) < 0.1).float()
            edge_v = (torch.abs(gt_log[:, :, 1:, :-1] - gt_log[:, :, :-1, :-1]) < 0.1).float()
            vn_valid = m00 * m01 * m10 * edge_u * edge_v * (gt_n_norm > 0.5).float()
            cos_v = (vn * gt_n_crop).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
            l_virt_n = ((1.0 - cos_v) * vn_valid).sum() / vn_valid.sum().clamp_min(1.0)
        else:
            l_virt_n = pred_log.sum() * 0.0

        # Auxiliary FoV loss (training-only)
        if "log_tan_fov" in pred and self.w_fov > 0:
            fov_valid = (fov_x > 5.0) & (fov_x < 160.0) & torch.isfinite(fov_x)
            if fov_valid.any():
                target_fov = torch.log(torch.tan(torch.deg2rad(fov_x[fov_valid]) * 0.5).clamp_min(1e-3))
                l_fov = F.smooth_l1_loss(pred["log_tan_fov"].float()[fov_valid], target_fov, beta=0.1)
            else:
                l_fov = pred_log.sum() * 0.0
        else:
            l_fov = pred_log.sum() * 0.0

        total = (
            self.w_abs * l_abs
            + self.w_si * l_si
            + self.w_grad * l_grad
            + self.w_aux_normal * l_aux_n
            + self.w_virt_normal * l_virt_n
            + self.w_mask * l_mask
            + self.w_fov * l_fov
        )

        stats = {
            "total": float(total.detach().item()),
            "abs": float(l_abs.detach().item()),
            "si": float(l_si.detach().item()),
            "grad": float(l_grad.detach().item()),
            "aux_n": float(l_aux_n.detach().item()),
            "virt_n": float(l_virt_n.detach().item()),
            "mask": float(l_mask.detach().item()),
            "fov": float(l_fov.detach().item()),
        }
        return total, stats
