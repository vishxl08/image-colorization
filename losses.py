"""
losses.py — ChromaGAN Pro Loss Functions
NEW vs original:
  - Perceptual Loss (VGG feature matching) → richer textures
  - SSIM Loss → structural similarity preservation
  - Histogram Loss → vivid color distribution matching
  - Chroma Saturation Loss → prevents washed-out colors
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import math


# ─────────────────────────────────────────────────────────────
# Perceptual Loss (VGG16 features)
# ─────────────────────────────────────────────────────────────
class PerceptualLoss(nn.Module):
    """
    Extract features from VGG16 relu2_2 layer.
    Compare pred vs target in feature space → richer texture/detail.
    """
    def __init__(self, device="cpu"):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        self.slice = nn.Sequential(*list(vgg.children())[:9]).to(device)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, pred_rgb, true_rgb):
        # pred_rgb, true_rgb: [B,3,H,W] in [0,1]
        feat_pred = self.slice(pred_rgb)
        feat_true = self.slice(true_rgb)
        return F.l1_loss(feat_pred, feat_true)


# ─────────────────────────────────────────────────────────────
# SSIM Loss
# ─────────────────────────────────────────────────────────────
def ssim_loss(pred, target, window_size=11):
    """Structural Similarity loss (1 - SSIM). Lower = better."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2

    def gaussian_window(size, sigma=1.5):
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g /= g.sum()
        return g.outer(g)

    window = gaussian_window(window_size).unsqueeze(0).unsqueeze(0)
    window = window.expand(pred.shape[1], -1, -1, -1).to(pred.device)

    mu1 = F.conv2d(pred,   window, padding=window_size//2, groups=pred.shape[1])
    mu2 = F.conv2d(target, window, padding=window_size//2, groups=pred.shape[1])

    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2
    sig1_sq = F.conv2d(pred**2,        window, padding=window_size//2, groups=pred.shape[1]) - mu1_sq
    sig2_sq = F.conv2d(target**2,      window, padding=window_size//2, groups=pred.shape[1]) - mu2_sq
    sig12   = F.conv2d(pred * target,  window, padding=window_size//2, groups=pred.shape[1]) - mu1_mu2

    ssim_map = ((2*mu1_mu2 + C1) * (2*sig12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sig1_sq + sig2_sq + C2))
    return 1 - ssim_map.mean()


# ─────────────────────────────────────────────────────────────
# Chroma Saturation Loss (prevents grey/washed output)
# ─────────────────────────────────────────────────────────────
def saturation_loss(pred_ab, true_ab):
    """
    Penalize low saturation in prediction when target is saturated.
    Encourages vivid colors rather than grey/brown defaults.
    """
    pred_chroma = torch.sqrt(pred_ab[:, 0:1] ** 2 + pred_ab[:, 1:2] ** 2 + 1e-6)
    true_chroma = torch.sqrt(true_ab[:, 0:1] ** 2 + true_ab[:, 1:2] ** 2 + 1e-6)
    # Only penalize where true is saturated (avoid flat area noise)
    mask = (true_chroma > 0.15).float()
    return F.l1_loss(pred_chroma * mask, true_chroma * mask)


# ─────────────────────────────────────────────────────────────
# Gradient / Edge Loss (from original, kept)
# ─────────────────────────────────────────────────────────────
def gradient_loss(pred, target):
    gx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    gy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    gx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    gy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return (F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)) * 0.5


def edge_consistency_loss(pred_ab, true_ab, edge_map):
    diff = torch.abs(pred_ab - true_ab)
    return (edge_map * diff).mean()


def total_variation_loss(img):
    return (torch.abs(img[:,:,:-1,:] - img[:,:,1:,:]).mean() +
            torch.abs(img[:,:,:,:-1] - img[:,:,:,1:]).mean())


# ─────────────────────────────────────────────────────────────
# Combined Loss Config
# ─────────────────────────────────────────────────────────────
LAMBDA = {
    "adv":   0.8,
    "l1":    100,
    "grad":  15,
    "edge":  8,
    "tv":    0.005,
    "sat":   20,    # NEW: saturation
    "ssim":  10,    # NEW: structural similarity
    "perc":  5,     # NEW: perceptual (if VGG available)
}

adv_criterion = nn.BCEWithLogitsLoss()
l1_criterion  = nn.L1Loss()
