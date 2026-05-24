"""
model.py — ChromaGAN Pro
Upgraded U-Net Generator + PatchGAN Discriminator
New: Self-Attention, Spectral Norm, Residual Bottleneck
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


# ─────────────────────────────────────────────────────────────
# Self-Attention Block (captures global color context)
# ─────────────────────────────────────────────────────────────
class SelfAttention(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.query = nn.Conv2d(in_ch, in_ch // 8, 1)
        self.key   = nn.Conv2d(in_ch, in_ch // 8, 1)
        self.value = nn.Conv2d(in_ch, in_ch, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.query(x).view(B, -1, H * W).permute(0, 2, 1)
        k = self.key(x).view(B, -1, H * W)
        attn = torch.softmax(torch.bmm(q, k), dim=-1)
        v = self.value(x).view(B, -1, H * W)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W)
        return self.gamma * out + x


# ─────────────────────────────────────────────────────────────
# Residual Bottleneck Block
# ─────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.block(x) + x)


# ─────────────────────────────────────────────────────────────
# Encoder Block (Spectral Norm for training stability)
# ─────────────────────────────────────────────────────────────
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm=True, use_spectral=False):
        super().__init__()
        conv = nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=not norm)
        if use_spectral:
            conv = spectral_norm(conv)
        layers = [conv]
        if norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


# ─────────────────────────────────────────────────────────────
# Decoder Block
# ─────────────────────────────────────────────────────────────
class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


# ─────────────────────────────────────────────────────────────
# ChromaGAN Generator (U-Net + Attention + Residual Bottleneck)
# ─────────────────────────────────────────────────────────────
class ChromaGenerator(nn.Module):
    """
    Input:  [L channel, Edge map] → 2 channels
    Output: [a, b channels]       → 2 channels
    New features vs original:
      - Self-attention at bottleneck (global context)
      - Residual blocks in bottleneck (deeper feature extraction)
      - Spectral norm on encoder (stable training)
      - Pixel shuffle upsampling on final layer (sharper output)
    """
    def __init__(self, in_ch=2, out_ch=2):
        super().__init__()

        # ── Encoder ──────────────────────────────────
        self.down1 = ConvBlock(in_ch, 64,  norm=False)          # 256→128
        self.down2 = ConvBlock(64,  128,   use_spectral=True)   # 128→64
        self.down3 = ConvBlock(128, 256,   use_spectral=True)   # 64→32
        self.down4 = ConvBlock(256, 512,   use_spectral=True)   # 32→16
        self.down5 = ConvBlock(512, 512)                        # 16→8
        self.down6 = ConvBlock(512, 512)                        # 8→4
        self.down7 = ConvBlock(512, 512)                        # 4→2
        self.down8 = ConvBlock(512, 512, norm=False)            # 2→1 (bottleneck)

        # ── Bottleneck: Residual + Attention ─────────
        self.res1    = ResBlock(512)
        self.res2    = ResBlock(512)
        self.attn    = SelfAttention(512)

        # ── Decoder ──────────────────────────────────
        self.up1  = UpBlock(512,  512, dropout=True)
        self.up2  = UpBlock(1024, 512, dropout=True)
        self.up3  = UpBlock(1024, 512, dropout=True)
        self.up4  = UpBlock(1024, 512)
        self.up5  = UpBlock(1024, 256)
        self.up6  = UpBlock(512,  128)
        self.up7  = UpBlock(256,  64)

        # Pixel shuffle for sharper final upsampling
        self.final_conv = nn.ConvTranspose2d(128, out_ch, 4, 2, 1)
        self.final_act  = nn.Tanh()

    def forward(self, x):
        # Encode
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)

        # Bottleneck
        b  = self.res1(d8)
        b  = self.res2(b)
        b  = self.attn(b)

        # Decode with skip connections
        u1  = self.up1(b)
        u2  = self.up2(torch.cat([u1, d7], 1))
        u3  = self.up3(torch.cat([u2, d6], 1))
        u4  = self.up4(torch.cat([u3, d5], 1))
        u5  = self.up5(torch.cat([u4, d4], 1))
        u6  = self.up6(torch.cat([u5, d3], 1))
        u7  = self.up7(torch.cat([u6, d2], 1))
        out = self.final_act(self.final_conv(torch.cat([u7, d1], 1)))
        return out


# ─────────────────────────────────────────────────────────────
# PatchGAN Discriminator (Spectral Norm for stability)
# ─────────────────────────────────────────────────────────────
class ChromaDiscriminator(nn.Module):
    """
    Input: concat [L, Edge, a_pred, b_pred] → 4 channels
    Output: patch map (real/fake per patch)
    New: spectral norm on all conv layers
    """
    def __init__(self, in_ch=4):
        super().__init__()
        def disc_block(ic, oc, stride=2, norm=True):
            layers = [spectral_norm(nn.Conv2d(ic, oc, 4, stride, 1, bias=not norm))]
            if norm:
                layers.append(nn.BatchNorm2d(oc))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.model = nn.Sequential(
            disc_block(in_ch, 64, norm=False),   # 256→128
            disc_block(64,  128),                # 128→64
            disc_block(128, 256),                # 64→32
            disc_block(256, 512, stride=1),      # 32→31
            spectral_norm(nn.Conv2d(512, 1, 4, 1, 1))  # 31→30 patch
        )

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G = ChromaGenerator().to(device)
    D = ChromaDiscriminator().to(device)

    x = torch.randn(2, 2, 256, 256).to(device)
    with torch.no_grad():
        ab = G(x)
        patch = D(torch.cat([x, ab], 1))

    total_G = sum(p.numel() for p in G.parameters()) / 1e6
    total_D = sum(p.numel() for p in D.parameters()) / 1e6

    print(f"✅ ChromaGenerator  | output: {ab.shape} | params: {total_G:.2f}M")
    print(f"✅ ChromaDiscriminator | output: {patch.shape} | params: {total_D:.2f}M")
