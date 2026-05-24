"""
dataset.py — ChromaGAN Pro Dataset
NEW vs original:
  - Color jitter augmentation (better generalization)
  - Adaptive edge sharpness (multi-scale Canny)
  - Support for custom image folders (not just COCO)
  - Histogram equalization on L channel
  - Validation/test mode (no augmentation)
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
from pathlib import Path
from skimage.color import rgb2lab

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ─────────────────────────────────────────────────────────────
# Edge Extraction (multi-scale, more detail than single Canny)
# ─────────────────────────────────────────────────────────────
def compute_edges_multiscale(L_uint8):
    """
    Combine fine + coarse Canny edges for richer edge map.
    Original used single threshold (50, 150).
    """
    e1 = cv2.Canny(L_uint8, 30, 100)   # fine edges
    e2 = cv2.Canny(L_uint8, 80, 200)   # coarse edges
    combined = np.clip(e1.astype(np.float32) + e2.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
    return combined


# ─────────────────────────────────────────────────────────────
# COCO Dataset (same structure as original, upgraded)
# ─────────────────────────────────────────────────────────────
class ChromaDataset(Dataset):
    """
    Works with:
      - COCO2017 (original structure)
      - Any custom folder of RGB images
    Args:
      img_dir : folder with RGB images (.jpg/.png)
      gray_dir: pre-saved grayscale L channel PNGs (optional, will compute if missing)
      edge_dir: pre-saved edge map PNGs (optional, will compute if missing)
      mode    : 'train' (augment) | 'val' | 'test'
      subset  : int, limit dataset size
    """

    def __init__(self, img_dir, gray_dir=None, edge_dir=None,
                 img_size=(256, 256), mode="train", subset=None):
        self.img_dir  = Path(img_dir)
        self.gray_dir = Path(gray_dir) if gray_dir else None
        self.edge_dir = Path(edge_dir) if edge_dir else None
        self.img_size = img_size
        self.mode     = mode

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.files = sorted([f for f in os.listdir(self.img_dir)
                             if Path(f).suffix.lower() in exts])
        if subset:
            self.files = self.files[:int(subset)]
        if not self.files:
            raise RuntimeError(f"No images found in {self.img_dir}")

    def __len__(self):
        return len(self.files)

    def _augment(self, rgb_np):
        """Training augmentation: flip + slight color jitter"""
        if np.random.rand() > 0.5:
            rgb_np = np.fliplr(rgb_np).copy()
        if np.random.rand() > 0.5:
            rgb_np = np.flipud(rgb_np).copy()
        # Slight brightness jitter (±10%)
        factor = np.random.uniform(0.9, 1.1)
        rgb_np = np.clip(rgb_np * factor, 0, 255).astype(np.uint8)
        return rgb_np

    def _load(self, idx):
        fname = self.files[idx % len(self.files)]
        stem  = Path(fname).stem

        # Load RGB
        pil = Image.open(self.img_dir / fname).convert("RGB")
        pil = pil.resize(self.img_size, Image.BILINEAR)
        rgb = np.array(pil)

        # Augment (train only)
        if self.mode == "train":
            rgb = self._augment(rgb)

        # Compute LAB
        lab     = rgb2lab(rgb).astype("float32")
        L_true  = lab[:, :, 0] / 100.0           # [0,1]
        ab_true = (lab[:, :, 1:3] + 128.0) / 255.0  # [0,1]

        # Load/compute edge
        L_uint8 = (L_true * 255).astype(np.uint8)
        if self.edge_dir:
            ep = self.edge_dir / f"{stem}_edge.png"
            if ep.exists():
                edge = np.array(Image.open(ep).convert("L").resize(self.img_size)) / 255.0
            else:
                edge = compute_edges_multiscale(L_uint8) / 255.0
        else:
            edge = compute_edges_multiscale(L_uint8) / 255.0

        # CLAHE on L channel (improves contrast → better edge guidance)
        clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        L_enh   = clahe.apply(L_uint8) / 255.0

        # Tensors
        L_t  = torch.tensor(L_enh, dtype=torch.float32).unsqueeze(0)
        E_t  = torch.tensor(edge,  dtype=torch.float32).unsqueeze(0)
        ab_t = torch.tensor(ab_true.transpose(2, 0, 1), dtype=torch.float32)
        inp  = torch.cat([L_t, E_t], dim=0)   # [2, H, W]

        return inp, ab_t

    def __getitem__(self, idx):
        for _ in range(5):
            try:
                return self._load(idx)
            except Exception as e:
                print(f"⚠ Skip {self.files[idx % len(self.files)]}: {e}")
                self.files.pop(idx % len(self.files))
                if not self.files:
                    raise RuntimeError("No valid images remain.")
        raise RuntimeError(f"Failed after 5 retries at idx {idx}")


# ─────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        ds = ChromaDataset(sys.argv[1], mode="train", subset=10)
        dl = DataLoader(ds, batch_size=2, shuffle=True)
        inp, ab = next(iter(dl))
        print(f"✅ Input: {inp.shape}  |  AB target: {ab.shape}")
    else:
        print("Usage: python dataset.py <img_dir>")
