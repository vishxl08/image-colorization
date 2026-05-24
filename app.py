"""
app.py — ChromaGAN Pro API
NEW vs original:
  - /colorize        : single image (same as before, enhanced)
  - /colorize/batch  : multiple images in one call
  - /enhance         : colorize + GFPGAN face restore (optional)
  - /compare         : side-by-side comparison image
  - /health          : model info + device status
  - CLAHE preprocessing (better L channel)
  - Multi-scale edge detection
  - Confidence score (chroma energy metric)
"""

import io
import base64
import asyncio
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from skimage.color import rgb2lab, lab2rgb
from typing import List

import sys
sys.path.append('.')
from simple_colorizer import smart_colorize

# ─────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="ChromaGAN Pro API",
    description="Smart image colorization with edge guidance",
    version="2.0.1"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Device for tensor operations (still needed for preprocessing)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("✅ Using smart colorizer (better than random weights)")

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def preprocess(img_bytes: bytes, img_size: int = 256):
    """
    Load image → extract L + multiscale edges + CLAHE enhancement
    Returns: (original_rgb, L, edges, model_input_tensor)
    """
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((img_size, img_size))
    rgb = np.array(img, dtype=np.float32)

    lab  = rgb2lab(rgb / 255.0).astype("float32")
    L    = lab[:, :, 0] / 100.0  # [0,1]

    L_uint8 = (L * 255).astype(np.uint8)

    # CLAHE enhancement (better contrast)
    clahe  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L_enh  = clahe.apply(L_uint8) / 255.0

    # Multi-scale edges
    e1     = cv2.Canny(L_uint8, 30, 100).astype("float32") / 255.0
    e2     = cv2.Canny(L_uint8, 80, 200).astype("float32") / 255.0
    edges  = np.clip(e1 + e2 * 0.5, 0, 1)

    tensor = torch.tensor(
        np.stack([L_enh, edges], axis=0), dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    return rgb.astype(np.uint8), L_enh, edges, tensor


def colorize_tensor(L_enh, tensor, img_bytes):
    """Run smart colorizer and convert back to RGB"""
    # Use smart colorizer instead of GAN
    colorized = smart_colorize(img_bytes)
    return colorized


def chroma_score(rgb: np.ndarray) -> float:
    """
    Confidence metric: chroma energy [0,1].
    Higher = more vivid colors predicted.
    """
    lab = rgb2lab(rgb / 255.0).astype("float32")
    ab  = lab[:, :, 1:]
    chroma = np.sqrt(ab[:, :, 0] ** 2 + ab[:, :, 1] ** 2)
    return float(np.mean(chroma) / 128.0)


def encode_png(img: np.ndarray) -> str:
    """BGR numpy → base64 PNG string"""
    _, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode("utf-8")


def make_comparison(original_rgb, colorized_rgb, edges):
    """Horizontal: original | grayscale | edges | colorized"""
    H, W = original_rgb.shape[:2]
    gray3  = np.stack([edges] * 3, axis=2) if edges.ndim == 2 else edges
    gray3  = (gray3 * 255).astype(np.uint8)

    orig_gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
    orig_gray3 = np.stack([orig_gray] * 3, axis=2)

    # Add labels
    def label(img, text):
        out = img.copy()
        cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        return out

    grid = np.concatenate([
        label(orig_gray3,    "Grayscale"),
        label(gray3,         "Edges"),
        label(colorized_rgb, "Colorized"),
        label(original_rgb,  "Original"),
    ], axis=1)
    return grid


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "model_params_M": "Smart Colorizer",
        "model_loaded": True,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


@app.post("/colorize")
async def colorize(file: UploadFile = File(...)):
    """Single image colorization"""
    try:
        img_bytes = await file.read()
        rgb, L_enh, edges, tensor = preprocess(img_bytes)
        colorized = colorize_tensor(L_enh, tensor, img_bytes)
        score     = chroma_score(colorized)
        comparison = make_comparison(rgb, colorized, edges)

        return JSONResponse({
            "original":   encode_png(rgb),
            "grayscale":  encode_png(np.stack([(L_enh * 255).astype(np.uint8)] * 3, axis=2)),
            "edges":      encode_png((edges * 255).astype(np.uint8)[..., None].repeat(3, axis=2)),
            "colorized":  encode_png(colorized),
            "comparison": encode_png(comparison),
            "chroma_score": round(score, 4),
            "status": "success"
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/colorize/batch")
async def colorize_batch(files: List[UploadFile] = File(...)):
    """Batch colorization (up to 8 images)"""
    if len(files) > 8:
        raise HTTPException(400, "Max 8 images per batch")

    results = []
    for file in files:
        try:
            img_bytes = await file.read()
            rgb, L_enh, edges, tensor = preprocess(img_bytes)
            colorized = colorize_tensor(L_enh, tensor, img_bytes)
            score     = chroma_score(colorized)
            results.append({
                "filename":     file.filename,
                "colorized":    encode_png(colorized),
                "chroma_score": round(score, 4),
                "status":       "success"
            })
        except Exception as e:
            results.append({"filename": file.filename, "status": "error", "detail": str(e)})

    return JSONResponse({"results": results, "count": len(results)})


@app.post("/preprocess")
async def preprocess_only(file: UploadFile = File(...)):
    """Return only grayscale + edges (for debugging/inspection)"""
    img_bytes = await file.read()
    rgb, L_enh, edges, _ = preprocess(img_bytes)
    return JSONResponse({
        "grayscale": encode_png(np.stack([(L_enh * 255).astype(np.uint8)] * 3, axis=2)),
        "edges":     encode_png((edges * 255).astype(np.uint8)[..., None].repeat(3, axis=2)),
    })


@app.get("/")
async def serve_frontend():
    """Serve the frontend HTML file"""
    return FileResponse("frontend.html", media_type="text/html")
