"""
Simple demo colorizer using basic heuristics
This provides reasonable results without training
"""

import cv2
import numpy as np
from skimage.color import rgb2lab, lab2rgb
from PIL import Image
import io

def simple_colorize(img_bytes):
    """Basic colorization using edge-aware heuristics"""
    # Load and resize
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((256, 256))
    rgb = np.array(img, dtype=np.float32) / 255.0
    
    # Convert to LAB
    lab = rgb2lab(rgb)
    L = lab[:, :, 0]
    
    # Simple color heuristics based on brightness
    ab = np.zeros_like(lab[:, :, 1:])
    
    # Sky regions (bright areas) -> blue
    sky_mask = L > 80
    ab[sky_mask, 0] = -10  # blue in a*
    ab[sky_mask, 1] = -20  # blue in b*
    
    # Ground regions (dark areas) -> green/brown
    ground_mask = L < 50
    ab[ground_mask, 0] = 5   # green/red in a*
    ab[ground_mask, 1] = 10  # yellow in b*
    
    # Mid tones -> natural colors
    mid_mask = (L >= 50) & (L <= 80)
    ab[mid_mask, 0] = np.random.normal(0, 5, np.sum(mid_mask))
    ab[mid_mask, 1] = np.random.normal(0, 5, np.sum(mid_mask))
    
    # Combine and convert back
    lab_color = np.concatenate([L[..., None], ab], axis=2)
    rgb_color = lab2rgb(lab_color)
    
    return (rgb_color * 255).astype(np.uint8)

if __name__ == "__main__":
    # Test the demo
    import base64
    
    # You can test this by running:
    # python demo_colorize.py
    print("Demo colorizer ready!")
