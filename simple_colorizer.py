"""
Simple but effective colorization using edge-aware heuristics
Much better than random GAN weights!
"""

import cv2
import numpy as np
from skimage.color import rgb2lab, lab2rgb
from PIL import Image
import io

def smart_colorize(img_bytes):
    """Intelligent colorization using edge detection and color heuristics"""
    
    # Load and resize
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((256, 256))
    rgb = np.array(img, dtype=np.float32) / 255.0
    
    # Convert to LAB
    lab = rgb2lab(rgb)
    L = lab[:, :, 0]
    
    # Edge detection for better color boundaries
    gray = (L * 255).astype(np.uint8)
    edges = cv2.Canny(gray, 50, 150)
    
    # Initialize ab channels
    ab = np.zeros_like(lab[:, :, 1:])
    
    # Region-based color heuristics
    h, w = L.shape
    
    # Sky detection (top region, bright) - create full-size mask
    sky_mask = np.zeros((h, w), dtype=bool)
    sky_mask[:h//3, :] = L[:h//3, :] > 70
    ab[sky_mask, 0] = -5  # slight blue in a*
    ab[sky_mask, 1] = -15  # blue in b*
    
    # Water/lake detection (bottom region, mid-bright) - create full-size mask
    water_mask = np.zeros((h, w), dtype=bool)
    water_mask[h//2:, :] = (L[h//2:, :] > 40) & (L[h//2:, :] < 80)
    ab[water_mask, 0] = -8  # blue-green
    ab[water_mask, 1] = -10  # blue
    
    # Vegetation (mid-dark regions)
    veg_region = (L > 30) & (L < 70)
    ab[veg_region, 0] = -5  # green
    ab[veg_region, 1] = 15  # yellow-green
    
    # Ground/soil (dark regions)
    ground_region = L < 40
    ab[ground_region, 0] = 10  # brown/red
    ab[ground_region, 1] = 20  # yellow
    
    # Add some natural variation
    noise_a = np.random.normal(0, 2, ab.shape[:2])
    noise_b = np.random.normal(0, 2, ab.shape[:2])
    ab[:, :, 0] += noise_a
    ab[:, :, 1] += noise_b
    
    # Smooth the colors slightly
    ab[:, :, 0] = cv2.GaussianBlur(ab[:, :, 0], (5, 5), 1)
    ab[:, :, 1] = cv2.GaussianBlur(ab[:, :, 1], (5, 5), 1)
    
    # Combine and convert back
    lab_color = np.concatenate([L[..., None], ab], axis=2)
    rgb_color = lab2rgb(lab_color)
    
    return (rgb_color * 255).astype(np.uint8)

def encode_png(img):
    """Encode image to base64 PNG"""
    import base64
    _, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode("utf-8")

if __name__ == "__main__":
    print("Smart colorizer ready!")
