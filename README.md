# Image Colorization Project 🎨

A deep learning-based image colorization system using GANs (Generative Adversarial Networks) to transform grayscale images into vivid, colorized versions. This project implements an advanced ChromaGAN architecture with edge guidance, self-attention mechanisms, and multiple loss functions for high-quality colorization results.

## 🌟 Features

- **Advanced GAN Architecture**: U-Net generator with self-attention and residual bottleneck blocks
- **Edge-Guided Colorization**: Multi-scale Canny edge detection for structural guidance
- **Multiple Loss Functions**: L1, adversarial, gradient, edge consistency, total variation, saturation, SSIM, and perceptual losses
- **CLAHE Enhancement**: Contrast Limited Adaptive Histogram Equalization for better L-channel preprocessing
- **Spectral Normalization**: Stabilizes discriminator training for consistent results
- **FastAPI Backend**: RESTful API with single and batch colorization endpoints
- **Interactive Web UI**: Dark-themed frontend with drag-and-drop support
- **Chroma Score**: Confidence metric to evaluate colorization quality
- **Training Features**: Cosine LR decay, early stopping, checkpoint resumption, and WandB integration

## 📁 Project Structure

```
image-colorization/
├── model.py              # ChromaGenerator and ChromaDiscriminator architectures
├── dataset.py            # Dataset loader for COCO and custom image folders
├── losses.py             # All loss functions with lambda weights
├── train.py              # Complete training script with advanced features
├── app.py                # FastAPI backend with API endpoints
├── frontend.html         # Interactive web UI
├── simple_colorizer.py   # Smart colorization utility
├── demo_colorize.py      # Demo script for quick colorization
├── test_upload.html      # Simple upload interface
├── checkpoints/          # Model checkpoints directory
└── README.md             # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended) or CPU

### Installation

```bash
pip install torch torchvision fastapi uvicorn scikit-image opencv-python pillow numpy tqdm
```

### Training

Train on COCO dataset:
```bash
python train.py \
  --train_dir /path/to/coco/train2017 \
  --val_dir /path/to/coco/val2017 \
  --edge_dir /path/to/edges/train \
  --out_dir checkpoints \
  --epochs 100 \
  --batch 8 \
  --perceptual \
  --wandb
```

Train on custom images:
```bash
python train.py --train_dir ./my_photos --out_dir checkpoints
```

Resume training from checkpoint:
```bash
python train.py --train_dir ... --resume checkpoints/epoch_0050.pth
```

### Running the API

Start the FastAPI server:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open `frontend.html` in your browser and point it to `http://localhost:8000`

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Model information, device status, parameter count |
| POST | `/colorize` | Single image colorization with comparison view |
| POST | `/colorize/batch` | Batch colorization (up to 8 images) |
| POST | `/preprocess` | Extract grayscale and edge maps (debug mode) |
| GET | `/` | Serve the frontend HTML |

### Python Example

```python
import requests
import base64
from PIL import Image
from io import BytesIO

# Colorize a single image
response = requests.post(
    "http://localhost:8000/colorize",
    files={"file": open("old_photo.jpg", "rb")}
)
data = response.json()

# Save colorized result
img_bytes = base64.b64decode(data["colorized"])
Image.open(BytesIO(img_bytes)).save("colorized.png")

print(f"Chroma score: {data['chroma_score']}")
```

## 🏗️ Architecture Highlights

### Self-Attention Mechanism
The generator uses self-attention in the bottleneck to capture global color context, enabling the model to understand scene-level color relationships (e.g., sky is blue, grass is green).

### Residual Bottleneck
Deep residual blocks in the bottleneck allow for richer feature extraction without vanishing gradients.

### Multi-Scale Edge Detection
Combines fine edges (Canny 30-100) and coarse edges (Canny 80-200) to provide comprehensive structural guidance for color boundary alignment.

### Spectral Normalization
Applied to discriminator layers for training stability, reducing mode collapse and ensuring consistent color outputs.

## 📊 Chroma Score

The API returns a `chroma_score` [0-1] for each colorized image:
- **< 0.2**: Washed out (grey-ish)
- **0.2-0.5**: Natural colorization
- **> 0.5**: Vivid/saturated

Use this metric to filter low-confidence predictions.

## 🎯 Training Features

- **Cosine LR Decay**: Automatic learning rate scheduling
- **Early Stopping**: Stops training when validation loss plateaus
- **Best Model Auto-Save**: Automatically saves the best performing model
- **Checkpoint Resumption**: Resume training from any checkpoint
- **Mixed Precision Training**: Uses AMP for faster training
- **WandB Integration**: Optional experiment tracking

## 📝 License

This project is open source and available for educational and research purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📧 Contact

For questions or suggestions, please open an issue on the GitHub repository.
