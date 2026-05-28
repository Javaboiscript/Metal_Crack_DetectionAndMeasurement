# Metal Crack Analysis & Segmentation

A deep learning-based system for automated detection, segmentation, and analysis of metal surface cracks. This project uses a ResNet34+UNet architecture to generate precise segmentation masks and extract quantitative measurements of crack properties including length, width, and morphological characteristics.

## 📋 Project Overview

This project provides an end-to-end pipeline for:
- **Mask Generation**: UNet-based semantic segmentation to detect and segment cracks
- **Skeleton Extraction**: Extract centerline of cracks using morphological operations
- **Quantitative Analysis**: Measure crack length, width, and other geometric properties
- **Visualization**: Generate detailed reports with visualizations of detected cracks

## 🗂️ Project Structure

```
.
├── metal_resnet/                  # Core Python package
│   ├── __init__.py               # Package initialization
│   ├── mask_generator.py         # Mask generation utilities
│   └── crack_analysis.py         # Analysis functions
├── metal_resnet+unet.ipynb       # Model training notebook
├── app.py                        # Streamlit web application
├── Dockerfile                    # Docker containerization
├── requirements.txt              # Python dependencies
├── model/
│   └── best_modelv2(100ep).pth  # Pre-trained UNet model weights
├── MetalCrack_Dataset/           # Training/validation dataset
│   ├── images/
│   │   ├── train/                # Training images
│   │   └── val/                  # Validation images
│   └── masks/
│       ├── train/                # Training masks
│       └── val/                  # Validation masks
└── README.md                     # This file
```

## 🔧 Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended for training)
- PyTorch 2.0.0+

### Setup Instructions

1. **Clone/Navigate to project directory**:
   ```bash
   cd path/to/metal_crack_analysis
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # Windows
   # or
   source venv/bin/activate      # Linux/Mac
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | ≥2.0.0 | Deep learning framework |
| torchvision | ≥0.15.0 | Computer vision utilities |
| opencv-python | ≥4.8.0 | Image processing |
| numpy | ≥1.24.0 | Numerical operations |
| matplotlib | ≥3.7.0 | Visualization |
| segmentation-models-pytorch | ≥0.3.3 | Pre-built segmentation models |
| albumentations | ≥1.3.0 | Data augmentation |
| scipy | ≥1.10.0 | Scientific computing |
| scikit-image | ≥0.21.0 | Image analysis |

## 🚀 Quick Start

### Option 1: Run with Streamlit (Recommended for UI)

**Step 1: Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 2: Run Streamlit app**
```bash
streamlit run app.py
```

The app will open at: `http://localhost:8501`

**Features:**
- Upload metal surface images
- Adjust confidence threshold
- View real-time segmentation masks
- Get instant measurements (length, width)
- Download analysis reports

---

### Option 2: Run with Docker (One Command)

**Build and run:**
```bash
# Build the Docker image
docker build -t metal-crack-detection .

# Run the app
docker run -p 8501:8501 \
  -v $(pwd)/MetalCrack_Dataset:/app/MetalCrack_Dataset:ro \
  -v $(pwd)/model:/app/model:ro \
  metal-crack-detection
```

Then access: `http://localhost:8501`

**Windows users:**
```bash
docker run -p 8501:8501 ^
  -v %CD%\MetalCrack_Dataset:/app/MetalCrack_Dataset:ro ^
  -v %CD%\model:/app/model:ro ^
  metal-crack-detection
```

---

### Option 3: Python Script (Programmatic Usage)

**1. Training the Model(Retrain with your dataset)** 

Open `metal_resnet+unet.ipynb` and follow these steps:

```python
# Load dataset ##Put your dataset here for custom training 
train_images, train_masks = load_pairs(
    "MetalCrack_Dataset/images/train",
    "MetalCrack_Dataset/masks/train"
)

# Train the model (100 epochs with early stopping)
# The best model is saved as best_modelv2(100ep).pth
```

**Key Features**:
- ResNet34 encoder with ImageNet pre-training
- UNet decoder architecture
- Dice Loss + Focal Tversky Loss combination
- Early stopping with 10-epoch patience
- Automatic model checkpointing

**2. Generating Masks for New Images**

```python
from metal_resnet import generate_mask, get_test_transform
import torch

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model("model/best_modelv2(100ep).pth", device)

# Generate mask
test_transform = get_test_transform()
pred_binary, pred_confidence, image = generate_mask(
    "path/to/image.jpg",
    model,
    device,
    test_transform,
    threshold=0.5
)
```

**3. Analyzing Crack Properties**

```python
from metal_resnet import analyze_crack_mask

# Analyze the generated mask
results = analyze_crack_mask(
    pred_mask=pred_binary,
    known_image_length_mm=75.0,  # Calibration: image width in mm
    min_component_size=10          # Minimum crack component size
)
```



## 📊 Output Metrics

The analysis provides the following measurements for each detected crack:

| Metric | Unit | Description |
|--------|------|-------------|
| **MST Length** | pixels / mm | Minimum spanning tree length (crack centerline) |
| **Max Width** | mm | Maximum crack width |
| **Mean Width** | mm | Average crack width |
| **Components** | count | Number of distinct crack regions |
| **Points** | count | Number of skeleton pixels per component |

## 🎨 Core Functions

### `crack_analysis.py`

**`analyze_crack_mask(pred_mask, known_image_length_mm, min_component_size)`**
- Analyzes crack properties from a segmentation mask
- Extracts skeleton and calculates length/width
- Returns detailed component analysis and statistics

**`clean_binary_mask(binary_mask, kernel_size, iterations)`**
- Applies morphological operations (closing, dilation, erosion)
- Cleans noisy segmentation masks

**`extract_skeleton(binary_mask)`**
- Extracts centerline of cracks using medial axis transform
- Returns skeleton and distance map

**`calculate_scale_px_to_mm(width_px, known_image_length_mm)`**
- Calibrates pixel-to-millimeter conversion
- Converts all measurements to real-world units

**`get_width(y, x, skel, dist_map, win)`**
- Calculates crack width at specific points
- Uses distance transform for accurate width estimation

### `mask_generator.py`

**`generate_mask(image_path, model, device, test_transform, threshold)`**
- Loads image and generates segmentation mask
- Returns binary mask, confidence heatmap, and original image

**`get_test_transform()`**
- Returns standardized augmentation pipeline
- Resizes to 256×256, normalizes, converts to tensor

## 🔍 Data Augmentation

Training data is augmented with:
- Horizontal/Vertical flips
- Random rotations (90° and ±30°)
- Brightness/Contrast adjustments
- Gaussian noise
- Elastic transformations
- Grid distortion

## 📈 Model Architecture

```
Input (1 channel, 256×256)
    ↓
ResNet34 Encoder (pre-trained on ImageNet)
    ↓
Feature Maps (64, 128, 256, 512 channels)
    ↓
UNet Decoder (upsampling + skip connections)
    ↓
Output (1 channel, 256×256)
    ↓
Sigmoid activation → Binary mask
```

## ⚙️ Training Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| Epochs | 100 | With early stopping |
| Batch Size | 16 | Per GPU batch |
| Learning Rate | 1e-4 | Adam optimizer |
| Loss Function | 0.3×Dice + 0.7×Focal Tversky | Weighted combination |
| Early Stopping Patience | 10 epochs | Stop if no improvement |
| Image Resolution | 256×256 | Standardized input size |
| Input Channels | 1 | Grayscale images |

## 📝 Usage Examples

### Complete Workflow

```python
import cv2
import torch
from metal_resnet import generate_mask, analyze_crack_mask, get_test_transform

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model("model/best_modelv2(100ep).pth", device)
test_transform = get_test_transform()

# Generate mask
image_path = "test_image.png"
pred_binary, confidence, original_image = generate_mask(
    image_path, model, device, test_transform
)

# Analyze
results = analyze_crack_mask(
    pred_binary,
    known_image_length_mm=75.0
)

# Print results
print(f"Total Crack Length: {results['total_length_mm']:.2f} mm")
print(f"Max Width: {results['max_width_mm']:.3f} mm")
print(f"Mean Width: {results['mean_width_mm']:.3f} mm")
print(f"Number of Components: {len(results['component_summaries'])}")
```

## 🎯 Performance Metrics

The model is evaluated using:
- **Dice Score**: Measures overlap between predictions and ground truth
- **IoU (Intersection over Union)**: Region-based accuracy metric
- **Validation Loss**: Combined Dice + Focal Tversky loss

Typical performance on validation set:
- Dice Score: ~0.85-0.90
- IoU: ~0.75-0.85
