# Running the Streamlit App

## Quick Start

### 1. Install Dependencies (if not already installed)

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit Application

```bash
streamlit run app.py
```

The app will launch in your default web browser at `http://localhost:8501`

---

## Features

### 🎯 Input
- Upload metal surface images (JPG, PNG, BMP)
- Adjust confidence threshold for detection sensitivity
- Configure calibration parameters

### 🔍 Processing
- Automatic mask generation using pre-trained UNet model
- Crack skeleton extraction
- Pixel-to-millimeter conversion
- Component analysis

### 📊 Output
- **Visualization**: 6-panel comparison (original, confidence heatmap, mask, skeleton, distance map, overlay)
- **Quick Metrics**: Total length, max width, mean width, component count
- **Detailed Analysis**: Per-component breakdown, width distribution histogram
- **Data Export**: CSV downloads for component data and width measurements
- **Image Download**: Processed mask, skeleton, and visualization images

---

## Configuration Options (in Sidebar)

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| **Confidence Threshold** | 0.5 | 0.1 - 0.9 | Detection sensitivity (lower = more sensitive) |
| **Image Calibration (mm)** | 75 | 10 - 500 | Known width of image in real-world units |
| **Min Component Size** | 10 | 1 - 100 | Minimum crack size to consider (pixels) |

---

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `R` | Rerun app |
| `C` | Clear cache |
| `?` | Help menu |

---

## Example Workflow

1. **Upload Image**: Click upload area and select a metal surface image
2. **Adjust Settings**: Use sidebar to tune parameters if needed
3. **View Results**: 
   - Check quick metrics on the right
   - Review full visualization
   - Explore detailed analysis in tabs
4. **Export Data**: Download CSV or image files as needed

---

## Troubleshooting

### App won't start
```bash
# Clear Streamlit cache
streamlit cache clear

# Run with verbose logging
streamlit run app.py --logger.level=debug
```

### Model not found error
- Ensure `model/best_modelv2(100ep).pth` exists
- Check file path in sidebar

### Out of memory errors
- Reduce image size before uploading
- Close other applications

### Slow performance
- Use GPU: Ensure CUDA is properly installed
- Reduce image resolution
- Lower confidence threshold

---

## Advanced Options

### Run on specific port
```bash
streamlit run app.py --server.port 8502
```

### Run without browser
```bash
streamlit run app.py --server.headless true
```

### Enable theme
```bash
streamlit run app.py --theme.base=dark
```

---

## Requirements

- Python 3.8+
- ~2-4 GB RAM
- GPU recommended for faster processing

---

## Output Files

Generated files can be downloaded directly from the app:
- `crack_mask.png` - Binary segmentation mask
- `crack_skeleton.png` - Skeleton/centerline
- `crack_analysis_visualization.png` - Full analysis visualization
- `crack_analysis_components.csv` - Component metrics
- `crack_widths.csv` - Width measurements

---

## Additional Notes

- Model uses ResNet34 + UNet architecture
- Input images are resized to 256×256 pixels
- Calibration unit is millimeters by default
- All measurements are converted to real-world units using calibration factor

---

For more information, see `README.md`
