import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_test_transform():
    """Return the shared transform used for mask generation."""
    return A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.5,), std=(0.5,)),
        ToTensorV2()
    ])


def generate_mask(image_path, model, device, test_transform, threshold=0.5):
    """Load an image and generate a binary mask plus confidence heatmap."""
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    original_height, original_width = image.shape
    image_float = image.astype(np.float32) / 255.0
    augmented = test_transform(image=image_float)
    image_tensor = augmented["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)
        pred = torch.sigmoid(output)

    pred_confidence = pred[0][0].cpu().numpy()
    pred_binary = (pred_confidence > threshold).astype(np.uint8)
    
    # Resize mask and confidence back to original image size
    pred_binary = cv2.resize(pred_binary, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
    pred_confidence = cv2.resize(pred_confidence, (original_width, original_height), interpolation=cv2.INTER_LINEAR)

    return pred_binary, pred_confidence, image
