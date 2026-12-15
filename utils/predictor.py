import os

import cv2
import numpy as np
import torch

from data.preprocess import CLASSES, remove_padding, resize_with_padding
from utils.checkpoint import load_model
from utils.scan_check import get_features, scan_distance

# Limits for unknown images, all BUSI images are far inside them
MIN_IMAGE_SIZE = 80
MAX_SIDE_RATIO = 3
MIN_CONTRAST = 5
OUTLINE_ONLY = 1.08  # Up to 8% over the distance limit, show the outline but no class
WHITE_BORDER = 235  # Rows and columns brighter than this at the edge are a border

NOT_A_SCAN = ("This does not look like the ultrasound images that the model knows. "
              "Mammograms and other X-rays, CT, MRI, photos and other organs do not work. "
              "A rotated scan or a scan from a different machine can also be refused.")

# ------------------- IMAGE FUNCTIONS -------------------


def decode_image(data):
    """Convert the bytes of an image file to an image, None if it is not an image"""
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    except cv2.error:
        return None  # empty file or far too large


def read_image(path):
    """Read an image file, photos from a phone are turned upright"""
    with open(path, 'rb') as f:
        image = decode_image(f.read())

    if image is None:
        raise ValueError(f"Could not read {os.path.basename(str(path))} as an image. Use a PNG or JPG file.")

    return image


def convert_to_gray(image):
    """Convert any image type to 8-bit grayscale"""
    # 16-bit and float images
    if image.dtype == np.uint16:
        image = np.round(image / 257).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)

    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]

    # Ignore the alpha channel
    return cv2.cvtColor(image[:, :, :3].copy(), cv2.COLOR_BGR2GRAY)


def is_color_photo(image):
    """Check if the image has many colored pixels"""
    if image.ndim < 3 or image.shape[2] < 3:
        return False

    channels = image[:, :, :3].astype(float)
    difference = channels.max(axis=2) - channels.min(axis=2)
    return (difference > 0.1 * channels.max()).mean() > 0.2


def draw_lesion(gray_image, mask):
    """Draw the predicted lesion on the image"""
    overlay = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2RGB)

    # Light red color inside the lesion
    overlay[mask] = (0.75 * overlay[mask] + 0.25 * np.array([255, 60, 60])).astype(np.uint8)

    # Outline
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    thickness = max(1, round(max(gray_image.shape) / 300))
    return cv2.drawContours(overlay, contours, -1, (255, 60, 60), thickness)


def check_image(gray_image):
    """Stop if the image can not be used"""
    height, width = gray_image.shape

    if min(height, width) < MIN_IMAGE_SIZE:
        raise ValueError(f"Image is too small, both sides must have at least {MIN_IMAGE_SIZE} pixels.")
    if max(height, width) > MAX_SIDE_RATIO * min(height, width):
        raise ValueError("Image is too long and narrow. Use the complete ultrasound image.")
    if gray_image.std() < MIN_CONTRAST:
        raise ValueError("Image is blank or has almost no contrast.")


def find_scan_area(gray_image):
    """Find the scan inside white borders, pictures from websites often have them"""
    rows = np.where(gray_image.mean(axis=1) < WHITE_BORDER)[0]
    columns = np.where(gray_image.mean(axis=0) < WHITE_BORDER)[0]

    # Completely white image
    if len(rows) == 0 or len(columns) == 0:
        return 0, gray_image.shape[0], 0, gray_image.shape[1]
    return int(rows[0]), int(rows[-1]) + 1, int(columns[0]), int(columns[-1]) + 1

# ------------------- PREDICTOR -------------------

class Predictor:
    """Load a trained model and predict single images"""
    def __init__(self, model_path, device='cpu'):
        self.model, checkpoint = load_model(model_path, device)
        self.image_size = checkpoint['image_size']
        self.device = device

        if 'scan_check' not in checkpoint:
            raise ValueError(f"{model_path} can not recognize unknown images. Train it again with train.py.")
        self.scan_check = {name: value.to(device) if torch.is_tensor(value) else value
                           for name, value in checkpoint['scan_check'].items()}

    @torch.inference_mode()
    def predict(self, image):
        """
        Predict one image

        Args:
            image: Image from read_image, any size

        Returns:
            Dictionary with class, probabilities, mask and warnings.
            An image that is not a breast ultrasound gives a ValueError.
        """
        # Check the image
        if image.size == 0:
            raise ValueError("Image is too small, it has no pixels.")
        gray_image = convert_to_gray(image)
        check_image(gray_image)

        # Remove white borders
        top, bottom, left, right = find_scan_area(gray_image)
        scan = gray_image[top:bottom, left:right]
        check_image(scan)

        # Same preprocessing as training
        resized = resize_with_padding(scan, self.image_size)
        tensor = torch.from_numpy(resized).float().unsqueeze(0).unsqueeze(0) / 255.0

        tensor = tensor.to(self.device)

        # Compare with the training scans
        distance = scan_distance(get_features(self.model, tensor), self.scan_check).item()
        if distance > self.scan_check['limit'] * OUTLINE_ONLY:
            raise ValueError(NOT_A_SCAN)
        is_different = distance > self.scan_check['limit']

        # Forward pass
        mask_output, cls_output = self.model(tensor)

        # Class
        probs = torch.softmax(cls_output, dim=1)[0].cpu().tolist()
        class_name = CLASSES[probs.index(max(probs))]

        # Mask in the original size
        small_mask = (mask_output[0, 0] > 0).cpu().numpy().astype(np.uint8)
        scan_mask = remove_padding(small_mask, scan.shape, is_mask=True).astype(bool)
        mask = np.zeros(gray_image.shape, dtype=bool)
        mask[top:bottom, left:right] = scan_mask

        # Warnings
        warnings = []
        if is_color_photo(image):
            warnings.append("The image has colors. Use the original ultrasound image, not a photo of a screen.")
        if is_different:
            warnings.append("This scan looks a bit different from the training scans, so only the marked area is shown, without a class.")
        if max(probs) < self.scan_check['min_confidence']:
            warnings.append("The model is not sure about the class.")
        if class_name == 'normal' and mask.any():
            warnings.append("The results disagree: class is normal, but a tumor was marked.")
        if class_name != 'normal' and not mask.any():
            warnings.append(f"The results disagree: class is {class_name}, but no tumor was marked.")

        # Do not trust the class of a different scan, or if the model is not sure or the two results disagree
        uncertain = (is_different or max(probs) < self.scan_check['min_confidence']
                     or (class_name == 'normal') == mask.any())

        return {
            'class': class_name,
            'probabilities': dict(zip(CLASSES, probs)),
            'mask': mask,
            'mask_coverage': float(scan_mask.mean() * 100),
            'gray_image': gray_image,
            'uncertain': bool(uncertain),
            'warnings': warnings
        }
