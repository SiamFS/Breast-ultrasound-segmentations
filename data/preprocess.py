import os
import re
from collections import namedtuple
from glob import glob

import cv2
import numpy as np

# Class names, the position is the class number
CLASSES = ['normal', 'benign', 'malignant']

# One image of the dataset with all of its masks
Sample = namedtuple('Sample', ['name', 'label', 'image_path', 'mask_paths'])


def get_dataset_folder(dataset_path):
    """
    Check the dataset path and return the main folder

    Args:
        dataset_path: Dataset folder, 'folder/*/*' also works

    Returns:
        Path of the dataset folder
    """
    # Remove the pattern part if there is one
    folder = os.path.normpath(re.split(r'[\\/]?\*', str(dataset_path))[0])

    # Check the class folders
    for class_name in CLASSES:
        if not os.path.isdir(os.path.join(folder, class_name)):
            raise FileNotFoundError(f"Folder '{class_name}' not found in {folder}. "
                                    f"It must contain benign, malignant and normal.")

    return folder


def find_samples(dataset_path):
    """
    Find all images and their masks

    Args:
        dataset_path: Path to the dataset

    Returns:
        List of samples
    """
    folder = get_dataset_folder(dataset_path)
    samples = []

    for class_name in CLASSES:
        image_files = []
        mask_files = {}

        # Separate images and masks
        for path in sorted(glob(os.path.join(folder, class_name, '*.png'))):
            file_name = os.path.splitext(os.path.basename(path))[0]
            match = re.fullmatch(r'(.+)_mask(_\d+)?', file_name)

            if match:
                image_name = match.group(1)
                mask_files.setdefault(image_name, []).append(path)
            else:
                image_files.append((file_name, path))

        # Match every image with its masks
        for image_name, path in image_files:
            if image_name not in mask_files:
                raise ValueError(f"Mask not found for {path}")
            samples.append(Sample(image_name, class_name, path, mask_files[image_name]))

    if len(samples) == 0:
        raise ValueError(f"No images found in {folder}")

    return samples


def load_gray_image(path):
    """Load an image in grayscale"""
    # cv2.imread can not open some file names on Windows
    data = np.fromfile(str(path), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Could not read image {path}")

    return image


def load_combined_mask(mask_paths, image_shape):
    """
    Load all masks of one image and combine them

    Args:
        mask_paths: List of mask files
        image_shape: Height and width of the image

    Returns:
        One mask with values 0 and 255
    """
    combined_mask = np.zeros(image_shape, dtype=np.uint8)

    for mask_path in mask_paths:
        mask = load_gray_image(mask_path)

        if mask.shape != tuple(image_shape):
            raise ValueError(f"Mask {mask_path} has size {mask.shape}, "
                             f"but the image has size {tuple(image_shape)}")

        # Add this mask
        combined_mask[mask > 127] = 255

    return combined_mask


def get_padding(image_shape, size):
    """Calculate the new size and padding for a square image"""
    height, width = image_shape
    scale = size / max(height, width)

    new_height = max(1, round(height * scale))
    new_width = max(1, round(width * scale))
    top = (size - new_height) // 2
    left = (size - new_width) // 2

    return new_height, new_width, top, left


def resize(image, new_width, new_height, is_mask):
    """Resize an image or a mask"""
    if is_mask:
        # Keeps the mask binary and does not shift it
        method = cv2.INTER_NEAREST_EXACT
    elif new_width < image.shape[1]:
        method = cv2.INTER_AREA
    else:
        method = cv2.INTER_LINEAR

    return cv2.resize(image, (new_width, new_height), interpolation=method)


def resize_with_padding(image, size, is_mask=False):
    """Resize to a square without stretching, empty space becomes black"""
    new_height, new_width, top, left = get_padding(image.shape, size)

    square = np.zeros((size, size), dtype=image.dtype)
    square[top:top + new_height, left:left + new_width] = resize(image, new_width, new_height, is_mask)

    return square


def remove_padding(image, original_shape, is_mask=False):
    """Remove the padding and go back to the original size"""
    new_height, new_width, top, left = get_padding(original_shape, image.shape[0])

    cropped = image[top:top + new_height, left:left + new_width]

    return resize(cropped, original_shape[1], original_shape[0], is_mask)
