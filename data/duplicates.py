from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

# Limits were chosen by looking at real image pairs
MIN_TEXTURE_SCORE = 0.80
MIN_THUMBNAIL_SCORE = 0.97
MAX_HASH_DIFFERENCE = 0.15

TEXTURE_WIDTH = 128
SCALES = [0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12]


def get_texture(image, width):
    """Resize the image and keep only the texture, without light and shadow"""
    height = max(8, round(image.shape[0] * width / image.shape[1]))
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), 1)

    # Remove the background light
    detail = small - cv2.GaussianBlur(small, (0, 0), 6)

    # Normalize the contrast
    contrast = np.sqrt(cv2.GaussianBlur(detail * detail, (0, 0), 6))
    return detail / (contrast + 4)


def texture_scores(images):
    """Search the center of each image inside all other images"""
    textures = [get_texture(image, TEXTURE_WIDTH) for image in images]

    def compare_one_image(i):
        scores = np.zeros(len(images), dtype=np.float32)

        # Different scales find copies that were resized
        for scale in SCALES:
            texture = get_texture(images[i], round(TEXTURE_WIDTH * scale))
            height, width = texture.shape
            center = texture[height // 4:height - height // 4, width // 4:width - width // 4]

            for j in range(len(images)):
                if i == j or textures[j].shape[0] < center.shape[0]:
                    continue
                score = cv2.matchTemplate(textures[j], center, cv2.TM_CCOEFF_NORMED).max()
                scores[j] = max(scores[j], score)

        return scores

    # Use all CPU cores
    with ThreadPoolExecutor() as executor:
        scores = np.stack(list(executor.map(compare_one_image, range(len(images)))))

    return np.maximum(scores, scores.T)


def thumbnail_scores(images):
    """Compare small versions of the images"""
    thumbnails = []

    for image in images:
        small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
        small = small.flatten().astype(np.float32)
        thumbnails.append((small - small.mean()) / (small.std() + 1e-6))

    thumbnails = np.stack(thumbnails)
    return thumbnails @ thumbnails.T / thumbnails.shape[1]


def hash_differences(images):
    """Compare perceptual hashes of the images"""
    hashes = []

    for image in images:
        small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
        values = cv2.dct(np.float32(small))[:12, :12].flatten()[1:]
        hashes.append(values > np.median(values))

    hashes = np.stack(hashes)
    return (hashes[:, None] != hashes[None]).mean(axis=2)


def find_same_scans(images):
    """
    Find images that show the same scan

    Args:
        images: List of grayscale images

    Returns:
        Table with True where two images are the same scan
    """
    same_texture = texture_scores(images) > MIN_TEXTURE_SCORE
    same_thumbnail = thumbnail_scores(images) > MIN_THUMBNAIL_SCORE
    same_hash = hash_differences(images) < MAX_HASH_DIFFERENCE

    same_scan = same_texture | same_thumbnail | same_hash
    np.fill_diagonal(same_scan, False)

    return same_scan


def add_published_duplicates(same_scan, image_names, csv_path):
    """Add the duplicate list that experts published for BUSI"""
    positions = {name: i for i, name in enumerate(image_names)}
    table = pd.read_csv(csv_path)

    for _, group in table.groupby('group'):
        members = [positions[name] for name in group['name'] if name in positions]

        for i in members:
            for j in members:
                if i != j:
                    same_scan[i, j] = True

    return same_scan


def make_groups(same_scan):
    """
    Give the same group number to all copies of a scan

    Args:
        same_scan: Table from find_same_scans

    Returns:
        List with one group number for each image
    """
    groups = [-1] * len(same_scan)

    for start in range(len(same_scan)):
        if groups[start] != -1:
            continue

        # Follow all links from this image
        to_visit = [start]
        while to_visit:
            current = to_visit.pop()
            if groups[current] != -1:
                continue
            groups[current] = start
            to_visit.extend(np.where(same_scan[current])[0].tolist())

    return groups
