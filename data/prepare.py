import os

import cv2

from data.preprocess import find_samples, load_combined_mask, load_gray_image, resize_with_padding
from data.split import split_dataset


def save_image(path, image):
    """Save an image as PNG"""
    cv2.imencode('.png', image)[1].tofile(str(path))


def prepare_dataset(dataset_path, processed_dir, splits_file, image_size, seed,
                    published_duplicates=None, published_exclusions=None):
    """
    Resize all images and masks and create the split file

    Args:
        dataset_path: Path to the original dataset, it is never changed
        processed_dir: Folder for the resized images
        splits_file: CSV file for the split
        image_size: New image size
        seed: Random seed
        published_duplicates: CSV file with known duplicates
        published_exclusions: CSV file with images that are not normal breast scans

    Returns:
        DataFrame with the split
    """
    # Create directories
    images_dir = os.path.join(processed_dir, 'images')
    masks_dir = os.path.join(processed_dir, 'masks')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    # Split the dataset
    df = split_dataset(dataset_path, seed, published_duplicates, published_exclusions)

    # Process all images
    for sample in find_samples(dataset_path):
        image = load_gray_image(sample.image_path)
        mask = load_combined_mask(sample.mask_paths, image.shape)

        image = resize_with_padding(image, image_size)
        mask = resize_with_padding(mask, image_size, is_mask=True)

        save_image(os.path.join(images_dir, f'{sample.name}.png'), image)
        save_image(os.path.join(masks_dir, f'{sample.name}.png'), mask)

    # Save the split
    df.to_csv(splits_file, index=False, lineterminator='\n')

    return df
