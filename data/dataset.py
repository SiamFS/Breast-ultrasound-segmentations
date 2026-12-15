import os

import numpy as np
import torch

from data.augment import augment_batch
from data.preprocess import CLASSES, load_gray_image


def load_images(processed_dir, df):
    """
    Load the resized images and masks

    Args:
        processed_dir: Folder created by prepare_data.py
        df: Rows of the split table

    Returns:
        images, masks, labels tensors
    """
    images = []
    masks = []
    labels = []

    for name, label in zip(df['name'], df['label']):
        image_path = os.path.join(processed_dir, 'images', f'{name}.png')
        mask_path = os.path.join(processed_dir, 'masks', f'{name}.png')

        if not os.path.exists(image_path) or not os.path.exists(mask_path):
            raise FileNotFoundError(f"{name} not found in {processed_dir}. Run prepare_data.py first.")

        images.append(load_gray_image(image_path))
        masks.append(load_gray_image(mask_path) > 127)
        labels.append(CLASSES.index(label))

    # Add channel dimension
    images = torch.from_numpy(np.array(images)).unsqueeze(1)                 # (N, 1, H, W)
    masks = torch.from_numpy(np.array(masks).astype(np.uint8)).unsqueeze(1)  # (N, 1, H, W)
    labels = torch.tensor(labels)

    return images, masks, labels


class GPULoader:
    """
    Gives batches directly from GPU memory

    The full dataset is small (about 100 MB), so it stays on the GPU.
    This is much faster than DataLoader workers on Windows.
    """
    def __init__(self, images, masks, labels, batch_size, device,
                 train=False, seed=42, augment=True, stretch=0.0, strong=False):
        self.images = images.to(device)
        self.masks = masks.to(device)
        self.labels = labels.to(device)
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.train = train
        self.augment = augment
        self.stretch = stretch
        self.strong = strong
        self.generator = torch.Generator(device).manual_seed(seed)

    def __len__(self):
        full_batches = len(self.labels) // self.batch_size
        remaining = len(self.labels) % self.batch_size

        # BatchNorm can not train with a single image
        if remaining == 0 or (self.train and remaining == 1 and full_batches > 0):
            return full_batches
        return full_batches + 1

    def __iter__(self):
        # Shuffle only for training
        if self.train:
            order = torch.randperm(len(self.labels), device=self.device, generator=self.generator)
        else:
            order = torch.arange(len(self.labels), device=self.device)

        for i in range(len(self)):
            index = order[i * self.batch_size:(i + 1) * self.batch_size]

            images = self.images[index].float() / 255.0  # Normalize
            masks = self.masks[index].float()
            labels = self.labels[index]

            # Augment only for training
            if self.train and self.augment:
                images, masks = augment_batch(images, masks, self.generator, self.stretch, self.strong)

            yield images, masks, labels
