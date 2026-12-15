import math

import torch
import torch.nn.functional as F


def augment_batch(images, masks, generator, stretch=0.0, strong=False):
    """
    Random changes for a batch of training images, runs on the GPU

    Args:
        images: Images with values 0 to 1 (B, 1, H, W)
        masks: Masks with values 0 and 1 (B, 1, H, W)
        generator: Random generator
        stretch: How much width and height can change separately
        strong: More zoom and contrast, with blur and low resolution like nnU-Net

    Returns:
        Changed images and masks
    """
    device = images.device

    def random(low, high):
        """One random number for each image"""
        values = torch.rand(len(images), device=device, generator=generator)
        return values * (high - low) + low

    # Rotation, zoom and shift
    angle = random(-15, 15) * math.pi / 180
    zoom = random(0.7, 1.4) if strong else random(0.85, 1.15)
    zoom_x = zoom * (1 + random(-stretch, stretch))
    zoom_y = zoom * (1 + random(-stretch, stretch))
    shift_x = random(-0.1, 0.1)
    shift_y = random(-0.1, 0.1)

    # Horizontal flip only, skin is always at the top
    flip = torch.where(random(0, 1) < 0.5, -1.0, 1.0)

    # Same change for image and mask
    row_x = torch.stack([torch.cos(angle) * zoom_x * flip, -torch.sin(angle) * zoom_x, shift_x], dim=1)
    row_y = torch.stack([torch.sin(angle) * zoom_y * flip, torch.cos(angle) * zoom_y, shift_y], dim=1)
    matrix = torch.stack([row_x, row_y], dim=1)
    grid = F.affine_grid(matrix, list(images.shape), align_corners=False)

    images = F.grid_sample(images, grid, mode='bilinear', align_corners=False)
    masks = F.grid_sample(masks, grid, mode='nearest', align_corners=False)

    # Contrast and brightness
    contrast = (random(0.7, 1.5) if strong else random(0.8, 1.25)).view(-1, 1, 1, 1)
    brightness = random(0.8, 1.2).view(-1, 1, 1, 1)
    images = images.clamp(min=0) ** contrast * brightness

    if strong:
        # Blur 20% of the images
        blurred = F.avg_pool2d(F.pad(images, (1, 1, 1, 1), mode='replicate'), 3, stride=1)
        images = torch.where(random(0, 1).view(-1, 1, 1, 1) < 0.2, blurred, images)

        # Low resolution for 25% of the images
        small = F.interpolate(images, scale_factor=0.5, mode='area')
        low_resolution = F.interpolate(small, size=images.shape[-2:], mode='bilinear', align_corners=False)
        images = torch.where(random(0, 1).view(-1, 1, 1, 1) < 0.25, low_resolution, images)

    # Speckle noise
    noise_level = random(0, 0.1).view(-1, 1, 1, 1)
    noise = torch.randn(images.shape, device=device, generator=generator)
    images = images * (1 + noise_level * noise)

    return images.clamp(0, 1), masks
