import torch
import torch.nn as nn
import torch.nn.functional as F


def get_class_weights(labels, num_classes=3):
    """Give more weight to classes with fewer images"""
    counts = torch.bincount(labels, minlength=num_classes).clamp(min=1).float()
    weights = 1.0 / counts
    return weights / weights.mean()


def dice_loss(mask_outputs, masks, smooth=1.0):
    """
    Calculate Dice loss for each image and then average

    Args:
        mask_outputs: Predicted masks before sigmoid (B, 1, H, W)
        masks: Ground truth masks (B, 1, H, W)
        smooth: Small constant to avoid division by zero

    Returns:
        Dice loss, normal images are skipped because they have no lesion
    """
    predictions = torch.sigmoid(mask_outputs)

    intersection = (predictions * masks).sum(dim=(1, 2, 3))
    total = predictions.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
    loss = 1 - (2 * intersection + smooth) / (total + smooth)

    # Use only images with a lesion
    has_lesion = (masks.sum(dim=(1, 2, 3)) > 0).float()
    return (loss * has_lesion).sum() / has_lesion.sum().clamp(min=1)


class MultiTaskLoss(nn.Module):
    """
    Segmentation loss (BCE + Dice) and classification loss
    """
    def __init__(self, class_weights=None, cls_weight=0.5):
        super(MultiTaskLoss, self).__init__()
        self.register_buffer('class_weights', class_weights)
        self.cls_weight = cls_weight

    def forward(self, mask_outputs, cls_outputs, masks, labels):
        # Segmentation loss
        bce = F.binary_cross_entropy_with_logits(mask_outputs, masks)
        dice = dice_loss(mask_outputs, masks)

        # Classification loss
        cls_loss = F.cross_entropy(cls_outputs, labels, weight=self.class_weights)

        # Total loss, the parts are used for the log
        total = bce + dice + self.cls_weight * cls_loss
        return {'loss': total, 'bce': bce, 'dice_loss': dice, 'cls_loss': cls_loss}
