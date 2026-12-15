import numpy as np
import torch

from utils.checkpoint import load_checkpoint, load_model, save_checkpoint
from utils.trainer import get_device, get_loader, predict_all

NEIGHBORS = 5

# ------------------- COMPARE AN IMAGE WITH THE TRAINING SCANS -------------------

@torch.inference_mode()
def get_features(model, images):
    """
    Describe images with the middle layers of the U-Net

    Args:
        model: Trained model
        images: Images with values 0 to 1 (B, 1, H, W)

    Returns:
        Average and spread of each channel, one row for each image
    """
    x = model.enc2(model.maxpool(model.enc1(images)))
    e3 = model.enc3(model.maxpool(x))
    e4 = model.enc4(model.maxpool(e3))

    features = [e3.mean(dim=(2, 3)), e3.std(dim=(2, 3)), e4.mean(dim=(2, 3)), e4.std(dim=(2, 3))]
    return torch.cat(features, dim=1).float()


def scan_distance(features, check, skip=0):
    """
    Average distance to the 5 most similar training scans

    Args:
        features: Output of get_features
        check: Dictionary from create_scan_check
        skip: 1 for training images, so an image is not compared with itself

    Returns:
        One distance for each image, high means it looks different
    """
    features = (features - check['mean']) / check['std']
    distances = torch.cdist(features, check['features']) / features.shape[1] ** 0.5

    return distances.sort(dim=1).values[:, skip:skip + NEIGHBORS].mean(dim=1)


def create_scan_check(model, loader):
    """Save how the training scans look and how different they are from each other"""
    features = torch.cat([get_features(model, batch[0]) for batch in loader])

    check = {'mean': features.mean(dim=0), 'std': features.std(dim=0) + 1e-3}
    check['features'] = (features - check['mean']) / check['std']

    # 99% of the training scans are below this limit
    check['limit'] = scan_distance(features, check, skip=1).quantile(0.99).item()

    return {name: value.cpu() if torch.is_tensor(value) else value for name, value in check.items()}

# ------------------- CONFIDENCE -------------------

def find_confidence_limit(probs, labels, target=0.9):
    """
    Find the lowest confidence where enough answers are correct

    Args:
        probs: Class probabilities of the validation images (N, 3)
        labels: Correct classes
        target: Share of the answers that must be correct

    Returns:
        Confidence limit, answers below it are shown as uncertain
    """
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels

    for limit in np.sort(confidence):
        if correct[confidence >= limit].mean() >= target:
            return float(limit)

    return float(confidence.max())

# ------------------- SAVE WITH THE MODEL -------------------

def add_scan_check(config, model_path, train_df, val_df):
    """Add the limits for unknown images to a trained model, used by predict.py and app.py"""
    device = get_device(config.device)
    checkpoint = load_checkpoint(model_path)
    model, _ = load_model(model_path, device)

    check = create_scan_check(model, get_loader(config, train_df, device))
    results, _ = predict_all(model, get_loader(config, val_df, device), config.amp)
    check['min_confidence'] = find_confidence_limit(results['prob'], results['label'])

    checkpoint['scan_check'] = check
    save_checkpoint(model_path, checkpoint)
    return check
