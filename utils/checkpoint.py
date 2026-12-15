import os

import torch
from huggingface_hub import hf_hub_download

from models.unet import MultiTaskUNet


def save_checkpoint(path, checkpoint):
    """Save a checkpoint, the old file stays safe if saving stops halfway"""
    temp_path = f'{path}.tmp'
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, path)


def find_model(path, repo, version):
    """
    Use the model on this PC, or download the published one

    Args:
        path: Path to best_model.pth
        repo: Model repository on Hugging Face
        version: Published version, for example 'v1'

    Returns:
        Path to the model. Only runs/final is downloaded, so a wrong
        run name never gives the results of a different model.
    """
    if os.path.exists(path) or os.path.normpath(path) != os.path.normpath('runs/final/best_model.pth'):
        return path

    try:
        return hf_hub_download(repo, 'best_model.pth', revision=version)
    except Exception as e:
        raise FileNotFoundError(f"No model found at {path}, and {repo} {version} could not be downloaded. "
                                "Check the internet connection or run train.py first.") from e


def load_checkpoint(path, device='cpu'):
    """Load a checkpoint"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No model found at {path}. Run train.py first.")

    return torch.load(path, map_location=device, weights_only=True)


def load_model(path, device='cpu'):
    """
    Load a trained model

    Args:
        path: Path to best_model.pth
        device: Device to run on

    Returns:
        Model in evaluation mode and the checkpoint
    """
    checkpoint = load_checkpoint(path, device)

    model = MultiTaskUNet()
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model, checkpoint
