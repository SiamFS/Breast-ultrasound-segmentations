import math
import os
import time

import pandas as pd
import torch
import torch.optim as optim
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn, update_bn

from data.dataset import GPULoader, load_images
from data.preprocess import CLASSES
from models.losses import MultiTaskLoss, get_class_weights
from models.unet import MultiTaskUNet
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.logger import logger
from utils.metrics import calculate_metrics, iou_and_dice
from utils.plots import plot_training_curves

LOSS_NAMES = ['loss', 'bce', 'dice_loss', 'cls_loss']

# ------------------- HELPER FUNCTIONS -------------------

def get_device(name):
    """Select GPU or CPU"""
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use --device cpu or install PyTorch with CUDA.")
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(name)


def get_loader(config, df, device, train=False):
    """Load images and create a data loader"""
    images, masks, labels = load_images(config.processed_dir, df)

    if images.shape[-1] != config.image_size:
        raise ValueError(f"Images have {images.shape[-1]} pixels, but IMAGE_SIZE is {config.image_size}. "
                         "Run prepare_data.py again.")

    return GPULoader(images, masks, labels, config.batch_size, device, train=train,
                     seed=config.seed, augment=config.augment, stretch=config.stretch,
                     strong=config.strong_augment)


def mixed_precision(device, enabled):
    """Use bf16 on the GPU, it is faster and uses less memory"""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled and device.type == 'cuda')


def get_score(metrics):
    """Score to select the best epoch, uses both tasks"""
    return (metrics['lesion_dice'] + metrics['macro_f1']) / 2


def get_scheduler(optimizer, warmup_steps, total_steps):
    """Learning rate goes up in the warmup and then slowly down to 1%"""
    def get_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2

    return optim.lr_scheduler.LambdaLR(optimizer, get_factor)


class EarlyStopping:
    """Stop training when the score does not improve"""
    def __init__(self, patience):
        """
        Args:
            patience (int): How many epochs to wait after the last improvement
        """
        self.patience = patience
        self.counter = 0
        self.best_score = -1.0
        self.early_stop = False

    def __call__(self, score):
        """
        Check the score of this epoch

        Args:
            score (float): Validation score, higher is better

        Returns:
            True if this is the best score
        """
        if score > self.best_score:
            self.best_score = score
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
        return False

# ------------------- TRAIN AND PREDICT -------------------

def train_one_epoch(model, average_model, loader, criterion, optimizer, scheduler, amp):
    """Train for one epoch and return the average losses and accuracy"""
    model.train()
    device = loader.device
    total_losses = torch.zeros(len(LOSS_NAMES), device=device)
    correct = torch.zeros(1, device=device)
    total = 0

    for images, masks, labels in loader:
        images = images.to(memory_format=torch.channels_last)

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        with mixed_precision(device, amp):
            mask_outputs, cls_outputs = model(images)
        losses = criterion(mask_outputs, cls_outputs, masks, labels)

        # Backward pass and optimize
        losses['loss'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Update the average weights
        average_model.update_parameters(model)

        # Keep the loss on the GPU, reading it every batch is slow
        total_losses += torch.stack([losses[name].detach() for name in LOSS_NAMES])

        # Count correct classes
        correct += (cls_outputs.argmax(dim=1) == labels).sum()
        total += len(labels)

    results = dict(zip(LOSS_NAMES, (total_losses / len(loader)).tolist()))
    results['accuracy'] = correct.item() / total
    return results


@torch.no_grad()
def refresh_batchnorm(average_model, loader, amp):
    """
    Calculate the BatchNorm statistics again for the averaged weights

    Without this the statistics do not fit the weights and predictions are wrong.
    """
    images = (batch[0].to(memory_format=torch.channels_last) for batch in loader)
    with mixed_precision(loader.device, amp):
        update_bn(images, average_model)


@torch.inference_mode()
def predict_all(model, loader, amp, criterion=None):
    """
    Predict all images

    Args:
        model: The model
        loader: Data loader
        amp: Use mixed precision
        criterion: Loss function, optional

    Returns:
        Results for each image and the average losses
    """
    model.eval()
    device = loader.device
    results = {'iou': [], 'dice': [], 'pred_area': [], 'true_area': [], 'label': [], 'prob': []}
    total_losses = torch.zeros(len(LOSS_NAMES), device=device)

    for images, masks, labels in loader:
        images = images.to(memory_format=torch.channels_last)

        # Forward pass
        with mixed_precision(device, amp):
            mask_outputs, cls_outputs = model(images)

        if criterion is not None:
            losses = criterion(mask_outputs, cls_outputs, masks, labels)
            total_losses += torch.stack([losses[name] for name in LOSS_NAMES]) * len(labels)

        # Same as sigmoid > 0.5
        predictions = (mask_outputs > 0).float()
        iou, dice = iou_and_dice(predictions, masks)

        # Store results of this batch
        results['iou'].append(iou)
        results['dice'].append(dice)
        results['pred_area'].append(predictions.mean(dim=(1, 2, 3)))
        results['true_area'].append(masks.mean(dim=(1, 2, 3)))
        results['label'].append(labels)
        results['prob'].append(torch.softmax(cls_outputs, dim=1))

    # Combine all batches
    results = {name: torch.cat(values).cpu().numpy() for name, values in results.items()}
    average_losses = dict(zip(LOSS_NAMES, (total_losses / len(results['label'])).tolist()))

    return results, average_losses

# ------------------- LOGGING -------------------

def log_setup(config, device, model, train_df, val_df, class_weights):
    """Write all information about the training to the log file"""
    logger.info("=" * 50)
    logger.info("TRAINING STARTED")
    logger.info("=" * 50)

    # Computer
    logger.info(f"Using device: {device}")
    logger.debug(f"PyTorch: {torch.__version__}")
    if device.type == 'cuda':
        memory = torch.cuda.get_device_properties(device).total_memory / 1024 ** 3
        logger.info(f"GPU: {torch.cuda.get_device_name(device)} ({memory:.1f} GB)")
        logger.debug(f"CUDA: {torch.version.cuda}")

    # Settings
    logger.debug("SETTINGS")
    for name, value in vars(config).items():
        logger.debug(f"  {name}: {value}")

    # Data
    logger.info(f"Training images: {len(train_df)}, validation images: {len(val_df)}")
    logger.debug(f"  Training classes: {train_df['label'].value_counts().to_dict()}")
    logger.debug(f"  Validation classes: {val_df['label'].value_counts().to_dict()}")
    logger.debug(f"  Class weights: {dict(zip(CLASSES, [round(x, 3) for x in class_weights.tolist()]))}")

    # Model
    logger.info(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.debug(f"Model:\n{model}")


def log_epoch(row, metrics, epochs, early_stopping, is_best, device):
    """Write the results of one epoch"""
    # Short line for the screen
    logger.info(f"Epoch {row['epoch']}/{epochs} - "
                f"Train Loss: {row['train_loss']:.4f}, Val Loss: {row['val_loss']:.4f}, "
                f"Train Acc: {row['train_accuracy']:.4f}, Val Acc: {row['val_accuracy']:.4f}, "
                f"Dice: {metrics['lesion_dice']:.4f}, IoU: {metrics['lesion_iou']:.4f}, "
                f"F1: {metrics['macro_f1']:.4f}, Malignant Recall: {metrics['malignant_recall']:.4f}, "
                f"Time: {row['seconds']:.1f}s{' (best)' if is_best else ''}")

    # All details for the file
    for part in ['train', 'val']:
        logger.debug(f"  {part} - BCE: {row[part + '_bce']:.4f}, Dice Loss: {row[part + '_dice_loss']:.4f}, "
                     f"Classification Loss: {row[part + '_cls_loss']:.4f}, Accuracy: {row[part + '_accuracy']:.4f}")
    for name, value in metrics.items():
        if name not in ['confusion', 'accuracy']:
            logger.debug(f"  {name}: {value:.4f}")

    logger.debug(f"  Confusion Matrix (rows: true, columns: predicted, {', '.join(CLASSES)})")
    for class_name, counts in zip(CLASSES, metrics['confusion']):
        logger.debug(f"    {class_name}: {counts}")

    logger.debug(f"  learning_rate: {row['lr']:.6f}")
    logger.debug(f"  Score: {row['score']:.4f}, best score: {early_stopping.best_score:.4f}")
    logger.debug(f"  Early stopping counter: {early_stopping.counter} out of {early_stopping.patience}")
    if device.type == 'cuda':
        logger.debug(f"  GPU memory: {torch.cuda.max_memory_allocated(device) / 1024 ** 3:.2f} GB")

# ------------------- TRAINING FUNCTION -------------------

def train_model(config, train_df, val_df, save_path, resume=False):
    """
    Train the multi-task U-Net

    Args:
        config: All settings
        train_df: Training rows of the split table
        val_df: Validation rows of the split table
        save_path: Folder for the model, log and curves
        resume: Continue a stopped training

    Returns:
        Validation metrics of the best epoch
    """
    best_path = os.path.join(save_path, 'best_model.pth')
    last_path = os.path.join(save_path, 'last_checkpoint.pth')
    log_path = os.path.join(save_path, 'log.csv')

    # Do not overwrite an old training
    if os.path.exists(log_path) and not resume:
        raise FileExistsError(f"{save_path} already has a training. Use --resume true or another --run_name.")
    os.makedirs(save_path, exist_ok=True)

    # GPU settings
    torch.manual_seed(config.seed)
    device = get_device(config.device)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

    # Load data
    train_loader = get_loader(config, train_df, device, train=True)
    val_loader = get_loader(config, val_df, device)
    batchnorm_loader = get_loader(config, train_df, device)  # training images without augmentation

    # Initialize model
    model = MultiTaskUNet().to(device, memory_format=torch.channels_last)

    # Average of the weights, makes validation more stable
    average_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(config.ema_decay))

    # Loss, optimizer and scheduler
    class_weights = get_class_weights(train_loader.labels)
    criterion = MultiTaskLoss(class_weights, config.cls_weight).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay,
                            fused=device.type == 'cuda')
    steps = len(train_loader)
    scheduler = get_scheduler(optimizer, config.warmup_epochs * steps, config.epochs * steps)

    log_setup(config, device, model, train_df, val_df, class_weights)

    early_stopping = EarlyStopping(config.patience)
    best_metrics = None
    history = []
    start_epoch = 1

    # Continue a stopped training
    if resume:
        checkpoint = load_checkpoint(last_path, device)

        for name, value in vars(config).items():
            if checkpoint['config'].get(name) != value:
                raise ValueError(f"Can not resume, setting '{name}' was changed")

        model.load_state_dict(checkpoint['model_state_dict'])
        average_model.load_state_dict(checkpoint['average_model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        early_stopping.best_score = checkpoint['best_score']
        early_stopping.counter = checkpoint['counter']
        early_stopping.early_stop = checkpoint['early_stop']
        best_metrics = checkpoint['best_metrics']
        history = checkpoint['history']
        start_epoch = checkpoint['epoch'] + 1
        logger.info(f"Continue from epoch {start_epoch}")

        # Random states
        train_loader.generator.set_state(checkpoint['loader_random'].cpu())
        torch.set_rng_state(checkpoint['cpu_random'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state(checkpoint['gpu_random'].cpu())

    for epoch in range(start_epoch, config.epochs + 1):
        if early_stopping.early_stop:
            logger.info("Early stopping triggered!")
            break

        start_time = time.time()
        learning_rate = optimizer.param_groups[0]['lr']

        # Train and validate
        try:
            train_results = train_one_epoch(model, average_model, train_loader, criterion,
                                            optimizer, scheduler, config.amp)
            if not math.isfinite(train_results['loss']):
                raise FloatingPointError(f"Loss is {train_results['loss']} in epoch {epoch}. Try a smaller --lr.")
            refresh_batchnorm(average_model, batchnorm_loader, config.amp)
            results, val_losses = predict_all(average_model.module, val_loader, config.amp, criterion)
        except torch.OutOfMemoryError:
            raise RuntimeError(f"GPU memory is full. Try --batch_size {config.batch_size // 2}")

        metrics = calculate_metrics(results)
        score = get_score(metrics)
        epoch_time = time.time() - start_time

        # Save the best model
        is_best = early_stopping(score)
        if is_best:
            best_metrics = metrics
            save_checkpoint(best_path, {
                'epoch': epoch,
                'model_state_dict': average_model.module.state_dict(),
                'image_size': config.image_size,
                'fold': config.fold,
                'metrics': metrics
            })

        # Save metrics to file
        row = {'epoch': epoch, 'score': score, 'lr': learning_rate, 'seconds': epoch_time}
        for name in LOSS_NAMES:
            row[f'train_{name}'] = train_results[name]
            row[f'val_{name}'] = val_losses[name]
        row['train_accuracy'] = train_results['accuracy']
        row['val_accuracy'] = metrics['accuracy']
        for name, value in metrics.items():
            if name not in ['confusion', 'accuracy']:
                row[name] = value
        history.append(row)
        pd.DataFrame(history).to_csv(log_path, index=False)

        # Save everything needed to resume
        save_checkpoint(last_path, {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'average_model_state_dict': average_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_score': early_stopping.best_score,
            'counter': early_stopping.counter,
            'early_stop': early_stopping.early_stop,
            'best_metrics': best_metrics,
            'history': history,
            'config': vars(config),
            'loader_random': train_loader.generator.get_state(),
            'cpu_random': torch.get_rng_state(),
            'gpu_random': torch.cuda.get_rng_state() if device.type == 'cuda' else None
        })

        log_epoch(row, metrics, config.epochs, early_stopping, is_best, device)

    plot_training_curves(log_path, os.path.join(save_path, 'curves.png'))

    # Summary
    best_epoch = max(history, key=lambda row: row['score'])['epoch']
    total_time = sum(row['seconds'] for row in history) / 60
    logger.info(f"Training finished in {total_time:.1f} minutes, best epoch: {best_epoch}")

    return best_metrics
