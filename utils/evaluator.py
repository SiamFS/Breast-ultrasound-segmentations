import json
import os
import shutil

import torch

from data.preprocess import CLASSES
from utils.checkpoint import load_model
from utils.metrics import calculate_metrics, confidence_intervals
from utils.plots import (plot_calibration, plot_confusion_matrix, plot_dice, plot_examples,
                         plot_roc_curves)
from utils.trainer import get_device, get_loader, mixed_precision, predict_all


def pick_examples(table):
    """Row numbers of the best, middle and worst Dice for benign and malignant"""
    examples = []
    for class_name in ['benign', 'malignant']:
        dice = table['dice'].reset_index(drop=True)[(table['label'] == class_name).to_numpy()]
        rows = dice.sort_values(ascending=False).index.tolist()
        for row in [rows[0], rows[len(rows) // 2], rows[-1]] if rows else []:
            if row not in examples:
                examples.append(row)
    return examples


@torch.inference_mode()
def save_examples(model, loader, table, rows, save_path, title, amp):
    """Predict the masks of some images again and plot them"""
    images = loader.images[rows]
    with mixed_precision(loader.device, amp):
        outputs, _ = model(images.float() / 255.0)

    titles = [f"{row['name']}, Dice {row['dice']:.2f}\ntrue: {row['label']}, predicted: {row['prediction']}"
              for _, row in table.iloc[rows].iterrows()]
    plot_examples(images[:, 0].cpu().numpy(), loader.masks[rows][:, 0].cpu().numpy(),
                  (outputs[:, 0] > 0).cpu().numpy(), titles, save_path, title)


def save_plots(config, model, loader, table, metrics, model_path, save_path):
    """Save all evaluation plots"""
    plot_confusion_matrix(metrics['confusion'], CLASSES, os.path.join(save_path, 'confusion_matrix.png'))
    plot_roc_curves(table, os.path.join(save_path, 'roc_curves.png'))
    plot_calibration(table, os.path.join(save_path, 'calibration.png'))

    # Lesions
    examples = pick_examples(table)
    if examples:
        plot_dice(table, os.path.join(save_path, 'dice.png'))
        save_examples(model, loader, table, examples, os.path.join(save_path, 'examples.png'),
                      'Best, Middle and Worst Dice', config.amp)

    # Malignant lesions with a wrong class, remove the plot of an older evaluation
    missed_path = os.path.join(save_path, 'missed_malignant.png')
    if os.path.exists(missed_path):
        os.remove(missed_path)
    missed = ((table['label'] == 'malignant') & (table['prediction'] != 'malignant')).to_numpy().nonzero()[0].tolist()
    if missed:
        save_examples(model, loader, table, missed, missed_path, 'Malignant Lesions with a Wrong Class', config.amp)

    # Training curves of the same model
    curves_path = os.path.join(os.path.dirname(model_path), 'curves.png')
    if os.path.exists(curves_path):
        shutil.copy(curves_path, os.path.join(save_path, 'training_curves.png'))


def evaluate_model(config, model_path, df, save_path):
    """
    Evaluate a trained model and save all results

    Args:
        config: All settings
        model_path: Path to best_model.pth
        df: Rows of the split table
        save_path: Folder for the results

    Returns:
        Metrics and confidence intervals
    """
    os.makedirs(save_path, exist_ok=True)

    # Load model and predict
    device = get_device(config.device)
    model, checkpoint = load_model(model_path, device)

    # The model must not know these images
    if ((df['split'] != 'test') & (df['fold'] != checkpoint['fold'])).any():
        raise ValueError(f"The model was trained on some of these images. Use --fold {checkpoint['fold']}.")

    loader = get_loader(config, df, device)
    results, _ = predict_all(model, loader, config.amp)

    # Calculate metrics
    metrics = calculate_metrics(results)
    intervals = confidence_intervals(results, df['group'].to_numpy())

    # Save metrics
    with open(os.path.join(save_path, 'metrics.json'), 'w') as f:
        json.dump({'epoch': checkpoint['epoch'], 'images': len(df),
                   'metrics': metrics, 'confidence_intervals': intervals}, f, indent=2)

    # Save results of each image
    table = df[['name', 'label', 'group', 'color_marks']].copy()
    table['prediction'] = [CLASSES[i] for i in results['prob'].argmax(axis=1)]
    for i, class_name in enumerate(CLASSES):
        table[f'prob_{class_name}'] = results['prob'][:, i]
    table['iou'] = results['iou']
    table['dice'] = results['dice']
    table['pred_area'] = results['pred_area']
    table['true_area'] = results['true_area']
    table.to_csv(os.path.join(save_path, 'predictions.csv'), index=False, lineterminator='\n')

    # Save plots
    save_plots(config, model, loader, table, metrics, model_path, save_path)

    return metrics, intervals
