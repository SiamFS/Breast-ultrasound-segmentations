import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

NORMAL = 0
BENIGN = 1
MALIGNANT = 2

# ------------------- SEGMENTATION METRICS -------------------

def iou_and_dice(predictions, masks):
    """
    Calculate IoU and Dice for each image

    Args:
        predictions: Predicted masks with values 0 and 1 (B, 1, H, W)
        masks: Ground truth masks with values 0 and 1 (B, 1, H, W)

    Returns:
        IoU and Dice, one value for each image
    """
    intersection = (predictions * masks).sum(dim=(1, 2, 3))
    total = predictions.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
    union = total - intersection

    iou = intersection / union.clamp(min=1)
    dice = 2 * intersection / total.clamp(min=1)

    return iou, dice

# ------------------- ALL METRICS -------------------

def average(values):
    """Average as a normal Python number"""
    return float(np.mean(values)) if len(values) > 0 else float('nan')


def calculate_metrics(results):
    """
    Calculate segmentation and classification metrics

    Args:
        results: Dictionary with iou, dice, pred_area, label and prob for each image

    Returns:
        Dictionary with metrics
    """
    labels = results['label']
    probs = results['prob']
    predictions = probs.argmax(axis=1)

    has_lesion = labels != NORMAL
    is_malignant = labels == MALIGNANT

    metrics = {}

    # Only images with a lesion, an empty normal image is not a perfect score
    metrics['lesion_iou'] = average(results['iou'][has_lesion])
    metrics['lesion_dice'] = average(results['dice'][has_lesion])

    # Normal images where no lesion was predicted
    metrics['normal_clean_rate'] = average(results['pred_area'][~has_lesion] == 0)

    # Classification
    metrics['accuracy'] = average(predictions == labels)
    metrics['macro_f1'] = float(f1_score(labels, predictions, average='macro', labels=[0, 1, 2], zero_division=0))

    # How many malignant images were found
    metrics['malignant_recall'] = average(predictions[is_malignant] == MALIGNANT)
    metrics['malignant_specificity'] = average(predictions[~is_malignant] != MALIGNANT)

    # AUC needs both groups
    if is_malignant.any() and not is_malignant.all():
        metrics['malignant_auc'] = float(roc_auc_score(is_malignant, probs[:, MALIGNANT]))
    else:
        metrics['malignant_auc'] = float('nan')

    metrics['confusion'] = confusion_matrix(labels, predictions, labels=[0, 1, 2]).tolist()

    return metrics


def confidence_intervals(results, groups, rounds=2000, seed=0):
    """
    Calculate 95% confidence intervals with bootstrap

    Args:
        results: Same dictionary as calculate_metrics
        groups: Group number of each image, copies of a scan stay together
        rounds: Number of random samples
        seed: Random seed

    Returns:
        Dictionary with low and high value for each metric
    """
    random = np.random.default_rng(seed)
    members = [np.where(groups == group)[0] for group in np.unique(groups)]
    all_metrics = []

    for _ in range(rounds):
        # Pick random groups, the same group can be picked again
        picked = random.integers(len(members), size=len(members))
        index = np.concatenate([members[i] for i in picked])

        sample = {name: values[index] for name, values in results.items()}
        all_metrics.append(calculate_metrics(sample))

    intervals = {}
    for name in all_metrics[0]:
        if name != 'confusion':
            values = np.array([metrics[name] for metrics in all_metrics])

            # Ignore samples where the metric does not exist
            values = values[~np.isnan(values)]
            if len(values) == 0:
                values = np.array([np.nan])
            low, high = np.percentile(values, [2.5, 97.5])
            intervals[name] = [float(low), float(high)]

    return intervals
