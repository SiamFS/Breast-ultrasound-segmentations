import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

# Same color for a class in every plot, also safe for color blind people
CLASS_COLORS = {'normal': '#00b894', 'benign': '#257de0', 'malignant': '#f47230'}

# ------------------- TRAINING -------------------

def plot_training_curves(log_path, save_path):
    """Plot training and validation curves"""
    log = pd.read_csv(log_path)
    best_epoch = log.loc[log['score'].idxmax(), 'epoch']

    plots = {
        'Loss': ['train_loss', 'val_loss'],
        'Accuracy': ['train_accuracy', 'val_accuracy'],
        'Validation Segmentation': ['lesion_dice', 'lesion_iou'],
        'Validation Classification': ['macro_f1', 'malignant_recall', 'malignant_auc'],
        'Learning Rate': ['lr']
    }

    plt.figure(figsize=(22, 4))

    for i, (title, columns) in enumerate(plots.items()):
        plt.subplot(1, len(plots), i + 1)
        for column in columns:
            plt.plot(log['epoch'], log[column], label=column)

        # Mark the saved epoch
        plt.axvline(best_epoch, color='gray', linestyle='--', label='saved epoch')
        plt.title(title)
        plt.xlabel('Epoch')
        plt.legend()
        plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_folds(summary, save_path):
    """Plot the results of all cross-validation folds"""
    names = ['lesion_dice', 'lesion_iou', 'accuracy', 'macro_f1', 'malignant_recall', 'malignant_auc']

    plt.figure(figsize=(9, 5))

    for i, name in enumerate(names):
        # One dot for each fold and a line for the average
        plt.scatter([i] * len(summary), summary[name], s=45, color='#257de0', alpha=0.6,
                    label='one fold' if i == 0 else None)
        plt.hlines(summary[name].mean(), i - 0.25, i + 0.25, color='black',
                   label='average' if i == 0 else None)
        plt.text(i + 0.3, summary[name].mean(), f'{summary[name].mean():.2f}', va='center')

    plt.xticks(range(len(names)), [name.replace('_', ' ') for name in names])
    plt.xlim(-0.5, len(names) - 0.2)
    plt.title('Cross-Validation, Best Epoch of Each Fold')
    plt.legend(loc='lower right')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()

# ------------------- CLASSIFICATION -------------------

def plot_confusion_matrix(confusion, class_names, save_path):
    """Plot the confusion matrix, color and percent are the share of each true class"""
    confusion = np.array(confusion)
    percent = 100 * confusion / confusion.sum(axis=1, keepdims=True).clip(min=1)
    text = [[f'{count}\n{p:.0f}%' for count, p in zip(*row)] for row in zip(confusion, percent)]

    plt.figure(figsize=(6, 5))
    sns.heatmap(percent, annot=text, fmt='', cmap='Blues', vmin=0, vmax=100,
                cbar_kws={'label': '% of the true class'},
                xticklabels=class_names,
                yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()


def plot_roc_curves(table, save_path):
    """Plot ROC and precision-recall curves, each class against the other two"""
    plt.figure(figsize=(12, 5))

    # Real curves have steps, one step for each image
    for class_name, color in CLASS_COLORS.items():
        is_class = table['label'] == class_name
        prob = table[f'prob_{class_name}']

        # A curve needs images of this class and of the others
        if not is_class.any() or is_class.all():
            continue

        plt.subplot(1, 2, 1)
        false_positive, true_positive, _ = roc_curve(is_class, prob)
        plt.plot(false_positive, true_positive, color=color, lw=2,
                 label=f'{class_name} (AUC {roc_auc_score(is_class, prob):.3f})')

        plt.subplot(1, 2, 2)
        precision, recall, _ = precision_recall_curve(is_class, prob)
        plt.plot(recall, precision, color=color, lw=2, drawstyle='steps-post',
                 label=f'{class_name} (AP {average_precision_score(is_class, prob):.3f})')

    plt.subplot(1, 2, 1)
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label='random guess')
    plt.title('ROC Curves')
    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate (recall)')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.title('Precision-Recall Curves')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.ylim(0, 1.03)
    plt.legend(loc='lower center')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()


def calibration_groups(confidence, correct, num_groups=5):
    """Sort images by confidence, make equal groups and compare with the real accuracy"""
    order = np.argsort(confidence)
    groups = [index for index in np.array_split(order, num_groups) if len(index) > 0]

    return pd.DataFrame({'confidence': [confidence[index].mean() for index in groups],
                         'accuracy': [correct[index].mean() for index in groups],
                         'images': [len(index) for index in groups]})


def plot_calibration(table, save_path):
    """Plot if the confidence of the model can be trusted"""
    confidence = table[[f'prob_{name}' for name in CLASS_COLORS]].max(axis=1).to_numpy()
    correct = (table['label'] == table['prediction']).to_numpy()
    groups = calibration_groups(confidence, correct)

    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label='perfect')
    plt.plot(groups['confidence'], groups['accuracy'], color='#257de0', lw=2, marker='o', ms=8, label='model')
    plt.xlabel('Confidence of the model')
    plt.ylabel('Real accuracy')
    plt.title(f"Calibration, about {groups['images'].max()} images per dot")
    plt.xlim(0.3, 1.03)
    plt.ylim(0, 1.05)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()

# ------------------- SEGMENTATION -------------------

def plot_dice(table, save_path):
    """Plot Dice of each lesion, by class and by lesion size"""
    plt.figure(figsize=(12, 5))

    for class_name in ['benign', 'malignant']:
        rows = table[table['label'] == class_name]
        if len(rows) == 0:
            continue
        label = f"{class_name} (average {rows['dice'].mean():.2f})"

        plt.subplot(1, 2, 1)
        plt.hist(rows['dice'], bins=np.linspace(0, 1, 11), histtype='step', lw=2,
                 color=CLASS_COLORS[class_name], label=label)

        plt.subplot(1, 2, 2)
        plt.scatter(100 * rows['true_area'], rows['dice'], s=35, alpha=0.7,
                    color=CLASS_COLORS[class_name], label=class_name)

    plt.subplot(1, 2, 1)
    plt.title('Dice of Each Lesion')
    plt.xlabel('Dice')
    plt.ylabel('Number of images')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.title('Dice and Lesion Size')
    plt.xlabel('Lesion size (% of the image)')
    plt.ylabel('Dice')
    plt.ylim(-0.03, 1.03)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()


def plot_examples(images, masks, predictions, titles, save_path, title):
    """Plot images with the outline of the ground truth mask and the predicted mask"""
    columns = 3
    rows = int(np.ceil(len(images) / columns))
    figure = plt.figure(figsize=(4 * columns, 4.6 * rows + 0.8), layout='constrained')

    for i in range(len(images)):
        plt.subplot(rows, columns, i + 1)
        plt.imshow(images[i], cmap='gray', vmin=0, vmax=255)

        # An empty mask has no outline
        if masks[i].any():
            plt.contour(masks[i], levels=[0.5], colors='#00b894', linewidths=2)
        if predictions[i].any():
            plt.contour(predictions[i], levels=[0.5], colors='#f47230', linewidths=2, linestyles='--')
        plt.title(titles[i], fontsize=10)
        plt.axis('off')

    lines = [plt.Line2D([], [], color='#00b894', lw=2, label='ground truth mask'),
             plt.Line2D([], [], color='#f47230', lw=2, linestyle='--', label='predicted mask')]
    figure.legend(handles=lines, loc='outside lower center', ncol=2)
    plt.suptitle(title, fontsize=14)
    plt.savefig(save_path, dpi=130)
    plt.close()
