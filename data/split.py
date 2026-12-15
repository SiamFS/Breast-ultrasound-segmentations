import cv2
import numpy as np
import pandas as pd

from data.duplicates import add_published_duplicates, find_same_scans, make_groups
from data.preprocess import CLASSES, find_samples, load_gray_image

TEST_SIZE = 0.15
NUM_FOLDS = 5


def has_color_marks(path):
    """Check if someone drew colored marks on the image"""
    data = np.fromfile(str(path), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR).astype(int)

    # Gray pixels have the same value in all channels
    difference = image.max(axis=2) - image.min(axis=2)
    return bool((difference > 25).mean() > 0.0005)


def split_dataset(dataset_path, seed=42, published_duplicates=None, published_exclusions=None):
    """
    Split the dataset and keep all copies of a scan together

    Args:
        dataset_path: Path to the dataset
        seed: Random seed
        published_duplicates: CSV file with known duplicates
        published_exclusions: CSV file with images that are not normal breast scans

    Returns:
        DataFrame with one row for each image
    """
    # Load all images
    samples = find_samples(dataset_path)
    images = [load_gray_image(sample.image_path) for sample in samples]

    df = pd.DataFrame({
        'name': [sample.name for sample in samples],
        'label': [sample.label for sample in samples],
        'color_marks': [has_color_marks(sample.image_path) for sample in samples]
    })

    # Find copies of the same scan
    same_scan = find_same_scans(images)
    if published_duplicates:
        same_scan = add_published_duplicates(same_scan, df['name'], published_duplicates)
    df['group'] = make_groups(same_scan)

    df['split'] = ''
    df['fold'] = -1
    df['reason'] = ''

    # Remove groups where the copies have different labels
    labels_in_group = df.groupby('group')['label'].transform('nunique')
    df.loc[labels_in_group > 1, 'split'] = 'excluded'
    df.loc[labels_in_group > 1, 'reason'] = 'label_conflict'

    # Remove exact copies, keep the first one
    df['pixels'] = [str(image.shape) + str(hash(image.tobytes())) for image in images]
    exact_copy = df.duplicated('pixels') & (df['split'] == '')
    df.loc[exact_copy, 'split'] = 'excluded'
    df.loc[exact_copy, 'reason'] = 'exact_copy'
    df = df.drop(columns='pixels')

    random = np.random.default_rng(seed)

    # Split each class separately
    for class_name in CLASSES:
        class_df = df[(df['split'] == '') & (df['label'] == class_name)]
        group_sizes = class_df.groupby('group').size()
        group_sizes = group_sizes.iloc[random.permutation(len(group_sizes))]

        test_target = round(len(class_df) * TEST_SIZE)
        test_count = 0
        fold_counts = [0] * NUM_FOLDS

        for group, size in group_sizes.items():
            rows = class_df.index[class_df['group'] == group]

            # Fill the test set first
            if test_count + size <= test_target:
                df.loc[rows, 'split'] = 'test'
                test_count += size
                continue

            # Then add to the smallest fold, fold 0 is the validation set
            fold = fold_counts.index(min(fold_counts))
            fold_counts[fold] += size
            df.loc[rows, 'fold'] = fold
            df.loc[rows, 'split'] = 'val' if fold == 0 else 'train'

    # Remove armpit and biopsy needle images, all other images keep their split
    if published_exclusions:
        table = pd.read_csv(published_exclusions)
        reasons = df['name'].map(dict(zip(table['name'], table['reason'])))
        remove = reasons.notna() & (df['split'] != 'excluded')
        df.loc[remove, 'split'] = 'excluded'
        df.loc[remove, 'fold'] = -1
        df.loc[remove, 'reason'] = reasons[remove]

    return df


def get_fold(df, fold):
    """
    Get training and validation images for one fold

    Args:
        df: Split table
        fold: Number of the validation fold

    Returns:
        Training rows and validation rows, test images are never included
    """
    df = df[df['split'].isin(['train', 'val'])]

    if fold not in df['fold'].values:
        raise ValueError(f"fold {fold} does not exist")

    return df[df['fold'] != fold], df[df['fold'] == fold]
