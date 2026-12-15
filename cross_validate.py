# %% 1. Import and settings
import os

import pandas as pd

from config import get_config
from data.split import NUM_FOLDS, get_fold
from utils.logger import logger, setup_logger
from utils.plots import plot_folds
from utils.trainer import get_score, train_model

config = get_config()
setup_logger(f'cross_validation_{config.run_name}')
df = pd.read_csv(config.splits_file)
save_path = os.path.join('runs', 'cross_validation', config.run_name)

# %% 2. Train one model for each fold
results = []

for fold in range(NUM_FOLDS):
    logger.info(f"Fold {fold + 1}/{NUM_FOLDS}")
    config.fold = fold
    fold_path = os.path.join(save_path, f'fold_{fold}')

    train_df, val_df = get_fold(df, fold)
    metrics = train_model(config, train_df, val_df, fold_path)

    # Large file, only needed to resume
    os.remove(os.path.join(fold_path, 'last_checkpoint.pth'))

    # Score of the saved epoch and of the last epoch
    log = pd.read_csv(os.path.join(fold_path, 'log.csv'))
    row = {'fold': fold, 'score': get_score(metrics), 'last_epoch_score': log['score'].iloc[-1]}
    for name, value in metrics.items():
        if name != 'confusion':
            row[name] = value
    results.append(row)

# %% 3. Average of all folds
summary = pd.DataFrame(results).set_index('fold')
plot_folds(summary, os.path.join(save_path, 'folds.png'))
mean = summary.mean()
std = summary.std()
summary.loc['mean'] = mean
summary.loc['std'] = std

summary.to_csv(os.path.join(save_path, 'summary.csv'))
logger.info(f"CROSS VALIDATION RESULTS\n{summary.round(3).T.to_string()}")
