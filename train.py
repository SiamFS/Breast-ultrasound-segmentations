# %% 1. Import and settings
import os

import pandas as pd

from config import get_config, get_parser, str_to_bool
from data.split import get_fold
from utils.logger import logger, setup_logger
from utils.scan_check import add_scan_check
from utils.trainer import train_model

parser = get_parser('Train the multi-task U-Net')
parser.add_argument('--resume', type=str_to_bool, default=False, help='Continue a stopped training')
config = get_config(parser)

resume = config.resume
del config.resume

setup_logger(f'train_{config.run_name}')

# %% 2. Load the split
df = pd.read_csv(config.splits_file)
train_df, val_df = get_fold(df, config.fold)

# %% 3. Train the model
save_path = os.path.join('runs', config.run_name)
metrics = train_model(config, train_df, val_df, save_path, resume)

# %% 4. Save the limits for unknown images
check = add_scan_check(config, os.path.join(save_path, 'best_model.pth'), train_df, val_df)
logger.info(f"Distance limit: {check['limit']:.3f}, confidence limit: {check['min_confidence']:.3f}")

# %% 5. Show the best validation results
logger.info("BEST VALIDATION RESULTS")
for name, value in metrics.items():
    logger.info(f"{name}: {value}")
logger.info(f"Model and curves saved to {save_path}")
