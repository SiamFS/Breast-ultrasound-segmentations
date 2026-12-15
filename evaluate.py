# %% 1. Import and settings
import os

import pandas as pd

from config import get_config, get_parser
from data.split import get_fold
from utils.evaluator import evaluate_model
from utils.logger import logger, setup_logger

parser = get_parser('Evaluate a trained model')
parser.add_argument('--split', type=str, default='val', choices=['val', 'test'],
                    help='Use test only once, after all choices are final')
config = get_config(parser)
setup_logger(f'evaluate_{config.split}_{config.run_name}')

# %% 2. Evaluate the model
df = pd.read_csv(config.splits_file)
if config.split == 'test':
    df = df[df['split'] == 'test']
else:
    df = get_fold(df, config.fold)[1]

model_path = os.path.join('runs', config.run_name, 'best_model.pth')
save_path = os.path.join('results', config.split)
metrics, intervals = evaluate_model(config, model_path, df, save_path)

# %% 3. Show the results
logger.info(f"EVALUATION RESULTS ({config.split}, {len(df)} images)")
for name, (low, high) in intervals.items():
    logger.info(f"{name}: {metrics[name]:.4f} (95% CI: {low:.4f} - {high:.4f})")
logger.info(f"confusion matrix: {metrics['confusion']}")
logger.info(f"Results saved to {save_path}")
