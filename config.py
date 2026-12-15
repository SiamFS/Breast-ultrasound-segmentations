"""
All settings of the project

Change a value here, or only for one run in the terminal: python train.py --epochs 100
"""
import argparse
import sys

# ------------------- DATA -------------------

DATASET_PATH = 'Dataset_BUSI_with_GT'                     # Original dataset
PROCESSED_DIR = 'Dataset_BUSI_with_GT/processed'          # Resized images
SPLITS_FILE = 'data/splits.csv'                           # Train, validation and test split
PUBLISHED_DUPLICATES = 'data/published_duplicates.csv'    # Known copies of the same scan
PUBLISHED_EXCLUSIONS = 'data/published_exclusions.csv'    # Armpit and biopsy needle images to remove
IMAGE_SIZE = 256                                          # Run prepare_data.py again after a change
SPLIT_SEED = 42                                           # Decides the test images, do not change it

# ------------------- PUBLISHED MODEL -------------------

MODEL_REPO = 'SiamFS/breast-ultrasound-segmentation'      # Hugging Face, used if runs/final has no model
MODEL_VERSION = 'v1'                                      # Change it after huggingface/upload_model.py

# ------------------- TRAINING -------------------

RUN_NAME = 'final'        # Name of the training, saved in runs/<run_name>
EPOCHS = 100              # Number of epochs
PATIENCE = 30             # Stop after this many epochs without a better score, same as EPOCHS means off
BATCH_SIZE = 16           # Images in one batch
LR = 0.001                # Learning rate
WEIGHT_DECAY = 0.01       # Keeps the weights small
WARMUP_EPOCHS = 3         # Epochs to slowly increase the learning rate
CLS_WEIGHT = 0.5          # Weight of the classification loss
EMA_DECAY = 0.99          # Averaging of the model weights
FOLD = 0                  # Validation fold, 0 to 4, cross_validate.py uses all
SEED = 42                 # Random seed of the training

# ------------------- AUGMENTATION -------------------

AUGMENT = True            # Use data augmentation, the two below need it
STRONG_AUGMENT = True     # More zoom and contrast, with blur and low resolution
STRETCH = 0.0             # Random change of width and height, for example 0.2

# ------------------- GPU -------------------

DEVICE = 'auto'           # 'auto', 'cuda' or 'cpu'
AMP = True                # Mixed precision, faster on the GPU

# ------------------- READ THE SETTINGS -------------------

def str_to_bool(value):
    """Convert 'true' or 'false' text to a boolean"""
    if value.lower() in ['true', 'yes', '1']:
        return True
    if value.lower() in ['false', 'no', '0']:
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got '{value}'")


def str_to_number(value):
    """Convert text to a number, 60 stays a whole number"""
    try:
        return int(value)
    except ValueError:
        return float(value)


def get_parser(description=None):
    """Make a terminal option for every variable above, EPOCHS becomes --epochs"""
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)

    for name, value in globals().items():
        if name.isupper():
            if isinstance(value, bool):
                value_type = str_to_bool
            elif isinstance(value, (int, float)):
                value_type = str_to_number
            else:
                value_type = str
            parser.add_argument(f'--{name.lower()}', type=value_type, default=value, help=f'default: {value}')

    return parser


def check_config(config):
    """Stop if a setting has a wrong value"""
    # True or False, without quotes
    for name in ['augment', 'strong_augment', 'amp']:
        if not isinstance(getattr(config, name), bool):
            raise ValueError(f"{name.upper()} must be True or False, without quotes")

    # Whole numbers
    for name in ['image_size', 'epochs', 'patience', 'batch_size', 'warmup_epochs', 'fold', 'seed', 'split_seed']:
        if not isinstance(getattr(config, name), int):
            raise ValueError(f"{name.upper()} must be a whole number")

    # Allowed values
    if config.image_size < 16 or config.image_size % 16 != 0:
        raise ValueError("IMAGE_SIZE must be a multiple of 16")
    if config.epochs < 1:
        raise ValueError("EPOCHS must be at least 1")
    if config.patience < 1:
        raise ValueError("PATIENCE must be at least 1, use the same value as EPOCHS to turn it off")
    if config.batch_size < 2:
        raise ValueError("BATCH_SIZE must be at least 2")
    if not 0 <= config.warmup_epochs <= config.epochs:
        raise ValueError("WARMUP_EPOCHS must be 0 to EPOCHS")
    if config.lr <= 0:
        raise ValueError("LR must be more than 0")
    if config.weight_decay < 0:
        raise ValueError("WEIGHT_DECAY can not be negative")
    if config.cls_weight < 0:
        raise ValueError("CLS_WEIGHT can not be negative")
    if not 0 <= config.ema_decay < 1:
        raise ValueError("EMA_DECAY must be from 0 to less than 1")
    if not 0 <= config.fold <= 4:
        raise ValueError("FOLD must be 0 to 4")
    if not 0 <= config.stretch <= 0.5:
        raise ValueError("STRETCH must be 0 to 0.5")
    if not config.augment and (config.strong_augment or config.stretch > 0):
        raise ValueError("STRONG_AUGMENT and STRETCH need AUGMENT = True")
    if config.device not in ['auto', 'cuda', 'cpu']:
        raise ValueError("DEVICE must be 'auto', 'cuda' or 'cpu'")


def get_config(parser=None, arguments=None):
    """Read the settings, notebook cells use the values above"""
    if parser is None:
        parser = get_parser()

    # Notebook cells have no command line
    if arguments is None and 'ipykernel' in sys.modules:
        arguments = []

    config = parser.parse_args(arguments)
    check_config(config)
    return config
