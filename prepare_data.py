# %% 1. Import and settings
import pandas as pd

from config import get_config
from data.prepare import prepare_dataset

config = get_config()

# %% 2. Resize all images and create the split
print("Preparing dataset, finding duplicates takes about 2 minutes...")
df = prepare_dataset(config.dataset_path, config.processed_dir, config.splits_file,
                     config.image_size, config.split_seed, config.published_duplicates,
                     config.published_exclusions)

# %% 3. Show the split
print(pd.crosstab(df['split'], df['label'], margins=True))
print(f"\nRemoved images: {df[df['split'] == 'excluded']['reason'].value_counts().to_dict()}")
print(f"Split saved to {config.splits_file}")
