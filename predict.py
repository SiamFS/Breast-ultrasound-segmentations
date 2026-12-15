# %% 1. Import and settings
import os
from glob import glob

import cv2

from config import get_config, get_parser
from data.prepare import save_image
from utils.checkpoint import find_model
from utils.predictor import Predictor, draw_lesion, read_image
from utils.trainer import get_device

parser = get_parser('Predict new images')
parser.add_argument('--images', type=str, default='test_images', help='Image file or folder')
parser.add_argument('--output_dir', type=str, default='runs/predictions', help='Folder for the results')
config = get_config(parser)

# %% 2. Load the model
model_path = os.path.join('runs', config.run_name, 'best_model.pth')
predictor = Predictor(find_model(model_path, config.model_repo, config.model_version), get_device(config.device))

# %% 3. Predict all images
if os.path.isdir(config.images):
    image_files = sorted(glob(os.path.join(config.images, '*.*')))
else:
    image_files = [config.images]
os.makedirs(config.output_dir, exist_ok=True)

for path in image_files:
    file_name = os.path.basename(path)

    # Skip files that are not usable
    try:
        result = predictor.predict(read_image(path))
    except (ValueError, OSError) as e:
        print(f"{file_name}: skipped, {e}")
        continue

    # Save the image with the lesion
    overlay = draw_lesion(result['gray_image'], result['mask'])
    output_path = os.path.join(config.output_dir, os.path.splitext(file_name)[0] + '_prediction.png')
    save_image(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    # Print the result
    print(f"\n{file_name}: {'uncertain' if result['uncertain'] else result['class']}")
    for class_name, prob in result['probabilities'].items():
        print(f"  {class_name}: {prob:.4f}")
    print(f"  Mask Coverage: {result['mask_coverage']:.2f}%")
    for warning in result['warnings']:
        print(f"  Warning: {warning}")

print(f"\nPredictions saved to {config.output_dir}")
