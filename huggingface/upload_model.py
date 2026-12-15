"""
Upload a new trained model to Hugging Face, run it on the PC after training

1. python huggingface/upload_model.py v2
2. Change MODEL_VERSION in config.py to 'v2' and merge it into main
"""
import os
import sys

from huggingface_hub import HfApi

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_REPO
from utils.predictor import Predictor

MODEL_PATH = 'runs/final/best_model.pth'


def upload_model(api, version):
    """Upload the model with a version name, an old version is never replaced"""
    # Stop if the model is missing or broken
    Predictor(MODEL_PATH)

    api.create_repo(MODEL_REPO, repo_type='model', exist_ok=True)
    if version in [tag.name for tag in api.list_repo_refs(MODEL_REPO).tags]:
        sys.exit(f"{version} already exists, use a new version name")

    api.upload_file(path_or_fileobj=MODEL_PATH, path_in_repo='best_model.pth', repo_id=MODEL_REPO,
                    commit_message=f'Model {version}')
    api.upload_file(path_or_fileobj='huggingface/MODEL_CARD.md', path_in_repo='README.md', repo_id=MODEL_REPO,
                    commit_message=f'Model card {version}')
    api.create_tag(MODEL_REPO, tag=version)
    print(f"Uploaded {version}, now set MODEL_VERSION = '{version}' in config.py")


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit("Give a version name: python huggingface/upload_model.py v2")
    upload_model(HfApi(), sys.argv[1])
