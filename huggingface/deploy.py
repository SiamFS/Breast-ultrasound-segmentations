"""
Update the live app on Hugging Face

GitHub Actions runs this after a merge into main, if all tests pass.
Only build the folder, without an upload: python huggingface/deploy.py --build
"""
import os
import shutil
import sys
import time
from glob import glob

from gradio_client import Client, handle_file
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

SPACE = 'SiamFS/breast-ultrasound-segmentation'
FOLDER = 'space'
SAMPLE = 'test_images/benign_75.png'
SAMPLE_RESULT = 'Looks harmless (benign)'
MAX_MINUTES = 20
HARDWARE = 'zero-a10g'  # ZeroGPU, a free account can have 2 of these apps

# ZeroGPU needs one GPU function to start.
# The model runs on the CPU, so this function is never called
GPU_CODE = '''import spaces


@spaces.GPU(duration=1)
def gpu_not_used():
    pass


'''

# ------------------- BUILD -------------------

def make_folder(folder=FOLDER):
    """Put everything the live app needs in one folder"""
    shutil.rmtree(folder, ignore_errors=True)

    files = ['app.css', 'app.js', 'config.py', 'results/test/metrics.json']
    for pattern in ['data/*.py', 'models/*.py', 'utils/*.py', 'test_images/*.png']:
        files += glob(pattern)
    for file in files:
        os.makedirs(os.path.join(folder, os.path.dirname(file)), exist_ok=True)
        shutil.copy(file, os.path.join(folder, file))

    for file in ['README.md', 'requirements.txt']:
        shutil.copy(os.path.join('huggingface', file), folder)

    with open('app.py', encoding='utf-8') as f:
        code = f.read()
    with open(os.path.join(folder, 'app.py'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(GPU_CODE + code)

# ------------------- CHECK -------------------

def wait_until_running(api, version, seconds=10):
    """Wait until the new version runs, stop if it can not start"""
    restarted = False

    for _ in range(int(MAX_MINUTES * 60 / seconds)):
        try:
            runtime = api.get_space_runtime(SPACE)
        except HfHubHTTPError as e:
            print(f"No answer from Hugging Face, trying again: {e}")
            time.sleep(seconds)
            continue

        # The state can still belong to the old version
        is_new = runtime.raw.get('sha', version) == version
        print(f"{runtime.stage} ({'new' if is_new else 'old'} version)", flush=True)

        if runtime.stage == 'RUNNING' and is_new:
            return
        if 'ERROR' in runtime.stage and is_new:
            sys.exit("The live app did not start, see the logs on Hugging Face")
        if runtime.stage == 'PAUSED':
            sys.exit("The live app is paused, start it again on Hugging Face")
        # A free app sleeps if nobody uses it
        if runtime.stage == 'SLEEPING' and not restarted:
            api.restart_space(SPACE)
            restarted = True
        time.sleep(seconds)

    sys.exit(f"The live app did not start in {MAX_MINUTES} minutes")


def check_app(address):
    """Send one sample scan to a running app and check the result"""
    overlay, text = Client(address, verbose=False).predict(handle_file(SAMPLE), api_name='/analyze')
    if not overlay or SAMPLE_RESULT not in text:
        sys.exit(f"The app gives a wrong result for {SAMPLE}: {text}")
    print(f"{SAMPLE}: {SAMPLE_RESULT}")

# ------------------- DEPLOY -------------------

def deploy():
    """Upload the app, then check that it works"""
    token = os.environ.get('HF_TOKEN')
    if os.environ.get('GITHUB_ACTIONS') and not token:
        sys.exit("The secret HF_TOKEN is missing. Add it in GitHub: Settings, Secrets and variables, Actions")

    make_folder()
    api = HfApi(token=token)
    if not api.repo_exists(SPACE, repo_type='space'):
        api.create_repo(SPACE, repo_type='space', space_sdk='gradio', space_hardware=HARDWARE)
    # Files that are not in the project any more are deleted
    api.upload_folder(folder_path=FOLDER, repo_id=SPACE, repo_type='space', delete_patterns='*',
                      commit_message='Update from GitHub')

    wait_until_running(api, api.space_info(SPACE).sha)
    check_app(SPACE)
    print(f"The live app is updated: https://huggingface.co/spaces/{SPACE}")


if __name__ == '__main__':
    if '--build' in sys.argv:
        make_folder()
    else:
        deploy()
