import base64
import json
import os
from functools import lru_cache
from html import escape

import cv2
import gradio as gr

from gradio.processing_utils import save_bytes_to_cache
from gradio.utils import get_upload_folder
from safehttpx import get_sync  # installed with Gradio, refuses private addresses

from config import MODEL_REPO, MODEL_VERSION, RUN_NAME
from utils.checkpoint import find_model
from utils.predictor import Predictor, decode_image, draw_lesion, read_image

MODEL_PATH = os.environ.get('MODEL_PATH', f'runs/{RUN_NAME}/best_model.pth')
IMAGE_HEIGHT = 400
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
SCRIPT_FILE = 'app.js'
DELETE_IMAGES = (600, 3600)  # Every 10 minutes, delete images older than 1 hour

# ------------------- TEXT -------------------

HEADER = """<header>
<h1>Breast Tumor Detection in Ultrasound Images</h1>
<p>Upload an ultrasound image to detect a tumor. The model marks the tumor and classifies it as benign (harmless) or malignant (suspicious).</p>
<p class="notice"><strong>This is a research demo, not a medical device.</strong> It can miss a malignant tumor.
Do not use it for diagnosis, and do not upload images that identify a patient.</p>
</header>"""

HELP = """**What to upload:** one upright ultrasound image as PNG or JPG, not a photo of a screen.

**Please check it yourself:** other pictures are usually refused, but ultrasound of the armpit or another organ
can look similar and may still get a wrong result. Scans from other machines are often refused,
because the harmless or suspicious result was not reliable on them."""

# Simple word first, medical word in brackets
CLASS_NAMES = {
    'normal': 'Normal',
    'benign': 'Harmless (benign)',
    'malignant': 'Suspicious (malignant)'
}

ADVICE = {
    'normal': 'The model found no tumor. It can miss one, so this is not a diagnosis.',
    'benign': 'The model sees no signs of a malignant tumor. It can be wrong, so this is not a diagnosis.',
    'malignant': 'This is not proof of cancer. A doctor should check it, and only a biopsy can tell.'
}

# ------------------- RESULT -------------------

def make_message(title, text, style='none'):
    """Short message with a title, text from errors can not change the page"""
    return f'<div class="result {style}" role="status"><h2>{escape(title)}</h2><p>{escape(text)}</p></div>'


EMPTY = make_message('Your result appears here', 'Add an ultrasound image and press Analyze.')


def percent(prob):
    """Never show 100%, the model can always be wrong"""
    if prob > 0.99:
        return 'over 99%'
    if prob < 0.01:
        return 'under 1%'
    return f'{100 * prob:.0f}%'


def make_result(result):
    """Create the result text for one prediction"""
    if result['mask'].any():
        details = f"Tumor area: {result['mask_coverage']:.1f}% of the image"
    else:
        details = "No tumor marked"
    details = f'<p class="details">{details}</p>'

    for warning in result['warnings']:
        details += f'<p class="warning">{escape(warning)}</p>'

    # Do not show a class that can not be trusted
    if result['uncertain']:
        return f'<div class="result uncertain" role="status"><h2>Uncertain, needs a doctor</h2>{details}</div>'

    # One bar for each class
    bars = ''
    for name, prob in result['probabilities'].items():
        bars += (f'<div class="bar {name}"><span>{CLASS_NAMES[name]}</span>'
                 f'<div class="track"><div class="fill" style="width: {100 * prob:.0f}%"></div></div>'
                 f'<span class="number">{percent(prob)}</span></div>')

    name = result['class']
    return (f'<div class="result {name}" role="status"><h2>Looks {CLASS_NAMES[name].lower()}</h2>'
            f'<p>{ADVICE[name]}</p>{bars}{details}</div>')


def get_test_results(path='results/test/metrics.json'):
    """Results of the test set, saved by evaluate.py"""
    if not os.path.exists(path):
        return ''

    with open(path) as f:
        saved = json.load(f)
    metrics = saved['metrics']
    malignant = metrics['confusion'][2]

    return (f"**How good is the model?** On {saved['images']} test images it gave the right class for "
            f"{100 * metrics['accuracy']:.0f}% and found {malignant[2]} of {sum(malignant)} suspicious (malignant) scans. "
            f"The marked tumor areas matched the expert outlines with a score of {metrics['lesion_dice']:.2f} (Dice), where 1 is perfect.")

# ------------------- PREDICTION -------------------


@lru_cache(maxsize=1)
def get_predictor(model_path):
    """Load the model only once"""
    return Predictor(find_model(model_path, MODEL_REPO, MODEL_VERSION))


def analyze(image_path):
    """
    Predict one uploaded image

    Args:
        image_path: Path of the uploaded image

    Returns:
        Image with the lesion and the result text.
        There is no image if the upload can not be used.
    """
    if not image_path:
        return None, make_message('No result', 'Add an ultrasound image first.')

    try:
        result = get_predictor(MODEL_PATH).predict(read_image(image_path))
    except (ValueError, FileNotFoundError) as e:
        return None, make_message('No result', str(e))

    return draw_lesion(result['gray_image'], result['mask']), make_result(result)


def read_link(link):
    """Get the bytes behind an image link"""
    # Some websites copy the whole image as text
    if link.startswith('data:image'):
        return base64.b64decode(link.split(',', 1)[1])

    response = get_sync(link, follow_redirects=True, max_bytes=MAX_FILE_SIZE, timeout=10,
                        headers={'User-Agent': 'image-loader/1.0'})
    if response.status_code != 200:
        raise ValueError(f"status {response.status_code}")
    return response.content


def load_link(link):
    """
    Load a scan from an image link

    Args:
        link: Link that the user pasted

    Returns:
        Path of the image, no lesion image and the message.
        The current scan stays if the link does not work.
    """
    link = (link or '').strip()
    if not link:
        return gr.skip(), None, make_message('No image', 'Paste a link to an image first.')

    try:
        image = decode_image(read_link(link))
    except Exception:
        image = None  # wrong link, no answer, private address or too large

    if image is None:
        return gr.skip(), None, make_message('No image found at this link', 'Right-click the picture, choose '
                                             '"Copy image address" and paste it here. Or save the picture and upload it.')

    data = cv2.imencode('.png', image)[1].tobytes()
    return save_bytes_to_cache(data, 'scan.png', get_upload_folder()), None, EMPTY


def clear_results():
    """Remove the old result when the image changes"""
    return None, EMPTY

# ------------------- PAGE -------------------

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.sky,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont('Atkinson Hyperlegible', weights=(400, 700)), 'Verdana', 'sans-serif']
)


def create_app():
    """Create the Gradio page"""
    with gr.Blocks(title='Breast Tumor Detection in Ultrasound Images', delete_cache=DELETE_IMAGES) as app:
        gr.HTML(HEADER, elem_classes='flat')

        # Scan and result next to each other, same size
        with gr.Row(equal_height=True):
            # image_mode=None uses the original file, a converted copy would never be deleted
            image_input = gr.Image(type='filepath', image_mode=None, label='Ultrasound image', height=IMAGE_HEIGHT, elem_id='scan',
                                   elem_classes='viewer', sources=['upload'],
                                   placeholder='Drop an ultrasound image here, click to upload or paste it with Ctrl+V')
            image_output = gr.Image(label='Detected tumor', height=IMAGE_HEIGHT, elem_classes='viewer',
                                    buttons=['download', 'fullscreen'], interactive=False)

        with gr.Row():
            with gr.Column():
                button = gr.Button('Analyze', variant='primary', size='lg')
                gr.HTML('<p class="note">Only ultrasound images. Mammograms (X-rays), CT and MRI do not work.</p>', elem_classes='flat')
                link_input = gr.Textbox(label='Or paste an image link', placeholder='https://...', max_lines=1,
                                        submit_btn='Load', elem_id='link')
                if os.path.isdir('test_images'):
                    examples = [os.path.join('test_images', name) for name in sorted(os.listdir('test_images'))]
                    gr.Examples(examples, image_input, label='Or try a sample image')

            with gr.Column():
                result_output = gr.HTML(EMPTY, elem_classes='flat')

        gr.Markdown(HELP + '\n\n' + get_test_results(), elem_id='help')

        button.click(analyze, image_input, [image_output, result_output])
        link_input.submit(load_link, link_input, [image_input, image_output, result_output])
        image_input.change(clear_results, None, [image_output, result_output])

    return app


if __name__ == "__main__":
    get_predictor(MODEL_PATH)  # Load the model now, so the first user does not wait

    with open(SCRIPT_FILE) as f:
        script = f.read()
    create_app().launch(max_file_size=MAX_FILE_SIZE, theme=THEME, css_paths='app.css', js=script, run_history=False)
