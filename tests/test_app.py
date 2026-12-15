import base64
import runpy
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

pytest.importorskip("gradio")

from gradio_client import Client, handle_file
from gradio.route_utils import delete_files_created_by_app

import app

SCAN = np.random.default_rng(0).integers(0, 255, (90, 140), np.uint8)


@pytest.fixture
def demo(checkpoint, monkeypatch):
    monkeypatch.setattr(app, "MODEL_PATH", str(checkpoint))
    app.get_predictor.cache_clear()
    cv2.imwrite(str(checkpoint.parent / "scan.png"), SCAN)
    yield checkpoint.parent
    app.get_predictor.cache_clear()


def _force(label, lesion):
    model = app.get_predictor(app.MODEL_PATH).model
    for head in (model.classifier[-1], model.final_conv):
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
    model.classifier[-1].bias.data[label] = 9
    model.final_conv.bias.data[:] = 9 if lesion else -9


def test_a_clear_result_shows_outline_class_and_all_probabilities(demo):
    _force(2, True)
    overlay, text = app.analyze(str(demo / "scan.png"))
    assert overlay.shape == (90, 140, 3)
    assert "Looks suspicious (malignant)" in text and "Tumor area" in text and "biopsy" in text
    assert all(name in text for name in ["Normal", "Harmless (benign)", "Suspicious (malignant)", "over 99%"])


@pytest.mark.parametrize("prob, text", [(0.99996, "over 99%"), (0.0002, "under 1%"), (0.734, "73%")])
def test_the_model_is_never_shown_as_completely_certain(prob, text):
    assert app.percent(prob) == text


def test_an_uncertain_result_shows_no_class(demo):
    _force(0, True)
    overlay, text = app.analyze(str(demo / "scan.png"))
    assert overlay is not None
    assert "Uncertain" in text and "doctor" in text
    assert "Looks" not in text and "benign" not in text


def test_an_unknown_image_shows_nothing_from_the_model(demo):
    app.get_predictor(app.MODEL_PATH).scan_check["limit"] = 0.0
    overlay, text = app.analyze(str(demo / "scan.png"))
    assert overlay is None and "Looks" not in text
    assert "No result" in text and "Mammograms" in text


@pytest.mark.parametrize("name, expected", [(None, "Add an ultrasound image"), ("bad.png", "bad.png")])
def test_missing_and_bad_files_are_explained(demo, name, expected):
    (demo / "bad.png").write_bytes(b"nope")
    overlay, text = app.analyze(str(demo / name) if name else None)
    assert overlay is None
    assert "No result" in text and expected in text


def test_text_from_a_file_name_can_not_change_the_page():
    text = app.make_message("No result", "<img src=x onerror=alert(1)>.png")
    assert "<img" not in text and "&lt;img" in text


def test_a_missing_model_is_explained(demo, monkeypatch):
    monkeypatch.setattr(app, "MODEL_PATH", "no/model.pth")
    assert "train.py" in app.analyze(str(demo / "scan.png"))[1]


def test_a_new_image_removes_the_old_result():
    assert app.clear_results() == (None, app.EMPTY)
    events = [d["targets"][0][1] for d in app.create_app().get_config_file()["dependencies"]]
    assert "click" in events and "change" in events


PNG = cv2.imencode(".png", SCAN)[1].tobytes()


def _website(monkeypatch, content, status=200):
    calls = []

    def get(link, **settings):
        calls.append(settings)
        return SimpleNamespace(status_code=status, content=content)

    monkeypatch.setattr(app, "get_sync", get)
    return calls


def test_an_image_link_is_loaded_as_the_scan(monkeypatch):
    calls = _website(monkeypatch, PNG)
    path, overlay, text = app.load_link("  https://example.com/scan?id=1 ")
    assert (cv2.imread(path, cv2.IMREAD_GRAYSCALE) == SCAN).all()
    assert overlay is None and text == app.EMPTY
    assert calls[0]["max_bytes"] == app.MAX_FILE_SIZE and calls[0]["timeout"]


def test_an_image_inside_the_link_is_loaded():
    path, _, _ = app.load_link("data:image/png;base64," + base64.b64encode(PNG).decode())
    assert (cv2.imread(path, cv2.IMREAD_GRAYSCALE) == SCAN).all()


@pytest.mark.parametrize("link, content, status", [
    ("https://example.com", b"<html>page</html>", 200),
    ("https://example.com/a.png", PNG, 404),
    ("https://example.com/a.png", b"", 200),
    ("data:image/png;base64,???", b"", 200),
    ("data:image/png", b"", 200)
])
def test_a_link_without_an_image_is_explained(monkeypatch, link, content, status):
    _website(monkeypatch, content, status)
    path, overlay, text = app.load_link(link)
    assert not isinstance(path, str) and overlay is None
    assert "No image" in text and "Copy image address" in text


@pytest.mark.parametrize("link", ["", None, "  "])
def test_an_empty_link_is_explained(link):
    assert "Paste a link" in app.load_link(link)[2]


@pytest.mark.parametrize("link", ["http://127.0.0.1:7860/a.png", "http://localhost/a.png", "http://192.168.1.1/a.png",
                                  "http://169.254.169.254/latest", "file:///C:/Windows/win.ini", "C:/Windows/win.ini"])
def test_a_link_can_not_open_private_addresses_or_files(link):
    path, _, text = app.load_link(link)
    assert not isinstance(path, str) and "No image" in text


def test_the_page_has_a_link_field_and_paste_support():
    page = str(app.create_app().get_config_file())
    assert "image link" in page and "Ctrl+V" in page
    with open(app.SCRIPT_FILE, encoding="utf-8") as f:
        script = f.read()
    for elem_id in ["scan", "link"]:
        assert f"'elem_id': '{elem_id}'" in page and f"#{elem_id} " in script


def test_test_results_come_from_the_evaluation_file(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text('{"images": 50, "metrics": {"accuracy": 0.8, "lesion_dice": 0.71, '
                    '"confusion": [[1, 0, 0], [0, 1, 0], [2, 1, 7]]}}')
    text = app.get_test_results(path)
    assert "50" in text and "80%" in text and "0.71" in text and "7 of 10" in text
    assert app.get_test_results(tmp_path / "missing.json") == ""


def test_app_builds_and_carries_the_medical_notice():
    page = str(app.create_app().get_config_file())
    assert "not a medical device" in page and "armpit" in page and "Mammograms (X-rays), CT and MRI do not work" in page


def test_uploaded_images_are_deleted_and_never_saved_in_the_history():
    with open(app.__file__, encoding="utf-8") as f:
        assert "run_history=False" in f.read()
    frequency, age = app.create_app().delete_cache
    assert frequency <= 600 and age <= 3600


def test_uploaded_linked_and_result_images_are_deleted(demo, monkeypatch, tmp_path):
    folder = tmp_path / "cache"
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(folder))
    _force(2, True)
    page = app.create_app()
    _, address, _ = page.launch(prevent_thread_lock=True, quiet=True)
    samples = {path.name for path in Path("test_images").glob("*.png")}

    def private_images():
        return [path for path in folder.rglob("*.*") if path.is_file() and path.name not in samples]

    try:
        client = Client(address, verbose=False, download_files=False)
        client.predict("data:image/png;base64," + base64.b64encode(PNG).decode(), api_name="/load_link")
        cv2.imwrite(str(demo / "upload.png"), 255 - SCAN)
        client.predict(handle_file(str(demo / "upload.png")), api_name="/analyze")
        assert {path.name for path in private_images()} == {"scan.png", "upload.png", "image.webp"}
        delete_files_created_by_app(page, None)
        assert private_images() == []
    finally:
        page.close()


def test_app_uses_the_run_name_of_the_config(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setattr("config.RUN_NAME", "other")
    assert runpy.run_path(app.__file__)["MODEL_PATH"] == "runs/other/best_model.pth"
