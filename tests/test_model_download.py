import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from utils import checkpoint

PUBLISHED = "runs/final/best_model.pth"


@pytest.fixture
def downloads(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = []

    def download(repo, name, revision):
        calls.append((repo, name, revision))
        return "downloaded.pth"

    monkeypatch.setattr(checkpoint, "hf_hub_download", download)
    return calls


def test_the_model_on_this_pc_is_used_first(downloads, tmp_path):
    (tmp_path / "runs/final").mkdir(parents=True)
    (tmp_path / PUBLISHED).write_bytes(b"model")
    assert checkpoint.find_model(PUBLISHED, "me/model", "v1") == PUBLISHED
    assert downloads == []


def test_the_published_model_is_downloaded_if_there_is_none(downloads):
    assert checkpoint.find_model(PUBLISHED, "me/model", "v3") == "downloaded.pth"
    assert downloads == [("me/model", "best_model.pth", "v3")]


def test_a_wrong_run_name_never_gets_a_different_model(downloads):
    assert checkpoint.find_model("runs/tset/best_model.pth", "me/model", "v1") == "runs/tset/best_model.pth"
    assert downloads == []


def test_no_internet_is_explained(monkeypatch, tmp_path):
    def offline(*args, **settings):
        raise LocalEntryNotFoundError("offline")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(checkpoint, "hf_hub_download", offline)
    with pytest.raises(FileNotFoundError, match="train.py"):
        checkpoint.find_model(PUBLISHED, "me/model", "v1")
