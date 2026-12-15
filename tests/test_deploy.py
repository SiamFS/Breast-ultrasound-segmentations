import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("gradio_client")
sys.path.insert(0, "huggingface")

import deploy
import upload_model


class FakeSpace:
    def __init__(self, *states):
        self.states = list(states)
        self.restarts = 0

    def get_space_runtime(self, space):
        stage, sha = self.states.pop(0)
        return SimpleNamespace(stage=stage, raw={"sha": sha})

    def restart_space(self, space):
        self.restarts += 1


def test_deploy_waits_for_the_new_version():
    space = FakeSpace(("RUNNING", "old"), ("RUNTIME_ERROR", "old"), ("BUILDING", "new"), ("RUNNING", "new"))
    deploy.wait_until_running(space, "new", seconds=0.001)
    assert space.states == []


def test_a_sleeping_app_is_started():
    space = FakeSpace(("SLEEPING", "new"), ("SLEEPING", "new"), ("RUNNING", "new"))
    deploy.wait_until_running(space, "new", seconds=0.001)
    assert space.restarts == 1


@pytest.mark.parametrize("stage", ["BUILD_ERROR", "RUNTIME_ERROR", "PAUSED"])
def test_an_app_that_does_not_start_stops_the_deploy(stage):
    with pytest.raises(SystemExit):
        deploy.wait_until_running(FakeSpace((stage, "new")), "new", seconds=0.001)


def test_a_missing_token_is_explained(monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        deploy.deploy()


def test_an_old_model_version_is_never_replaced(monkeypatch):
    class Api:
        def create_repo(self, *args, **settings):
            pass

        def list_repo_refs(self, repo):
            return SimpleNamespace(tags=[SimpleNamespace(name="v1")])

    monkeypatch.setattr(upload_model, "Predictor", lambda path: None)
    with pytest.raises(SystemExit, match="already exists"):
        upload_model.upload_model(Api(), "v1")


def test_tests_and_live_app_use_the_same_gradio():
    live = re.search(r"sdk_version: (\S+)", Path("huggingface/README.md").read_text(encoding="utf-8"))[1]
    assert f"gradio=={live}" in Path("huggingface/requirements-ci.txt").read_text()


def test_the_built_app_starts_and_gives_a_result(tmp_path):
    pytest.importorskip("spaces")
    deploy.make_folder(str(tmp_path / "space"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    # The folder has no model, so this also tests the download
    process = subprocess.Popen([sys.executable, "app.py"], cwd=tmp_path / "space",
                               env={**os.environ, "GRADIO_SERVER_PORT": str(port)})
    try:
        for _ in range(120):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            assert process.poll() is None, "the app stopped"
            time.sleep(1)
        deploy.check_app(f"http://127.0.0.1:{port}")
    finally:
        process.terminate()
        process.wait()
