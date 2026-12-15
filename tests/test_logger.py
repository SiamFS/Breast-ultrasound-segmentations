import logging
import subprocess
import sys

import pandas as pd
import pytest

import utils.trainer as T
from config import get_config
from data.prepare import prepare_dataset
from utils.logger import close_logger, setup_logger


@pytest.fixture
def log_file(tmp_path):
    yield setup_logger("test run", tmp_path / "logs")
    close_logger()


def _text(path):
    return open(path, encoding="utf-8").read()


def test_each_run_gets_its_own_log_file(tmp_path):
    first = setup_logger("a", tmp_path)
    second = setup_logger("a", tmp_path)
    close_logger()
    assert first != second


def test_details_go_to_the_file_and_not_to_the_screen(tmp_path, capsys):
    log_file = setup_logger("screen", tmp_path)
    logging.getLogger("busi").debug("small detail")
    logging.getLogger("busi").info("main message")
    screen = capsys.readouterr().out
    close_logger()
    assert "main message" in screen and "small detail" not in screen
    assert "main message" in _text(log_file) and "small detail" in _text(log_file)


def test_training_log_holds_everything_needed_to_check_a_run(raw_dataset, tmp_path, log_file):
    config = get_config(arguments=["--epochs", "2", "--warmup_epochs", "1", "--batch_size", "8",
                                   "--image_size", "32", "--device", "cpu"])
    config.processed_dir = str(tmp_path / "p")
    df = prepare_dataset(raw_dataset, config.processed_dir, tmp_path / "s.csv", image_size=32, seed=42)
    T.train_model(config, df[df["split"] == "train"], df[df["split"] == "val"], tmp_path / "run")
    text = _text(log_file)
    for expected in ("learning_rate: ", "lr: 0.001", "seed: 42", "PyTorch", "Parameters: 31,699,268",
                     "benign", "Epoch 1/2", "Epoch 2/2", "BCE", "Dice Loss", "Confusion Matrix",
                     "Early stopping counter", "Training finished"):
        assert expected in text, expected


def test_separate_losses_add_up_to_the_total(raw_dataset, tmp_path):
    config = get_config(arguments=["--epochs", "1", "--warmup_epochs", "1", "--batch_size", "8",
                                   "--image_size", "32", "--device", "cpu"])
    config.processed_dir = str(tmp_path / "p")
    df = prepare_dataset(raw_dataset, config.processed_dir, tmp_path / "s.csv", image_size=32, seed=42)
    T.train_model(config, df[df["split"] == "train"], df[df["split"] == "val"], tmp_path / "run")
    log = pd.read_csv(tmp_path / "run" / "log.csv").iloc[0]
    for part in ("train", "val"):
        total = log[f"{part}_bce"] + log[f"{part}_dice_loss"] + config.cls_weight * log[f"{part}_cls_loss"]
        assert total == pytest.approx(log[f"{part}_loss"], rel=1e-4)


def test_a_crash_is_written_to_the_log(tmp_path):
    code = (f"from utils.logger import setup_logger; setup_logger('crash', r'{tmp_path}'); "
            "raise ValueError('something broke')")
    subprocess.run([sys.executable, "-c", code], capture_output=True)
    text = _text(next(tmp_path.glob("*.log")))
    assert "Traceback" in text and "something broke" in text


def test_short_log_has_the_screen_lines_and_verbose_log_has_everything(tmp_path, capsys):
    verbose = setup_logger("two", tmp_path)
    logging.getLogger("busi").debug("small detail")
    logging.getLogger("busi").info("Epoch 1/2 - main message")
    close_logger()
    assert verbose.endswith("_two_verbose.log")
    short = verbose.replace("_verbose.log", ".log")
    assert _text(short) == capsys.readouterr().out
    assert "main message" in _text(short) and "small detail" not in _text(short)
    assert "main message" in _text(verbose) and "small detail" in _text(verbose)
