import os

import pytest

import run


@pytest.fixture
def calls(monkeypatch):
    """Save the commands instead of running them."""
    saved = []
    monkeypatch.setattr(run, "run_command", lambda command: saved.append(command) or 0)
    return saved


def answers(monkeypatch, *texts):
    replies = iter(texts)
    monkeypatch.setattr("builtins.input", lambda question="": next(replies))


def test_every_step_starts_a_file_that_exists():
    for _, _, command in run.STEPS:
        assert command[0] == "-m" or os.path.exists(os.path.join(run.PROJECT, command[0]))


def test_short_command_runs_the_step_with_extra_options(calls):
    assert run.main(["train", "--epochs", "20"]) == 0
    assert calls == [["train.py", "--epochs", "20"]]


def test_menu_number_and_name_both_work_and_zero_stops(calls, monkeypatch):
    answers(monkeypatch, "3", "--run_name 'my test'", "val", "", "0")
    run.main([])
    assert calls == [["train.py", "--run_name", "my test"], ["evaluate.py", "--split", "val"]]


def test_wrong_choice_runs_nothing(calls, monkeypatch, capsys):
    answers(monkeypatch, "99", "hello", "", "-1", "0")
    run.main([])
    assert calls == [] and "Please choose" in capsys.readouterr().out
    assert run.main(["hello"]) == 1 and calls == []


def test_unclosed_quote_does_not_stop_the_menu(calls, monkeypatch):
    answers(monkeypatch, "3", "--run_name 'abc", "0")
    run.main([])
    assert calls == []


def test_windows_path_keeps_its_folders(calls, monkeypatch):
    answers(monkeypatch, "predict", r'--images "C:\my scans\a.png"', "0")
    run.main([])
    assert calls == [["predict.py", "--images", "C:/my scans/a.png"]]


def test_app_starts_without_asking_for_settings(calls, monkeypatch):
    answers(monkeypatch, "app", "0")
    run.main([])
    assert calls == [["app.py"]]


def test_test_set_needs_a_yes(calls, monkeypatch):
    answers(monkeypatch, "test", "", "n", "test", "", "y", "0")
    run.main([])
    assert calls == [["evaluate.py", "--split", "test"]]


def test_error_code_of_the_step_is_returned(monkeypatch):
    monkeypatch.setattr(run, "run_command", lambda command: 3)
    assert run.main(["val"]) == 3


def test_real_step_runs():
    assert run.run_command(["train.py", "--help"]) == 0
    assert run.run_command(["train.py", "--wrong_option", "1"]) != 0
