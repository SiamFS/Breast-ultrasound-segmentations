import sys

import pytest

import config as config_file
from config import get_config


def test_options_change_the_defaults_with_the_right_type():
    config = get_config(arguments=["--lr", "1e-4", "--epochs", "9", "--amp", "false"])
    assert (config.lr, config.epochs, config.amp, config.batch_size) == (1e-4, 9, False, config_file.BATCH_SIZE)


@pytest.mark.parametrize("arguments", [["--epoch", "9"], ["--epochs", "many"], ["--amp", "maybe"]])
def test_wrong_options_are_rejected(arguments):
    with pytest.raises(SystemExit):
        get_config(arguments=arguments)


def test_notebook_cells_use_the_defaults(monkeypatch):
    monkeypatch.setitem(sys.modules, "ipykernel", object())
    monkeypatch.setattr(sys, "argv", ["kernel", "-f", "connection.json"])
    assert get_config().epochs == config_file.EPOCHS


def test_changing_a_variable_in_the_file_changes_the_setting(monkeypatch):
    monkeypatch.setattr(config_file, "EPOCHS", 5)
    monkeypatch.setattr(config_file, "AUGMENT", False)
    monkeypatch.setattr(config_file, "STRONG_AUGMENT", False)         # needs AUGMENT
    monkeypatch.setattr(config_file, "STRETCH", 0.0)
    config = get_config(arguments=[])
    assert config.epochs == 5 and config.augment is False
    assert get_config(arguments=["--epochs", "7"]).epochs == 7          # the command is stronger


def test_every_variable_is_a_setting():
    names = {name.lower() for name in vars(config_file) if name.isupper()}
    assert names == set(vars(get_config(arguments=[])))


@pytest.mark.parametrize("name, value", [
    ("epochs", "0"), ("patience", "0"), ("batch_size", "1"), ("lr", "0"), ("weight_decay", "-1"),
    ("warmup_epochs", "500"), ("warmup_epochs", "-1"), ("cls_weight", "-1"), ("ema_decay", "1"),
    ("stretch", "1.5"), ("image_size", "100"), ("fold", "5"), ("device", "gpu")])
def test_wrong_values_are_refused_and_name_the_setting(name, value):
    with pytest.raises(ValueError, match=name.upper()):
        get_config(arguments=[f"--{name}={value}"])


@pytest.mark.parametrize("name", ["strong_augment", "stretch"])
def test_augmentation_options_need_augment(name):
    value = {"strong_augment": "true", "stretch": "0.2"}[name]
    with pytest.raises(ValueError, match="AUGMENT"):
        get_config(arguments=["--augment", "false", "--strong_augment", "false", f"--{name}", value])


def test_text_instead_of_true_or_false_in_the_file_is_refused(monkeypatch):
    monkeypatch.setattr(config_file, "AMP", "False")          # 'False' in quotes would count as True
    with pytest.raises(ValueError, match="AMP"):
        get_config(arguments=[])


def test_whole_number_in_the_file_still_allows_decimals_in_the_terminal(monkeypatch):
    monkeypatch.setattr(config_file, "STRETCH", 0)
    assert get_config(arguments=["--stretch", "0.2"]).stretch == 0.2


def test_training_seed_does_not_change_the_split():
    config = get_config(arguments=["--seed", "7"])
    assert config.split_seed == config_file.SPLIT_SEED
