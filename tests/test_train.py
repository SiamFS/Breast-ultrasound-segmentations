import pandas as pd
import pytest
import torch

import utils.trainer as T
from config import get_config
from data.prepare import prepare_dataset
from utils.checkpoint import load_checkpoint, load_model
from utils.logger import close_logger, setup_logger


@pytest.fixture
def setup(raw_dataset, tmp_path):
    cfg = get_config(arguments=["--epochs", "3", "--batch_size", "8", "--image_size", "32",
                                "--warmup_epochs", "1", "--device", "cpu"])
    cfg.processed_dir = str(tmp_path / "p")
    df = prepare_dataset(raw_dataset, cfg.processed_dir, tmp_path / "s.csv", image_size=32, seed=42)
    return cfg, df[df["split"] == "train"], df[df["split"] == "val"], tmp_path / "run"


def test_training_writes_checkpoints_and_one_log_row_per_epoch(setup):
    cfg, train, val, out = setup
    T.train_model(cfg, train, val, out)
    log = pd.read_csv(out / "log.csv")
    assert log["epoch"].tolist() == [1, 2, 3]
    assert {"train_loss", "lesion_iou", "malignant_recall", "lr"} <= set(log.columns)
    assert (out / "best_model.pth").exists() and (out / "last_checkpoint.pth").exists()


def test_best_checkpoint_loads_safely_and_reproduces_its_metrics(setup):
    cfg, train, val, out = setup
    T.train_model(cfg, train, val, out)
    torch.load(out / "best_model.pth", weights_only=True)          # the old checkpoints failed here
    model, info = load_model(out / "best_model.pth", "cpu")
    batches = T.get_loader(cfg, val, torch.device("cpu"))
    again = T.calculate_metrics(T.predict_all(model, batches, amp=False)[0])
    assert again["lesion_iou"] == pytest.approx(info["metrics"]["lesion_iou"], abs=1e-5)


def test_resumed_run_equals_an_uninterrupted_run(setup, monkeypatch):
    cfg, train, val, out = setup
    T.train_model(cfg, train, val, out / "full")

    real, calls = T.save_checkpoint, []

    def crash_after_first_epoch(path, state):
        real(path, state)
        if path.endswith("last_checkpoint.pth"):
            calls.append(1)
            if len(calls) == 1:
                raise KeyboardInterrupt

    monkeypatch.setattr(T, "save_checkpoint", crash_after_first_epoch)
    with pytest.raises(KeyboardInterrupt):
        T.train_model(cfg, train, val, out / "cut")
    T.train_model(cfg, train, val, out / "cut", resume=True)

    a, b = (load_checkpoint(out / n / "last_checkpoint.pth")["model_state_dict"] for n in ("full", "cut"))
    assert all(torch.allclose(a[k].float(), b[k].float(), atol=1e-5) for k in a)
    assert pd.read_csv(out / "cut" / "log.csv")["epoch"].tolist() == [1, 2, 3]


def test_resume_refuses_changed_settings(setup):
    cfg, train, val, out = setup
    T.train_model(cfg, train, val, out)
    cfg.lr = 0.5
    with pytest.raises(ValueError, match="lr"):
        T.train_model(cfg, train, val, out, resume=True)


def test_existing_run_is_not_overwritten(setup):
    cfg, train, val, out = setup
    T.train_model(cfg, train, val, out)
    with pytest.raises(FileExistsError):
        T.train_model(cfg, train, val, out)


def test_nan_loss_stops_training_with_a_clear_message(setup):
    cfg, train, val, out = setup
    cfg.lr = float("inf")
    with pytest.raises(FloatingPointError, match="epoch"):
        T.train_model(cfg, train, val, out)


def test_out_of_memory_suggests_a_smaller_batch(setup, monkeypatch):
    cfg, train, val, out = setup

    def oom(*args):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(T, "train_one_epoch", oom)
    with pytest.raises(RuntimeError, match="batch_size 4"):
        T.train_model(cfg, train, val, out)


def test_asking_for_cuda_without_a_gpu_is_an_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        T.get_device("cuda")
    assert T.get_device("auto").type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_trained_weights_run_on_cpu(setup):
    cfg, train, val, out = setup
    cfg.device = "cuda"
    T.train_model(cfg, train, val, out)
    model, _ = load_model(out / "best_model.pth", "cpu")
    assert next(model.parameters()).device.type == "cpu"
    assert model(torch.rand(1, 1, 32, 32))[0].isfinite().all()


def test_early_stopping_waits_exactly_patience_epochs_and_resets_on_improvement():
    stopper = T.EarlyStopping(patience=3)
    improved = [stopper(x) for x in (0.5, 0.4, 0.4, 0.6, 0.5, 0.6)]
    assert improved == [True, False, False, True, False, False]     # a tie is not an improvement
    assert not stopper.early_stop
    stopper(0.1)
    assert stopper.early_stop


def test_early_stopping_ends_training(setup, monkeypatch):
    cfg, train, val, out = setup
    cfg.epochs, cfg.patience = 6, 2
    scores = iter([0.5, 0.4, 0.3, 0.9, 0.9, 0.9])
    monkeypatch.setattr(T, "get_score", lambda m: next(scores))
    T.train_model(cfg, train, val, out)
    assert pd.read_csv(out / "log.csv")["epoch"].tolist() == [1, 2, 3]
    assert load_checkpoint(out / "best_model.pth")["epoch"] == 1


def test_learning_rate_warms_up_and_ends_at_one_percent():
    optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    scheduler = T.get_scheduler(optimizer, warmup_steps=10, total_steps=100)
    rates = []
    for _ in range(100):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[0] == pytest.approx(0.1) and max(rates) == pytest.approx(1.0)
    assert rates[-1] == pytest.approx(0.01, abs=0.001)


def test_validation_loss_is_logged_and_curves_are_drawn(setup):
    cfg, train, val, out = setup
    T.train_model(cfg, train, val, out)
    assert pd.read_csv(out / "log.csv")["val_loss"].gt(0).all()
    assert (out / "curves.png").exists()


def test_averaged_weights_are_the_ones_that_are_saved(setup):
    cfg, train, val, out = setup
    cfg.epochs = 1
    T.train_model(cfg, train, val, out)
    raw, averaged = (load_checkpoint(out / f)["model_state_dict"] for f in ("last_checkpoint.pth", "best_model.pth"))
    assert any(not torch.equal(raw[k], averaged[k]) for k in raw)


def test_saved_model_has_batchnorm_statistics_that_fit_its_weights(setup):
    """Averaged weights with the wrong statistics gave a Dice of 0 on every image."""
    cfg, train, val, out = setup
    T.train_model(cfg, train, val, out)
    model, _ = load_model(out / "best_model.pth", "cpu")
    images = torch.cat([b[0] for b in T.get_loader(cfg, train, torch.device("cpu"))])
    with torch.no_grad():
        features = model.enc1.conv[0](images)
    norm = model.enc1.conv[1]
    assert torch.allclose(norm.running_mean, features.mean((0, 2, 3)), atol=0.02)
    assert torch.allclose(norm.running_var, features.var((0, 2, 3)), rtol=0.15, atol=1e-3)


def test_training_accuracy_is_the_share_of_correct_classes(setup):
    cfg, train, val, out = setup

    class AlwaysBenign(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scores = torch.nn.Parameter(torch.tensor([0.0, 9.0, 0.0]))     # normal, benign, malignant

        def forward(self, images):
            return images * self.scores.mean(), self.scores.repeat(len(images), 1)

    model = AlwaysBenign()
    loader = T.get_loader(cfg, train, torch.device("cpu"))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    result = T.train_one_epoch(model, T.AveragedModel(model), loader, T.MultiTaskLoss(torch.ones(3), 0.5),
                               optimizer, T.get_scheduler(optimizer, 1, 10), amp=False)
    assert result["accuracy"] == pytest.approx((train["label"] == "benign").mean())


def test_training_and_validation_accuracy_are_shown_every_epoch(setup, tmp_path, capsys):
    cfg, train, val, out = setup
    log_file = setup_logger("accuracy", tmp_path / "logs")
    T.train_model(cfg, train, val, out)
    close_logger()
    log = pd.read_csv(out / "log.csv")
    assert log[["train_accuracy", "val_accuracy"]].apply(lambda c: c.between(0, 1).all()).all()
    for text in (capsys.readouterr().out, open(log_file, encoding="utf-8").read()):
        lines = [line for line in text.splitlines() if "Epoch " in line]
        assert len(lines) == 3 and all("Train Acc:" in line and "Val Acc:" in line for line in lines)


def test_images_of_another_size_are_refused(setup):
    cfg, train, _, _ = setup
    cfg.image_size = 64                                        # the images were prepared with 32
    with pytest.raises(ValueError, match="prepare_data.py"):
        T.get_loader(cfg, train, torch.device("cpu"))
