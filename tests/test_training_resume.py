"""Run the training entry point on fixed CPU batches to test checkpoint continuity."""

import logging
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train_code import utils


@pytest.fixture
def train(monkeypatch, tmp_path):
    # A single parameter and identical batches remove shuffle/augmentation noise.
    def model_generator(method):
        model = nn.Conv2d(1, 1, kernel_size=1, bias=False)
        nn.init.constant_(model.weight, 0.1)
        return model

    def batch(size):
        image = torch.ones(1, 1, size, size)
        return image, image * 0.9

    datasets = SimpleNamespace(
        TrainDataset=lambda **kwargs: [batch(1)] * 8,
        ValidDataset=lambda **kwargs: [batch(257)],
    )
    monkeypatch.setitem(
        sys.modules, "architecture", SimpleNamespace(model_generator=model_generator)
    )
    monkeypatch.setitem(sys.modules, "hsi_dataset", datasets)
    monkeypatch.setitem(sys.modules, "utils", utils)
    monkeypatch.setattr(utils, "initialize_logger", lambda path: logging.getLogger("resume-test"))
    monkeypatch.setattr(torch.utils.data, "DataLoader", lambda dataset, **kwargs: dataset)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    def run(name, checkpoint=None, end_epoch=2):
        args = ["train.py", "--outf", str(tmp_path / name) + "/", "--end_epoch", str(end_epoch)]
        if checkpoint is not None:
            args.extend(["--pretrained_model_path", str(checkpoint)])
            # The last loader has more batches than the remaining training budget.
            datasets.TrainDataset = lambda **kwargs: [batch(1)] * 7
        monkeypatch.setattr(sys, "argv", args)
        return runpy.run_path(str(ROOT / "train_code/train.py"), run_name="__main__")

    return run


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_matches_uninterrupted_training(train, tmp_path, legacy):
    reference = train("full")
    path = next((tmp_path / "full").glob("*/net_1epoch.pth"))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["iter"] == checkpoint["scheduler"]["last_epoch"] == 1000
    if legacy:
        del checkpoint["scheduler"], checkpoint["best_mrae"]
        checkpoint["state_dict"] = {"module." + k: v for k, v in checkpoint["state_dict"].items()}
        path = tmp_path / "legacy.pth"
        torch.save(checkpoint, path)

    resumed = train("resumed", path)
    assert resumed["scheduler"].last_epoch == 2000
    assert resumed["optimizer"].param_groups[0]["lr"] == pytest.approx(1e-6)
    assert not list((tmp_path / "resumed").glob("*/net_1epoch.pth"))
    saved = next((tmp_path / "resumed").glob("*/net_2epoch.pth"))
    final = torch.load(saved, map_location="cpu", weights_only=True)
    assert final["iter"] == final["scheduler"]["last_epoch"] == 2000
    if not legacy:
        assert resumed["best_mrae"] == checkpoint["best_mrae"]
        assert final["scheduler"] == reference["scheduler"].state_dict()
    for key in ("model", "optimizer"):
        torch.testing.assert_close(
            resumed[key].state_dict(), reference[key].state_dict(), rtol=0, atol=0
        )


@pytest.mark.parametrize("iteration", [1000, 2000])
def test_completed_checkpoint_exits_before_loading_data(train, tmp_path, monkeypatch, iteration):
    path = tmp_path / "complete.pth"
    torch.save({"iter": iteration, "state_dict": {}, "optimizer": {}}, path)
    monkeypatch.setattr(sys.modules["hsi_dataset"], "ValidDataset", lambda **kw: pytest.fail())
    with pytest.raises(SystemExit) as exit_info:
        train("done", path, end_epoch=1)
    assert exit_info.value.code == 0
    assert not (tmp_path / "done").exists()


@pytest.mark.parametrize("partial", [{"iter": 500}, {"optimizer": {}}])
def test_incomplete_training_state_cannot_silently_restart(train, tmp_path, partial):
    path = tmp_path / "incomplete.pth"
    torch.save({"state_dict": {}, **partial}, path)
    with pytest.raises(ValueError, match="iter and optimizer"):
        train("broken", path)


def test_weights_only_initialize_a_fresh_run(train, tmp_path):
    path = tmp_path / "weights.pth"
    # This weight predicts the fixture's exact target, so its gradient stays zero.
    weight = torch.full((1, 1, 1, 1), 0.9)
    torch.save({"state_dict": {"weight": weight}}, path)
    run = train("initialized", path, end_epoch=1)
    assert run["start_iteration"] == 0
    saved = next((tmp_path / "initialized").glob("*/net_1epoch.pth"))
    final = torch.load(saved, map_location="cpu", weights_only=True)
    torch.testing.assert_close(final["state_dict"]["weight"], weight, rtol=0, atol=0)


def test_extended_schedule_resumes_at_the_saved_step():
    optimizer = torch.optim.Adam(nn.Linear(1, 1).parameters(), lr=4e-4)
    original = utils.create_scheduler(optimizer, 2)
    for _ in range(2):
        optimizer.step()
        original.step()
    assert original.get_last_lr() == pytest.approx([1e-6])
    extended = utils.create_scheduler(optimizer, 4, 2, original.state_dict())
    assert extended.last_epoch == 2
    assert extended.get_last_lr() == pytest.approx([(4e-4 + 1e-6) / 2])
    for _ in range(2):
        optimizer.step()
        extended.step()
    assert extended.get_last_lr() == pytest.approx([1e-6])
