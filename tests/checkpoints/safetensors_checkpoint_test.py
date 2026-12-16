"""safetensors checkpoint tests."""

import operator as op
import os
from importlib.metadata import EntryPoint

import helpers
import numpy as np
import pytest

# Skip all these tests if tensorflow is not installed
safetensors = pytest.importorskip("safetensors")

from git_theta import checkpoints
from git_theta.checkpoints import safetensors_checkpoint


@pytest.fixture
def fake_model():
    return {
        "layer1/weight": np.random.rand(1024, 1024),
        "layer1/bias": np.random.rand(1024),
        "layer2/weight": np.random.rand(512, 1024),
        "layer2/bias": np.random.rand(512),
    }


def test_round_trip(fake_model):
    with helpers.utils.named_temporary_file() as f:
        ckpt = safetensors_checkpoint.SafeTensorsCheckpoint(fake_model)
        ckpt.save(f.name)
        f.flush()
        f.close()
        ckpt2 = safetensors_checkpoint.SafeTensorsCheckpoint.from_file(f.name)
    for (_, og), (_, new) in zip(
        sorted(ckpt.items(), key=op.itemgetter(0)),
        sorted(ckpt2.items(), key=op.itemgetter(0)),
    ):
        np.testing.assert_array_equal(og, new)


def test_get_checkpoint_handler_safetensors():
    for alias in ("safetensors", "safetensors-checkpoint"):
        out = checkpoints.get_checkpoint_handler(alias)
        assert out == safetensors_checkpoint.SafeTensorsCheckpoint


@pytest.mark.parametrize("filename", ["model.safetensors", "MODEL.SAFETENSORS"])
def test_detect_handler_from_filename(monkeypatch, tmp_path, filename):
    monkeypatch.delenv("GIT_THETA_CHECKPOINT_TYPE", raising=False)
    handler = checkpoints.get_checkpoint_handler(checkpoint_path=tmp_path / filename)
    assert handler is safetensors_checkpoint.SafeTensorsCheckpoint


def test_explicit_handler_overrides_detection(monkeypatch):
    monkeypatch.setenv("GIT_THETA_CHECKPOINT_TYPE", "sniff")
    handler = checkpoints.get_checkpoint_handler(
        "safetensors", checkpoint_path="unrecognized.ckpt"
    )
    assert handler is safetensors_checkpoint.SafeTensorsCheckpoint


@pytest.mark.parametrize("filename", [None, "model.pt", "unrecognized.ckpt"])
def test_detection_falls_back_to_pytorch(monkeypatch, filename):
    monkeypatch.delenv("GIT_THETA_CHECKPOINT_TYPE", raising=False)
    assert (
        checkpoints.get_checkpoint_handler_name(checkpoint_path=filename) == "pytorch"
    )


def test_environment_overrides_detection(monkeypatch):
    monkeypatch.setenv("GIT_THETA_CHECKPOINT_TYPE", "pytorch")
    handler_name = checkpoints.get_checkpoint_handler_name(
        checkpoint_path="model.safetensors"
    )
    assert handler_name == "pytorch"


def test_detect_flax_from_filename(monkeypatch):
    monkeypatch.delenv("GIT_THETA_CHECKPOINT_TYPE", raising=False)
    assert (
        checkpoints.get_checkpoint_handler_name(checkpoint_path="flax_model.msgpack")
        == "flax"
    )


def test_ambiguous_detection_lists_matching_handlers(monkeypatch):
    monkeypatch.setenv("GIT_THETA_CHECKPOINT_TYPE", "sniff")
    group = "git_theta.plugins.checkpoints_sniff"
    detector = "git_theta.checkpoints.sniffers:is_safetensors"
    entries = [
        EntryPoint(name="safetensors", value=detector, group=group),
        EntryPoint(name="external", value=detector, group=group),
    ]
    monkeypatch.setattr(checkpoints.base, "entry_points", lambda **kwargs: entries)
    with pytest.raises(ValueError, match="external, safetensors"):
        checkpoints.get_checkpoint_handler_name(checkpoint_path="model.safetensors")
