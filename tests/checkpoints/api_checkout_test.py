"""Regression tests for API checkout with a named checkpoint handler."""

import shutil
import sys
from pathlib import Path

import git
import numpy as np
import pytest

from git_theta import api

flax = pytest.importorskip("flax.serialization")
safetensors = pytest.importorskip("safetensors.numpy")


@pytest.mark.skipif(shutil.which("git-lfs") is None, reason="Git LFS is required")
def test_load_checkout_uses_explicit_handler_for_requested_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GIT_THETA_CHECKPOINT_TYPE", raising=False)
    repo = git.Repo.init(tmp_path)
    with repo.config_writer(config_level="repository") as config:
        config.set_value("user", "name", "Test")
        config.set_value("user", "email", "test@example.invalid")
        python = Path(sys.executable).as_posix()
        config.set_value(
            'filter "theta"',
            "clean",
            f'"{python}" -m git_theta.scripts.git_theta_filter clean %f',
        )
        config.set_value(
            'filter "theta"',
            "smudge",
            f'"{python}" -m git_theta.scripts.git_theta_filter smudge %f',
        )
        config.set_value('filter "theta"', "required", "true")

    (tmp_path / ".gitattributes").write_text(
        "*.safetensors filter=theta\n", encoding="utf-8"
    )
    repo.index.add([".gitattributes"])
    base = repo.index.commit("Track model files")

    weights = np.array([1.25, 2.5, 5.0], dtype=np.float32)
    api.save_to_git(
        {"weights": weights},
        "ordinary.safetensors",
        "Save SafeTensors",
        checkpoint_type="safetensors",
    )
    target = api.save_to_git(
        {"weights": weights},
        "renamed.safetensors",
        "Save Flax under a different extension",
        checkpoint_type="flax",
    )
    repo.git.checkout(base.hexsha, force=True)

    model = api.load_from_git(
        target.hexsha, "renamed.safetensors", checkpoint_type="flax", checkout=True
    )
    np.testing.assert_array_equal(model["weights"], weights)
    restored = flax.msgpack_restore((tmp_path / "renamed.safetensors").read_bytes())
    np.testing.assert_array_equal(restored["weights"], weights)
    ordinary = safetensors.load_file(tmp_path / "ordinary.safetensors")
    np.testing.assert_array_equal(ordinary["weights"], weights)
