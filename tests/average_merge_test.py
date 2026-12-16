"""Tests for averaging checkpoint parameters during a merge."""

import git
import numpy as np
import pytest

from git_theta import metadata
from git_theta.merges.average import (
    Average,
    AverageAll,
    AverageOursOriginal,
    AverageTheirsOriginal,
)


@pytest.mark.parametrize(
    ("merge_strategy", "weights", "expected"),
    [
        (Average, {"alpha": 0.25}, [3.0, 5.25]),
        (AverageAll, {"alpha1": 0.25, "alpha2": 0.5}, [3.0, 5.0]),
        (AverageOursOriginal, {"alpha": 0.25}, [3.0, 4.5]),
        (AverageTheirsOriginal, {"alpha": 0.25}, [3.0, 4.25]),
    ],
)
def test_averaged_parameter_roundtrip(
    tmp_path, monkeypatch, merge_strategy, weights, expected
):
    with git.Repo.init(tmp_path):
        monkeypatch.chdir(tmp_path)
        param_name = ("layer", "weight")
        merge = merge_strategy()
        ours, theirs, ancestor = [
            merge.write_merged(np.array([3.0, value], dtype=np.float32), param_name)
            for value in (6.0, 5.0, 4.0)
        ]
        metadata_per_branch = [{param_name: m} for m in (ours, theirs, ancestor)]
        merged = merge.merge(
            param_name,
            ours,
            theirs,
            ancestor,
            *metadata_per_branch,
            {},
            {},
            {},
            "model",
            **weights,
        )

        metadata_path = tmp_path / "merged.json"
        metadata.Metadata({param_name: merged}).unflatten().write(metadata_path)
        loaded = metadata.Metadata.from_file(metadata_path).flatten()[param_name]

        assert loaded == merged
        np.testing.assert_array_equal(
            merge.read_parameter(loaded, param_name, "model"),
            np.array(expected, dtype=np.float32),
        )
