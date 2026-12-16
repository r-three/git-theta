"""Base class and utilities for different checkpoint format backends."""

import os
import sys
from abc import ABCMeta, abstractmethod
from pathlib import Path
from typing import Optional, Type, Union

import numpy as np

if sys.version_info < (3, 10):
    from importlib_metadata import entry_points
else:
    from importlib.metadata import entry_points

from git_theta import utils


@utils.abstract_classattributes("name")
class Checkpoint(dict, metaclass=ABCMeta):
    """Abstract base class for wrapping checkpoint formats."""

    name: str = NotImplemented  # The name of this checkpoint handler, can be used to lookup the plugin.

    @classmethod
    def from_file(cls, checkpoint_path):
        """Create a new Checkpoint object.

        Parameters
        ----------
        checkpoint_path : str or file-like object
            Path to a checkpoint file
        """
        return cls.from_framework(cls.load(checkpoint_path))

    @classmethod
    @abstractmethod
    def load(cls, checkpoint_path):
        """Load a checkpoint into a dict format.

        Parameters
        ----------
        checkpoint_path : str or file-like object
            Path to a checkpoint file

        Returns
        -------
        model_dict : dict
            Dictionary mapping parameter names to parameter values.  Parameters
            should be numpy arrays.
        """

    @classmethod
    @abstractmethod
    def from_framework(cls, model_dict):
        """Convert a checkpoint from the native framework format to git-thetas."""

    @abstractmethod
    def to_framework(self):
        """Convert out checkpoint into the native framework state dict."""

    @abstractmethod
    def save(self, checkpoint_path):
        """Load a checkpoint into a dict format.

        Parameters
        ----------
        checkpoint_path : str or file-like object
            Path to write out the checkpoint file to
        """

    def flatten(self):
        return utils.flatten(self, is_leaf=lambda v: isinstance(v, np.ndarray))

    def unflatten(self):
        return utils.unflatten(self)

    @classmethod
    def diff(cls, m1: "Checkpoint", m2: "Checkpoint") -> "Checkpoint":
        """Compute the diff between two checkpoints.

        Parameters
        ----------
        m1 : Checkpoint
            The new checkpoint
        m2 : Checkpoint
            The old checkpoint

        Returns
        -------
        added : Checkpoint
            Checkpoint containing the parameter groups added to m1
        removed : Checkpoint
            Checkpoint containing the parameter groups removed from m2
        modified : Checkpoint
            Checkpoint containing the parameter groups modified between m1 and m2
        """
        m1_flat = m1.flatten()
        m2_flat = m2.flatten()
        # N.b.: This is actually faster than set operations on m1 and m2's keys
        added = cls({k: v for k, v in m1_flat.items() if k not in m2_flat}).unflatten()
        removed = cls(
            {k: v for k, v in m2_flat.items() if k not in m1_flat}
        ).unflatten()
        modified = cls(
            {
                k: v
                for k, v in m1_flat.items()
                if k in m2_flat and not np.allclose(v, m2_flat[k])
            }
        ).unflatten()
        return added, removed, modified


def get_checkpoint_handler_name(
    checkpoint_type: Optional[str] = None,
    *,
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
) -> str:
    """Get the name of the checkpoint handler to use.

    Order of precedence is
    1. `checkpoint_type` argument
    2. Checkpoint type for the path being checked out by the Python API
    3. `$GIT_THETA_CHECKPOINT_TYPE` environment variable
    4. Filename detection, falling back to pytorch

    Parameters
    ----------
    checkpoint_type
        Name of the checkpoint handler, or `sniff` to detect it.
    checkpoint_path
        Filename passed to installed checkpoint detectors.

    Returns
    -------
    str
        Name of the checkpoint handler
    """
    if not checkpoint_type and checkpoint_path is not None:
        if Path(checkpoint_path).as_posix() == os.environ.get(
            "GIT_THETA_CHECKOUT_PATH"
        ):
            checkpoint_type = os.environ.get("GIT_THETA_CHECKOUT_TYPE")
    checkpoint_type = checkpoint_type or utils.EnvVarConstants.CHECKPOINT_TYPE
    if checkpoint_type != "sniff":
        return checkpoint_type
    if checkpoint_path is None:
        return "pytorch"

    filename = os.fspath(checkpoint_path)
    sniffers = entry_points(group="git_theta.plugins.checkpoints_sniff")
    matches = [plugin.name for plugin in sniffers if plugin.load()(filename)]
    if len(matches) > 1:
        raise ValueError(
            f"Multiple checkpoint handlers match {filename!r}: "
            f"{', '.join(sorted(matches))}. "
            "Set GIT_THETA_CHECKPOINT_TYPE to a registered handler."
        )
    return matches[0] if matches else "pytorch"


def get_checkpoint_handler(
    checkpoint_type: Optional[str] = None,
    *,
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
) -> Type[Checkpoint]:
    """Get a checkpoint handler by explicit name or filename detection.

    Parameters
    ----------
    checkpoint_type
        Name of the checkpoint handler
    checkpoint_path
        Filename used for detection when the handler name is `sniff`.

    Returns
    -------
    Type[Checkpoint]
        The checkpoint handler class, which may come from an installed plugin.
    """
    checkpoint_type = get_checkpoint_handler_name(
        checkpoint_type, checkpoint_path=checkpoint_path
    )
    discovered_plugins = entry_points(group="git_theta.plugins.checkpoints")
    return discovered_plugins[checkpoint_type].load()
