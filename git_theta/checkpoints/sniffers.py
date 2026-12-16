"""Filename detectors for built-in checkpoint handlers."""

from pathlib import PurePath


def is_safetensors(filename: str) -> bool:
    return PurePath(filename).suffix.lower() == ".safetensors"


def is_flax(filename: str) -> bool:
    return PurePath(filename).suffix.lower() == ".msgpack"
