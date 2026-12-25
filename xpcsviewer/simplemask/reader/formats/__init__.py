"""Scattering-format loaders and extension-based dispatch.

HDF5 and IMM are supported.
"""

from __future__ import annotations

import logging
from typing import Any

from .base import ScatteringDataset
from .hdf import HdfDataset
from .imm import ImmDataset

logger = logging.getLogger(__name__)

__all__ = [
    "HDF5_SUFFIXES",
    "HdfDataset",
    "ImmDataset",
    "ScatteringDataset",
    "get_format_loader",
]

HDF5_SUFFIXES: tuple[str, ...] = (".h5", ".hdf5", ".hdf")


def get_format_loader(fname: str, **kwargs: Any) -> ScatteringDataset:
    """Return a scattering-format loader appropriate for ``fname``'s extension.

    Recognized extensions: ``.h5``/``.hdf5``/``.hdf`` and ``.imm``.

    Raises:
        ValueError: If the extension is not recognized.
    """
    if fname.casefold().endswith(HDF5_SUFFIXES):
        logger.info("APS HDF dataset")
        return HdfDataset(fname, **kwargs)
    if fname.casefold().endswith(".imm"):
        logger.info("IMM dataset")
        return ImmDataset(fname, **kwargs)
    raise ValueError(
        f"unsupported dataset file: {fname} (expected .h5, .hdf5, .hdf or .imm)"
    )
