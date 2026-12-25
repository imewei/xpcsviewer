"""Scattering-format loaders and extension-based dispatch.

HDF5, IMM, Rigaku 500k (``.bin``) and ``.bix`` are supported.
"""

from __future__ import annotations

import logging
from typing import Any

from .base import ScatteringDataset
from .hdf import HdfDataset
from .imm import ImmDataset
from .rigaku import LAYOUT_500K, LAYOUT_BIX, RigakuDataset

logger = logging.getLogger(__name__)

__all__ = [
    "HDF5_SUFFIXES",
    "HdfDataset",
    "ImmDataset",
    "RigakuDataset",
    "ScatteringDataset",
    "get_format_loader",
]

HDF5_SUFFIXES: tuple[str, ...] = (".h5", ".hdf5", ".hdf")


def get_format_loader(fname: str, **kwargs: Any) -> ScatteringDataset:
    """Return a scattering-format loader appropriate for ``fname``'s extension.

    Recognized extensions: ``.h5``/``.hdf5``/``.hdf``, ``.imm``,
    ``.bin`` and ``.bix``.

    Raises:
        ValueError: If the extension is not recognized.
    """
    if fname.casefold().endswith(HDF5_SUFFIXES):
        logger.info("APS HDF dataset")
        return HdfDataset(fname, **kwargs)
    if fname.casefold().endswith(".imm"):
        logger.info("IMM dataset")
        return ImmDataset(fname, **kwargs)
    if fname.casefold().endswith(".bin"):
        logger.info("Rigaku 500k dataset")
        return RigakuDataset(fname, LAYOUT_500K, **kwargs)
    if fname.casefold().endswith(".bix"):
        logger.info("Rigaku .bix dataset")
        return RigakuDataset(fname, LAYOUT_BIX, **kwargs)
    raise ValueError(
        f"unsupported dataset file: {fname} "
        "(expected .h5, .hdf5, .hdf, .imm, .bin or .bix)"
    )
