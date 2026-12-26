"""Scattering-format loaders and extension-based dispatch.

HDF5, IMM, Rigaku 500k (``.bin``), ``.bix``, Rigaku 3M module sets
(``.bin.000`` to ``.bin.005``), TIFF and, with the optional ``timepix_dataset``
package, Timepix are supported.
"""

from __future__ import annotations

import logging
from typing import Any

from .base import ScatteringDataset
from .hdf import HdfDataset
from .imm import ImmDataset
from .rigaku import LAYOUT_500K, LAYOUT_BIX, Rigaku3MDataset, RigakuDataset
from .tiff import TiffDataset
from .timepix import TimepixDataset

logger = logging.getLogger(__name__)

__all__ = [
    "HDF5_SUFFIXES",
    "IMM_SUFFIXES",
    "RIGAKU_SUFFIXES",
    "TIFF_SUFFIXES",
    "TIMEPIX_SUFFIXES",
    "HdfDataset",
    "ImmDataset",
    "Rigaku3MDataset",
    "RigakuDataset",
    "ScatteringDataset",
    "TiffDataset",
    "TimepixDataset",
    "get_format_loader",
]

HDF5_SUFFIXES: tuple[str, ...] = (".h5", ".hdf5", ".hdf")
IMM_SUFFIXES: tuple[str, ...] = (".imm",)
_RIGAKU_500K_SUFFIX = ".bin"
_RIGAKU_3M_SUFFIXES: tuple[str, ...] = tuple(f".bin.00{n}" for n in range(6))
_RIGAKU_BIX_SUFFIX = ".bix"
RIGAKU_SUFFIXES: tuple[str, ...] = (
    _RIGAKU_500K_SUFFIX,
    *_RIGAKU_3M_SUFFIXES,
    _RIGAKU_BIX_SUFFIX,
)
TIFF_SUFFIXES: tuple[str, ...] = (".tif", ".tiff")
TIMEPIX_SUFFIXES: tuple[str, ...] = (".tpx", ".tpx.000")


def get_format_loader(fname: str, **kwargs: Any) -> ScatteringDataset:
    """Return a scattering-format loader appropriate for ``fname``'s extension.

    Recognized extensions: ``.h5``/``.hdf5``/``.hdf``, ``.imm``,
    ``.bin.000`` to ``.bin.005``, ``.bin``, ``.bix``, ``.tif``/``.tiff`` and
    ``.tpx``/``.tpx.000``, in any case.

    Raises:
        ValueError: If the extension is not recognized.
        ImportError: A Timepix file without the ``timepix_dataset`` package.
    """
    if fname.casefold().endswith(HDF5_SUFFIXES):
        logger.info("APS HDF dataset")
        return HdfDataset(fname, **kwargs)
    if fname.casefold().endswith(IMM_SUFFIXES):
        logger.info("IMM dataset")
        return ImmDataset(fname, **kwargs)
    if fname.casefold().endswith(_RIGAKU_3M_SUFFIXES):
        logger.info("Rigaku 3M dataset")
        return Rigaku3MDataset(fname, **kwargs)
    if fname.casefold().endswith(_RIGAKU_500K_SUFFIX):
        logger.info("Rigaku 500k dataset")
        return RigakuDataset(fname, LAYOUT_500K, **kwargs)
    if fname.casefold().endswith(_RIGAKU_BIX_SUFFIX):
        logger.info("Rigaku .bix dataset")
        return RigakuDataset(fname, LAYOUT_BIX, **kwargs)
    if fname.casefold().endswith(TIFF_SUFFIXES):
        logger.info("TIFF dataset")
        return TiffDataset(fname, **kwargs)
    if fname.casefold().endswith(TIMEPIX_SUFFIXES):
        logger.info("Timepix dataset")
        return TimepixDataset(fname, **kwargs)
    raise ValueError(
        f"unsupported dataset file: {fname} "
        "(expected .h5, .hdf5, .hdf, .imm, .bin, .bin.000-.005, .bix, .tif, .tiff, "
        ".tpx or .tpx.000)"
    )
