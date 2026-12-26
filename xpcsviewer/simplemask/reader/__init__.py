"""Qt-free raw detector file reader stack (beamline + format dispatch)."""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from typing import Any

from xpcsviewer.constants.beamlines import READERS, SUPPORTED_BEAMLINES

from .base_reader import FileReader
from .formats import (
    HDF5_SUFFIXES,
    IMM_SUFFIXES,
    RIGAKU_SUFFIXES,
    TIFF_SUFFIXES,
    TIMEPIX_SUFFIXES,
)

logger = logging.getLogger(__name__)

__all__ = [
    "RAW_SOURCES",
    "READERS",
    "SUPPORTED_BEAMLINES",
    "FileReader",
    "RawSource",
    "get_reader",
    "name_filter",
    "source_for_filter",
]


@dataclass(frozen=True)
class RawSource:
    """One entry of the mask editor's raw-file chooser."""

    label: str
    beamline: str  # a key of READERS
    suffixes: tuple[str, ...]  # lower case, with the leading dot


RAW_SOURCES: tuple[RawSource, ...] = (
    RawSource("APS 8-ID-I HDF5", "APS_8IDI", HDF5_SUFFIXES),
    RawSource("APS 9-ID-D HDF5 (reflection)", "APS_9IDD", HDF5_SUFFIXES),
    RawSource("APS 8-ID-I IMM", "APS_8IDI", IMM_SUFFIXES),
    RawSource("APS 8-ID-I Rigaku", "APS_8IDI", RIGAKU_SUFFIXES),
    RawSource("APS 8-ID-I Timepix (optional package)", "APS_8IDI", TIMEPIX_SUFFIXES),
    RawSource("TIFF image (enter geometry by hand)", "NativeFiles", TIFF_SUFFIXES),
)


def name_filter(src: RawSource) -> str:
    """Return the file-dialog name filter of a source."""
    return f"{src.label} ({' '.join('*' + s for s in src.suffixes)})"


def source_for_filter(text: str) -> RawSource:
    """Return the source whose :func:`name_filter` is ``text``.

    Raises:
        ValueError: If no source has that filter.
    """
    for src in RAW_SOURCES:
        if name_filter(src) == text:
            return src
    raise ValueError(f"unknown raw-file filter: {text}")


def get_reader(beamline: str, fname: str, **kwargs: Any) -> FileReader:
    """Construct the reader registered for a beamline.

    Args:
        beamline: A key of :data:`READERS`. The CLI offers only
            :data:`SUPPORTED_BEAMLINES`.
        fname: Path to the data file.
        **kwargs: Additional arguments forwarded to the reader constructor
            (e.g., custom data_path for the format loader).

    Returns:
        A FileReader instance for the specified beamline.

    Raises:
        ValueError: If the beamline is not supported.
    """
    try:
        module, name = READERS[beamline]
    except KeyError:
        raise ValueError(f"unsupported beamline: {beamline}") from None
    reader: type[FileReader] = getattr(importlib.import_module(module), name)
    return reader(fname, **kwargs)
