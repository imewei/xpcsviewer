"""Qt-free raw detector file reader stack (beamline + format dispatch)."""

from __future__ import annotations

import importlib
import logging
from typing import Any

from xpcsviewer.constants.beamlines import READERS, SUPPORTED_BEAMLINES

from .base_reader import FileReader

logger = logging.getLogger(__name__)

__all__ = ["READERS", "SUPPORTED_BEAMLINES", "FileReader", "get_reader"]


def get_reader(beamline: str, fname: str, **kwargs: Any) -> FileReader:
    """Construct the reader registered for a beamline.

    Args:
        beamline: A key of :data:`READERS` (``"APS_9IDD"`` and ``"NativeFiles"``
            land in PR2/PR3).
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
