"""Choose a reader from what a file contains, not only from the beamline."""

from __future__ import annotations

from typing import Any, Literal

import h5py

from . import get_reader
from .base_reader import FileReader
from .beamlines.xpcs_result import XPCSResultReader


def classify_hdf(fname: str) -> Literal["result", "artifact", "other"]:
    """Tell an XPCS result file from a file this project derived, and from the rest.

    "artifact" is any file with the root attribute ``xpcsviewer_artifact`` (the g2
    regroup export also has ``/xpcs``); "other" includes files that are not HDF5.
    """
    try:
        with h5py.File(fname, "r") as f:
            if "xpcsviewer_artifact" in f.attrs:
                return "artifact"
            return "result" if isinstance(f.get("/xpcs"), h5py.Group) else "other"
    except OSError:
        return "other"


def get_handler(beamline: str, fname: str, **kwargs: Any) -> FileReader:
    """Construct the reader for ``fname``: a result file's own, else the beamline's.

    ``kwargs`` configure the beamline's reader; a result file takes none.

    Raises:
        ValueError: A derived artifact, a result file under a reflection beamline,
            or an unsupported beamline.
    """
    kind = classify_hdf(fname)
    if kind == "artifact":
        raise ValueError("derived xpcsviewer artifact, not a result file")
    if kind == "result":
        if beamline == "APS_9IDD":
            raise ValueError("result files carry no reflection geometry")
        return XPCSResultReader(fname)  # the options are the raw reader's
    return get_reader(beamline, fname, **kwargs)
