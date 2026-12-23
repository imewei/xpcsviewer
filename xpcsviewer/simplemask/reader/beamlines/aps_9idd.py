"""APS 9-ID-D reader (reflection / GISAXS-XPCS)."""

from __future__ import annotations

import math
from typing import Any

import h5py
import numpy as np

from ..base_reader import LoaderReader
from ..exceptions import InvalidMetadataError
from ..formats import HdfDataset
from ..metadata import read_nexus_metadata

# Metadata key -> NeXus HDF5 path. Keys prefixed with "_" are intermediate.
METADATA_KEYMAPS: dict[str, str] = {
    "energy": "/entry/instrument/incident_beam/incident_energy",
    "detector_distance": "/entry/instrument/detector_1/current_stage_z",
    "pixel_size": "/entry/instrument/detector_1/x_pixel_size",
    "incident_angle": "/entry/sample/rotation_x",
    "exposure_time": "/entry/instrument/detector_1/count_time",
    "detector_x": "/entry/instrument/detector_1/current_stage_x",
    "detector_y": "/entry/instrument/detector_1/current_stage_y",
    "orientation": "/entry/instrument/detector_1/rotation_z",
    "_bcx": "/entry/instrument/detector_1/direct_beam_image_x",
    "_bcy": "/entry/instrument/detector_1/direct_beam_image_y",
    "_bc_det_x0": "/entry/instrument/detector_1/direct_beam_stage_x",
    "_bc_det_y0": "/entry/instrument/detector_1/direct_beam_stage_y",
    "_spx": "/entry/instrument/detector_1/specular_beam_image_x",
    "_spy": "/entry/instrument/detector_1/specular_beam_image_y",
    "_sp_det_x0": "/entry/instrument/detector_1/specular_beam_stage_x",
    "_sp_det_y0": "/entry/instrument/detector_1/specular_beam_stage_y",
}

# rotation_z within this many degrees of 0 or +-180 counts as that orientation
ORIENTATION_TOL_DEG = 0.1
_ROUNDING = 1e-9  # 180.0 - 179.9 is 0.1000000000000227


def get_stage_sign(orientation: float) -> int:
    """Image shift per stage shift: +1 upright (0 deg), -1 rotated 180 deg."""
    angle = (float(orientation) + 180.0) % 360.0 - 180.0  # wrap into [-180, 180)
    if abs(angle) <= ORIENTATION_TOL_DEG + _ROUNDING:
        return 1
    if 180.0 - abs(angle) <= ORIENTATION_TOL_DEG + _ROUNDING:
        return -1
    raise InvalidMetadataError(
        f"detector orientation {orientation} deg "
        f"({METADATA_KEYMAPS['orientation']}) is not supported; "
        "expected 0 or +-180 deg"
    )


def _real_scalar(value: object, key: str, meta_fname: object) -> float:
    """``value`` as a float64, refusing anything but a finite real number."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(value)
    ):
        raise InvalidMetadataError(
            f"{key} ({METADATA_KEYMAPS[key]}) in {meta_fname} must be a finite "
            f"real scalar, got {value!r}"
        )
    return float(value)


def get_nexus_metadata(
    fname: str,
    metadata_fname: str | None = None,
    inspected: list[str] | None = None,
    unverified: list[str] | None = None,
) -> dict[str, Any]:
    """Read 9-ID-D NeXus metadata and derive the beam and specular positions.

    Args:
        fname: Path to the NeXus HDF5 data file.
        metadata_fname: Optional path to an external metadata file.
        inspected: Receives every metadata file opened, before it is parsed.
        unverified: Receives the fields whose source files cannot all be listed.

    Returns:
        SI-unit metadata with ``beam_center_x``/``beam_center_y`` and
        ``specular_x``/``specular_y`` in pixels.

    Raises:
        FileNotFoundError: No metadata source holds every field.
        InvalidMetadataError: A value is not a finite real scalar, the pixel
            size is not positive, or the detector orientation is unsupported.
    """
    raw, meta_fname = read_nexus_metadata(
        fname,
        METADATA_KEYMAPS,
        metadata_fname=metadata_fname,
        inspected=inspected,
        unverified=unverified,
    )
    with h5py.File(str(meta_fname), "r") as f:
        for key, path in METADATA_KEYMAPS.items():
            dset = f[path]
            # HDF5 answers with a fill value for a dataset never written, and for
            # a virtual one whose source is missing or partly written. External
            # storage is left to HDF5, which fails on a missing raw file.
            stored = dset.external or dset.id.get_storage_size()
            if dset.is_virtual or not stored:
                raise InvalidMetadataError(
                    f"{key} ({path}) in {meta_fname} is virtual or was never "
                    "written; HDF5 may answer with a fill value"
                )
    meta: dict[str, Any] = {
        key: _real_scalar(raw[key], key, meta_fname) for key in METADATA_KEYMAPS
    }
    meta["meta_fname"] = meta_fname

    pixel_size = meta["pixel_size"]
    if pixel_size <= 0:
        raise InvalidMetadataError(
            f"pixel_size ({METADATA_KEYMAPS['pixel_size']}) in {meta_fname} "
            f"must be positive, got {pixel_size}"
        )
    sign = get_stage_sign(meta["orientation"])

    for name, image, stage, origin in (
        ("beam_center_x", "_bcx", "detector_x", "_bc_det_x0"),
        ("beam_center_y", "_bcy", "detector_y", "_bc_det_y0"),
        ("specular_x", "_spx", "detector_x", "_sp_det_x0"),
        ("specular_y", "_spy", "detector_y", "_sp_det_y0"),
    ):
        shift = sign * (meta[stage] - meta[origin]) / pixel_size
        meta[name] = meta[image] + shift  # not rounded: float64 as computed

    return {key: value for key, value in meta.items() if not key.startswith("_")}


class APS9IDDReader(LoaderReader):
    """Reader for APS 9-ID-D reflection (GISAXS) XPCS data.

    Never substitutes placeholder geometry: an unreadable value raises.
    """

    allow_placeholder = False

    def __init__(self, fname: str) -> None:
        super().__init__(fname, HdfDataset(fname, data_path="/entry/data/data"))
        self.ftype = "APS_9IDD"
        self.stype = "Reflection"

    def _get_metadata(self, metadata_fname: str | None = None) -> dict[str, Any]:
        return get_nexus_metadata(
            self.fname,
            metadata_fname=metadata_fname,
            inspected=self._metadata_inputs,
            unverified=self._metadata_unverified,
        )
