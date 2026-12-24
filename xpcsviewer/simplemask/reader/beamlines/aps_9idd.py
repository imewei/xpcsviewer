"""APS 9-ID-D reader (reflection / GISAXS-XPCS)."""

from __future__ import annotations

from typing import Any

import h5py
import numpy as np

from ..base_reader import LoaderReader
from ..exceptions import InvalidMetadataError
from ..formats import HdfDataset
from ..metadata import read_nexus_metadata, real_scalar, require_stored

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

# Accepted unit labels of the fields read as m, keV or degrees; a label is optional.
_DEGREES = ("degrees", "degree", "deg")
_LENGTH_KEYS = (
    "detector_distance",
    "pixel_size",
    "detector_x",
    "detector_y",
    "_bc_det_x0",
    "_bc_det_y0",
    "_sp_det_x0",
    "_sp_det_y0",
)
_UNITS = {
    "energy": ("keV",),
    "incident_angle": _DEGREES,
    "orientation": _DEGREES,
    **dict.fromkeys(_LENGTH_KEYS, ("m",)),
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


def _require_unit(dataset: h5py.Dataset, expected: tuple[str, ...], what: str) -> None:
    """Refuse a unit label other than the one the value is read as."""
    for name in ("units", "unit"):
        if name in dataset.attrs:
            values = np.asarray(dataset.attrs[name]).ravel()
            if values.size != 1:
                raise InvalidMetadataError(
                    f"{what} has {values.size} unit labels, expected {expected[0]!r}"
                )
            label = values[0]
            label = label.decode() if isinstance(label, bytes) else str(label)
            if label.strip() not in expected:
                raise InvalidMetadataError(
                    f"{what} is labelled {label!r}, expected {expected[0]!r}"
                )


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
        InvalidMetadataError: A value is not a finite real scalar or carries
            another unit label, the pixel size is not positive, or the detector
            orientation is unsupported.
    """
    raw, meta_fname = read_nexus_metadata(
        fname,
        METADATA_KEYMAPS,
        metadata_fname=metadata_fname,
        inspected=inspected,
        unverified=unverified,
        sidecar_by_name=True,
    )
    with h5py.File(str(meta_fname), "r") as f:
        for key, path in METADATA_KEYMAPS.items():
            require_stored(f[path], f"{key} ({path}) in {meta_fname}")
            if key in _UNITS:
                _require_unit(f[path], _UNITS[key], f"{key} ({path}) in {meta_fname}")
    meta: dict[str, Any] = {
        key: real_scalar(raw[key], f"{key} ({path}) in {meta_fname}")
        for key, path in METADATA_KEYMAPS.items()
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
