"""APS 8-ID-I reader (transmission SAXS/XPCS)."""

from __future__ import annotations

import logging
from typing import Any

from ..base_reader import LoaderReader
from ..formats import TIFF_SUFFIXES, get_format_loader
from ..metadata import read_nexus_metadata

logger = logging.getLogger(__name__)

# Metadata key -> NeXus HDF5 path.
METADATA_KEYMAPS: dict[str, str] = {
    "energy": "/entry/instrument/incident_beam/incident_energy",
    "detector_distance": "/entry/instrument/detector_1/distance",
    "x_pixel_size": "/entry/instrument/detector_1/x_pixel_size",
    "y_pixel_size": "/entry/instrument/detector_1/y_pixel_size",
    "ccdx": "/entry/instrument/detector_1/position_x",
    "ccdy": "/entry/instrument/detector_1/position_y",
    "ccdx0": "/entry/instrument/detector_1/beam_center_position_x",
    "ccdy0": "/entry/instrument/detector_1/beam_center_position_y",
    "bcx0": "/entry/instrument/detector_1/beam_center_x",
    "bcy0": "/entry/instrument/detector_1/beam_center_y",
    "swing_angle_horizontal": "/entry/instrument/detector_1/flightpath_swing",
    "swing_angle_vertical": "/entry/instrument/detector_1/flightpath_swing_vertical",
}

# Detector swing (degrees); absent in unswung scans, which then read as 0.0.
OPTIONAL_FIELDS: list[str] = ["swing_angle_horizontal", "swing_angle_vertical"]


def get_nexus_metadata(
    fname: str,
    metadata_fname: str | None = None,
    inspected: list[str] | None = None,
    unverified: list[str] | None = None,
) -> dict[str, Any]:
    """Read 8-ID-I NeXus metadata and derive the beam center.

    Args:
        fname: Path to the raw file. When it lacks the metadata, a
            ``*_metadata.hdf`` beside it is used: the one named after it, or the
            only one.
        metadata_fname: Optional path to an external metadata file.
        inspected: Receives every metadata file opened, before it is parsed.
        unverified: Receives the fields whose source files cannot all be listed.

    Returns:
        Dictionary with derived metadata including energy, detector_distance,
        beam_center_x, beam_center_y, and pixel_size.

    Raises:
        KeyError: A required field is missing from the NeXus file.
        FileNotFoundError: No valid metadata source could be located.
    """
    meta, _meta_fname = read_nexus_metadata(
        fname,
        METADATA_KEYMAPS,
        OPTIONAL_FIELDS,
        metadata_fname=metadata_fname,
        inspected=inspected,
        unverified=unverified,
    )

    for key in OPTIONAL_FIELDS:
        if meta.get(key) is None:
            logger.info("%s not found in metadata, set to 0.0 degree", key)
            meta[key] = 0.0

    # Beam center = recorded center + detector translation in pixels.
    # Type: ignore needed because dict values are Any, but arithmetic is safe.
    meta["beam_center_x"] = (
        meta["bcx0"] + (meta["ccdx"] - meta["ccdx0"]) / meta["x_pixel_size"]  # type: ignore[operator]
    )
    meta["beam_center_y"] = (
        meta["bcy0"] + (meta["ccdy"] - meta["ccdy0"]) / meta["y_pixel_size"]  # type: ignore[operator]
    )
    meta["pixel_size"] = meta["x_pixel_size"]

    for key in (
        "bcx0",
        "bcy0",
        "ccdx",
        "ccdy",
        "ccdx0",
        "ccdy0",
        "x_pixel_size",
        "y_pixel_size",
    ):
        meta.pop(key, None)

    return meta


class APS8IDIReader(LoaderReader):
    """Reader for APS 8-ID-I beamline transmission SAXS/XPCS data."""

    def __init__(self, fname: str, **kwargs: Any) -> None:
        """Initialize the APS 8-ID-I reader.

        Args:
            fname: Path to the detector file (HDF5, IMM, Rigaku or Timepix).
            **kwargs: Additional arguments forwarded to the format loader
                (e.g., custom data_path).

        Raises:
            ValueError: A TIFF, which carries no geometry; a metadata file beside
                it belongs to another file.
        """
        if fname.casefold().endswith(TIFF_SUFFIXES):
            raise ValueError(
                "a TIFF image carries no APS 8-ID-I geometry; use --beamline "
                "NativeFiles and enter the geometry by hand"
            )
        # **kwargs forwarded to the format loader (e.g. a future custom
        # data_path override) -- get_reader() passes **kwargs through here,
        # so this constructor must accept and forward them, not swallow them.
        super().__init__(fname, get_format_loader(fname, **kwargs))
        self.ftype: str = "APS_8IDI"
        self.stype: str = "Transmission"

    def _get_metadata(self, metadata_fname: str | None = None) -> dict[str, Any]:
        """Get metadata for this file.

        Args:
            metadata_fname: Optional path to an external metadata file.

        Returns:
            Dictionary of metadata.

        Raises:
            KeyError: A required metadata field is missing.
            FileNotFoundError: Metadata could not be located.

        Note:
            This calls get_nexus_metadata() directly rather than through a
            catch-and-default wrapper. That's deliberate: FileReader.
            get_metadata() (base_reader.py) is the ONE place that catches a
            failure here, falls back to placeholder metadata, and sets
            metadata_is_placeholder. Adding a local try/except in this
            method (or a module-level get_metadata() wrapper, as upstream
            pySimpleMask has) would swallow the exception before the base
            class ever sees it, silently making metadata_is_placeholder
            dead code. Let failures propagate.
        """
        return get_nexus_metadata(
            self.fname,
            metadata_fname=metadata_fname,
            inspected=self._metadata_inputs,
            unverified=self._metadata_unverified,
        )
