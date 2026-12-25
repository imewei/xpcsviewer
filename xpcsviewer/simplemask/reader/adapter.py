"""Translate FileReader's (upstream-schema) metadata into SimpleMaskKernel's schema.

Two independent conversion rules -- do not conflate them:

1. Beam center (``beam_center_x``/``beam_center_y`` -> ``bcx``/``bcy``):
   rename only. Both schemas store these in pixels.
2. Length fields (``pixel_size`` -> ``pix_dim``, ``detector_distance`` ->
   ``det_dist``): rename AND convert meters -> millimeters (``x * 1000``).

See docs/superpowers/specs/2026-08-10-multi-format-reader-stack-design.md
for the full rationale, including why this was wrong in the spec's first
draft.
"""

from __future__ import annotations

import math
from typing import Any

_REQUIRED_READER_FIELDS = (
    "energy",
    "beam_center_x",
    "beam_center_y",
    "detector_shape_x",
    "detector_shape_y",
    "pixel_size",
    "detector_distance",
)

# Switches 9-ID-D reflection geometry. Real files load, but the geometry is not
# independently calibrated: it rests on the file's own direct-beam position.
REFLECTION_ENABLED = True


def _swing_degrees(reader_metadata: dict[str, Any], key: str) -> float:
    """Return a swing angle in degrees; absent means 0.0, present must be finite."""
    value = reader_metadata.get(key)
    if value is None:
        return 0.0
    try:
        angle = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a finite scalar, got {value!r}") from exc
    if not math.isfinite(angle):
        raise ValueError(f"{key} must be a finite scalar, got {value!r}")
    return angle


def to_kernel_metadata(reader_metadata: dict[str, Any], stype: str) -> dict[str, Any]:
    """Convert a :class:`~xpcsviewer.simplemask.reader.base_reader.FileReader`
    metadata dict into the schema :meth:`SimpleMaskKernel.read_data` expects.

    Args:
        reader_metadata: ``reader.metadata`` after ``prepare_data()``.
        stype: ``reader.stype`` ("Transmission" or "Reflection").

    Raises:
        KeyError: A field this function needs is missing (a reader bug: the
            readers, and the 8-ID-I placeholder metadata, supply them all).
        ValueError: A swing angle is present but not a finite scalar. Callers
            in the raw-file worker wrap this in ``RawDataReadError``.
        NotImplementedError: ``stype == "Reflection"`` while
            :data:`REFLECTION_ENABLED` is False. Refusing beats silently
            returning unvalidated geometry.
    """
    missing = [f for f in _REQUIRED_READER_FIELDS if f not in reader_metadata]
    if missing:
        raise KeyError(f"reader metadata missing required field(s): {missing}")

    reflection: dict[str, Any] = {}
    if stype == "Reflection":
        if not REFLECTION_ENABLED:
            raise NotImplementedError(
                "reflection geometry not yet validated against a real 9-ID-D file"
            )
        # The detector orientation is already folded into these positions.
        reflection = {
            "alpha_i_deg": reader_metadata["incident_angle"],
            "specular_x": reader_metadata["specular_x"],
            "specular_y": reader_metadata["specular_y"],
        }

    return {
        "bcx": reader_metadata["beam_center_x"],
        "bcy": reader_metadata["beam_center_y"],
        "pix_dim": reader_metadata["pixel_size"] * 1000.0,
        "det_dist": reader_metadata["detector_distance"] * 1000.0,
        "energy": reader_metadata["energy"],
        "shape": (
            reader_metadata["detector_shape_y"],
            reader_metadata["detector_shape_x"],
        ),
        "stype": stype,
        "swing_angle_horizontal": _swing_degrees(
            reader_metadata, "swing_angle_horizontal"
        ),
        "swing_angle_vertical": _swing_degrees(reader_metadata, "swing_angle_vertical"),
        **reflection,
        # The file's own mask (result files); the kernel takes it as its base layer.
        **({"mask": reader_metadata["mask"]} if "mask" in reader_metadata else {}),
    }
