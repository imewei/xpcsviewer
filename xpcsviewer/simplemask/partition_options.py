"""Validated options for SimpleMask partition computation."""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable
from dataclasses import dataclass, fields
from typing import Any, Literal

import numpy as np

from xpcsviewer.simplemask.utils import (
    ANGULAR_AXES,
    PartitionValidationError,
    plain,
    printable,
)

__all__ = [
    "ANGULAR_AXES",
    "MODES",
    "PartitionOptions",
    "as_integer",
    "least_multiple",
]

MODES: dict[str, tuple[str, str] | None] = {
    "q-phi": ("q", "phi"),
    "x-y": ("x", "y"),
    "ellipse": ("eq", "ephi"),
    "general": None,
}
_ELLIPSE_AXES = ("eq", "ephi")
_COUNT_NAMES = ("dq_num", "sq_num", "dp_num", "sp_num")


def least_multiple(a: int, b: int) -> int:
    """Smallest multiple of ``a`` that is >= ``b``."""
    return -(-b // a) * a


def as_integer(name: str, value: Any) -> int:
    """``value`` as a Python int; floats are rejected, booleans are accepted."""
    if isinstance(value, np.bool_):  # NumPy booleans have no __index__
        return int(value)
    try:
        return operator.index(value)
    except TypeError:
        raise PartitionValidationError(
            f"{name}={printable(value, name)} must be an integer"
        ) from None


def excluded_notes(excluded: dict[str, int], axis0: str) -> list[str]:
    """One note for each reason a partition left pixels out."""
    notes = []
    for key, reason in (
        ("nonfinite", "with non-finite axis values"),
        ("outside_groups", "outside groups"),
        ("nonpositive", f"with {axis0} <= 0"),
    ):
        count = excluded[key]
        if count:
            plural = "" if count == 1 else "s"
            notes.append(f"{count} pixel{plural} {reason} excluded")
    return notes


@dataclass(frozen=True)
class PartitionOptions:
    """Partition settings; ``phi_offset`` is in degrees."""

    axes: tuple[str, str] = ("q", "phi")
    dq_num: int = 10
    sq_num: int = 100
    dp_num: int = 36
    sp_num: int = 360
    style: Literal["linear", "logarithmic"] = "linear"
    phi_offset: float = 0.0
    symmetry_fold: int = 1
    per_group: bool = False

    @property
    def is_ellipse(self) -> bool:
        return self.axes == _ELLIPSE_AXES

    def validate(self, qmap_keys: Iterable[str]) -> None:
        """Raise ``PartitionValidationError`` on the first invalid setting."""
        axes = self.axes
        if not (
            isinstance(axes, tuple)
            and len(axes) == 2
            and all(isinstance(a, str) and a for a in axes)
        ):
            raise PartitionValidationError(
                f"axes={printable(axes, 'axes')} must be a tuple of two axis names"
            )
        if not isinstance(self.style, str) or self.style not in (
            "linear",
            "logarithmic",
        ):
            raise PartitionValidationError(
                f"style={printable(self.style, 'style')} must be "
                "'linear' or 'logarithmic'"
            )
        if not isinstance(self.per_group, bool):
            raise PartitionValidationError(
                f"per_group={printable(self.per_group, 'per_group')} must be a bool"
            )
        counts = {n: as_integer(n, getattr(self, n)) for n in _COUNT_NAMES}
        fold = as_integer("symmetry_fold", self.symmetry_fold)

        for name, value in counts.items():
            if value < 1:
                shown = printable(value, name, conv=plain)
                raise PartitionValidationError(f"{name}={shown} must be at least 1")

        # before the key check: eq/ephi are never Q-map keys
        if not self.is_ellipse and set(axes) & set(_ELLIPSE_AXES):
            raise PartitionValidationError(
                f"axes={printable(axes, 'axes')}: "
                "eq/ephi are valid only as the ellipse pair"
            )

        keys = set(qmap_keys)
        if self.is_ellipse:
            if not {"x", "y"} <= keys:
                raise PartitionValidationError(
                    "ellipse requires 'x' and 'y' in the Q map"
                )
        else:
            if axes[0] == axes[1]:
                raise PartitionValidationError(
                    f"axes must differ, got {printable(axes, 'axes')}"
                )
            for axis in axes:
                if axis not in keys:
                    raise PartitionValidationError(
                        f"unknown axis {printable(axis, 'axis')}"
                    )

        for dynamic, static in (("dq_num", "sq_num"), ("dp_num", "sp_num")):
            d, s = counts[dynamic], counts[static]
            if s % d:
                raise PartitionValidationError(
                    f"{static}={printable(s, static, conv=plain)} must be a multiple "
                    f"of {dynamic}={printable(d, dynamic, conv=plain)}; next valid "
                    "value is "
                    f"{printable(least_multiple(d, s), 'next valid value', conv=plain)}"
                )
        if self.style == "logarithmic" and axes[0] in ANGULAR_AXES:
            raise PartitionValidationError(
                "logarithmic style is not valid on the angular axis "
                f"{printable(axes[0], 'axis')}"
            )
        if fold < 1:
            shown = printable(fold, "symmetry_fold", conv=plain)
            raise PartitionValidationError(f"symmetry_fold={shown} must be at least 1")
        if fold >= 2**32:  # a chosen bound: far above it the int64 sectors break
            shown = printable(fold, "symmetry_fold", conv=plain)
            raise PartitionValidationError(
                f"symmetry_fold={shown} must be less than 2**32"
            )
        try:
            # NumPy's float() silently drops an imaginary part. Read the dtype, not
            # np.iscomplexobj: that calls __array__, which can raise anything.
            dtype = getattr(self.phi_offset, "dtype", None)
            if (
                isinstance(self.phi_offset, complex)
                or getattr(dtype, "kind", "") == "c"
            ):
                raise TypeError
            offset = float(self.phi_offset)
        except (TypeError, ValueError, OverflowError):
            raise PartitionValidationError(
                f"phi_offset={printable(self.phi_offset, 'phi_offset')} must be a number"
            ) from None
        if not math.isfinite(offset):
            raise PartitionValidationError(f"phi_offset={offset} must be finite")
        if (offset != 0 or fold != 1) and not ANGULAR_AXES & set(axes):
            raise PartitionValidationError(
                f"phi_offset and symmetry_fold do not apply: "
                f"no angular axis in {printable(axes, 'axes')}"
            )
        if counts["sq_num"] * counts["sp_num"] >= 2**32:
            raise PartitionValidationError(
                f"{printable(counts['sq_num'], 'sq_num', conv=plain)} x "
                f"{printable(counts['sp_num'], 'sp_num', conv=plain)} static bins "
                "do not fit the 32-bit labels"
            )

    @classmethod
    def from_legacy(
        cls,
        mode: str | None,
        dq_num: int | None,
        sq_num: int | None,
        dp_num: int | None,
        sp_num: int | None,
        style: str | None,
        phi_offset: float | None,
        symmetry_fold: int | None,
    ) -> PartitionOptions:
        """Build options from the old keyword arguments, without validating them.

        ``None`` means the field default. ``mode`` is ``q-phi``, ``x-y``,
        ``ellipse`` or ``A-B`` for any two axis names.
        """
        given: dict[str, Any] = {
            "dq_num": dq_num,
            "sq_num": sq_num,
            "dp_num": dp_num,
            "sp_num": sp_num,
            "style": style,
            "phi_offset": phi_offset,
            "symmetry_fold": symmetry_fold,
        }
        if mode is not None:
            axes = None
            if isinstance(mode, str):
                axes = MODES.get(mode) or tuple(mode.split("-"))
            if axes is None or len(axes) != 2 or not all(axes):
                raise PartitionValidationError(
                    f"mode={printable(mode, 'mode')} must be "
                    "'q-phi', 'x-y', 'ellipse' or 'A-B'"
                )
            given["axes"] = axes
        return cls(**{k: v for k, v in given.items() if v is not None})

    def to_json_dict(self) -> dict[str, Any]:
        """JSON-serializable record of validated options."""
        record = {f.name: getattr(self, f.name) for f in fields(self)}
        for name in (*_COUNT_NAMES, "symmetry_fold"):
            record[name] = as_integer(name, record[name])
        record["phi_offset"] = float(self.phi_offset)
        record["axes"] = list(self.axes)
        mode = next((m for m, a in MODES.items() if a == self.axes), "general")
        return {"mode": mode, **record}
