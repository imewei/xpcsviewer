"""One-page PDF/PNG report of a Q-map partition record.

The report is drawn from a ``PartitionFile`` (a saved file or an unsaved
``build_partition_record()``): blemish, scattering x mask (log), mask,
beam-centre crop, static map and dynamic map, a header with the geometry and a
footer with the provenance. It is published with ``publish_file`` (atomic,
no-clobber) from a bare matplotlib ``Figure``; ``pyplot`` is never imported, so
the module is safe in a headless process.

Registration of an external image (``check_image_registration``) compares the
loader's kernel-unit metadata with the record's geometry in the on-image pixel
frame, where the file's ``beam_center_x/y`` lives (``image_beam_center``).
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal, cast

import numpy as np
from matplotlib import colormaps, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties

from xpcsviewer.simplemask.partition_file import (
    _GEOMETRY_KEYS,
    PartitionFile,
    _decode,
    _is_text,
    _loads_unique,
    layout_version_of,
    partition_digest,
    validate_partition,
)
from xpcsviewer.simplemask.utils import PartitionValidationError
from xpcsviewer.utils.atomic_publish import (
    FileIdentity,
    check_destination,
    check_file_name,
    destination_exists,
    publish_file,
)

ImageRegistration = Literal["file", "registered", "accepted-unregistered"]
Orientation = Literal["landscape", "portrait"]

_PAGE_INCHES = {"landscape": (11.0, 8.5), "portrait": (8.5, 11.0)}
_DPI = 150
_INK = "black"
_PAPER = "white"
# Every colour and the TeX switch the report relies on, set explicitly so that no
# caller style (dark backgrounds, usetex) reaches the text, ticks, axes or page.
_REPORT_RC: dict[str, object] = {
    "text.usetex": False,
    # The fitter measures with these; the drawn text must not inherit a caller's.
    "font.family": ["sans-serif"],
    "font.style": "normal",
    "font.variant": "normal",
    "font.weight": "normal",
    "font.stretch": "normal",
    "font.size": 10.0,
    "text.color": _INK,
    "axes.labelcolor": _INK,
    "axes.titlecolor": _INK,
    "axes.edgecolor": _INK,
    "axes.facecolor": _PAPER,
    "xtick.color": _INK,
    "ytick.color": _INK,
    "xtick.labelcolor": _INK,
    "ytick.labelcolor": _INK,
    "grid.color": "0.8",
    "legend.facecolor": _PAPER,
    "legend.edgecolor": _INK,
    "legend.labelcolor": _INK,
    "patch.edgecolor": _INK,
    "figure.facecolor": _PAPER,
    "figure.edgecolor": _PAPER,
    "savefig.facecolor": _PAPER,
    "savefig.edgecolor": _PAPER,
    "savefig.bbox": "standard",
    "savefig.pad_inches": 0.1,
    "savefig.dpi": "figure",
    "figure.constrained_layout.use": False,
    "figure.autolayout": False,
    "figure.frameon": True,
    "savefig.transparent": False,
    # Appearance of axes, ticks, text and the file writers: the matplotlib defaults.
    # (axes.prop_cycle, image.* and lines.* were checked: every colour, cmap,
    # interpolation and line the report draws is passed explicitly.)
    "axes.grid": False,
    "axes.linewidth": 0.8,
    "axes.titlepad": 6.0,
    "axes.labelpad": 4.0,
    "axes.titleweight": "normal",
    "axes.titlelocation": "center",
    "axes.labelweight": "normal",
    "axes.axisbelow": "line",
    "axes.spines.left": True,
    "axes.spines.bottom": True,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.formatter.use_mathtext": False,
    "xaxis.labellocation": "center",
    "yaxis.labellocation": "center",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.pad": 3.5,
    "ytick.major.pad": 3.5,
    "xtick.top": False,
    "xtick.bottom": True,
    "ytick.left": True,
    "ytick.right": False,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "font.sans-serif": ["DejaVu Sans"],
    "text.antialiased": True,
    "patch.antialiased": True,
    "path.sketch": None,
    "pdf.compression": 6,
    "pdf.fonttype": 3,
    "pdf.use14corefonts": False,
    "pdf.inheritcolor": False,
}
_MARGIN = 0.45  # inches, every side
_TITLE_PT, _HEAD_PT, _FOOT_PT, _PANEL_PT, _TICK_PT = 11.0, 8.0, 6.5, 8.0, 6.0
_LINE_SPACING = 1.4
# The PDF backend measures text a little differently from the Agg renderer used to
# measure it here; keep this share of the width free.
_WIDTH_SAFETY = 0.97
_MAX_LISTED_INPUTS = 6
_MAX_BASENAME = 40

_NO_IMAGE = "not available: no scattering image in file; pass --dataset"
_NO_POSITIVE = "not available: no positive finite scattering inside the mask"
_OUTSIDE = "not available: beam centre outside the detector"

# Geometry compared in this order by ``check_image_registration``.
_REL_TOL = 1e-6  # distance, pixel size, energy, extra numeric fields
_SWING_ATOL_DEG = 1e-9
_CENTRE_ATOL_PX = 0.01
_SWING_KEYS = ("swing_angle_horizontal", "swing_angle_vertical")


# ----------------------------------------------------------------- small helpers


def report_format(path: str | os.PathLike[str]) -> Literal["pdf", "png"]:
    """The output format from the suffix (case-insensitive); the one rule shared by
    the renderer, the CLI preflights and the GUI.

    Raises:
        ValueError: the suffix is not ``.pdf`` or ``.png`` (a name such as
            ``.pdf`` has no suffix).
    """
    check_file_name(path)  # before Path() hides a trailing separator
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".png":
        return "png"
    raise ValueError(
        f"report file name must end in .pdf or .png, got {os.fspath(path)!r}"
    )


def describe_frames(
    frame_range: tuple[int, int] | None, frame_count: int | None, frame_note: str
) -> str:
    """The frame text of the image line.

    ``frames [b, e) of n`` for a range (``of n`` when the count is known), with
    `` (<note>)`` appended when the note is not empty. Without a range: the note,
    or ``single image`` only when the note is empty. A missing range is never
    inferred to be a single image by the callers.
    """
    if frame_range is None:
        return frame_note or "single image"
    begin, end = frame_range
    text = f"frames [{begin}, {end})"
    if frame_count is not None:
        text += f" of {frame_count}"
    if frame_note:
        text += f" ({frame_note})"
    return text


def for_report(record: PartitionFile) -> PartitionFile:
    """A copy of an unsaved record with the layout version the writer would store."""
    return dataclasses.replace(
        record,
        attrs={**record.attrs, "layout_version": layout_version_of(record)},
    )


def _basename(path: str) -> str:
    """Last component by the rules of the path's own flavour: a drive letter or a
    leading ``\\\\`` marks a Windows path, anything else is POSIX, where a
    backslash is an ordinary name character."""
    windows = re.match(r"[A-Za-z]:|\\\\", path)
    return (PureWindowsPath(path) if windows else PurePosixPath(path)).name


def _escape(text: str) -> str:
    """Line breaks, tabs and other non-printable characters as ``\\n``, ``\\t``,
    ``\\xNN`` (``\\uNNNN``/``\\UNNNNNNNN`` above 0xFF)."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch.isprintable():
            out.append(ch)
        elif code < 0x100:
            out.append(f"\\x{code:02x}")
        elif code < 0x10000:
            out.append(f"\\u{code:04x}")
        else:
            out.append(f"\\U{code:08x}")
    return "".join(out)


def _shorten(text: str, kept: int) -> str:
    """``text`` cut in the middle to ``kept`` original characters plus an ellipsis."""
    if kept >= len(text):
        return text
    head, tail = (kept + 1) // 2, kept // 2
    return text[:head] + "…" + (text[len(text) - tail :] if tail else "")


class _Fitter:
    """Measures text with the Agg renderer and truncates it to a pixel width."""

    def __init__(self, fig: Figure) -> None:
        self._renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]

    def width(self, text: str, size: float, weight: str = "normal") -> float:
        prop = FontProperties(size=size, weight=weight)
        width, _, _ = self._renderer.get_text_width_height_descent(text, prop, False)
        return float(width)

    def fit(
        self,
        text: str,
        size: float,
        available: float,
        *,
        prefix: str = "",
        weight: str = "normal",
    ) -> str:
        """``prefix + text`` with ``text`` escaped and, if it does not fit
        ``available`` pixels, cut in the middle until it does."""
        text = _escape(text)
        if self.width(prefix + text, size, weight) <= available:
            return prefix + text
        low, high = 0, len(text)  # largest kept count that fits
        while low < high:
            mid = (low + high + 1) // 2
            if self.width(prefix + _shorten(text, mid), size, weight) <= available:
                low = mid
            else:
                high = mid - 1
        return prefix + _shorten(text, low)


def _json_value(raw: Any) -> Any:
    """Decoded JSON of a text attribute; ``None`` when it is not text, not JSON,
    has a repeated key or nests too deeply."""
    text = _decode(raw)
    if not isinstance(text, str):
        return None
    try:
        return _loads_unique(text, "attribute")
    except (PartitionValidationError, ValueError, RecursionError):
        return None


def _options_text(attrs: Mapping[str, Any]) -> str | None:
    """Display text of ``partition_options``; ``None`` when unreadable. Absent reads
    as ``"none recorded"``."""
    if "partition_options" not in attrs:
        return "none recorded"
    options = _json_value(attrs["partition_options"])
    if not isinstance(options, dict):
        return None
    try:
        return json.dumps(options, sort_keys=True, ensure_ascii=False)
    except (ValueError, TypeError, RecursionError):
        return None


def _combined_entries(attrs: Mapping[str, Any]) -> list[tuple[str, str]] | None:
    """``(path, content_sha256)`` per ``combined_from`` entry; ``None`` when the
    attribute is not a non-empty list of objects with text ``path`` and digest."""
    entries = _json_value(attrs["combined_from"])
    if not isinstance(entries, list) or not entries:
        return None
    found: list[tuple[str, str]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            return None
        path, digest = entry.get("path"), entry.get("content_sha256")
        if not isinstance(path, str) or not isinstance(digest, str):
            return None
        found.append((path, digest))
    return found


def _own_frames(record: PartitionFile) -> str | None:
    """Frame text from the record's ``source_frames``; ``None`` when unreadable."""
    frames = _json_value(record.attrs["source_frames"])
    if not isinstance(frames, dict):
        return None
    try:
        begin, end, total = (int(frames[k]) for k in ("begin", "end", "total"))
    except (KeyError, TypeError, ValueError):
        return None
    return describe_frames((begin, end), total, record.frame_note)


# ---------------------------------------------------------------- registration


def image_beam_center(image_metadata: Mapping[str, Any]) -> tuple[float, float]:
    """On-image centre of kernel-unit metadata (the writer's formula).

    ``bcx + det_dist / pix_dim * tan(swing_h)`` and ``bcy + det_dist / pix_dim *
    tan(swing_v)``; ``det_dist`` and ``pix_dim`` share a unit, so the ratio is
    unit-free. An absent swing is 0.

    Raises:
        KeyError: ``bcx``, ``bcy``, ``det_dist`` or ``pix_dim`` is missing.
        ValueError: ``pix_dim`` is not positive.
    """
    for key in ("bcx", "bcy", "det_dist", "pix_dim"):
        if key not in image_metadata:
            raise KeyError(f"image metadata has no {key}")
    pix_dim = float(image_metadata["pix_dim"])
    if not pix_dim > 0:
        raise ValueError(f"pix_dim must be positive, got {pix_dim}")
    scale = float(image_metadata["det_dist"]) / pix_dim
    centre = []
    for axis, swing_key in (("bcx", _SWING_KEYS[0]), ("bcy", _SWING_KEYS[1])):
        swing = _swing_number(image_metadata, swing_key)
        with np.errstate(all="ignore"):  # tan of an extreme swing is nan or huge
            shift = scale * float(np.tan(np.deg2rad(swing)))
        centre.append(float(image_metadata[axis]) + shift)
    return centre[0], centre[1]


def _record_number(geometry: Mapping[str, Any], key: str) -> float:
    if key not in geometry:
        raise PartitionValidationError(f"{key} missing in the Q-map")
    return float(geometry[key])


def _meta_number(meta: Mapping[str, Any], key: str) -> float:
    value = meta.get(key)
    if value is None:
        raise PartitionValidationError(f"{key} missing in the image metadata")
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise PartitionValidationError(
            f"{key}: image metadata value is not a number, got {value!r}"
        )
    return float(value)


def _swing_number(meta: Mapping[str, Any], key: str) -> float:
    """The swing angle in degrees: 0 only when the key is absent. A supplied value
    that is not a number (``""``, ``None``, ``[]``, a bool) is refused, not read as 0."""
    if key not in meta:
        return 0.0
    if meta[key] is None:  # supplied, so not "absent"
        raise PartitionValidationError(
            f"{key}: image metadata value is not a number, got None"
        )
    return _meta_number(meta, key)


def _relatively_close(a: Any, b: Any, rtol: float) -> bool:
    # inf <= rtol * inf would pass: both operands must be finite (False for NaN too)
    return (
        bool(np.isfinite(a))
        and bool(np.isfinite(b))
        # divided, not multiplied: rtol * subnormal rounds up to a whole ulp
        and (a == b or abs(a - b) / max(abs(a), abs(b)) <= rtol)  # a != b: max > 0
    )


def check_image_registration(
    record: PartitionFile, image_metadata: Mapping[str, Any]
) -> None:
    """Refuse an image whose acquisition differs from the record's.

    ``image_metadata`` is in kernel units (mm, unswung stored centre) as
    ``load_raw_average`` returns it. Compared in this order, refusing on the first
    difference: ``stype`` (exact), the swing angles (``atol=1e-9`` deg), distance,
    pixel size and energy (``rtol=1e-6``, on metres), the on-image beam centre
    (absolute 0.01 px), then every other geometry field of the record (strings
    exact, numbers ``rtol=1e-6``). A missing field is a refusal; nothing is
    defaulted except an absent image swing, which means 0.

    Raises:
        PartitionValidationError: naming the first differing or missing field.
    """
    geometry = record.geometry
    if "stype" not in geometry:
        raise PartitionValidationError("stype missing in the Q-map")
    stype = image_metadata.get("stype")
    if stype is None:
        raise PartitionValidationError("stype missing in the image metadata")
    if geometry["stype"] != stype:
        raise PartitionValidationError(
            f"stype differs: Q-map {geometry['stype']!r}, image {stype!r}"
        )
    for key in _SWING_KEYS:
        mine = _record_number(geometry, key)
        theirs = _swing_number(image_metadata, key)
        if not abs(mine - theirs) <= _SWING_ATOL_DEG:
            raise PartitionValidationError(
                f"{key} differs: Q-map {mine:.9g} deg, image {theirs:.9g} deg"
            )
    for key, meta_key, unit in (
        ("detector_distance_m", "det_dist", "m"),
        ("pixel_size_m", "pix_dim", "m"),
        ("energy_kev", "energy", "keV"),
    ):
        mine = _record_number(geometry, key)
        theirs = _meta_number(image_metadata, meta_key)
        if meta_key != "energy":
            theirs /= 1000.0  # kernel millimetres to metres
        if not _relatively_close(mine, theirs, _REL_TOL):
            raise PartitionValidationError(
                f"{key} differs: Q-map {mine:.9g} {unit}, image {theirs:.9g} {unit}"
            )
    for key in ("bcx", "bcy", "det_dist", "pix_dim"):
        _meta_number(image_metadata, key)
    centre = image_beam_center(image_metadata)
    for key, theirs in zip(("beam_center_x", "beam_center_y"), centre, strict=True):
        mine = _record_number(geometry, key)
        if not abs(mine - theirs) <= _CENTRE_ATOL_PX:
            raise PartitionValidationError(
                f"{key} differs: Q-map {mine:.9g} px, image {theirs:.9g} px "
                "(on-image frame)"
            )
    for key in sorted(set(geometry) - _GEOMETRY_KEYS):
        if key not in image_metadata:
            raise PartitionValidationError(f"{key} missing in the image metadata")
        mine, theirs = geometry[key], image_metadata[key]
        numbers = all(
            isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, bool)
            for v in (mine, theirs)
        )
        # float64, or np.longdouble when either is: 1e-400 and 2e-400 must stay apart
        wide = np.longdouble if np.longdouble in (type(mine), type(theirs)) else float
        same = (
            _relatively_close(wide(mine), wide(theirs), _REL_TOL)
            if numbers
            else bool(mine == theirs)
        )
        if not same:
            raise PartitionValidationError(
                f"{key} differs: Q-map {mine!r}, image {theirs!r}"
            )


# --------------------------------------------------------------------- figure


def _check_arguments(
    record: PartitionFile,
    scattering: np.ndarray | None,
    image_registration: ImageRegistration | None,
    crop_half_size: int,
    orientation: str,
) -> np.ndarray | None:
    """Refuse a bad argument combination; return the external image as an array."""
    if (
        isinstance(crop_half_size, bool)
        or not isinstance(crop_half_size, (int, np.integer))
        or crop_half_size < 1
    ):
        raise ValueError(
            f"crop_half_size must be a positive integer, got {crop_half_size!r}"
        )
    if orientation not in _PAGE_INCHES:
        raise ValueError(
            f"orientation must be 'landscape' or 'portrait', got {orientation!r}"
        )
    if scattering is None:
        if image_registration not in (None, "file"):
            raise ValueError(
                f"image_registration {image_registration!r} needs a scattering "
                "image; without one only None or 'file' is allowed"
            )
        return None
    if image_registration not in ("registered", "accepted-unregistered"):
        raise ValueError(
            "image_registration must be 'registered' or 'accepted-unregistered' "
            f"for a scattering image, got {image_registration!r}"
        )
    image = np.asarray(scattering)
    if image.shape != record.mask.shape:
        raise ValueError(
            f"scattering shape {image.shape} does not match mask shape "
            f"{record.mask.shape}"
        )
    if image.dtype.kind not in "biuf":
        raise ValueError(f"scattering must be real numbers, got dtype {image.dtype}")
    return image


def _log_image(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, bool]:
    """``log10`` of exactly the ``mask & isfinite & (> 0)`` pixels, NaN elsewhere."""
    # float64 at least, but a wider input keeps its range: 1e400 is finite there
    values = np.asarray(image, dtype=np.result_type(image.dtype, np.float64))
    chosen = mask.astype(bool) & np.isfinite(values) & (values > 0)
    shown = np.full(values.shape, np.nan)
    shown[chosen] = np.log10(values[chosen])
    return shown, bool(chosen.any())


def _crop_window(centre: float, half: int, size: int) -> tuple[int, int] | None:
    """``[ci - half, ci + half)`` clipped to ``[0, size)``, ``ci`` the pixel nearest
    ``centre`` with ties up (the centre of pixel ``i`` is at coordinate ``i``);
    ``None`` if empty."""
    if not math.isfinite(centre):
        return None
    # not floor(centre + 0.5): that sum rounds 0.49999999999999994 up to 1.0
    f = math.floor(centre)
    ci = f + 1 if centre - f >= 0.5 else f
    low, high = max(0, ci - half), min(size, ci + half)
    return (low, high) if low < high else None


def _message(ax: Any, fitter: _Fitter, text: str) -> None:
    """A centred note in an empty panel, shrunk to fit the panel width."""
    ax.set_xticks([])
    ax.set_yticks([])
    size = _FOOT_PT
    room = ax.get_window_extent().width * 0.94
    width = fitter.width(text, size)
    if width > room:
        size = max(3.0, size * room / width)
    ax.text(
        0.5,
        0.5,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=size,
        color=_INK,
        parse_math=False,
    )


def _footer_lines(
    record: PartitionFile,
    image: np.ndarray | None,
    scattering: np.ndarray | None,
    image_registration: ImageRegistration | None,
    registration_note: str | None,
    image_note: str | None,
) -> list[tuple[str, str]]:
    """``(prefix, value)`` per footer line; the value is escaped and fitted later."""
    attrs = record.attrs
    unreadable = "provenance unreadable: "
    lines: list[tuple[str, str]] = []

    options = _options_text(attrs)
    if options is None:
        lines.append((unreadable, "partition_options"))
    else:
        lines.append(("partition_options: ", options))
    layout = attrs.get("layout_version")
    lines.append(("layout_version: ", "not stored" if layout is None else str(layout)))
    lines.append(("content_sha256: ", partition_digest(record)[:16]))
    lines.append(("source_file: ", record.source_file or "(none)"))
    lines.append(("length_unit_source: ", record.length_unit_source))

    if image_note:
        lines.append(("image: ", image_note))
    elif scattering is not None:
        lines.append(("image: ", "frame provenance unavailable (external image)"))
    elif "source_frames" in attrs:
        frames = _own_frames(record)
        lines.append(
            (unreadable, "source_frames") if frames is None else ("image: ", frames)
        )
    elif record.frame_note:
        lines.append(("image: ", record.frame_note))
    else:
        lines.append(("image: ", "no frame range recorded"))
    if "combine_note" in attrs:  # what the combination left out; apart from image:
        note = _decode(attrs["combine_note"])
        lines.append(
            ("combined: ", note) if _is_text(note) else (unreadable, "combine_note")
        )

    if image_registration == "accepted-unregistered":
        state = "image not registered to partition geometry"
    elif image_registration == "registered":
        state = "image registered to partition geometry"
    elif image is not None:
        state = "image registration: the file's own image"
    else:
        state = "image registration: no image"
    lines.append(("", state + (f" ({registration_note})" if registration_note else "")))

    if "combined_from" in attrs:
        entries = _combined_entries(attrs)
        if entries is None:
            lines.append((unreadable, "combined_from"))
        else:
            for path, digest in entries[:_MAX_LISTED_INPUTS]:
                base = _shorten(
                    _escape(_basename(path) or path),
                    _MAX_BASENAME - 1,
                )
                lines.append(("combined from: ", f"{base} ({digest[:16]})"))
            if len(entries) > _MAX_LISTED_INPUTS:
                more = len(entries) - _MAX_LISTED_INPUTS
                lines.append(("", f"and {more} more (see combined_from)"))
    return lines


def build_report_figure(
    record: PartitionFile,
    *,
    scattering: np.ndarray | None,
    image_registration: ImageRegistration | None,
    registration_note: str | None = None,
    image_note: str | None,
    crop_half_size: int,
    orientation: Orientation,
    title: str | None,
) -> Figure:
    """The one-page report as a matplotlib ``Figure`` (no ``pyplot``), drawn in the
    report's own colours whatever style is active; see ``_build_report_figure``."""
    with rc_context(cast("dict[Any, Any]", _REPORT_RC)):  # stub wants Literal keys
        return _build_report_figure(
            record,
            scattering=scattering,
            image_registration=image_registration,
            registration_note=registration_note,
            image_note=image_note,
            crop_half_size=crop_half_size,
            orientation=orientation,
            title=title,
        )


def _build_report_figure(
    record: PartitionFile,
    *,
    scattering: np.ndarray | None,
    image_registration: ImageRegistration | None,
    registration_note: str | None = None,
    image_note: str | None,
    crop_half_size: int,
    orientation: Orientation,
    title: str | None,
) -> Figure:
    """The one-page report as a matplotlib ``Figure`` (no ``pyplot``).

    The image shown is ``scattering`` when given, else the record's own, else none;
    see ``render_partition_report`` for the argument rules.

    Raises:
        ValueError: an argument is invalid (shape, registration state, crop size,
            orientation).
    """
    external = _check_arguments(
        record, scattering, image_registration, crop_half_size, orientation
    )
    image = external if external is not None else record.scattering
    page_w, page_h = _PAGE_INCHES[orientation]
    fig = Figure(
        figsize=(page_w, page_h),
        dpi=_DPI,
        facecolor=_PAPER,
        edgecolor=_PAPER,
    )
    fig.set_layout_engine("none")  # the explicit GridSpec margins, not the rcs
    FigureCanvasAgg(fig)
    fitter = _Fitter(fig)
    room = (page_w - 2 * _MARGIN) * _DPI * _WIDTH_SAFETY  # pixels per text line

    geometry = record.geometry
    height, width = record.mask.shape
    centre_x, centre_y = (
        float(geometry["beam_center_x"]),
        float(geometry["beam_center_y"]),
    )
    masked = 100.0 * (1.0 - float(np.mean(record.mask.astype(bool))))
    header = [
        (_TITLE_PT, "bold", title if title is not None else "partition report"),
        (
            _HEAD_PT,
            "normal",
            f"shape: {height} x {width} px    beam centre: ({centre_x:.4g}, "
            f"{centre_y:.4g}) px    masked: {masked:.4g}%",
        ),
        (
            _HEAD_PT,
            "normal",
            f"energy: {geometry['energy_kev']:.4g} keV    distance: "
            f"{geometry['detector_distance_m']:.4g} m    pixel size: "
            f"{geometry['pixel_size_m'] * 1e6:.1f} µm",
        ),
    ]
    footer = _footer_lines(
        record, image, external, image_registration, registration_note, image_note
    )

    def line_inches(size: float) -> float:
        return size * _LINE_SPACING / 72.0

    top = _MARGIN * 0.8
    for size, weight, text in header:
        fig.text(
            _MARGIN / page_w,
            1.0 - top / page_h,
            fitter.fit(text, size, room, weight=weight),
            fontsize=size,
            fontweight=weight,
            color=_INK,
            va="top",
            ha="left",
            parse_math=False,
        )
        top += line_inches(size)
    foot = _MARGIN * 0.8 + len(footer) * line_inches(_FOOT_PT)
    for i, (prefix, value) in enumerate(footer):
        fig.text(
            _MARGIN / page_w,
            (foot - i * line_inches(_FOOT_PT)) / page_h,
            fitter.fit(value, _FOOT_PT, room, prefix=prefix),
            fontsize=_FOOT_PT,
            fontweight="normal",
            color=_INK,
            va="top",
            ha="left",
            parse_math=False,
        )

    rows, cols = (2, 3) if orientation == "landscape" else (3, 2)
    grid = fig.add_gridspec(
        rows,
        cols,
        left=_MARGIN / page_w,
        right=1.0 - _MARGIN / page_w,
        top=1.0 - (top + 0.1) / page_h,
        bottom=(foot + 0.2) / page_h,
        wspace=0.4,
        hspace=0.3,
    )
    axes = [fig.add_subplot(grid[i // cols, i % cols]) for i in range(6)]

    def set_up(ax: Any, panel_title: str) -> None:
        ax.set_title(panel_title, fontsize=_PANEL_PT, color=_INK)
        ax.tick_params(labelsize=_TICK_PT)

    def draw_image(ax: Any, data: Any, **kw: Any) -> Any:
        shown = ax.imshow(
            data, interpolation="nearest", aspect="equal", origin="upper", **kw
        )
        ax.set_autoscale_on(False)  # the marker must not move the limits
        ax.plot([centre_x], [centre_y], "+", color="red", markersize=8)
        return shown

    gray = colormaps["gray"]
    set_up(axes[0], "blemish")
    draw_image(axes[0], record.blemish, cmap=gray, vmin=0, vmax=1)
    set_up(axes[2], "mask")
    draw_image(axes[2], record.mask, cmap=gray, vmin=0, vmax=1)

    set_up(axes[1], "scattering x mask (log10)")
    set_up(axes[3], "beam-centre crop")
    if image is None:
        _message(axes[1], fitter, _NO_IMAGE)
        _message(axes[3], fitter, _NO_IMAGE)
    else:
        logged, any_chosen = _log_image(image, record.mask)
        if not any_chosen:
            _message(axes[1], fitter, _NO_POSITIVE)
        else:
            lo, hi = float(np.nanmin(logged)), float(np.nanmax(logged))
            full = draw_image(axes[1], logged, cmap="viridis", vmin=lo, vmax=hi)
            colourbar = fig.colorbar(full, ax=axes[1], fraction=0.046, pad=0.03)
            colourbar.ax.tick_params(labelsize=_TICK_PT)
        cols_range = _crop_window(centre_x, int(crop_half_size), width)
        rows_range = _crop_window(centre_y, int(crop_half_size), height)
        if cols_range is None or rows_range is None:
            _message(axes[3], fitter, _OUTSIDE)
        else:
            (c0, c1), (r0, r1) = cols_range, rows_range
            window = logged[r0:r1, c0:c1]
            if not np.isfinite(window).any():
                _message(axes[3], fitter, _NO_POSITIVE)
            else:
                draw_image(
                    axes[3],
                    window,
                    cmap="viridis",
                    vmin=float(np.nanmin(window)),
                    vmax=float(np.nanmax(window)),
                    extent=(c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5),
                )

    palette = colormaps["tab20"]
    for ax, prefix in ((axes[4], "static"), (axes[5], "dynamic")):
        labels = np.asarray(getattr(record, f"{prefix}_roi_map")).astype(np.int64)
        set_up(ax, f"{prefix} map")
        cycled = np.ma.masked_array((labels - 1) % 20, mask=labels == 0)
        draw_image(ax, cycled, cmap=palette, vmin=0, vmax=19)
        n0, n1 = getattr(record, f"{prefix}_num_pts")
        names = " x ".join(_shorten(_escape(str(n)), 12) for n in record.map_names)
        ax.set_xlabel(
            f"{n0} x {n1} bins ({names})", fontsize=_TICK_PT, parse_math=False
        )
    return fig


# --------------------------------------------------------------------- render


def render_partition_report(
    record: PartitionFile,
    output: str | os.PathLike[str],
    *,
    scattering: np.ndarray | None = None,
    image_registration: ImageRegistration | None = None,
    registration_note: str | None = None,
    image_note: str | None = None,
    crop_half_size: int = 100,
    orientation: Orientation = "landscape",
    replace: bool = False,
    title: str | None = None,
    input_paths: Iterable[str] = (),
    input_identities: Iterable[tuple[int, int]] = (),
    confirmed_identity: FileIdentity | None = None,
) -> Path:
    """Render the report of ``record`` to ``output`` (``.pdf`` or ``.png``).

    ``scattering`` replaces the record's own image and needs ``image_registration``
    ``"registered"`` or ``"accepted-unregistered"``; without it only ``None`` or
    ``"file"`` is allowed. ``registration_note`` is appended to the registration
    line, ``image_note`` replaces the image line, ``crop_half_size`` is a positive
    integer. The file is published atomically with ``publish_file``; ``replace``,
    ``input_paths``, ``input_identities`` and ``confirmed_identity`` go to it
    unchanged.

    Raises:
        PartitionValidationError: ``record`` is not a valid partition.
        ValueError: the suffix, an argument combination, a shape or
            ``confirmed_identity`` without ``replace`` is wrong.
        FileExistsError: ``output`` exists (or dangles) and ``replace`` is False, or
            it changed during the write.
        ExportCollisionError: ``output`` is, or aliases, an input.
    """
    validate_partition(record)
    fmt = report_format(output)
    check_destination(output)  # before the lexists test below
    if confirmed_identity is not None and not replace:
        raise ValueError("confirmed_identity requires replace=True")
    if not replace and destination_exists(output):  # a dangling link counts
        raise FileExistsError(f"{output} exists; pass replace=True to replace it")
    # parse_math=False does not switch the TeX path off, and the caller's style
    # may be dark: the report fixes both, while building and while saving.
    with rc_context(cast("dict[Any, Any]", _REPORT_RC)):  # stub wants Literal keys
        fig = build_report_figure(
            record,
            scattering=scattering,
            image_registration=image_registration,
            registration_note=registration_note,
            image_note=image_note,
            crop_half_size=crop_half_size,
            orientation=orientation,
            title=title,
        )

        def write(tmp_path: str) -> None:
            # black text on a light page whatever savefig.facecolor says
            fig.savefig(
                tmp_path,
                format=fmt,
                facecolor=_PAPER,
                edgecolor=_PAPER,
                bbox_inches=None,  # the page, not the artists' bounding box
                dpi=_DPI,
            )

        publish_file(
            output,
            write,
            replace=replace,
            input_paths=input_paths,
            input_identities=input_identities,
            confirmed_identity=confirmed_identity,
        )
    return Path(output)
