"""Exact N-way combination of Q-map partition files.

``combine_partition_records`` checks every compatibility rule on the records
before building anything, then builds one record: labels and grid indices are
offset in ``int64`` (never in the stored width), masks are OR-ed, blemishes
AND-ed. ``combine_partition_files`` reads, combines and publishes through
``write_partition_file``, so the combined file gets its own digest and layout.
"""

from __future__ import annotations

import itertools
import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import numpy as np

from xpcsviewer.simplemask.partition_file import (
    PartitionFile,
    _decode,
    _is_absolute,
    _loads_unique,
    partition_digest,
    read_partition_with_inputs,
    validate_partition,
    write_partition_file,
)
from xpcsviewer.simplemask.utils import PartitionValidationError, optimize_integer_array
from xpcsviewer.utils.atomic_publish import check_destination, destination_exists

_RTOL = 1e-9
# Compared exactly (the others, numbers, within _RTOL); a string is always exact.
_EXACT_GEOMETRY = frozenset(("swing_angle_horizontal", "swing_angle_vertical"))
_REQUIRED_GEOMETRY = ("stype", "swing_angle_horizontal", "swing_angle_vertical")
# Attributes copied into a ``combined_from`` entry when an input has them.
_COPIED_ATTRS = ("source_frames", "geometry_source")
_GEOMETRY_SOURCE = json.dumps(
    dict.fromkeys(("bcx", "bcy", "det_dist", "pix_dim", "energy"), "file"),
    sort_keys=True,
)
_PREFIXES = ("dynamic", "static")


def _fail(message: str) -> PartitionValidationError:
    return PartitionValidationError(message)


def _close(a: Any, b: Any) -> bool:
    """``abs(a - b) / max(abs(a), abs(b)) <= 1e-9``, symmetric, zero absolute part.

    Both operands become Python floats first: NumPy scalar promotion would give
    ``max(abs(float16), abs(float64))`` a float16 tolerance of zero. Extended
    precision (``np.longdouble``) keeps its own range and digits: ``_all_close``.
    """
    if isinstance(a, np.longdouble) or isinstance(b, np.longdouble):
        return _all_close([a], [b])
    x, y = float(a), float(b)
    if x == y:
        return True
    return (
        math.isfinite(x)
        and math.isfinite(y)
        # divided, not multiplied: rtol * subnormal rounds up to one whole ulp
        and abs(x - y) / max(abs(x), abs(y)) <= _RTOL  # x != y: the max is > 0
    )


def _all_close(a: Any, b: Any, rtol: float = _RTOL) -> bool:
    """Elementwise ``_close`` of two equally long 1-D arrays (the same rule: both
    are widened to float64, which is exact for float16 and float32, or to
    ``np.longdouble`` when either is: narrowing 1e-400 and 2e-400 to 0.0 would
    equate them)."""
    arrays = (np.asarray(a), np.asarray(b))
    wide = np.result_type(np.float64, *(x.dtype for x in arrays if x.dtype.kind == "f"))
    x, y = (x.astype(wide) for x in arrays)
    # Underflow (subnormal centres) and overflow (1e308 vs -1e308) are expected here
    # whatever error state the caller set; a non-finite pair is close only if equal.
    with np.errstate(all="ignore"):
        # divided, not multiplied (see _close); x == y covers max == 0
        near = np.abs(x - y) / np.maximum(np.abs(x), np.abs(y)) <= rtol
        return bool(np.all((x == y) | (np.isfinite(x) & np.isfinite(y) & near)))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    )


def _geometry_difference(a: Mapping[str, Any], b: Mapping[str, Any]) -> str | None:
    """The first geometry field (sorted) on which ``a`` and ``b`` differ, else None.

    A key present in one mapping only counts as a difference. Strings and the
    swing angles must be equal; other numbers agree within ``rtol=1e-9``
    (``_close``).
    """
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            return key
        # Python scalars, so == is Python's exact int/float comparison: NumPy would
        # promote an int64 to float64 and equate 2**53 + 1 with 2**53.
        va, vb = (
            v.item() if isinstance(v, np.generic) else v for v in (a[key], b[key])
        )
        if key in _EXACT_GEOMETRY or not (_is_number(va) and _is_number(vb)):
            same = bool(va == vb)
        else:
            same = _close(va, vb)
        if not same:
            return key
    return None


def _read_options(record: PartitionFile, name: str) -> tuple[float, int, bool]:
    """``(phi_offset, symmetry_fold, per_group)`` of ``record``; absent reads as
    ``(0.0, 1, False)``. Anything malformed is refused naming the file."""
    raw = record.attrs.get("partition_options")
    if raw is None:
        return 0.0, 1, False

    def bad(reason: str) -> PartitionValidationError:
        return _fail(f"{name}: partition_options: {reason}")

    text = _decode(raw)
    if not isinstance(text, str):
        raise bad("must be text holding a JSON object")
    try:
        options = _loads_unique(text, "partition_options")
    except PartitionValidationError as exc:
        raise _fail(f"{name}: {exc}") from None
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise bad("not valid JSON") from None
    if not isinstance(options, dict):
        raise bad("must be a JSON object")

    phi = options.get("phi_offset")
    phi_value: int | float = 0.0
    if phi is not None:
        try:
            if isinstance(phi, bool) or not isinstance(phi, (int, float)):
                raise TypeError
            finite = math.isfinite(float(phi))  # OverflowError for a huge int
        except (TypeError, OverflowError):
            raise bad("phi_offset must be a finite number or null") from None
        if not finite:
            raise bad("phi_offset must be a finite number or null")
        phi_value = phi  # as read: no float() copy, so 2**53 + 1 stays itself
    fold = options.get("symmetry_fold")
    if fold is None:
        fold = 1
    elif isinstance(fold, bool) or not isinstance(fold, int) or fold < 1:
        raise bad("symmetry_fold must be an integer >= 1 or null")
    per_group = options.get("per_group", False)
    if not isinstance(per_group, bool):
        raise bad("per_group must be true or false")
    return phi_value, fold, per_group


def _text_attr(record: PartitionFile, name: str, attr: str) -> str:
    value = _decode(record.attrs[attr])
    if not isinstance(value, str):
        raise _fail(f"{name}: attribute {attr} is not text")
    return value


def _check_record(record: PartitionFile, name: str) -> tuple[float, int]:
    """Per-file rules; returns the file's ``(phi_offset, symmetry_fold)``."""
    try:
        validate_partition(record)
    except PartitionValidationError as exc:
        raise _fail(f"{name}: {exc}") from None
    for field in _REQUIRED_GEOMETRY:
        if field not in record.geometry:
            raise _fail(f"{name}: geometry field {field} missing")
    phi, fold, per_group = _read_options(record, name)
    if {"eq", "ephi"} & set(record.map_names):  # either axis, in either position
        raise _fail(f"{name}: ellipse (eq/ephi) partition cannot be combined")
    if per_group:
        raise _fail(f"{name}: per-group partition cannot be combined")
    for attr in _COPIED_ATTRS:
        if attr in record.attrs:
            _text_attr(record, name, attr)
    _blemish_conflict(record, record, name, name)
    return phi, fold


def _blemish_conflict(
    valid: PartitionFile, blemish: PartitionFile, valid_name: str, blemish_name: str
) -> None:
    n = int(np.count_nonzero((valid.mask > 0) & (blemish.blemish == 0)))
    if n:
        raise _fail(
            f"{n} pixels valid in {valid_name} are bad in the blemish of {blemish_name}"
        )


def _check_pair(
    a: PartitionFile,
    b: PartitionFile,
    na: str,
    nb: str,
    options: tuple[tuple[float, int], tuple[float, int]],
) -> None:
    """Pairwise rules, in this order: detector shape, map names and units,
    stype, layout version, geometry, phi_offset and symmetry_fold, dim-1 bins, overlapping
    valid pixels, blemish conflicts (both directions)."""
    if a.mask.shape != b.mask.shape:
        raise _fail(
            f"detector shape differs: {a.mask.shape} in {na} vs {b.mask.shape} in {nb}"
        )
    for field in ("map_names", "map_units"):
        va, vb = tuple(getattr(a, field)), tuple(getattr(b, field))
        if va != vb:
            raise _fail(f"{field} differ: {va} in {na} vs {vb} in {nb}")
    # Before layout_version and the other keys, which only follow from it.
    sa, sb = a.geometry["stype"], b.geometry["stype"]
    if sa != sb:
        raise _fail(f"stype: {sa} in {na} vs {sb} in {nb}")
    la, lb = a.attrs.get("layout_version"), b.attrs.get("layout_version")
    if la is not None and lb is not None and la != lb:
        raise _fail(f"layout_version: {la} in {na} vs {lb} in {nb}")
    key = _geometry_difference(a.geometry, b.geometry)
    if key is not None:
        va, vb = a.geometry.get(key, "absent"), b.geometry.get(key, "absent")
        raise _fail(f"{key}: {va} in {na} vs {vb} in {nb}")
    for index, field in enumerate(("phi_offset", "symmetry_fold")):
        if options[0][index] != options[1][index]:
            raise _fail(
                f"{field}: {options[0][index]} in {na} vs {options[1][index]} in {nb}"
            )
    for prefix in _PREFIXES:
        grid_a, grid_b = (
            getattr(a, f"{prefix}_num_pts"),
            getattr(b, f"{prefix}_num_pts"),
        )
        centres_a = getattr(a, f"{prefix}_v_list")[1]
        centres_b = getattr(b, f"{prefix}_v_list")[1]
        if grid_a[1] != grid_b[1] or not _all_close(centres_a, centres_b):
            raise _fail(f"{prefix} dim-1 bins differ: {na} vs {nb}")
    overlap = int(np.count_nonzero((a.mask > 0) & (b.mask > 0)))
    if overlap:
        raise _fail(f"{overlap} pixels valid in both {na} and {nb}")
    _blemish_conflict(a, b, na, nb)
    _blemish_conflict(b, a, nb, na)


def _kept_scattering(records: Sequence[PartitionFile]) -> np.ndarray | None:
    """Input 0's image if every input has an equal one (NaNs in the same places are
    equal), else None."""
    images = [r.scattering for r in records if r.scattering is not None]
    if len(images) != len(records):
        return None
    if all(_images_equal(images[0], image) for image in images[1:]):
        return images[0]
    return None


def _images_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Exact pixel equality (NaNs in the same places are equal).

    NumPy promotes integer against float, or int64 against uint64, to float64, which
    makes ``2**53 + 1`` equal ``2.0**53``; those pairs are compared in integer
    arithmetic instead.
    """
    if a.shape != b.shape:
        return False
    ka, kb = a.dtype.kind, b.dtype.kind
    if {ka, kb} == {"i", "u"}:  # no common exact dtype for int64 and uint64
        signed, unsigned = (a, b) if ka == "i" else (b, a)
        return bool(
            (signed >= 0).all() and np.array_equal(signed.astype(np.uint64), unsigned)
        )
    if ka == "f" and kb in "iu":
        a, b, ka, kb = b, a, kb, ka
    if ka in "iu" and kb == "f":  # a is the integer array, b the float one
        lo, hi, wide = (
            (0.0, 2.0**64, np.uint64) if ka == "u" else (-(2.0**63), 2.0**63, np.int64)
        )
        # float64 at least, but extended precision keeps its own digits: the
        # integrality, range and conversion below must not see a float64 copy
        f = np.asarray(b, np.result_type(b.dtype, np.float64))
        with np.errstate(invalid="ignore"):
            exact = np.isfinite(f) & (f == np.trunc(f)) & (f >= lo) & (f < hi)
        return bool(
            exact.all() and np.array_equal(np.where(exact, f, 0).astype(wide), a)
        )
    return bool(np.array_equal(a, b, equal_nan=True))  # promotion is exact


def _as_float32(image: np.ndarray, name: str) -> np.ndarray:
    """``image`` as float32; refused if a finite value overflows or a nonzero one
    becomes zero (precision loss inside the range is the format's own)."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        narrow = image.astype(np.float32)
        lost = (np.isfinite(image) & ~np.isfinite(narrow)) | (
            (image != 0) & (narrow == 0)
        )
    if lost.any():
        raise _fail(f"{name}: scattering does not fit float32")
    return narrow


_TINY = float(np.finfo(np.float64).tiny)  # the smallest normal float64


def _as_float64(values: Any, name: str, what: str) -> np.ndarray:
    """``values`` as the layout's float64. Refused: a nonzero value below the normal
    range (subnormal spacing is absolute, so 1e-9 relative accuracy cannot hold and
    the result would depend on input order), and any value whose round trip is
    not within ``_close`` (extended-range 1e-400 becoming 0.0, 1e400 inf)."""
    wide = np.asarray(values)
    with np.errstate(all="ignore"):
        below = (wide != 0) & (np.abs(wide) < _TINY)
    if below.any():
        raise _fail(
            f"{name}: {what} does not fit float64 "
            "(nonzero value below the float64 normal range)"
        )
    narrow = wide.astype(np.float64)
    if not _all_close(wide, narrow):
        raise _fail(f"{name}: {what} does not fit float64")
    return narrow


def _offset_prefix(
    records: Sequence[PartitionFile], prefix: str, names: Sequence[str]
) -> tuple[np.ndarray, tuple[int, int], tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Combined map (narrowed), grid, ``v_list`` pair and index mapping of one
    prefix. Labels are offset by each input's label count ``K`` and grid indices
    by its dim-0 count ``n0``: an unoccupied bin makes them differ."""
    # Python ints: a NumPy uint64 count would promote the int64 indices to float64.
    n1 = int(getattr(records[0], f"{prefix}_num_pts")[1])
    label_offset = grid_offset = 0
    combined = np.zeros(records[0].mask.shape, np.int64)
    mappings, axis0 = [], []
    for record, name in zip(records, names, strict=True):
        labels = np.asarray(getattr(record, f"{prefix}_roi_map")).astype(np.int64)
        combined += np.where(labels > 0, labels + label_offset, 0)
        grid = np.asarray(getattr(record, f"{prefix}_index_mapping")).astype(np.int64)
        mappings.append((grid // n1 + grid_offset) * n1 + grid % n1)
        axis0.append(
            _as_float64(
                getattr(record, f"{prefix}_v_list")[0], name, f"{prefix} dim-0 centres"
            )
        )
        label_offset += int(labels.max())
        grid_offset += int(getattr(record, f"{prefix}_num_pts")[0])
    inputs = [np.asarray(getattr(r, f"{prefix}_v_list")[1]) for r in records]
    for table, name in zip(inputs, names, strict=True):  # every input, not the first
        _as_float64(table, name, f"{prefix} dim-1 centres")
    # Emission does not depend on the argument order: per element the input value of
    # smallest magnitude, taken in the widest input precision (the inputs agree
    # pairwise within _RTOL, so they share a sign), rounded to float64 once.
    wide = np.result_type(np.float64, *(t.dtype for t in inputs if t.dtype.kind == "f"))
    stacked = np.stack([t.astype(wide) for t in inputs])
    pick = np.argmin(np.abs(stacked), axis=0)
    emitted = np.take_along_axis(stacked, pick[None], axis=0)[0]
    emitted = emitted + 0.0  # -0.0 ties with +0.0 in argmin: one sign, any order
    centres = _as_float64(emitted, names[0], f"{prefix} dim-1 centres")
    for table, name in zip(inputs, names, strict=True):
        # the stored table is within _RTOL plus the float64 representation budget
        # (relative 2 eps) of every input, in that input's own precision
        if not _all_close(table, centres, _RTOL + 2 * np.finfo(np.float64).eps):
            raise _fail(f"{name}: {prefix} dim-1 centres does not fit float64")
    return (
        optimize_integer_array(combined),
        (grid_offset, n1),
        (np.concatenate(axis0), centres),
        np.concatenate(mappings),
    )


def combine_partition_records(
    records: Sequence[PartitionFile], sources: Sequence[str]
) -> PartitionFile:
    """Combine disjoint, compatible partitions into one record.

    ``sources`` are the names of the inputs (their basenames appear in every
    message, the full string for inputs whose basenames collide, and the full
    strings in the ``combined_from`` entries). Every rule
    is checked before anything is built.

    Raises:
        ValueError: ``records`` and ``sources`` differ in length or hold fewer
            than two items (misuse, not a data problem).
        PartitionValidationError: an input is invalid or the inputs are not
            compatible; the message names the file(s).
    """
    if len(records) != len(sources) or len(records) < 2:
        raise ValueError(
            "need one source name per record and at least two records, got "
            f"{len(records)} records and {len(sources)} names"
        )
    short = [os.path.basename(s) or s for s in sources]
    # a basename shared by several inputs (run1/q.h5, run2/q.h5) is not a name
    names = [
        s if short.count(b) > 1 else b for s, b in zip(sources, short, strict=True)
    ]
    options = [_check_record(r, n) for r, n in zip(records, names, strict=True)]
    for i, j in itertools.combinations(range(len(records)), 2):
        _check_pair(
            records[i], records[j], names[i], names[j], (options[i], options[j])
        )
    kept = _kept_scattering(records)
    scattering = None if kept is None else _as_float32(np.asarray(kept), names[0])

    first = records[0]
    entries = []
    for record, source in zip(records, sources, strict=True):
        entry: dict[str, Any] = {
            "path": source,
            "content_sha256": partition_digest(record),
            "partition_options": _decode(record.attrs.get("partition_options", "{}")),
            "length_unit_source": record.length_unit_source,
        }
        for attr in _COPIED_ATTRS:
            if attr in record.attrs:
                entry[attr] = _decode(record.attrs[attr])
        if record.frame_note:
            entry["source_frame_note"] = record.frame_note
        if unknown := record.attrs.get("restored_unknown"):
            entry["restored_unknown"] = list(unknown)
        entries.append(entry)
    attrs: dict[str, Any] = {
        "partition_options": json.dumps(
            {
                "mode": "combined",
                "phi_offset": options[0][0],
                "symmetry_fold": options[0][1],
            },
            sort_keys=True,
        ),
        "geometry_source": _GEOMETRY_SOURCE,
        "combined_from": json.dumps(entries, sort_keys=True),
    }
    if scattering is not None and all("source_frames" in r.attrs for r in records):
        # Compared as decoded ranges: JSON key order and spacing are not content.
        # The inputs were validated above, so an unreadable value cannot get here.
        ranges = {_frame_range(r.attrs["source_frames"]) for r in records}
        agreed = ranges.pop() if len(ranges) == 1 else None
        if agreed is not None:
            attrs["source_frames"] = json.dumps(
                dict(zip(("begin", "end", "total"), agreed, strict=True))
            )

    note = _left_out_note(records, scattering, attrs)
    if note:
        attrs["combine_note"] = note

    dynamic = _offset_prefix(records, "dynamic", names)
    static = _offset_prefix(records, "static", names)
    source_files = {r.source_file for r in records}
    source_file = source_files.pop() if len(source_files) == 1 else ""
    return PartitionFile(
        mask=np.bitwise_or.reduce([np.asarray(r.mask, np.uint8) for r in records]),
        blemish=np.bitwise_and.reduce(
            [np.asarray(r.blemish, np.uint8) for r in records]
        ),
        dynamic_roi_map=dynamic[0],
        static_roi_map=static[0],
        dynamic_num_pts=dynamic[1],
        static_num_pts=static[1],
        dynamic_v_list=dynamic[2],
        static_v_list=static[2],
        dynamic_index_mapping=dynamic[3],
        static_index_mapping=static[3],
        map_names=(first.map_names[0], first.map_names[1]),
        map_units=(first.map_units[0], first.map_units[1]),
        geometry=dict(first.geometry),
        source_file=source_file if _is_absolute(source_file) else "",
        scattering=scattering,
        attrs=attrs,
        length_unit_source="file",
        frame_note=first.frame_note if scattering is not None else "",
    )


def _left_out_note(
    records: Sequence[PartitionFile],
    scattering: np.ndarray | None,
    attrs: Mapping[str, Any],
) -> str:
    """What the combination dropped that an input carried; "" when nothing."""
    had_range = any("source_frames" in r.attrs for r in records)
    if scattering is None:
        if not any(r.scattering is not None for r in records):
            return ""
        note = "scattering image not kept (the inputs' images differ or are missing)"
        return note + ("; source_frames omitted" if had_range else "")
    if had_range and "source_frames" not in attrs:
        return "source_frames omitted (the inputs' frame ranges differ or are missing)"
    return ""


def _frame_range(value: Any) -> tuple[int, int, int] | None:
    """``(begin, end, total)`` of a ``source_frames`` attribute; ``None`` if unreadable."""
    try:
        frames = json.loads(_decode(value))
        return (int(frames["begin"]), int(frames["end"]), int(frames["total"]))
    except (ValueError, TypeError, KeyError):
        return None


def combine_partition_files(
    inputs: Iterable[str | os.PathLike[str]],
    output: str | os.PathLike[str],
    *,
    replace: bool = False,
    length_unit: Literal["m", "mm"] | None = None,
) -> PartitionFile:
    """Combine two or more partition files into ``output`` and return the record.

    Each input is read once, through ``read_partition_with_inputs``; every rule
    is checked before the output is built; the output is published atomically
    with the inputs (and the files their ``/qmap`` is linked to) protected.
    ``replace`` replaces an existing ``output`` (a blanket instruction: no
    identity is confirmed) and is refused when an input's dependencies cannot all
    be listed. ``length_unit`` declares the unit of inputs that state none.

    Raises:
        FileExistsError: ``output`` exists and ``replace`` is False.
        PartitionValidationError: fewer than two inputs, an invalid or
            incompatible input, or ``replace`` with an unlistable dependency.
        ExportCollisionError: ``output`` is one of the inputs or their targets.
    """
    check_destination(output)  # before the lexists test: "link/" resolves the link
    if not replace and destination_exists(output):  # a dangling link counts
        raise FileExistsError(f"{output} exists; pass replace=True to replace it")
    paths = [os.fspath(p) for p in inputs]  # a generator is spent by one pass
    if len(paths) < 2:
        raise _fail("need at least two inputs")
    records: list[PartitionFile] = []
    deps: list[str] = []
    ids: list[tuple[int, int]] = []
    for path in paths:
        record, found, found_ids, complete = read_partition_with_inputs(
            path, length_unit=length_unit
        )
        if replace and not complete:
            raise _fail(
                f"{path}: the files it is read from cannot all be listed, so it "
                "cannot be protected when replacing an output"
            )
        records.append(record)
        deps += found
        ids += found_ids
    combined = combine_partition_records(records, paths)
    write_partition_file(
        combined,
        output,
        input_paths=tuple(dict.fromkeys(deps)),
        input_identities=tuple(dict.fromkeys(ids)),
        replace=replace,
    )
    return combined
