"""Standalone Q-map partition file (HDF5 ``/qmap`` group, layout versions 1 and 2).

Version 2 is version 1 plus the reflection geometry, and is written only for a
Reflection partition.

``PartitionFile`` is the in-memory record of one partition: label maps, bin
tables, geometry in metres and keV, and provenance. ``write_partition_file``
publishes it atomically, ``read_partition_file`` / ``parse_partition_group``
read it back with full validation, and ``partition_digest`` is the canonical
SHA-256 of the record (independent of on-disk integer widths and byte order).
"""

from __future__ import annotations

import hashlib
import json
import ntpath
import os
import posixpath
import struct
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import h5py
import numpy as np

from xpcsviewer.simplemask.reader.io_utils import (
    file_ids,
    hdf5_inputs,
    with_real_paths,
)
from xpcsviewer.simplemask.utils import (
    PartitionValidationError,
    optimize_integer_array,
    validate_partition_maps,
)
from xpcsviewer.utils.atomic_publish import FileIdentity, publish_file

LAYOUT_VERSION: int = 1
REFLECTION_LAYOUT_VERSION: int = 2
SUPPORTED_LAYOUT_VERSIONS: frozenset[int] = frozenset(
    {LAYOUT_VERSION, REFLECTION_LAYOUT_VERSION}
)

# Compression threshold for HDF5 datasets (elements)
HDF5_COMPRESSION_THRESHOLD = 1024

# Divide (as the kernel does for its millimetres): one expression, one rounding.
_METRE_DIVISOR = {"m": 1.0, "mm": 1000.0}
# Scalar datasets and the unit a versioned file must store on each.
_SCALAR_UNITS = {
    "beam_center_x": "pixel",
    "beam_center_y": "pixel",
    "pixel_size": "m",
    "detector_distance": "m",
    "energy": "keV",
}
# Scalar datasets a Reflection partition adds (layout version 2), with their units.
# Each name is also its geometry key and its kernel metadata name. They are kept
# out of ``_GEOMETRY_KEYS`` so that image registration compares them by that name.
_REFLECTION_DATASETS = {
    "alpha_i_deg": "deg",
    "specular_x": "pixel",
    "specular_y": "pixel",
}
# Geometry fields kept as group attributes (the others are scalar datasets).
_GEOMETRY_ATTRS = ("stype", "swing_angle_horizontal", "swing_angle_vertical")
# Group attributes that become record fields instead of ``PartitionFile.attrs``.
_CONSUMED_ATTRS = frozenset((*_GEOMETRY_ATTRS, "source_frame_note"))
# Group attributes the writer sets itself; the record's values are never used.
_WRITER_OWNED_ATTRS = frozenset(
    (
        "version",
        "mask_source",
        "content_sha256",
        "layout_version",
        "xpcsviewer_artifact",
    )
)
# geometry_source: per kernel geometry key, where the value came from.
_GEOMETRY_SOURCE_KEYS = frozenset(("bcx", "bcy", "det_dist", "pix_dim", "energy"))
_GEOMETRY_SOURCES = frozenset(("file", "user", "fit"))
# What a new file must carry besides the writer-owned constants.
_REQUIRED_ATTRS = ("partition_options", "geometry_source")
_REQUIRED_GEOMETRY = _GEOMETRY_ATTRS
# Every dataset ``parse_partition_group`` reads (the reader's dependency inventory
# lists the files behind each); a test pins this tuple to what the parser asks for.
_PARTITION_DATASETS = (
    "mask",
    "blemish",
    "dynamic_roi_map",
    "static_roi_map",
    "dynamic_num_pts",
    "static_num_pts",
    "dynamic_v_list_dim0",
    "dynamic_v_list_dim1",
    "static_v_list_dim0",
    "static_v_list_dim1",
    "dynamic_index_mapping",
    "static_index_mapping",
    "map_names",
    "map_units",
    *_SCALAR_UNITS,
    "source_file",
    "scattering",
)
# geometry key -> dataset
_GEOMETRY_KEYS = frozenset(
    (
        "beam_center_x",
        "beam_center_y",
        "pixel_size_m",
        "detector_distance_m",
        "energy_kev",
        *_GEOMETRY_ATTRS,
    )
)
_GEOMETRY_DATASETS = {
    "beam_center_x": "beam_center_x",
    "beam_center_y": "beam_center_y",
    "pixel_size_m": "pixel_size",
    "detector_distance_m": "detector_distance",
    "energy_kev": "energy",
}


class PartitionUnavailableError(RuntimeError):
    """Raised when there is no fresh partition to save."""


@dataclass(frozen=True)
class PartitionFile:
    """One partition, normalized: lengths in metres, energy in keV."""

    mask: np.ndarray
    blemish: np.ndarray
    dynamic_roi_map: np.ndarray
    static_roi_map: np.ndarray
    dynamic_num_pts: tuple[int, int]
    static_num_pts: tuple[int, int]
    dynamic_v_list: tuple[np.ndarray, np.ndarray]
    static_v_list: tuple[np.ndarray, np.ndarray]
    dynamic_index_mapping: np.ndarray
    static_index_mapping: np.ndarray
    map_names: tuple[str, str]
    map_units: tuple[str, str]
    geometry: Mapping[str, Any]
    source_file: str
    scattering: np.ndarray | None
    attrs: Mapping[str, Any]
    length_unit_source: str
    frame_note: str = ""


# --------------------------------------------------------------------------- validation


def _fail(message: str) -> PartitionValidationError:
    return PartitionValidationError(message)


def _is_text(value: Any) -> bool:
    """A ``str`` that encodes to UTF-8 (no lone surrogates from bad bytes)."""
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _binary(name: str, array: np.ndarray, shape: tuple[int, ...]) -> None:
    if not isinstance(array, np.ndarray) or array.shape != shape:
        raise _fail(f"{name}: must be an array of the mask shape {shape}")
    if array.dtype.kind not in "biu" or not ((array == 0) | (array == 1)).all():
        raise _fail(f"{name}: must hold only 0 and 1")


def _is_reflection(stype: Any) -> bool:
    return isinstance(stype, str) and stype == "Reflection"


def layout_version_of(record: PartitionFile) -> int:
    """The layout version ``write_partition_file`` stores for ``record``."""
    if _is_reflection(record.geometry.get("stype")):
        return REFLECTION_LAYOUT_VERSION
    return LAYOUT_VERSION


def _geometry_number(geometry: Mapping[str, Any], key: str) -> float:
    value = geometry.get(key)
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise _fail(f"{key}: geometry value is missing or not a number, got {value!r}")
    return float(value)


def validate_partition(record: PartitionFile) -> None:
    """Check ``record`` as a whole: maps, tables, geometry, provenance.

    Raises:
        PartitionValidationError: naming the first failed check.
    """
    _validate(record)


def _loads_unique(text: Any, field: str) -> Any:
    """``json.loads`` of ``text`` for ``field``: a repeated member name is refused.

    Returns None for text that is not JSON.
    """

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [k for k, _ in pairs]
        if len(set(keys)) != len(keys):
            raise _fail(f"{field}: duplicate key in {text!r}")
        return dict(pairs)

    if not isinstance(text, str):
        return None
    try:
        return json.loads(text, object_pairs_hook=no_duplicates)
    except PartitionValidationError:
        raise
    except ValueError:
        return None


def _check_source_frames(value: Any) -> None:
    """``{"begin", "end", "total"}`` as JSON: integers, ``0 <= begin < end <= total``."""
    text = _decode(value)
    frames = _loads_unique(text, "source_frames")
    if (
        not isinstance(frames, dict)
        or set(frames) != {"begin", "end", "total"}
        or not all(_is_int(v) for v in frames.values())
    ):
        raise _fail(
            "source_frames: must be a JSON object of the integers begin, end and "
            f"total, got {text!r}"
        )
    begin, end, total = frames["begin"], frames["end"], frames["total"]
    if not 0 <= begin < end <= total:
        raise _fail(
            f"source_frames: need 0 <= begin < end <= total, got {begin}, {end}, {total}"
        )


def is_windows_rooted(path: str) -> bool:
    """A Windows path with its drive and root, or a UNC share, spelled out
    (``C:\\x``, ``C:/x``, ``\\\\server\\share\\x``). A lone leading backslash and
    ``D:x`` are not: ``ntpath.isabs`` answers differently across Python versions."""
    drive, rest = ntpath.splitdrive(path)
    if drive[:2] in ("\\\\", "//"):  # UNC: a server and a share
        return len([c for c in drive[2:].replace("/", "\\").split("\\") if c]) >= 2
    return bool(drive) and rest[:1] in ("\\", "/")


def _is_absolute(path: str) -> bool:
    """Absolute on the platform that wrote it (a file may travel between them)."""
    return posixpath.isabs(path) or is_windows_rooted(path)


def _check_source_file(record: PartitionFile) -> None:
    if not isinstance(record.source_file, str) or (
        record.source_file and not _is_absolute(record.source_file)
    ):
        raise _fail(
            f"source_file: must be an absolute path or empty, got {record.source_file!r}"
        )


def _validate(
    record: PartitionFile, after_v_lists: Callable[[], None] | None = None
) -> None:
    """``validate_partition``; ``after_v_lists`` runs between the v_list and
    index_mapping checks (the reader's on-disk attribute checks)."""
    validate_partition_maps(record.mask, record.dynamic_roi_map, record.static_roi_map)
    _binary("mask", record.mask, record.mask.shape)
    _binary("blemish", record.blemish, record.mask.shape)

    for prefix in ("dynamic", "static"):
        num_pts = getattr(record, f"{prefix}_num_pts")
        if len(num_pts) != 2 or not all(_is_int(n) and n >= 1 for n in num_pts):
            raise _fail(
                f"{prefix}_num_pts: must be two positive integers, got {num_pts!r}"
            )
    for prefix in ("dynamic", "static"):
        num_pts = getattr(record, f"{prefix}_num_pts")
        if len(getattr(record, f"{prefix}_v_list")) != 2:
            raise _fail(f"{prefix}_v_list: must hold two arrays (dim0 and dim1)")
        for i, v_list in enumerate(getattr(record, f"{prefix}_v_list")):
            name = f"{prefix}_v_list_dim{i}"
            if (
                not isinstance(v_list, np.ndarray)
                or v_list.ndim != 1
                or v_list.dtype.kind != "f"
            ):
                raise _fail(f"{name}: must be a 1-D floating array")
            # As stored (float64): a finite longdouble can overflow on writing, and
            # a subnormal one underflows (kept by the round-trip checks, not trapped).
            with np.errstate(over="ignore", under="ignore"):
                stored = v_list.astype(np.float64)
            if not np.isfinite(stored).all():
                raise _fail(f"{name}: bin centres must be finite")
            if v_list.size != num_pts[i]:
                raise _fail(
                    f"{name}: length {v_list.size} does not match "
                    f"num_pts[{i}] = {num_pts[i]}"
                )
    for name in ("map_names", "map_units"):
        value = getattr(record, name)
        # A bare string of two characters has length 2 and character elements.
        if (
            not isinstance(value, (tuple, list))
            or len(value) != 2
            or not all(_is_text(s) for s in value)
        ):
            raise _fail(f"{name}: must be a pair of two strings, got {value!r}")

    if after_v_lists is not None:
        after_v_lists()
    for prefix in ("dynamic", "static"):
        num_pts = getattr(record, f"{prefix}_num_pts")
        name = f"{prefix}_index_mapping"
        mapping = getattr(record, name)
        labels = int(getattr(record, f"{prefix}_roi_map").max())
        if (
            not isinstance(mapping, np.ndarray)
            or mapping.ndim != 1
            or mapping.dtype.kind not in "iu"
        ):
            raise _fail(f"{name}: must be a 1-D integer array")
        if mapping.size != labels:
            raise _fail(f"{name}: length {mapping.size} must equal {labels} labels")
        if labels:
            # Python ints: two uint8 counts of 16 would multiply to 0
            bins = int(num_pts[0]) * int(num_pts[1])
            if mapping.min() < 0 or mapping.max() >= bins:
                raise _fail(f"{name}: values must lie in [0, {bins})")
            if not (mapping[1:] > mapping[:-1]).all():
                raise _fail(f"{name}: values must be strictly increasing")

    geometry = record.geometry
    unknown = sorted(set(geometry) - _GEOMETRY_KEYS - set(_REFLECTION_DATASETS))
    if unknown:
        raise _fail(
            f"geometry {unknown[0]}: not a field of layout_version "
            f"{layout_version_of(record)}"
        )
    if "stype" in geometry and not _is_text(geometry["stype"]):
        raise _fail(f"stype: must be valid UTF-8 text, got {geometry['stype']!r}")
    for key in ("beam_center_x", "beam_center_y"):
        if not np.isfinite(_geometry_number(geometry, key)):
            raise _fail(f"{key}: must be finite")
    for key in ("swing_angle_horizontal", "swing_angle_vertical"):
        if key in geometry and not np.isfinite(_geometry_number(geometry, key)):
            raise _fail(f"{key}: must be finite")
    for key in ("pixel_size_m", "detector_distance_m", "energy_kev"):
        value = _geometry_number(geometry, key)
        if not (np.isfinite(value) and value > 0):
            raise _fail(f"{key}: must be finite and positive, got {value}")
    reflection = _is_reflection(geometry.get("stype"))
    for key in _REFLECTION_DATASETS:
        if not reflection:
            if key in geometry:
                raise _fail(f"{key}: only a Reflection partition may carry it")
            continue
        if key not in geometry:
            raise _fail(f"{key}: required for a Reflection partition, but missing")
        value = _geometry_number(geometry, key)
        if not np.isfinite(value):
            raise _fail(f"{key}: must be finite, got {value}")
        if key == "alpha_i_deg" and not 0 < value < 90:
            raise _fail(f"{key}: must lie in (0, 90) degrees, got {value}")

    scattering = record.scattering
    if scattering is not None:
        if not isinstance(scattering, np.ndarray) or scattering.ndim != 2:
            raise _fail("scattering: must be a 2-D array or None")
        # Before any cast to float32: a complex image would silently lose its
        # imaginary part, and another detector's image is not this partition's.
        if scattering.dtype.kind not in "iuf":
            raise _fail(f"scattering: unsupported dtype {scattering.dtype}")
        if scattering.shape != record.mask.shape:
            raise _fail(
                f"scattering: shape {scattering.shape} must equal the mask shape "
                f"{record.mask.shape}"
            )

    if not _is_text(record.source_file):
        raise _fail(
            f"source_file: must be valid UTF-8 text, got {record.source_file!r}"
        )
    if not _is_text(record.frame_note):
        raise _fail(
            f"source_frame_note: must be valid UTF-8 text, got {record.frame_note!r}"
        )
    if "source_frames" in record.attrs:
        _check_source_frames(record.attrs["source_frames"])
    if "source_frames" in record.attrs and record.frame_note:
        raise _fail(
            "source_frames and source_frame_note are mutually exclusive: a known "
            "frame range and a note that the range is unknown cannot both be stored"
        )


# --------------------------------------------------------------------------- digest


def _u64(n: int) -> bytes:
    return struct.pack("<Q", n)


def _text(s: str) -> bytes:
    data = s.encode("utf-8")
    return _u64(len(data)) + data


def _array(a: Any, dtype: str) -> bytes:
    arr = np.ascontiguousarray(a, dtype=dtype)
    return _u64(arr.ndim) + b"".join(_u64(d) for d in arr.shape) + arr.tobytes()


def partition_digest(record: PartitionFile) -> str:
    """SHA-256 of the canonical encoding of ``record``: mask, blemish, the four
    label/index arrays and the two grid sizes as little-endian integers, the
    v_lists as float64, map names and units, the sorted geometry, and the image
    as float32 (or an absence marker), each field named and length-prefixed.

    The float32 cast of the image may overflow to inf; that is the digest's defined
    value, whatever error state the caller set in NumPy.

    Integer widths and byte order on disk do not matter; any value does.
    ``source_file``, ``frame_note`` and ``attrs`` are provenance and excluded.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return _digest(record)


def _digest(record: PartitionFile) -> str:
    h = hashlib.sha256()

    def field(name: str, value: bytes) -> None:
        h.update(_text(name) + value)

    for name, dtype in (("mask", "<u1"), ("blemish", "<u1")):
        field(name, _array(getattr(record, name), dtype))
    for name in (
        "dynamic_roi_map",
        "static_roi_map",
        "dynamic_index_mapping",
        "static_index_mapping",
    ):
        field(name, _array(getattr(record, name), "<i8"))
    for name in ("dynamic_num_pts", "static_num_pts"):
        field(name, _array(getattr(record, name), "<i8"))
    for prefix in ("dynamic", "static"):
        for i, v_list in enumerate(getattr(record, f"{prefix}_v_list")):
            field(f"{prefix}_v_list_dim{i}", _array(v_list, "<f8"))
    for name in ("map_names", "map_units"):
        field(name, _u64(2) + b"".join(_text(s) for s in getattr(record, name)))
    geometry = b""
    for key in sorted(record.geometry):
        value = record.geometry[key]
        geometry += _text(key) + (
            b"s" + _text(value)
            if isinstance(value, str)
            else b"f" + struct.pack("<d", value)
        )
    field("geometry", _u64(len(record.geometry)) + geometry)
    field(
        "scattering",
        b"\x00"
        if record.scattering is None
        else b"\x01" + _array(record.scattering, "<f4"),
    )
    return h.hexdigest()


# --------------------------------------------------------------------------- writer


def _put(
    group: h5py.Group, key: str, data: Any, attrs: Mapping[str, Any] | None = None
) -> None:
    compress = isinstance(data, np.ndarray) and data.size > HDF5_COMPRESSION_THRESHOLD
    dset = group.create_dataset(key, data=data, compression="lzf" if compress else None)
    dset.attrs.update(attrs or {})


def _write(record: PartitionFile, tmp: str) -> None:
    string = h5py.string_dtype()
    # ``tmp`` is the publisher's existing empty staging file: "w", never "x".
    with h5py.File(tmp, "w") as f:
        q = f.create_group("qmap")
        # Extension attrs first; the writer-owned ones below always win.
        for key, value in record.attrs.items():
            if key not in (*_CONSUMED_ATTRS, *_WRITER_OWNED_ATTRS, "restored_unknown"):
                q.attrs[key] = value
        # h5py stores no plain list of str; empty means nothing is unknown.
        if unknown := list(record.attrs.get("restored_unknown", [])):
            q.attrs["restored_unknown"] = np.array(unknown, dtype=string)
        for key in _GEOMETRY_ATTRS:
            if key in record.geometry:
                q.attrs[key] = record.geometry[key]
        if record.frame_note:
            q.attrs["source_frame_note"] = record.frame_note

        _put(q, "mask", np.asarray(record.mask).astype(np.uint8))
        _put(q, "blemish", np.asarray(record.blemish).astype(np.uint8))
        for prefix in ("dynamic", "static"):
            _put(
                q,
                f"{prefix}_roi_map",
                optimize_integer_array(
                    np.asarray(getattr(record, f"{prefix}_roi_map"))
                ),
            )
            _put(
                q,
                f"{prefix}_num_pts",
                np.asarray(getattr(record, f"{prefix}_num_pts"), dtype=np.int64),
            )
            for i, v_list in enumerate(getattr(record, f"{prefix}_v_list")):
                with np.errstate(under="ignore"):  # a subnormal centre is not an error
                    stored = np.asarray(v_list, dtype=np.float64)
                _put(
                    q,
                    f"{prefix}_v_list_dim{i}",
                    stored,
                    {
                        "unit": record.map_units[i],
                        "name": record.map_names[i],
                        "size": v_list.size,
                    },
                )
            _put(
                q,
                f"{prefix}_index_mapping",
                np.asarray(getattr(record, f"{prefix}_index_mapping"), dtype=np.int64),
            )
        q.create_dataset(
            "map_names", data=np.array(record.map_names, dtype=object), dtype=string
        )
        q.create_dataset(
            "map_units", data=np.array(record.map_units, dtype=object), dtype=string
        )
        for key, name in _GEOMETRY_DATASETS.items():
            _put(q, name, float(record.geometry[key]), {"unit": _SCALAR_UNITS[name]})
        for key, unit in _REFLECTION_DATASETS.items():
            if key in record.geometry:
                _put(q, key, float(record.geometry[key]), {"unit": unit})
        q.create_dataset("source_file", data=record.source_file, dtype=string)
        if record.scattering is not None:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                narrow = np.asarray(record.scattering, dtype=np.float32)
            _put(q, "scattering", narrow)

        # Writer-owned constants: whatever the record carried is replaced.
        from xpcsviewer import __version__ as package_version

        q.attrs["version"] = package_version
        q.attrs["mask_source"] = "applied"
        q.attrs["content_sha256"] = partition_digest(record)
        q.attrs["layout_version"] = layout_version_of(record)
        q.attrs["xpcsviewer_artifact"] = "partition"


def _unknown_options(attrs: Mapping[str, Any], key: str) -> bool:
    """``key`` is the options, and a restore recorded that it never had them."""
    return (
        key == "partition_options"
        and key not in attrs
        and key in attrs.get("restored_unknown", [])
    )


def _string_list(value: Any, name: str) -> list[str]:
    """A 1-D string attribute as a list; anything else is refused naming ``name``."""
    array = np.asarray(value, dtype=object)
    items = [_decode(v) for v in array] if array.ndim == 1 else None
    if items is None or not all(_is_text(v) for v in items):
        raise _fail(f"{name}: must be a 1-D array of strings, got {value!r}")
    return items


def _require_provenance(record: PartitionFile) -> None:
    """A new file always carries the layout's provenance (reading stays lenient,
    except about ``partition_options``)."""
    if "restored_unknown" in record.attrs:  # a bare str would be split into letters
        _string_list(record.attrs["restored_unknown"], "restored_unknown")
    for key in _REQUIRED_ATTRS:
        if _unknown_options(record.attrs, key):
            continue
        if not isinstance(record.attrs.get(key), str):
            raise _fail(f"{key}: required group attribute (a JSON string) is missing")
    source = _loads_unique(record.attrs["geometry_source"], "geometry_source")
    if (
        not isinstance(source, dict)
        or set(source) != _GEOMETRY_SOURCE_KEYS
        or not all(
            isinstance(v, str) and v in _GEOMETRY_SOURCES for v in source.values()
        )
    ):
        raise _fail(
            "geometry_source: must be a JSON object with the keys "
            f"{sorted(_GEOMETRY_SOURCE_KEYS)}, each one of {sorted(_GEOMETRY_SOURCES)} "
            f"(an assumed value is never saved), got {record.attrs['geometry_source']!r}"
        )
    for key in _REQUIRED_GEOMETRY:
        if key not in record.geometry:
            raise _fail(f"{key}: required geometry field is missing")


def write_partition_file(
    record: PartitionFile,
    path: str | os.PathLike[str],
    *,
    input_paths: Iterable[str] = (),
    input_identities: Iterable[tuple[int, int]] = (),
    replace: bool = False,
    confirmed_identity: FileIdentity | None = None,
) -> None:
    """Validate ``record`` and publish it atomically at ``path`` (``/qmap`` group).

    Raises:
        PartitionValidationError: ``record`` is not a valid partition.
        ExportCollisionError, FileExistsError, ValueError: see ``publish_file``.
    """
    validate_partition(record)
    _require_provenance(record)
    _check_source_file(record)
    publish_file(
        path,
        lambda tmp: _write(record, tmp),
        replace=replace,
        input_paths=input_paths,
        input_identities=input_identities,
        confirmed_identity=confirmed_identity,
    )


# --------------------------------------------------------------------------- reader


def _decode(value: Any) -> Any:
    """Bytes as text; bytes that are not UTF-8 stay bytes, for ``_is_text`` to refuse."""
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value
    return value


def _unit_text(attrs: Mapping[str, Any]) -> str | None:
    """The ``unit`` attribute as text; ``None`` if absent, ``repr`` if not text."""
    value = _decode(attrs.get("unit"))
    return value if value is None or isinstance(value, str) else repr(value)


def _read(
    group: h5py.Group,
    name: str,
    kinds: str,
    *,
    shape: tuple[int, ...] | None = None,
    ndim: int | None = None,
) -> np.ndarray:
    """Read dataset ``name`` after checking presence, dtype kind and shape."""
    dset = _get(group, name)
    if not isinstance(dset, h5py.Dataset) or dset.shape is None:
        raise _fail(f"{name}: expected a non-empty dataset")
    if dset.dtype.kind not in kinds:
        raise _fail(f"{name}: unsupported dtype {dset.dtype}")
    if (shape is not None and dset.shape != shape) or (
        ndim is not None and len(dset.shape) != ndim
    ):
        raise _fail(f"{name}: unexpected shape {dset.shape}")
    return np.asarray(dset[()])


def _link_exists(group: h5py.Group, name: str) -> bool:
    """Whether a link called ``name`` is there, even if it dangles."""
    return group.get(name, getlink=True) is not None


def _get(group: h5py.Group, name: str) -> Any:
    """The object at ``name``; a missing or dangling link is a validation error."""
    try:
        return group[name]
    except KeyError:
        raise _fail(f"{name}: dataset is missing or its link is dangling") from None


def _read_strings(group: h5py.Group, name: str, shape: tuple[int, ...]) -> Any:
    dset = _get(group, name)
    if (
        not isinstance(dset, h5py.Dataset)
        or dset.shape is None
        or h5py.check_string_dtype(dset.dtype) is None
    ):
        raise _fail(f"{name}: expected a string dataset")
    if dset.shape != shape:
        raise _fail(f"{name}: unexpected shape {dset.shape}")
    # Undecodable bytes become lone surrogates; _validate refuses them by field.
    return dset.asstr(errors="surrogateescape")[()]


def _check_unit(group: h5py.Group, name: str, expected: str) -> None:
    """Refuse any unit of ``name`` but exactly ``expected``."""
    found = _unit_text(group[name].attrs)
    if found != expected:
        shown = "no unit attribute" if found is None else f'"{found}"'
        raise _fail(f'{name}: must store unit "{expected}", found {shown}')


def _length_conversion(
    group: h5py.Group, versioned: bool, length_unit: str | None
) -> tuple[float, str]:
    """Factor to metres and where the unit came from."""
    if versioned:
        for name, expected in _SCALAR_UNITS.items():
            _check_unit(group, name, expected)
        return 1.0, "file"
    units = [_unit_text(group[n].attrs) for n in ("pixel_size", "detector_distance")]
    if units != [None, None]:
        if units[0] != units[1] or units[0] not in _METRE_DIVISOR:
            raise _fail(
                f"pixel_size/detector_distance: unit attributes must both be "
                f'"m" or both "mm", found {units}'
            )
        return _METRE_DIVISOR[units[0]], "file"
    if length_unit is None:
        raise _fail(
            "pixel_size/detector_distance: the file declares no unit; pass "
            'length_unit="m" or "mm"'
        )
    if length_unit not in _METRE_DIVISOR:
        raise _fail(f'length_unit must be "m" or "mm", got {length_unit!r}')
    return _METRE_DIVISOR[length_unit], f"assumed by caller: {length_unit}"


def _check_v_list_attrs(group: h5py.Group, record: PartitionFile) -> None:
    for prefix in ("dynamic", "static"):
        for i in range(2):
            name = f"{prefix}_v_list_dim{i}"
            found = group[name].attrs
            expected = {
                "name": record.map_names[i],
                "unit": record.map_units[i],
                "size": getattr(record, f"{prefix}_num_pts")[i],
            }
            for attr, value in expected.items():
                if attr not in found:
                    continue
                stored = _decode(found[attr])
                # a text attribute must be text, ``size`` a number: no array compares
                comparable = (
                    isinstance(stored, str)
                    if isinstance(value, str)
                    else np.ndim(stored) == 0
                )
                if not comparable or stored != value:
                    raise _fail(
                        f"{name}: {attr} attribute {stored!r} does not match {value!r}"
                    )


def parse_partition_group(
    group: h5py.Group, *, length_unit: Literal["m", "mm"] | None = None
) -> PartitionFile:
    """Parse and validate an open group holding a partition.

    A group with a ``layout_version`` attribute is strict (supported version,
    every table dataset except ``scattering``, exact units, digest). A group
    without one is legacy: ``length_unit`` fills in missing unit attributes,
    ``scattering`` and ``source_file`` are optional, and there is no digest.
    Never opens or closes a file.

    Raises:
        PartitionValidationError: the group is not a valid partition.
    """
    if not isinstance(group, h5py.Group):
        raise _fail(f"{getattr(group, 'name', group)}: expected an HDF5 group")
    attrs = dict(group.attrs)
    versioned = "layout_version" in attrs
    if versioned:
        version = attrs["layout_version"]
        if not _is_int(version):
            raise _fail(f"layout_version: must be an integer, got {version!r}")
        if int(version) not in SUPPORTED_LAYOUT_VERSIONS:
            raise _fail(
                f"layout_version {int(version)} is not supported "
                f"(supported: {sorted(SUPPORTED_LAYOUT_VERSIONS)})"
            )

    mask = _read(group, "mask", "biu", ndim=2)
    blemish = _read(group, "blemish", "biu", ndim=2)
    maps = {
        n: _read(group, n, "iu", ndim=2) for n in ("dynamic_roi_map", "static_roi_map")
    }
    num_pts = {
        n: tuple(int(v) for v in _read(group, n, "iu", shape=(2,)))
        for n in ("dynamic_num_pts", "static_num_pts")
    }
    v_lists = {
        f"{p}_v_list": tuple(
            _read(group, f"{p}_v_list_dim{i}", "f", ndim=1) for i in range(2)
        )
        for p in ("dynamic", "static")
    }
    mappings = {
        n: _read(group, n, "iu", ndim=1)
        for n in ("dynamic_index_mapping", "static_index_mapping")
    }
    map_names = tuple(_read_strings(group, "map_names", (2,)))
    map_units = tuple(_read_strings(group, "map_units", (2,)))
    scalars = {n: _read(group, n, "iuf", shape=()) for n in _SCALAR_UNITS}
    # Required here, ahead of the unit checks, of a Reflection file that can hold
    # them (version 1 is refused for its version instead). Read whenever present.
    needed = _is_reflection(_decode(attrs.get("stype"))) and (
        not versioned or int(attrs["layout_version"]) >= REFLECTION_LAYOUT_VERSION
    )
    reflection = {
        n: _read(group, n, "iuf", shape=())
        for n in _REFLECTION_DATASETS
        if needed or _link_exists(group, n)
    }
    if versioned or _link_exists(group, "source_file"):
        source_file = _read_strings(group, "source_file", ())
    else:
        source_file = ""
    if _link_exists(group, "scattering"):
        scattering = _read(group, "scattering", "f", ndim=2)
    else:
        scattering = None

    stype = _decode(attrs.get("stype"))
    if _is_reflection(stype):
        if versioned and int(attrs["layout_version"]) < REFLECTION_LAYOUT_VERSION:
            raise _fail(
                f"layout_version {LAYOUT_VERSION} cannot hold a Reflection "
                f"partition, which needs layout_version {REFLECTION_LAYOUT_VERSION}"
            )
        for name in reflection:
            # A versionless file may state no unit, but not a different one.
            if versioned or _unit_text(group[name].attrs) is not None:
                _check_unit(group, name, _REFLECTION_DATASETS[name])

    divisor, length_unit_source = _length_conversion(group, versioned, length_unit)

    geometry: dict[str, Any] = {
        "beam_center_x": float(scalars["beam_center_x"]),
        "beam_center_y": float(scalars["beam_center_y"]),
        "pixel_size_m": float(scalars["pixel_size"]) / divisor,
        "detector_distance_m": float(scalars["detector_distance"]) / divisor,
        "energy_kev": float(scalars["energy"]),
        **{key: float(value) for key, value in reflection.items()},
    }
    # Raw values: _validate reports a wrong type at its own stage.
    if "stype" in attrs:
        geometry["stype"] = _decode(attrs["stype"])
    for key in ("swing_angle_horizontal", "swing_angle_vertical"):
        if key in attrs:
            geometry[key] = attrs[key]
    frame_note = _decode(attrs.get("source_frame_note", ""))
    extra = {k: v for k, v in attrs.items() if k not in _CONSUMED_ATTRS}
    if "restored_unknown" in extra:
        extra["restored_unknown"] = _string_list(
            extra["restored_unknown"], "restored_unknown"
        )

    record = PartitionFile(
        mask=mask.astype(np.uint8) if mask.dtype.kind == "b" else mask,
        blemish=blemish.astype(np.uint8) if blemish.dtype.kind == "b" else blemish,
        dynamic_roi_map=maps["dynamic_roi_map"],
        static_roi_map=maps["static_roi_map"],
        dynamic_num_pts=num_pts["dynamic_num_pts"],  # type: ignore[arg-type]
        static_num_pts=num_pts["static_num_pts"],  # type: ignore[arg-type]
        dynamic_v_list=v_lists["dynamic_v_list"],  # type: ignore[arg-type]
        static_v_list=v_lists["static_v_list"],  # type: ignore[arg-type]
        dynamic_index_mapping=mappings["dynamic_index_mapping"],
        static_index_mapping=mappings["static_index_mapping"],
        map_names=map_names,
        map_units=map_units,
        geometry=geometry,
        source_file=source_file,
        scattering=scattering,
        attrs=extra,
        length_unit_source=length_unit_source,
        frame_note=frame_note,
    )
    _validate(record, lambda: _check_v_list_attrs(group, record))
    if versioned:
        _check_source_file(record)
        if "partition_options" not in extra and not _unknown_options(
            extra, "partition_options"
        ):
            raise _fail(
                "partition_options: required group attribute is missing, and "
                "restored_unknown does not list it"
            )
        stored = _decode(attrs.get("content_sha256"))
        if stored is None:
            raise _fail("content_sha256: attribute is missing from a versioned file")
        if not isinstance(stored, str) or stored != partition_digest(record):
            raise _fail("content_sha256: digest mismatch, the file content was altered")
    return record


def _handle_identity(f: h5py.File) -> tuple[int, int] | None:
    """``(st_dev, st_ino)`` of the file behind the open handle ``f``.

    ``None`` where the driver exposes no POSIX descriptor (the caller then has
    only the pathname to go on).
    """
    try:
        st = os.fstat(f.id.get_vfd_handle())
    except (OSError, TypeError, ValueError, AttributeError):
        return None
    return (st.st_dev, st.st_ino)


def _path_identity(path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except (OSError, ValueError):  # gone, or a name that is not a path
        return None
    return (st.st_dev, st.st_ino)


def _inventory(
    f: h5py.File, qmap: h5py.Group, name: str
) -> tuple[tuple[str, ...], tuple[tuple[int, int], ...], bool]:
    """Pathnames and ids of every file read for ``/qmap``, and completeness.

    The outer pathname and the open handle's identity come first. The pathname
    must still name the handle's file. Raises ``PartitionValidationError``.
    """
    spelled = name if os.path.isabs(name) else os.path.join(os.getcwd(), name)
    opened = _handle_identity(f)
    if opened is not None and _path_identity(spelled) != opened:
        raise _fail("the file no longer exists under this name, or another file does")
    files: list[str] = []
    complete = True
    for target in (
        "/qmap",
        *(
            f"/qmap/{n}"
            for n in (*_PARTITION_DATASETS, *_REFLECTION_DATASETS)
            if _link_exists(qmap, n)
        ),
    ):
        try:
            found, ok = hdf5_inputs(f, target)
        except KeyError:  # a dangling link: name the dataset like the parser does
            raise _fail(
                f"{target.rpartition('/')[2]}: dataset is missing or its link is "
                "dangling"
            ) from None
        files += found
        complete = complete and ok
    paths = with_real_paths(dict.fromkeys([name, *files]))
    ids = file_ids(paths)
    if opened is not None:
        ids = tuple(dict.fromkeys([opened, *ids]))
    return paths, ids, complete


class PartitionInputs(NamedTuple):
    """A record and the files it was read from (see ``read_partition_with_inputs``);
    unpacks as the plain 4-tuple ``(record, paths, file_ids, complete)``."""

    record: PartitionFile
    paths: tuple[str, ...]
    file_ids: tuple[tuple[int, int], ...]
    complete: bool


def _read_partition(
    path: str | os.PathLike[str],
    length_unit: Literal["m", "mm"] | None,
    *,
    inventory: bool,
) -> PartitionInputs:
    """One open and one parse of ``path``; every failure names the file.

    With ``inventory`` the files behind the partition are listed first and their
    device and inode identities compared, path by path, before and after the read: a
    file renamed or replaced meanwhile refuses the input. Without it nothing is
    listed and the last three results are empty (``True`` for complete).
    """
    name = os.fspath(path)
    try:
        with h5py.File(path, "r") as f:
            try:
                qmap = f["/qmap"]
                problem = None if isinstance(qmap, h5py.Group) else "not a group"
            except KeyError:
                problem = "group not found (or its link is dangling)"
            if problem is not None:  # a dataset would fail later on .get()
                missing = _fail(f"/qmap: {problem} in {name}")
                missing.names_file = True
                raise missing from None
            if not inventory:
                return PartitionInputs(
                    parse_partition_group(qmap, length_unit=length_unit), (), (), True
                )
            paths, ids, complete = _inventory(f, qmap, name)
            before = [_path_identity(p) for p in paths]
            # A path re-pointed after the listing may be what a link resolves to at
            # read time (a dataset link is opened by the parser, a group link
            # already was): protect what the paths named at the snapshot as well as
            # what the listing saw.
            ids = tuple(
                dict.fromkeys([*ids, *(i for i in before if i is not None and i[1])])
            )
            record = parse_partition_group(qmap, length_unit=length_unit)
            if [_path_identity(p) for p in paths] != before:
                raise _fail(
                    "a file it reads from was renamed or replaced during the read"
                )
            return PartitionInputs(record, paths, ids, complete)
    except PartitionValidationError as exc:
        if getattr(exc, "names_file", False):
            raise
        raise _fail(f"{name}: {exc}") from exc
    except OSError as exc:
        # HDF5's own text (a truncated file, say) often omits the file.
        if type(exc) is OSError:
            raise OSError(f"{name}: {exc}") from exc
        raise


def read_partition_file(
    path: str | os.PathLike[str], *, length_unit: Literal["m", "mm"] | None = None
) -> PartitionFile:
    """Read and validate the ``/qmap`` group of the partition file at ``path``.

    Every failure names ``path``.
    """
    return _read_partition(path, length_unit, inventory=False)[0]


def read_partition_with_inputs(
    path: str | os.PathLike[str], *, length_unit: Literal["m", "mm"] | None = None
) -> PartitionInputs:
    """``read_partition_file`` plus the files it was read from.

    Returns ``PartitionInputs(record, paths, file_ids, complete)``. ``paths`` starts with
    ``path`` joined to the working directory (``..`` kept) and lists the real
    path of each file, then every file HDF5 opened to reach ``/qmap`` and the
    datasets the parser reads (external links, external storage, virtual
    sources); ``file_ids`` are their device and inode pairs, the open handle's
    first. ``complete`` is False when a virtual dataset or an unresolved link
    means the list may be short. A listed file renamed or replaced during the
    read raises ``PartitionValidationError`` (the window between the listing
    and the read stays open: a stated limit).
    """
    return _read_partition(path, length_unit, inventory=True)
