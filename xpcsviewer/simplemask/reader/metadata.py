"""Shared NeXus/HDF5 metadata helpers used by the beamline readers."""

from __future__ import annotations

import glob
import logging
import math
import os
import re

import h5py
import numpy as np

from .exceptions import InvalidMetadataError
from .io_utils import hdf5_inputs

logger = logging.getLogger(__name__)


def _open_metadata(fname: str) -> h5py.File:
    """Open ``fname``, naming it if HDF5 cannot (h5py's message may not)."""
    try:
        return h5py.File(fname, "r")
    except OSError as exc:
        raise OSError(f"cannot open metadata file {fname}: {exc}") from exc


def _normalize(value: object) -> object:
    """Turn a raw HDF5 value into a plain Python/NumPy scalar where possible."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.reshape(-1)[0]
        return value
    return value


def has_nexus_fields(
    fname: str, keymap: dict[str, str], optional_fields: list[str] | None = None
) -> bool:
    """Return True if ``fname`` is an HDF5 file containing every required field."""
    return h5py.is_hdf5(fname) and not _missing_fields(fname, keymap, optional_fields)


def _missing_fields(
    fname: str, keymap: dict[str, str], optional_fields: list[str] | None = None
) -> list[str]:
    """``key (path)`` of each required field that ``fname`` does not hold."""
    optional_set: set[str] = set(optional_fields or ())
    required = {k: p for k, p in keymap.items() if k not in optional_set}
    if h5py.is_hdf5(fname):
        with _open_metadata(fname) as f:
            required = {k: p for k, p in required.items() if p not in f}
    return [f"{key} ({path})" for key, path in required.items()]


def read_keymap(
    fname: str,
    keymap: dict[str, str],
    optional_fields: list[str] | None = None,
    inspected: list[str] | None = None,
    unverified: list[str] | None = None,
) -> dict[str, object | None]:
    """Read metadata values from an HDF5 file using a key -> path mapping.

    Optional fields that are missing are returned as ``None``. Required
    fields that are missing raise ``KeyError``. Every file a field is read
    from (external links, external storage, virtual sources) is appended to
    ``inspected`` before its value is read; a field whose files cannot all be
    listed is appended to ``unverified``.
    """
    optional_set: set[str] = set(optional_fields or ())
    metadata: dict[str, object | None] = {}
    with _open_metadata(fname) as f:
        for key, hdf_path in keymap.items():
            if hdf_path not in f:
                if key in optional_set:
                    metadata[key] = None
                    continue
                raise KeyError(f"required field {hdf_path!r} missing in {fname}")
            try:
                if inspected is not None:
                    files, complete = hdf5_inputs(f, hdf_path)
                    inspected.extend(files)
                    if not complete and unverified is not None:
                        unverified.append(hdf_path)
                metadata[key] = _normalize(f[hdf_path][()])
            except Exception as exc:  # dangling link, group, unreadable data
                raise InvalidMetadataError(
                    f"cannot read {key} ({hdf_path}) in {fname}: {exc}"
                ) from exc
    return metadata


def sidecar_names(fname: str) -> tuple[str, str]:
    """The names a metadata file of ``fname`` can have, the exact one first."""
    stem, suffix = os.path.splitext(os.path.basename(fname))
    if suffix[1:].isdigit():  # a module number, as in scan.bin.000
        stem = os.path.splitext(stem)[0]
    no_range = re.sub(r"_\d+-\d+$", "", stem)
    return f"{stem}_metadata.hdf", f"{no_range}_metadata.hdf"


def find_metadata_file(fname: str) -> str:
    """Find the ``*_metadata.hdf`` file of ``fname`` in the same folder.

    ``<name>_metadata.hdf`` is taken when it exists, where ``<name>`` is ``fname``
    without its suffix (``.bin.000`` for ``scan.bin.000``), then the same without
    a trailing frame range (``scan_00001-01000.imm``). Otherwise a single file is
    taken whatever its name.

    Raises:
        FileNotFoundError: If no metadata file is present, or several are and
            none is named after ``fname``.
    """
    folder = os.path.dirname(fname)
    pattern = os.path.join(glob.escape(folder), "*_metadata.hdf")
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"no *_metadata.hdf found in the folder of {fname}")
    for name in sidecar_names(fname):
        named = os.path.join(folder, name)
        if named in matches:
            return named
    if len(matches) > 1:
        raise FileNotFoundError(
            f"{len(matches)} *_metadata.hdf files in the folder of {fname} "
            f"and none is named {name}"
        )
    return matches[0]


def read_nexus_metadata(
    fname: str,
    keymap: dict[str, str],
    optional_fields: list[str] | None = None,
    metadata_fname: str | None = None,
    inspected: list[str] | None = None,
    unverified: list[str] | None = None,
) -> tuple[dict[str, object | None], str]:
    """Locate and read NeXus metadata for ``fname``.

    Discovery order: an explicit valid ``metadata_fname`` override, then
    ``fname`` itself, then a sibling ``*_metadata.hdf`` file. Every file other
    than ``fname`` is appended to ``inspected`` (when given) as soon as it is
    selected, before it is opened, whether or not it turns out to be usable,
    as is every file a read field is linked to; fields whose files cannot all
    be listed go to ``unverified``.

    Returns:
        tuple: ``(metadata_dict, meta_fname)``.

    Raises:
        FileNotFoundError: If no source has all required fields; the message
            names the missing ones.
    """
    if metadata_fname and inspected is not None:
        inspected.append(metadata_fname)
    if metadata_fname and has_nexus_fields(metadata_fname, keymap, optional_fields):
        meta_fname = metadata_fname
    elif has_nexus_fields(fname, keymap, optional_fields):
        meta_fname = fname
    else:
        if metadata_fname:
            logger.warning(
                "metadata_fname %s is missing required fields; "
                "falling back to automatic discovery",
                metadata_fname,
            )
        try:
            meta_fname = find_metadata_file(fname)
        except FileNotFoundError as exc:
            missing = ", ".join(_missing_fields(fname, keymap, optional_fields))
            raise FileNotFoundError(
                f"no valid metadata: {fname} is missing {missing}, and {exc}"
            ) from exc
        if inspected is not None:
            inspected.append(meta_fname)
        if not has_nexus_fields(meta_fname, keymap, optional_fields):
            missing = ", ".join(_missing_fields(meta_fname, keymap, optional_fields))
            raise FileNotFoundError(
                f"No valid metadata found in {meta_fname}: missing {missing}"
            )

    logger.info("using metadata file: %s", meta_fname)
    metadata = read_keymap(
        meta_fname, keymap, optional_fields, inspected=inspected, unverified=unverified
    )
    metadata["meta_fname"] = meta_fname
    return metadata, meta_fname


def real_scalar(value: object, what: str) -> float:
    """``value`` as a float64, refusing anything but a finite real number.

    Args:
        value: What was read.
        what: The field and file, for the message.

    Raises:
        InvalidMetadataError: ``value`` is a boolean, text, an array of more than
            one element or not finite.
    """
    if isinstance(value, np.ndarray) and value.size == 1:  # (1,) is a scalar too
        value = value.reshape(-1)[0]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(value)
    ):
        raise InvalidMetadataError(
            f"{what} must be a finite real scalar, got {value!r}"
        )
    return float(value)


def require_stored(dataset: h5py.Dataset, what: str) -> None:
    """Refuse a dataset HDF5 may answer with a fill value.

    That is one never written, and a virtual one whose source is missing or partly
    written. External storage is left to HDF5, which fails on a missing raw file.

    Raises:
        InvalidMetadataError: The dataset is virtual or has no stored value.
    """
    stored = dataset.external or dataset.id.get_storage_size()
    if dataset.is_virtual or not stored:
        raise InvalidMetadataError(
            f"{what} is virtual or was never written; HDF5 may answer with a fill value"
        )
