"""Reader for XPCS result files (the ``/xpcs`` group an analysis writes).

The image is the temporal mean and the geometry comes from the file: no geometry
value is invented. An absent swing reads as 0 and, without unit attributes,
lengths are in metres. A partition saved in ``/xpcs/qmap`` is parsed by
:func:`~xpcsviewer.simplemask.partition_file.parse_partition_group`.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import uuid
from collections.abc import Callable
from typing import Any, Literal

import h5py
import numpy as np

from ...partition_file import (
    _PARTITION_DATASETS,
    _REFLECTION_DATASETS,
    PartitionFile,
    _length_conversion,
    parse_partition_group,
)
from ...utils import PartitionValidationError
from ..base_reader import FileReader
from ..exceptions import InvalidMetadataError
from ..io_utils import hdf5_inputs, link_files
from ..metadata import real_scalar, require_stored
from .aps_8idi import METADATA_KEYMAPS as _8IDI_KEYMAPS

UNKNOWN_FRAMES_NOTE = "averaged image from an unknown number of frames"

_IMAGE = "/xpcs/temporal_mean/scattering_2d"
_QMAP = "/xpcs/qmap"
_ENTRY = "/entry/instrument"
_SCALARS = (
    "beam_center_x",
    "beam_center_y",
    "energy",
    "detector_distance",
    "pixel_size",
)
# geometry group -> scalar -> dataset path
_GEOMETRY = {
    _QMAP: {key: f"{_QMAP}/{key}" for key in _SCALARS},
    _ENTRY: {
        "beam_center_x": f"{_ENTRY}/detector_1/beam_center_x",
        "beam_center_y": f"{_ENTRY}/detector_1/beam_center_y",
        "energy": f"{_ENTRY}/incident_beam/incident_energy",
        "detector_distance": f"{_ENTRY}/detector_1/distance",
        "pixel_size": f"{_ENTRY}/detector_1/x_pixel_size",
    },
}
_UNCONFIRMED = "geometry: the partition's own geometry is unconfirmed"
# What the 8-ID-I reader corrects the recorded beam centre with: (position, reference)
_STAGE = (("ccdx", "ccdx0"), ("ccdy", "ccdy0"))
_SWING = ("swing_angle_horizontal", "swing_angle_vertical")
_MOTION = tuple(_8IDI_KEYMAPS[key] for key in (*_STAGE[0], *_STAGE[1], *_SWING))

logger = logging.getLogger(__name__)

PartitionStatus = Literal["absent", "invalid", "complete"]


def stored_center(
    on_image: tuple[float, float], scale: float, swing_deg: tuple[float, float]
) -> tuple[float, float]:
    """The unswung centre the kernel keeps, from the centre seen on the image.

    ``scale`` is the detector distance in pixels.
    """
    x, y = (
        centre - scale * math.tan(math.radians(angle))
        for centre, angle in zip(on_image, swing_deg, strict=True)
    )
    return x, y


def _swing_attrs(group: h5py.Group) -> tuple[float, float]:
    """``(horizontal, vertical)`` swing in degrees; an absent attribute is 0.0."""
    horizontal, vertical = (
        real_scalar(
            group.attrs.get(key, 0.0), f"{key} ({group.name}) in {group.file.filename}"
        )
        for key in _SWING
    )
    return horizontal, vertical


def _image_dataset(f: h5py.File) -> tuple[h5py.Dataset, tuple[int, int]]:
    """The temporal-mean dataset and the shape of its one image."""
    dataset = f.get(_IMAGE)
    if not isinstance(dataset, h5py.Dataset) or dataset.shape is None:
        raise ValueError(f"{_IMAGE} is missing from {f.filename}")
    if not dataset.is_virtual:  # a virtual image only flags the inputs incomplete
        require_stored(dataset, f"{_IMAGE} in {f.filename}")
    shape = dataset.shape
    if len(shape) == 2:
        return dataset, (shape[0], shape[1])
    if len(shape) == 3 and shape[0] == 1:
        return dataset, (shape[1], shape[2])
    raise ValueError(
        f"image rank: {_IMAGE} in {f.filename} has shape {shape}; "
        "expected (H, W) or (1, H, W)"
    )


def _geometry_group(f: h5py.File) -> str:
    """The first group holding all five geometry scalars (presence, not validity)."""
    # a dangling link or a non-group must not read as "no saved partition, no mask"
    if f.get(_QMAP, getlink=True) and not isinstance(f.get(_QMAP), h5py.Group):
        raise InvalidMetadataError(
            f"{_QMAP} in {f.filename} is not a group or its link dangles"
        )
    for group, paths in _GEOMETRY.items():
        if all(path in f for path in paths.values()):
            return group
    missing = [p for paths in _GEOMETRY.values() for p in paths.values() if p not in f]
    raise InvalidMetadataError(
        f"no complete geometry in {f.filename}: missing {', '.join(missing)}"
    )


def _read_number(f: h5py.File, path: str, what: str) -> float:
    """The finite real scalar stored at ``path``."""
    dataset = f.get(path)
    if not isinstance(dataset, h5py.Dataset):
        raise InvalidMetadataError(f"{what} is not a dataset or its link dangles")
    require_stored(dataset, what)
    return real_scalar(dataset[()], what)


def _refuse_moved_detector(f: h5py.File) -> None:
    """The ``/entry/instrument`` fallback takes the recorded beam centre as final and
    no swing: refuse a file whose datasets show a moved or swung detector.

    Raises:
        InvalidMetadataError: A position differs from its reference, a flight-path
            swing is not zero, or one of those values cannot be read.
    """
    values = {}
    for key in (*_STAGE[0], *_STAGE[1], *_SWING):
        path = _8IDI_KEYMAPS[key]
        if path in f:
            values[key] = _read_number(f, path, f"{key}: {path} in {f.filename}")
    moved = [
        f"{_8IDI_KEYMAPS[position]} = {values[position]!r} differs from "
        f"{_8IDI_KEYMAPS[reference]} = {values[reference]!r}"
        for position, reference in _STAGE
        if position in values
        and reference in values
        and values[position] != values[reference]
    ]
    moved += [
        f"{_8IDI_KEYMAPS[key]} = {values[key]!r} is not zero"
        for key in _SWING
        if values.get(key, 0.0) != 0.0
    ]
    saved = f.get(_QMAP)  # an incomplete saved group may still record a swing
    if isinstance(saved, h5py.Group):
        moved += [
            f"{_QMAP} {key} = {angle!r} is not zero"
            for key, angle in zip(_SWING, _swing_attrs(saved), strict=True)
            if angle != 0.0
        ]
    if moved:
        raise InvalidMetadataError(
            f"{'; '.join(moved)} in {f.filename}: the {_ENTRY} fallback does not "
            "correct the beam centre for a moved or swung detector"
        )


def _read_geometry(f: h5py.File, group: str) -> dict[str, float]:
    """The five scalars of ``group`` as stored (no unit conversion)."""
    if group == _ENTRY:
        _refuse_moved_detector(f)
    values = {}
    for key, path in _GEOMETRY[group].items():
        what = f"{key} ({path}) in {f.filename}"
        values[key] = _read_number(f, path, what)
        if key in ("energy", "detector_distance", "pixel_size") and values[key] <= 0:
            raise InvalidMetadataError(f"{what} must be positive, got {values[key]}")
    return values


def _read_mask(f: h5py.File, shape: tuple[int, int]) -> np.ndarray | None:
    """``/xpcs/qmap/mask``, or None without one.

    Raises:
        ValueError: It is there but is not a 0/1 mask of the image's shape.
    """
    group = f.get(_QMAP)
    if not isinstance(group, h5py.Group) or "mask" not in group:
        return None
    what = f"mask: {_QMAP}/mask in {f.filename}"
    dataset = group.get("mask")
    if not isinstance(dataset, h5py.Dataset) or dataset.shape is None:
        raise InvalidMetadataError(f"{what} is not a dataset or its link dangles")
    require_stored(dataset, what)
    if dataset.dtype.kind not in "biu" or dataset.shape != shape:
        raise InvalidMetadataError(
            f"{what} must be bool or integer of shape {shape}, got "
            f"{dataset.dtype} {dataset.shape}"
        )
    mask = np.asarray(dataset[()])
    if not np.isin(mask, (0, 1)).all():
        raise InvalidMetadataError(f"{what} must hold only 0 and 1")
    return mask


def _squeeze_scalars(group: h5py.Group) -> None:
    """One-element geometry scalars and swing attributes become true scalars, as
    the geometry reader takes them; the parser wants shape ``()``."""
    for name in _SCALARS:
        dataset = group.get(name)
        if isinstance(dataset, h5py.Dataset) and dataset.size == 1 and dataset.shape:
            value, attrs = np.asarray(dataset[()]).reshape(()), dict(dataset.attrs)
            del group[name]
            group[name] = value
            group[name].attrs.update(attrs)
    for key in _SWING:
        value = np.asarray(group.attrs.get(key))  # absent: shape ()
        if value.size == 1 and value.ndim:
            group.attrs[key] = value.reshape(())[()]


def _parse_result_group(
    group: h5py.Group, image_shape: tuple[int, int]
) -> PartitionFile:
    """Parse ``/xpcs/qmap``, adding only what a result file may lack."""
    # On the file's own group: a copy could turn an unreadable source into fill.
    for name in (*_PARTITION_DATASETS, *_REFLECTION_DATASETS):
        if group.get(name, getlink=True) is None:
            continue
        what = f"{name} ({group.name}/{name}) in {group.file.filename}"
        item = group.get(name)
        if item is None:
            raise PartitionValidationError(f"{what} has a dangling link")
        if isinstance(item, h5py.Dataset):
            try:
                require_stored(item, what)
            except InvalidMetadataError as exc:
                raise PartitionValidationError(str(exc)) from exc

    blemish_absent = False
    if "layout_version" in group.attrs:
        # Its digest covers its content, so nothing may be added.
        rec = parse_partition_group(group, length_unit="m")
    else:
        # A unique name: HDF5 refuses to open one in-memory name twice.
        with h5py.File(
            f"qmap-{uuid.uuid4().hex}", "w", driver="core", backing_store=False
        ) as mem:
            # Links are expanded: relative ones would not resolve from memory.
            group.file.copy(
                group, mem, name="qmap", expand_soft=True, expand_external=True
            )
            copy = mem["qmap"]
            _squeeze_scalars(copy)
            if "blemish" not in copy:
                copy["blemish"] = np.ones(image_shape, np.uint8)
                blemish_absent = True
            mask = copy.get("mask")
            if (
                isinstance(mask, h5py.Dataset)
                and mask.shape is not None
                and mask.dtype.kind in "biu"
            ):
                values = np.asarray(mask[()])
                if np.isin(values, (0, 1)).all():
                    del copy["mask"]
                    copy["mask"] = values.astype(np.uint8)
            rec = parse_partition_group(copy, length_unit="m")
        defaults = {
            "stype": "Transmission",
            "swing_angle_horizontal": 0.0,
            "swing_angle_vertical": 0.0,
        }
        rec = dataclasses.replace(rec, geometry={**defaults, **rec.geometry})

    stype = rec.geometry["stype"]
    if stype != "Transmission":
        raise PartitionValidationError(
            f"stype: a result file's partition must be Transmission, got {stype!r}"
        )
    for name, shape in (
        ("static_roi_map", rec.static_roi_map.shape),
        ("mask", rec.mask.shape),
    ):
        if shape != image_shape:
            raise PartitionValidationError(
                f"{name}: shape {shape} differs from the image shape {image_shape}"
            )

    absent = {
        "partition_options": "partition_options" not in rec.attrs,
        "blemish": blemish_absent,
    }
    # A re-saved restore of unknown provenance already lists what it never had.
    listed = rec.attrs.get("restored_unknown", [])
    attrs = {k: v for k, v in rec.attrs.items() if k != "content_sha256"}
    attrs["restored_unknown"] = [
        *(n for n in absent if absent[n] or n in listed),
        *(n for n in listed if n not in absent),  # never drop a marker
    ]
    return dataclasses.replace(rec, attrs=attrs)


def _has_partition(f: h5py.File) -> bool:
    """Whether ``/xpcs/qmap`` holds a saved partition: either ROI map."""
    group = f.get(_QMAP)
    return isinstance(group, h5py.Group) and any(
        group.get(name, getlink=True) is not None
        for name in ("dynamic_roi_map", "static_roi_map")
    )


def _problem(exc: Exception, fname: str) -> str:
    """Why the partition is not restored; a named refusal speaks for itself."""
    if isinstance(exc, ValueError):
        return str(exc)
    logger.warning("cannot restore the partition of %s", fname, exc_info=exc)
    return f"cannot read the partition or mask of {fname}: {exc}"


def read_result_partition(
    fname: str, image_shape: tuple[int, int]
) -> tuple[PartitionStatus, str | None, PartitionFile | None]:
    """Status, problem and record of the partition in ``fname``'s ``/xpcs/qmap``."""
    with h5py.File(fname, "r") as f:
        if not _has_partition(f):
            return "absent", None, None
        try:
            record = _parse_result_group(f[_QMAP], image_shape)
        except Exception as exc:  # optional restore: never lose the image
            return "invalid", _problem(exc, fname), None
    return "complete", None, record


class XPCSResultReader(FileReader):
    """Temporal mean, geometry, mask and saved partition of an XPCS result file.

    Never substitutes placeholder geometry: an unreadable value raises.
    """

    allow_placeholder = False

    def __init__(self, fname: str) -> None:
        super().__init__(fname)
        self.ftype = "XPCS_RESULT"
        self.stype = "Transmission"
        self._files: list[str] = []
        self._complete = True
        status, problem, record = self._inspect_partition()
        self.partition_status: PartitionStatus = status
        self.partition_problem: str | None = problem
        self.saved_partition: PartitionFile | None = record
        # Last: a stored note is kept only if it describes this very image.
        self._frame_note = UNKNOWN_FRAMES_NOTE
        if (
            record is not None
            and "layout_version" in record.attrs  # a versionless group has no note
            and record.frame_note
            and record.scattering is not None
            and np.array_equal(
                record.scattering,
                self.get_scattering().astype(np.float32),
                equal_nan=True,  # a NaN pixel is the same pixel in both
            )
        ):
            self._frame_note = record.frame_note

    @property
    def frame_note(self) -> str:
        """A temporal mean is an average: never empty, which would mean one image."""
        return self._frame_note

    @property
    def _data_inputs(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self._files))

    @property
    def inputs_complete(self) -> bool:
        """False when a virtual dataset or an unresolved link was read."""
        return self._complete

    def _note(self, f: h5py.File, path: str) -> None:
        """Record the other files read for ``f[path]`` (links, VDS, external)."""
        try:
            files, complete = hdf5_inputs(f, path)
        except KeyError:  # absent, or a dangling link
            files, complete = link_files(f, path)
        self._files.extend(p for p in files if p != f.filename)
        self._complete = self._complete and complete

    def _inspect_partition(
        self,
    ) -> tuple[PartitionStatus, str | None, PartitionFile | None]:
        """List the files read, then decide the partition (first failure wins)."""
        with h5py.File(self.fname, "r") as f:
            self._note(f, _IMAGE)
            group = f.get(_QMAP)
            if isinstance(group, h5py.Group):
                self._note(f, _QMAP)
                for name in group:
                    self._note(f, f"{_QMAP}/{name}")
            try:
                shape = _image_dataset(f)[1]
                geometry = _geometry_group(f)
                if geometry == _QMAP:
                    _read_geometry(f, _QMAP)
                    _swing_attrs(f[_QMAP])
                else:
                    for path in (*_GEOMETRY[_ENTRY].values(), *_MOTION):
                        if path in f:
                            self._note(f, path)
                # Before the partition: a rejected mask is not applied, so name it.
                _read_mask(f, shape)
                if geometry == _ENTRY and _has_partition(f):
                    return "invalid", _UNCONFIRMED, None
            except Exception as exc:  # optional restore: never lose the image
                return "invalid", _problem(exc, self.fname), None
        return read_result_partition(self.fname, shape)

    def get_scattering(
        self,
        num_frames: int = -1,
        begin_idx: int = 0,
        num_processes: int | None = None,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """The temporal mean; there are no frames to choose from."""
        # any negative count asks for a representative sample: here, the mean
        if begin_idx != 0 or num_frames > 1:
            raise ValueError(
                f"frame range (begin_idx={begin_idx}, num_frames={num_frames}) "
                "is outside a single 2-D image"
            )
        if check_cancelled is not None:
            check_cancelled()
        with h5py.File(self.fname, "r") as f:
            dataset = _image_dataset(f)[0]
            return np.asarray(dataset[0] if dataset.ndim == 3 else dataset[()])

    def _get_metadata(self, metadata_fname: str | None = None) -> dict[str, Any]:
        if metadata_fname is not None:
            raise ValueError("a result file takes its geometry from itself only")
        with h5py.File(self.fname, "r") as f:
            group = _geometry_group(f)
            values = _read_geometry(f, group)
            divisor, swing = 1.0, (0.0, 0.0)
            if group == _QMAP:
                try:  # "m" without unit attributes; else both "m" or both "mm"
                    divisor = _length_conversion(f[_QMAP], False, "m")[0]
                except PartitionValidationError as exc:
                    raise InvalidMetadataError(f"{exc} in {self.fname}") from exc
                swing = _swing_attrs(f[_QMAP])
            try:
                mask = _read_mask(f, _image_dataset(f)[1])
            except Exception:  # already the partition's problem; never passed on
                mask = None
        pixel_size = values["pixel_size"] / divisor
        distance = values["detector_distance"] / divisor
        x, y = stored_center(
            (values["beam_center_x"], values["beam_center_y"]),
            distance / pixel_size,
            swing,
        )
        return {
            "energy": values["energy"],
            "detector_distance": distance,
            "pixel_size": pixel_size,
            "beam_center_x": x,
            "beam_center_y": y,
            "swing_angle_horizontal": swing[0],
            "swing_angle_vertical": swing[1],
            "geometry_group": group,
            **({} if mask is None else {"mask": mask}),
        }
