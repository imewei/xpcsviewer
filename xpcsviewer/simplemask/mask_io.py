"""Mask file input for SimpleMask: HDF5 datasets and single-page TIFF images.

Replaces the HDF5-only loader ported from pySimpleMask (``MaskFile`` in
``area_mask.py``); the TIFF path uses ``tifffile`` as pySimpleMask does via
scikit-image.

Polarity: a pixel value ``> 0`` is valid (kept), ``<= 0`` is masked.
"""

import os
from typing import Literal

import h5py
import numpy as np
import tifffile

H5_EXTENSIONS = (".h5", ".hdf5", ".hdf")
TIFF_EXTENSIONS = (".tif", ".tiff")
_PREFERRED = ("/qmap/mask", "/xpcs/qmap/mask", "/mask")
_MAX_DEPTH = 5


class MaskFileError(ValueError):
    """A mask file could not be read as a mask for the detector."""


def _extension(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext not in H5_EXTENSIONS + TIFF_EXTENSIONS:
        raise MaskFileError(
            f"Unsupported mask file extension {ext!r} in {path}; "
            f"use one of {', '.join(H5_EXTENSIONS + TIFF_EXTENSIONS)}"
        )
    return ext


def _candidates(f: h5py.File, shape: tuple[int, int]) -> list[str]:
    wanted = {shape, shape[::-1], (1, *shape)}
    found: list[str] = []

    def visit(name: str, obj: object) -> None:
        if (
            isinstance(obj, h5py.Dataset)
            and obj.shape in wanted
            and name.count("/") < _MAX_DEPTH
        ):
            found.append("/" + name)

    f.visititems(visit)
    preferred = [p for p in _PREFERRED if p in found]
    return preferred + sorted(set(found) - set(preferred))


def list_mask_datasets(path: str, shape: tuple[int, int]) -> list[str]:
    """HDF5 datasets that can hold a mask of ``shape``, preferred paths first.

    Candidates have shape (H, W), (W, H) or (1, H, W) and lie at most
    ``_MAX_DEPTH`` levels deep.
    """
    shape = (int(shape[0]), int(shape[1]))
    try:
        with h5py.File(path, "r") as f:
            return _candidates(f, shape)
    except OSError as exc:
        raise MaskFileError(f"Cannot read HDF5 file {path}: {exc}") from exc


def pick_dataset(f: h5py.File, shape: tuple[int, int], dataset: str | None) -> str:
    """``dataset``, or the file's only candidate when it is None.

    Raises MaskFileError when there is none or several: nothing is chosen silently.
    """
    if dataset is not None:
        return dataset
    shape = (int(shape[0]), int(shape[1]))
    candidates = _candidates(f, shape)
    if not candidates:
        raise MaskFileError(
            f"No dataset of shape {shape} (or its transpose) in {f.filename}"
        )
    if len(candidates) > 1:
        raise MaskFileError(
            f"{f.filename} has several mask candidates, choose one: "
            + ", ".join(candidates)
        )
    return candidates[0]


def read_hdf5_mask(
    f: h5py.File, shape: tuple[int, int], dataset: str | None = None
) -> tuple[np.ndarray, bool]:
    """``read_mask`` on an open HDF5 file, so a caller can read and inspect one handle."""
    shape = (int(shape[0]), int(shape[1]))
    dataset = pick_dataset(f, shape, dataset)
    obj = f.get(dataset)
    if not isinstance(obj, h5py.Dataset):
        raise MaskFileError(f"No dataset {dataset!r} in {f.filename}")
    return _to_keep(np.asarray(obj[()]), shape, f"{f.filename}:{dataset}")


def _read_tiff(path: str) -> np.ndarray:
    try:
        with tifffile.TiffFile(path) as tif:
            if len(tif.pages) != 1:
                raise MaskFileError(
                    f"{path} has {len(tif.pages)} pages; a mask must be a "
                    "single-page TIFF"
                )
            return tif.pages[0].asarray()
    except (OSError, RuntimeError, tifffile.TiffFileError) as exc:
        raise MaskFileError(f"Cannot read TIFF file {path}: {exc}") from exc


def read_mask(
    path: str, shape: tuple[int, int], dataset: str | None = None
) -> tuple[np.ndarray, bool]:
    """Read a mask file as ``(keep_mask_bool, transposed)``.

    ``keep_mask_bool`` is True where the pixel is valid. ``transposed`` reports
    that the file held the exact transpose of ``shape`` and was swapped back; an
    (H, W) array is never swapped, so a square detector is taken as written.
    ``dataset`` selects the HDF5 dataset; None takes the only candidate and
    raises MaskFileError when there are several. It is ignored for TIFF.
    """
    shape = (int(shape[0]), int(shape[1]))
    if _extension(path) in TIFF_EXTENSIONS:
        return _to_keep(_read_tiff(path), shape, path)
    try:
        with h5py.File(path, "r") as f:
            return read_hdf5_mask(f, shape, dataset)
    except OSError as exc:
        raise MaskFileError(f"Cannot read HDF5 file {path}: {exc}") from exc


def _to_keep(
    data: np.ndarray, shape: tuple[int, int], source: str
) -> tuple[np.ndarray, bool]:
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    transposed = data.shape != shape and data.shape == shape[::-1]
    if data.shape != shape and not transposed:
        raise MaskFileError(
            f"Mask shape {data.shape} in {source} does not match detector shape {shape}"
        )
    # bool/int/uint/float only: bytes, strings and objects cannot be compared
    # with 0, and complex values have no ordering.
    if data.dtype.kind not in "biuf":
        raise MaskFileError(f"Unsupported mask dtype {data.dtype} in {source}")
    if data.dtype.kind == "f" and not np.isfinite(data).all():
        raise MaskFileError(f"Mask in {source} has non-finite values")
    keep = data > 0
    return (keep.T if transposed else keep), transposed


def write_mask(path: str, keep: np.ndarray, fmt: Literal["hdf5", "tiff"]) -> None:
    """Write ``keep`` (True = valid) as an HDF5 ``/mask`` or an LZW TIFF, 1 = valid.

    Writes only to ``path``, which is the temporary file ``publish_file`` hands
    over; the caller has claimed the destination.
    """
    data = np.asarray(keep).astype(np.uint8)
    if fmt == "hdf5":
        from xpcsviewer import __version__

        with h5py.File(path, "w") as hf:
            hf.create_dataset("mask", data=data, compression="lzf")
            hf.attrs["shape"] = data.shape
            hf.attrs["version"] = __version__
    elif fmt == "tiff":
        # An open handle: tifffile would otherwise judge the format by the
        # temporary name's extension.
        with open(path, "wb") as handle:
            tifffile.imwrite(handle, data, compression="lzw")
    else:
        raise ValueError(f"Unknown mask format {fmt!r}; use 'hdf5' or 'tiff'")
