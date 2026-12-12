"""Mask file input and output for SimpleMask: HDF5 datasets and single-page TIFFs.

``write_mask`` writes only the path it is given: ``publish_file``'s temporary
file, or the destination itself when ``save_mask`` falls back to an in-place
write in a folder the user cannot write to.

Backs ``MaskFile`` in ``area_mask.py`` (HDF5 and TIFF); the TIFF path uses
``tifffile`` as pySimpleMask does via scikit-image.

Polarity: a pixel value ``> 0`` is valid (kept), ``<= 0`` is masked.
"""

import heapq
import itertools
import json
import math
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from typing import BinaryIO, Literal, NamedTuple

import h5py
import numpy as np
import tifffile

H5_EXTENSIONS = (".h5", ".hdf5", ".hdf")
TIFF_EXTENSIONS = (".tif", ".tiff")
_PREFERRED = ("/qmap/mask", "/xpcs/qmap/mask", "/mask")
_MAX_DEPTH = 5


class MaskFileError(ValueError):
    """A mask file could not be read as a mask for the detector."""


class MaskRead(NamedTuple):
    """A mask read from a file."""

    keep: np.ndarray  # bool, True where the pixel is valid
    transposed: bool  # the file held the transpose of the detector shape


@contextmanager
def _hdf5_errors(path: str) -> Iterator[None]:
    """Report any h5py failure as a MaskFileError that names the file.

    h5py raises OSError for an unreadable file but KeyError, ValueError or
    RuntimeError for a broken dataset, filter or dataspace.
    """
    try:
        yield
    except MaskFileError:
        raise  # a ValueError too, but already worded
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        raise MaskFileError(f"Cannot read HDF5 file {path}: {exc}") from exc


def _extension(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext not in H5_EXTENSIONS + TIFF_EXTENSIONS:
        raise MaskFileError(
            f"Unsupported mask file extension {ext!r} in {path}; "
            f"use one of {', '.join(H5_EXTENSIONS + TIFF_EXTENSIONS)}"
        )
    return ext


def _candidates(f: h5py.File, shape: tuple[int, int]) -> list[str]:
    """Datasets of a mask shape and a dtype ``read_mask`` accepts (bool/int/float).

    The one definition behind the chooser and ``pick_dataset``, so they agree.
    """
    wanted = {shape, shape[::-1], (1, *shape), (1, *shape[::-1])}
    found: list[str] = []

    def usable(obj: object) -> bool:
        return (
            isinstance(obj, h5py.Dataset)
            and obj.shape in wanted
            and obj.dtype.kind in "biuf"
        )

    def add(path: str, obj: object) -> None:
        # an alias of a listed dataset is not a second choice
        if usable(obj) and path.count("/") <= _MAX_DEPTH:
            if all(obj != f[listed] for listed in found):
                found.append(path)

    def lookup(group: h5py.Group, name: str) -> object:
        try:
            return group.get(name)  # None for a dangling link
        except (OSError, RuntimeError):  # a link loop, or a target that is not HDF5
            return None

    def members(group: h5py.Group) -> tuple[list[str], list[str]]:
        """Names of the usable datasets and of the soft or external links."""
        names: list[str] = []
        links: list[str] = []

        # only names are collected: h5py turns an error raised inside a visitor
        # into SystemError
        def on_object(name: str, obj: object) -> None:
            if usable(obj):
                names.append(name)

        def on_link(name: str, link: object) -> None:
            if isinstance(link, h5py.SoftLink | h5py.ExternalLink):
                links.append(name)

        group.visititems(on_object)
        group.visititems_links(on_link)
        return names, links

    # preferred paths first, so that theirs is the name kept for a linked mask
    for path in _PREFERRED:
        add(path, lookup(f, path))
    # visititems does not follow soft or external links, so every group reached
    # through one is walked in turn, shallowest route first: a group reached twice
    # keeps the depth allowance of its shortest path
    order = itertools.count()  # ties in depth: discovery order, never the groups
    queue = [(0, next(order), "", f["/"])]
    seen: list[h5py.Group] = []
    while queue:
        _depth, _order, prefix, group = heapq.heappop(queue)
        if group in seen:
            continue
        seen.append(group)
        names, links = members(group)
        for name in names:
            add(f"{prefix}/{name}", group[name])
        for name in links:
            path = f"{prefix}/{name}"
            obj = lookup(group, name)
            if not isinstance(obj, h5py.Group):
                add(path, obj)
            elif path.count("/") < _MAX_DEPTH:
                heapq.heappush(queue, (path.count("/"), next(order), path, obj))
    preferred = [p for p in _PREFERRED if p in found]
    return preferred + sorted(set(found) - set(preferred))


def list_mask_datasets(path: str, shape: tuple[int, int]) -> list[str]:
    """HDF5 datasets that can hold a mask of ``shape``, preferred paths first.

    Candidates have shape (H, W), (W, H), (1, H, W) or (1, W, H) and lie at most
    ``_MAX_DEPTH`` levels deep. Datasets of a dtype ``read_mask`` refuses (bytes,
    strings, complex, objects) are left out, so a chooser never offers one.
    ``pick_dataset`` and ``read_mask(dataset=None)`` use the same list.
    """
    shape = (int(shape[0]), int(shape[1]))
    with _hdf5_errors(path), h5py.File(path, "r") as f:
        return _candidates(f, shape)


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
            f"No mask dataset of shape {shape} (or its transpose) with a numeric or "
            f"boolean dtype in {f.filename}"
        )
    if len(candidates) > 1:
        raise MaskFileError(
            f"{f.filename} has several mask candidates, choose one: "
            + ", ".join(candidates)
        )
    return candidates[0]


def read_hdf5_mask(
    f: h5py.File, shape: tuple[int, int], dataset: str | None = None
) -> MaskRead:
    """``read_mask`` on an open HDF5 file, so a caller can read and inspect one handle."""
    shape = (int(shape[0]), int(shape[1]))
    with _hdf5_errors(f.filename):
        dataset = pick_dataset(f, shape, dataset)
        obj = f.get(dataset)
        if not isinstance(obj, h5py.Dataset):
            raise MaskFileError(f"No dataset {dataset!r} in {f.filename}")
        source = f"{f.filename}:{dataset}"
        if obj.shape is None:  # a null dataspace (h5py.Empty) holds no array
            raise MaskFileError(f"Dataset {dataset!r} in {f.filename} has no data")
        _check_shape(obj.shape, shape, source)  # before decoding the whole dataset
        return _to_keep(np.asarray(obj[()]), shape, source)


def _read_tiff(path: str, shape: tuple[int, int]) -> np.ndarray:
    try:
        with tifffile.TiffFile(path) as tif:
            if len(tif.pages) != 1:
                raise MaskFileError(
                    f"{path} has {len(tif.pages)} pages; a mask must be a "
                    "single-page TIFF"
                )
            page = tif.pages[0]
            if page.photometric == tifffile.PHOTOMETRIC.MINISWHITE:
                # 0 is white in this encoding, so ``> 0`` would invert the mask
                raise MaskFileError(
                    f"{path} is a MINISWHITE TIFF (0 = white); re-save it as "
                    "MINISBLACK so that 1 means valid"
                )
            _check_shape(page.shape, shape, path)  # before decoding the page
            return page.asarray()
    except MaskFileError:
        raise  # a ValueError too, but already worded
    except (
        OSError,
        RuntimeError,
        ValueError,
        NotImplementedError,
        KeyError,
        ImportError,  # a codec that is not installed
        tifffile.TiffFileError,
    ) as exc:
        raise MaskFileError(f"Cannot read TIFF file {path}: {exc}") from exc


def read_mask(
    path: str, shape: tuple[int, int], dataset: str | None = None
) -> MaskRead:
    """Read a mask file as ``MaskRead(keep, transposed)``.

    ``keep`` (bool) is True where the pixel is valid. ``transposed`` reports
    that the file held the exact transpose of ``shape`` and was swapped back; an
    (H, W) array is never swapped, so a square detector is taken as written.
    ``dataset`` selects the HDF5 dataset; None takes the only candidate and
    raises MaskFileError when there are several. It is ignored for TIFF.
    """
    shape = (int(shape[0]), int(shape[1]))
    if _extension(path) in TIFF_EXTENSIONS:
        return _to_keep(_read_tiff(path, shape), shape, path)
    with _hdf5_errors(path), h5py.File(path, "r") as f:
        return read_hdf5_mask(f, shape, dataset)


def _check_shape(found: tuple[int, ...], shape: tuple[int, int], source: str) -> bool:
    """True when ``found`` (a leading 1 dropped) is the transpose of ``shape``.

    Raises MaskFileError when it is neither ``shape`` nor its transpose.
    """
    if len(found) == 3 and found[0] == 1:
        found = found[1:]
    transposed = found != shape and found == shape[::-1]
    if found != shape and not transposed:
        raise MaskFileError(
            f"Mask shape {found} in {source} does not match detector shape {shape}"
        )
    return transposed


def _to_keep(data: np.ndarray, shape: tuple[int, int], source: str) -> MaskRead:
    transposed = _check_shape(data.shape, shape, source)
    if data.ndim == 3:
        data = data[0]
    # bool/int/uint/float only: bytes, strings and objects cannot be compared
    # with 0, and complex values have no ordering.
    if data.dtype.kind not in "biuf":
        raise MaskFileError(f"Unsupported mask dtype {data.dtype} in {source}")
    if data.dtype.kind == "f" and not np.isfinite(data).all():
        raise MaskFileError(f"Mask in {source} has non-finite values")
    keep = data > 0
    return MaskRead(keep.T if transposed else keep, transposed)


def write_mask(
    path: str | BinaryIO, keep: np.ndarray, fmt: Literal["hdf5", "tiff"]
) -> None:
    """Write ``keep`` (True = valid) as an HDF5 ``/mask`` or an LZW TIFF, 1 = valid.

    Writes only to ``path``: normally the temporary file ``publish_file`` hands
    over, or the destination itself on the in-place fallback (an unwritable
    folder). The caller has claimed the destination either way.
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
        with open(path, "wb") if isinstance(path, str) else nullcontext(path) as out:
            tifffile.imwrite(out, data, compression="lzw")
    else:
        raise ValueError(f"Unknown mask format {fmt!r}; use 'hdf5' or 'tiff'")


class PixelListError(ValueError):
    """A pixel list is malformed or names a pixel outside the detector."""


# ASCII only: float() also takes "1_0" and non-ASCII digits, which are not typed
# coordinates.
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)


def _token_to_int(token: str) -> int:
    try:
        value = float(token)
    except ValueError:
        raise PixelListError(f"not a number: {token!r}") from None
    if not math.isfinite(value):  # first, so "1e999" says "not finite"
        raise PixelListError(f"not finite: {token!r}")
    if not _NUMBER.fullmatch(token):
        raise PixelListError(f"not a number: {token!r}")
    # Exact on the typed digits: float("2.9999999999999999") is 3.0.
    try:
        exact = Decimal(token)
        integral = exact == exact.to_integral_value()
    except ArithmeticError:  # an exponent Decimal cannot hold
        raise PixelListError(f"exponent out of range: {token!r}") from None
    if not integral:
        raise PixelListError(f"not an integer: {token!r}")
    # finite float: |value| < 1.8e308, or a zero coefficient (int is then 0)
    return int(exact)


class _FloatToken(str):
    """A JSON float as typed, so it is judged like a text token, not as a float."""

    __slots__ = ()

    def __repr__(self) -> str:
        return str(self)


def _json_to_int(raw: object) -> int:
    # bool is an int subclass but not a coordinate; a JSON int stays a Python
    # int (float(10**400) overflows) and goes straight to the bounds test.
    if isinstance(raw, _FloatToken):
        return _token_to_int(str(raw))
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise PixelListError(f"not a number: {raw!r}")
    if isinstance(raw, float):
        # parse_float keeps every JSON float as a _FloatToken, so only the NaN,
        # Infinity and -Infinity constants arrive as a plain float.
        raise PixelListError(f"not finite: {raw!r}")
    return raw


def _pairs_to_array(
    values: list[int],
    shape: tuple[int, int],
    row_col: bool,
    one_based: bool,
    typed: list[str] | None = None,
) -> np.ndarray:
    """``[rows, cols]`` (int64, shape (2, N)), deduplicated and sorted.

    Bounds are tested on Python ints, before any array exists, so a huge value
    reports ``outside`` instead of overflowing int64. ``typed`` holds the tokens
    as the user wrote them, for the ``outside`` message.
    """
    if len(values) % 2:
        raise PixelListError(f"odd number of values ({len(values)})")
    n_rows, n_cols = int(shape[0]), int(shape[1])
    first, second = ("row", "col") if row_col else ("x", "y")
    offset = 1 if one_based else 0
    rows: list[int] = []
    cols: list[int] = []
    typed = typed if typed is not None else [str(v) for v in values]
    for a, b, ta, tb in zip(
        values[0::2], values[1::2], typed[0::2], typed[1::2], strict=True
    ):
        row, col = (a, b) if row_col else (b, a)
        row -= offset
        col -= offset
        if not (0 <= row < n_rows and 0 <= col < n_cols):
            raise PixelListError(
                f"pixel ({first}={ta}, {second}={tb}) is outside the "
                f"{n_rows}x{n_cols} detector"
            )
        rows.append(row)
        cols.append(col)
    if not rows:
        return np.empty((2, 0), dtype=np.int64)
    pairs = np.stack([np.array(rows, np.int64), np.array(cols, np.int64)], axis=1)
    return np.unique(pairs, axis=0).T


def parse_pixel_text(
    text: str,
    shape: tuple[int, int],
    *,
    row_col: bool = False,
    one_based: bool = False,
) -> np.ndarray:
    """Pixels typed as numbers, as ``[rows, cols]`` (int64, shape (2, N)).

    Each of ``[](),`` separates like whitespace. Values are ``x, y`` pairs
    (zero-based) unless ``row_col`` / ``one_based`` say otherwise. Any value
    that is not a finite integer, or any pixel outside ``shape`` (rows,
    columns), raises PixelListError naming it; nothing is rounded or wrapped.
    """
    for sep in "[](),":
        text = text.replace(sep, " ")
    tokens = text.split()
    values = [_token_to_int(token) for token in tokens]
    return _pairs_to_array(values, shape, row_col, one_based, tokens)


def _parse_pixel_json(
    text: str, shape: tuple[int, int], row_col: bool, one_based: bool
) -> np.ndarray:
    try:
        data = json.loads(text, parse_float=_FloatToken)
    except (ValueError, RecursionError) as exc:  # RecursionError: 100k nested "["
        raise PixelListError(f"invalid JSON: {exc}") from exc
    entries = data.get("Bad pixels") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise PixelListError('JSON must be {"Bad pixels": [{"Pixel": [x, y]}, ...]}')
    values: list[int] = []
    typed: list[str] = []
    for entry in entries:
        pixel = entry.get("Pixel") if isinstance(entry, dict) else None
        if not isinstance(pixel, list) or len(pixel) != 2:
            raise PixelListError(f'"Pixel" must be a list of two numbers: {entry!r}')
        values.extend(_json_to_int(v) for v in pixel)
        typed.extend(str(v) for v in pixel)
    return _pairs_to_array(values, shape, row_col, one_based, typed)


def load_pixel_file(
    path: str,
    shape: tuple[int, int],
    *,
    row_col: bool = False,
    one_based: bool = False,
) -> np.ndarray:
    """``parse_pixel_text`` on a ``.txt`` / ``.csv`` file, or a ``.json`` file
    holding ``{"Bad pixels": [{"Pixel": [x, y]}, ...]}``; same validation."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".txt", ".csv", ".json"):
        raise PixelListError(
            f"Unsupported pixel file extension {ext!r} in {path}; "
            "use .txt, .csv or .json"
        )
    try:
        with open(path, encoding="utf-8-sig") as handle:
            text = handle.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise PixelListError(f"Cannot read pixel file {path}: {exc}") from exc
    if ext == ".json":
        return _parse_pixel_json(text, shape, row_col, one_based)
    return parse_pixel_text(text, shape, row_col=row_col, one_based=one_based)
