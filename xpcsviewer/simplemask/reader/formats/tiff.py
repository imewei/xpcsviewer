"""TIFF images and frame stacks, read through :mod:`tifffile`."""

from __future__ import annotations

import contextlib
import logging
import math
import struct
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from ..io_utils import assert_unchanged, file_revision, resolve_frame_range
from .base import ScatteringDataset

_COLOUR = {
    tifffile.PHOTOMETRIC.RGB,
    tifffile.PHOTOMETRIC.SEPARATED,
    tifffile.PHOTOMETRIC.YCBCR,
    tifffile.PHOTOMETRIC.CIELAB,
    tifffile.PHOTOMETRIC.ICCLAB,
    tifffile.PHOTOMETRIC.ITULAB,
    tifffile.PHOTOMETRIC.LOGLUV,
}


def _check_chain(tif: tifffile.TiffFile) -> None:
    """Raise unless every image directory reads and the last one ends the chain.

    tifffile reads a file cut between two directories as a shorter stack.
    """
    fh, form = tif.filehandle, tif.tiff
    # all of them: a half-written one raises, and can point on to a stray one
    offset = list(tif.pages)[-1].offset
    fh.seek(offset)
    tags = struct.unpack(form.tagnoformat, fh.read(form.tagnosize))[0]
    fh.seek(offset + form.tagnosize + tags * form.tagsize)
    if struct.unpack(form.offsetformat, fh.read(form.offsetsize))[0]:
        raise ValueError("the file is cut off")


# Layouts whose pages are checked and read one by one. The others are formats of
# microscope makers: tifffile repairs or infers their page tables, so they are
# decoded whole, as upstream does.
_PLAIN = {"generic", "uniform", "shaped", "imagej", "ome", "geotiff"}


@contextlib.contextmanager
def _own_page(
    page: tifffile.TiffPage | tifffile.TiffFrame,
) -> Iterator[tifffile.TiffPage | tifffile.TiffFrame]:
    """Open the page's file and give the page with the layout it has itself.

    tifffile assumes that later pages are laid out like the first one, and closes
    the other files of a set.
    """
    handle = page.parent.filehandle
    closed = handle.closed
    handle.open()
    try:
        stub = isinstance(page, tifffile.TiffFrame) and not page.is_virtual
        yield page.aspage() if stub else page
    finally:
        if closed:
            handle.close()


def _check_stored(
    page: tifffile.TiffPage | tifffile.TiffFrame, *, needed: bool = True
) -> None:
    """Raise unless the file holds the page's data; tifffile zero-fills the rest.

    ``needed`` False lets a directory that lists no data pass.
    """
    offsets, counts = page.dataoffsets, page.databytecounts
    size = page.parent.filehandle.size
    if any(o + n > size for o, n in zip(offsets, counts, strict=False)):
        raise ValueError("image data is cut off")
    if any(0 < o < (16 if page.parent.is_bigtiff else 8) for o in offsets):
        raise ValueError("the strip table points into the file header")
    if not needed:
        return
    if not any(offsets):
        raise ValueError("image data is missing from the strip table")
    keyframe = page.keyframe
    assert keyframe is not None  # set for every page of a series
    segments = math.prod(keyframe.chunked)
    if min(len(offsets), len(counts)) < segments:
        raise ValueError("image data is missing from the strip table")
    if offsets[0] and keyframe.is_contiguous:  # tifffile takes the size from the shape
        if offsets[0] + keyframe.nbytes > size:
            raise ValueError("image data is cut off")
        return
    # offset and count both 0 is a legal empty segment
    if any((o == 0) != (n == 0) for o, n in zip(offsets, counts, strict=False)):
        raise ValueError("the strip table has an entry without its offset or size")


def _check_ndtiff_index(data: bytes) -> None:
    """Raise unless the last record is complete; tifffile drops it with a warning."""
    position = 0
    while position < len(data):
        for numbers in (0, 32):  # the axes; the file name and eight numbers
            length = int.from_bytes(data[position : position + 4], "little")
            position += 4 + length + numbers
    if position != len(data):
        raise ValueError("NDTiff.index is cut off")


def _pages(series: tifffile.TiffPageSeries) -> list[Any]:
    """Return the pages of a series.

    ImageJ and tifffile can store a stack whole behind its first page. The library
    then lists whatever pages follow in the file as frames; they are left out here.
    """
    one_block = series.kind in ("imagej", "shaped")
    start = series.dataoffset if one_block else None
    count = len(series.pages)
    if start is not None and count > 1:
        first, tif = series.pages[0], series.parent
        assert first is not None and tif is not None  # it has a dataoffset
        index = int(first.index)
        following = tif.pages[index : index + count]
        places = [page.dataoffsets[:1] for page in following]
        if places != [(start + k * first.nbytes,) for k in range(count)]:
            return [first]
        return list(following)
    return list(series.pages)


def _sources(pages: list[Any]) -> list[tuple[str, Any, Any]]:
    """Return the file and place of each page; a set can have several files."""
    return [
        (page.parent.filehandle.path, page.offset, page.dataoffsets)
        for page in pages
        if page is not None
    ]


class _Errors(logging.Handler):
    """Collect the errors that one thread logs."""

    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.thread = threading.get_ident()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread == self.thread:
            self.messages.append(record.getMessage())


@contextlib.contextmanager
def _logged_errors() -> Iterator[list[str]]:
    """Collect tifffile's logged errors: it fills in lost data and carries on.

    Decode with ``maxworkers=1`` inside, so that this thread logs it.
    shortcut: blind under ``logging.disable``, which this app never calls; compare
    decoded sizes with the strip table if that is ever needed.
    """
    log = logging.getLogger("tifffile")
    if not log.isEnabledFor(logging.ERROR):
        # the app's log handlers keep their own level, so nothing more is shown;
        # not set back, as another thread may be decoding
        log.setLevel(logging.ERROR)
    errors = _Errors()
    log.addHandler(errors)
    try:
        yield errors.messages
    finally:
        log.removeHandler(errors)


class TiffDataset(ScatteringDataset):
    """Loader for one grayscale TIFF image or frame stack (``.tif``, ``.tiff``).

    The first image series is read. A 3-D series is a frame stack whatever its
    first axis is called.
    """

    def __init__(self, fname: str, **kwargs: Any) -> None:
        super().__init__(fname)
        self._revisions = {fname: file_revision(fname)}
        try:
            with tifffile.TiffFile(fname) as tif:
                with _logged_errors() as errors:
                    all_series = list(tif.series)  # tifffile builds them on use
                incomplete = bool(errors) and tif.is_ome
                if incomplete and all_series[0].kind != "ome":
                    # the frames are in other files, and tifffile found none of them
                    raise ValueError(errors[0])
                if all_series:
                    series = all_series[0]
                    axes, shape, dtype = series.axes, series.shape, series.dtype
                    photometric = series.keyframe.photometric
                    every = [_pages(each) for each in all_series]
                    found = every[0]
                    pages = [page for page in found if page is not None]
                    if len(pages) != len(found):
                        raise ValueError("frames are missing")
                    self._kind = series.kind
                    plain = series.kind in _PLAIN
                    if errors and not plain:
                        raise ValueError(errors[0])  # such as a missing page
                    samples = series.keyframe.samplesperpixel if plain else 1
                    # pages in other files can change while this one does not
                    self._is_set = tif.is_ome or not plain
                    self._sources = _sources(found)
                    files = [source[0] for each in every for source in _sources(each)]
                    main = tif.filehandle.path
                    if series.kind == "ndtiff":
                        index = Path(main).with_name("NDTiff.index")
                        _check_ndtiff_index(index.read_bytes())
                        files.append(str(index))
                    # offset and count both 0 is a legal empty segment
                    if not plain and any(
                        offset == 0 and count
                        for page in pages
                        for offset, count in zip(
                            page.dataoffsets, page.databytecounts, strict=False
                        )
                    ):
                        raise ValueError("a frame points into the file header")
                bad_imagej, described, unread, declared = False, False, 0, 0
                if all_series and plain:
                    _check_chain(tif)
                    for page in pages:
                        with _own_page(page) as own:
                            _check_stored(own)
                    with _own_page(tif.pages[len(tif.pages) - 1]) as own:
                        _check_stored(own, needed=False)
                    if tif.is_imagej and len(tif.pages) == 1:
                        metadata = tif.imagej_metadata or {}
                        counts = ("images", "channels", "slices", "frames")
                        declared = max(int(metadata.get(key, 0)) for key in counts)
                        # a cut stack with one page entry reads as its first frame
                        fallback = series.kind in ("generic", "uniform")
                        bad_imagej = fallback and declared > 1
                    # a description can list fewer pages than the file holds, and
                    # tifffile leaves out a page whose width or height is 0
                    described = series.kind in ("ome", "imagej", "shaped")
                    read = {
                        (page.offset, page.index)
                        for other in every
                        for page in other
                        if page is not None and page.parent is tif
                    }
                    for page in tif.pages:
                        if (page.offset, page.index) not in read:
                            with _own_page(page) as own:
                                unread += described or any(own.databytecounts)
        except OSError:  # names the file itself
            raise
        except Exception as exc:
            raise ValueError(f"cannot read TIFF file {fname}: {exc}") from exc

        if not all_series:
            raise ValueError(f"no pages in TIFF file {fname}")
        if bad_imagej:
            raise ValueError(
                f"cannot read TIFF file {fname}: "
                "its ImageJ description does not match the data"
            )
        colour = photometric in _COLOUR
        if (
            colour
            or samples > 1
            or len(shape) not in (2, 3)
            or not axes.endswith("YX")
            or "S" in axes
        ):
            raise ValueError(
                f"unsupported TIFF layout: axes {axes!r}, shape {shape}"
                f"{f', {tifffile.PHOTOMETRIC(photometric).name}' if colour else ''}"
                f"{f', {samples} samples per pixel' if samples > 1 else ''} in {fname}"
            )
        if dtype.kind not in "biuf":
            raise ValueError(f"unsupported TIFF pixel type {dtype} in {fname}")

        self.det_size = (shape[-2], shape[-1])
        self.frame_count = None
        if len(shape) == 3:
            # not shape[0]: an ImageJ description can miscount the pages
            self.frame_count = len(pages) if plain and len(pages) > 1 else shape[0]
        # False for a volume in one page, or an ImageJ stack with one page entry
        self._paged = plain and len(pages) == (self.frame_count or 1)
        self.backing_files = tuple(dict.fromkeys(f for f in files if f != main))
        for path in self.backing_files:
            self._revisions[path] = file_revision(path)
        if incomplete:
            self.notes.append(
                "Other images of the OME set could not be read (the log names the "
                "files); the image shown may not be the first of the set."
            )
        if len(all_series) > 1:
            self.notes.append(
                f"TIFF file has {len(all_series) - 1} further image series; "
                "they were ignored."
            )
        if declared > (self.frame_count or 1):
            # frames after the first are found only by "slices" or the like
            self.notes.append(
                f"The ImageJ description declares {declared} images; "
                f"{self.frame_count or 1} was read."
            )
        if unread > 0:
            why = (
                "not in the file's description"
                if described
                else "without a usable image"
            )
            self.notes.append(f"TIFF pages {why} were not read: {unread}.")
        self._assert_unchanged()

    def _assert_unchanged(self) -> None:
        for path, revision in self._revisions.items():
            assert_unchanged(path, revision)

    def _sum(
        self,
        series: tifffile.TiffPageSeries,
        begin_idx: int,
        end_idx: int,
        check_cancelled: Callable[[], None] | None,
    ) -> np.ndarray:
        """Return the float64 sum of the frames in ``[begin_idx, end_idx)``."""
        if self._paged:
            total = np.zeros(self.det_size, dtype=np.float64)
            for index in range(begin_idx, end_idx):
                if check_cancelled is not None:
                    check_cancelled()
                page = series.pages[index]
                assert page is not None  # refused at construction
                with _own_page(page) as own:
                    _check_stored(own)
                    frame = own.asarray(maxworkers=1)
                if frame.shape[-2:] != self.det_size:
                    raise ValueError(f"frame {index} has shape {frame.shape}")
                total += frame.reshape(self.det_size)
                del frame  # before the next one is decoded
            return total
        if check_cancelled is not None:
            check_cancelled()
        # shortcut: frames without pages of their own are decoded whole, so memory
        # is the whole volume; read by segment if such a volume does not fit
        assert series.parent is not None
        volume = series.parent.asarray(series=series, maxworkers=1)
        volume = volume.reshape(-1, *self.det_size)
        if len(volume) != (self.frame_count or 1):
            raise ValueError(f"only {len(volume)} frames are stored")
        return volume[begin_idx:end_idx].sum(axis=0, dtype=np.float64)

    def _mean(
        self,
        begin_idx: int,
        end_idx: int,
        check_cancelled: Callable[[], None] | None,
    ) -> np.ndarray:
        """Return the float64 mean of the frames in ``[begin_idx, end_idx)``."""
        try:
            with tifffile.TiffFile(self.fname) as tif:
                # only an OME file can have pages in other files
                now = tif.series[0]
                if now.kind != self._kind or (
                    self._is_set and _sources(_pages(now)) != self._sources
                ):
                    self._assert_unchanged()  # names the file if one was rewritten
                    raise OSError(
                        f"the files of {Path(self.fname).name} changed; reopen it"
                    )
                series = tif.series[0]
                with _logged_errors() as errors:
                    total = self._sum(series, begin_idx, end_idx, check_cancelled)
                if errors:
                    raise ValueError(errors[0])
        except OSError:  # includes InterruptedError
            raise
        except Exception as exc:
            # a changed file is the likelier cause
            self._assert_unchanged()
            raise ValueError(f"cannot read TIFF file {self.fname}: {exc}") from exc
        self._assert_unchanged()
        total /= end_idx - begin_idx  # in place: no second image in memory
        return total

    def get_scattering(
        self,
        num_frames: int | None = -1,
        begin_idx: int = 0,
        num_processes: int | None = None,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Return the mean over a frame range; see the base class."""
        self.read_range = None
        total = self.frame_count or 1  # a 2-D image is one frame, with no range
        end_idx = begin_idx + resolve_frame_range(total, begin_idx, num_frames)
        image = self._mean(begin_idx, end_idx, check_cancelled)
        if self.frame_count is not None:
            self.read_range = (begin_idx, end_idx, total)
        return image

    def get_frames_mean(
        self,
        begin_idx: int,
        end_idx: int,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Return the mean of zero-based frames up to the exclusive, clamped end."""
        end_idx = self._clamped_end(begin_idx, end_idx)
        return self._mean(begin_idx, end_idx, check_cancelled)
