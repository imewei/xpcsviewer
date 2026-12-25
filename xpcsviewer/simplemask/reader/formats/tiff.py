"""TIFF images and frame stacks, read through :mod:`tifffile`."""

from __future__ import annotations

import contextlib
import logging
import struct
import threading
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import tifffile

from ..io_utils import assert_unchanged, file_revision, resolve_frame_range
from .base import ScatteringDataset

# tifffile logs these and still returns an image: zero-filled or with frames gone.
# A cut file is also caught without its logger, by the two checks below.
_LOST_DATA = (
    "padded",
    "Missing data are filled",
    "invalid page offset",
    "invalid offset to",
    "missing data",
    "incompletely written",
)


class _LostData(logging.Handler):
    """Collect this thread's tifffile messages that mean image data is missing."""

    def __init__(self) -> None:
        super().__init__()
        self.thread = threading.get_ident()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if record.thread == self.thread and any(m in message for m in _LOST_DATA):
            self.messages.append(message)


@contextlib.contextmanager
def _decoding(fname: str) -> Iterator[None]:
    """Turn a tifffile failure, raised or only logged, into an error naming the file.

    Decode with ``maxworkers=1`` inside, so every message comes from this thread.
    """
    handler = _LostData()
    log = logging.getLogger("tifffile")
    log.addHandler(handler)
    try:
        yield
    except OSError:  # names the file itself; includes InterruptedError
        raise
    except Exception as exc:
        raise ValueError(f"cannot read TIFF file {fname}: {exc}") from exc
    finally:
        log.removeHandler(handler)
    if handler.messages:
        raise ValueError(f"cannot read TIFF file {fname}: {handler.messages[0]}")


def _check_chain(tif: tifffile.TiffFile) -> None:
    """Raise unless the last image directory ends the chain.

    tifffile reads a file cut between two directories as a shorter stack.
    """
    fh, form = tif.filehandle, tif.tiff
    offset = tif.pages[len(tif.pages) - 1].offset
    fh.seek(offset)
    tags = struct.unpack(form.tagnoformat, fh.read(form.tagnosize))[0]
    fh.seek(offset + form.tagnosize + tags * form.tagsize)
    if struct.unpack(form.offsetformat, fh.read(form.offsetsize))[0]:
        raise ValueError("the file is cut off")


def _check_stored(page: tifffile.TiffPage | tifffile.TiffFrame) -> None:
    """Raise unless the file holds the page's data; tifffile zero-fills the rest."""
    size = page.parent.filehandle.size
    ends = map(sum, zip(page.dataoffsets, page.databytecounts, strict=False))
    if not page.dataoffsets or max(ends, default=size + 1) > size:
        raise ValueError("image data is cut off")


class TiffDataset(ScatteringDataset):
    """Loader for one grayscale TIFF image or frame stack (``.tif``, ``.tiff``).

    The first image series is read. A 3-D series is a frame stack whatever its
    first axis is called.
    """

    def __init__(self, fname: str, **kwargs: Any) -> None:
        super().__init__(fname)
        self._revisions = {fname: file_revision(fname)}
        with _decoding(fname), tifffile.TiffFile(fname) as tif:
            all_series = tif.series
            if all_series:
                series = all_series[0]
                axes, shape, dtype = series.axes, series.shape, series.dtype
                pages = [page for page in series.pages if page is not None]
                if len(pages) != len(series.pages):
                    raise ValueError("frames are missing")
                _check_chain(tif)
                for page in (*pages, tif.pages[len(tif.pages) - 1]):
                    _check_stored(page)
                # a multi-file OME stack has pages in other files
                files = [page.parent.filehandle.path for page in pages]
                main = tif.filehandle.path
                # a damaged ImageJ stack is otherwise read as its first frame
                bad_imagej = tif.is_imagej and series.kind in ("generic", "uniform")

        if not all_series:
            raise ValueError(f"no pages in TIFF file {fname}")
        if bad_imagej:
            raise ValueError(
                f"cannot read TIFF file {fname}: "
                "its ImageJ description does not match the data"
            )
        if len(shape) not in (2, 3) or not axes.endswith("YX") or "S" in axes:
            raise ValueError(
                f"unsupported TIFF layout: axes {axes!r}, shape {shape} in {fname}"
            )
        if dtype.kind not in "biuf":
            raise ValueError(f"unsupported TIFF pixel type {dtype} in {fname}")

        self.det_size = (shape[-2], shape[-1])
        self.frame_count = shape[0] if len(shape) == 3 else None
        # False for a volume in one page, or an ImageJ stack with one page entry
        self._paged = len(pages) == (self.frame_count or 1)
        self.backing_files = tuple(dict.fromkeys(f for f in files if f != main))
        for path in self.backing_files:
            self._revisions[path] = file_revision(path)
        if len(all_series) > 1:
            self.notes.append(
                f"TIFF file has {len(all_series) - 1} further image series; "
                "they were ignored."
            )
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
        total = np.zeros(self.det_size, dtype=np.float64)
        if self._paged:
            for index in range(begin_idx, end_idx):
                if check_cancelled is not None:
                    check_cancelled()
                page = series.pages[index]
                if page is None:
                    raise ValueError(f"frame {index} is missing")
                _check_stored(page)
                frame = page.asarray(maxworkers=1)
                if frame.shape[-2:] != self.det_size:
                    raise ValueError(f"frame {index} has shape {frame.shape}")
                total += frame.reshape(self.det_size)
            return total
        if check_cancelled is not None:
            check_cancelled()
        # shortcut: frames without pages of their own are decoded whole, so memory
        # is the whole volume; read by segment if such a volume does not fit
        volume = series.asarray(maxworkers=1).reshape(-1, *self.det_size)
        if len(volume) < end_idx:
            raise ValueError(f"only {len(volume)} frames are stored")
        return total + volume[begin_idx:end_idx].sum(axis=0, dtype=np.float64)

    def _mean(
        self,
        begin_idx: int,
        end_idx: int,
        check_cancelled: Callable[[], None] | None,
    ) -> np.ndarray:
        """Return the float64 mean of the frames in ``[begin_idx, end_idx)``."""
        try:
            with _decoding(self.fname), tifffile.TiffFile(self.fname) as tif:
                total = self._sum(tif.series[0], begin_idx, end_idx, check_cancelled)
        except ValueError:
            self._assert_unchanged()  # a changed file is the likelier cause
            raise
        self._assert_unchanged()
        return total / (end_idx - begin_idx)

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
