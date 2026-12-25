"""Rigaku event-stream loaders: 500k ``.bin``, ``.bix`` and the 3M module set.

A file is a list of little-endian 64-bit words, one for each pixel of each frame
that counted photons, written frame by frame. The events are never all in
memory: one scan indexes where each frame starts, and a range of frames is one
stretch of the file, summed chunk by chunk.
"""

from __future__ import annotations

import abc
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from ..io_utils import (
    FileRevision,
    assert_unchanged,
    file_revision,
    resolve_frame_range,
)
from .base import ScatteringDataset


@dataclass(frozen=True)
class _Layout:
    """Bit fields of an event word (the count is in the lowest bits)."""

    frame_shift: int
    index_shift: int
    index_bits: int
    count_bits: int
    module_shape: tuple[int, int]


LAYOUT_500K = _Layout(40, 16, 21, 12, (512, 1024))
LAYOUT_BIX = _Layout(32, 12, 20, 12, (512, 448))

_WORD_BYTES = 8
_CHUNK_EVENTS = 1024 * 1024  # 8 MiB of the file
# The modules of a 3M set number their pixels from one mega-pixel up.
_MODULE_INDEX_OFFSET = 1024 * 1024
# A frame holds too few photons to show the pattern on its own.
_DEFAULT_FRAME_AVERAGE = 100
# 3M: the module file number at each position of the (rows, cols) layout, row by row.
_MODULE_ORDER_3M = (5, 0, 4, 1, 3, 2)
_LAYOUT_3M = (3, 2)
_GAP_3M = (70, 52)  # pixels between module rows and between module columns


@dataclass(frozen=True)
class _FrameIndex:
    """Where the events of each frame start; frames without events are left out."""

    frames: np.ndarray  # uint64, sorted distinct frame numbers
    starts: np.ndarray  # int64, the first event of each
    num_events: int

    def offset(self, frame: int) -> int:
        """Return the number of events before frame ``frame``."""
        i = int(np.searchsorted(self.frames, np.uint64(frame)))
        return int(self.starts[i]) if i < self.frames.size else self.num_events


_INDEX_CACHE: dict[tuple[object, ...], _FrameIndex] = {}
# shortcut: limited by entries, not bytes (16 bytes per frame with events); limit
# bytes if files with few events per frame make the cache large.
_INDEX_CACHE_SIZE = 8
_INDEX_LOCK = threading.Lock()  # the load and preview threads share the cache


def _short_read(f: BinaryIO) -> OSError:
    return OSError(f"{os.path.basename(f.name)} changed while being read; reopen it")


def _read_word(f: BinaryIO, n: int) -> int:
    """Return word ``n`` of the open file."""
    f.seek(n * _WORD_BYTES)
    word = f.read(_WORD_BYTES)
    if len(word) != _WORD_BYTES:
        raise _short_read(f)
    return int.from_bytes(word, "little")


def _read_chunk(f: BinaryIO, lo: int, n: int) -> np.ndarray:
    """Return ``n`` words of the open file from word ``lo``, as a writable array."""
    words = np.empty(n, dtype="<u8")
    f.seek(lo * _WORD_BYTES)
    if f.readinto(words) != words.nbytes:  # type: ignore[attr-defined]
        raise _short_read(f)
    return words


def _frame_index(
    fname: str,
    layout: _Layout,
    revision: FileRevision,
    check_cancelled: Callable[[], None] | None,
) -> _FrameIndex:
    """Index the frames of the file as it was at ``revision``, or reuse the index.

    Raises:
        ValueError: The events are not in frame order.
        OSError: The file changed while being read.
    """
    key = (os.path.realpath(fname), *revision, layout)
    with _INDEX_LOCK:
        cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached

    num_events = revision.identity.size // _WORD_BYTES
    frames: list[np.ndarray] = []
    starts: list[np.ndarray] = []
    previous = None  # frame of the last event of the chunk before
    with open(fname, "rb") as f:
        for lo in range(0, num_events, _CHUNK_EVENTS):
            if check_cancelled is not None:
                check_cancelled()
            frame = _read_chunk(f, lo, min(_CHUNK_EVENTS, num_events - lo))
            frame >>= layout.frame_shift
            change = np.flatnonzero(frame[1:] != frame[:-1]) + 1
            if previous is None or frame[0] != previous:
                change = np.concatenate(([0], change))
            # the frame can only decrease where it changes
            first = frame[0] if previous is None else previous
            sequence = np.concatenate(([first], frame[change]))
            down = np.flatnonzero(sequence[1:] < sequence[:-1])
            if down.size:
                assert_unchanged(fname, revision)  # a rewrite, not a bad file
                event = lo + int(change[down[0]])
                raise ValueError(f"{fname}: frame order decreases at event {event}")
            frames.append(sequence[1:])
            starts.append(change + lo)
            previous = frame[-1]
    assert_unchanged(fname, revision)

    index = _FrameIndex(np.concatenate(frames), np.concatenate(starts), num_events)
    with _INDEX_LOCK:
        _INDEX_CACHE[key] = index
        while len(_INDEX_CACHE) > _INDEX_CACHE_SIZE:
            del _INDEX_CACHE[next(iter(_INDEX_CACHE))]
    return index


class _RigakuStack(ScatteringDataset):
    """The frame-range reads shared by one module file and a 3M set."""

    @abc.abstractmethod
    def _mean(
        self,
        begin_idx: int,
        end_idx: int,
        check_cancelled: Callable[[], None] | None,
    ) -> np.ndarray:
        """Return the mean over the frames ``[begin_idx, end_idx)``."""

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
        assert self.frame_count is not None
        total = self.frame_count
        end_idx = begin_idx + resolve_frame_range(total, begin_idx, num_frames)
        image = self._mean(begin_idx, end_idx, check_cancelled)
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


class RigakuDataset(_RigakuStack):
    """Loader for one Rigaku module file: 500k ``.bin`` or ``.bix``.

    The file is read as it was at construction, so one still being written can
    be opened. Frames without events count as zeros.
    """

    def __init__(
        self,
        fname: str,
        layout: _Layout = LAYOUT_500K,
        total_frames: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(fname)
        self.layout = layout
        self.det_size = layout.module_shape
        self.default_frame_average = _DEFAULT_FRAME_AVERAGE
        self.revision = file_revision(fname)
        size = self.revision.identity.size
        if size < _WORD_BYTES:
            raise ValueError(f"{fname} is smaller than one 8-byte event")
        self.num_events = size // _WORD_BYTES
        if size % _WORD_BYTES:
            self.notes.append(
                f"ignored {size % _WORD_BYTES} trailing bytes after the last "
                "complete 8-byte event"
            )
        with open(fname, "rb") as f:
            last = _read_word(f, self.num_events - 1)
        assert_unchanged(fname, self.revision)
        # the first event is in the revision's first KiB
        first = int.from_bytes(self.revision.head[:_WORD_BYTES], "little")
        first_index = (first >> layout.index_shift) & ((1 << layout.index_bits) - 1)
        self.index_offset = (
            _MODULE_INDEX_OFFSET if first_index >= _MODULE_INDEX_OFFSET else 0
        )
        self.last_frame_count = (last >> layout.frame_shift) + 1
        self.set_total_frames(total_frames or 0)

    def set_total_frames(self, total: int) -> None:
        """Count ``total`` frames, but never fewer than the file's events span."""
        self.frame_count = max(total, self.last_frame_count)

    def assert_unchanged(self) -> None:
        """Raise ``OSError`` unless the file still holds what it did at first."""
        assert_unchanged(self.fname, self.revision)

    def sum_frames(
        self,
        begin_idx: int,
        end_idx: int,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Return the flat float64 sum over the frames ``[begin_idx, end_idx)``.

        Raises:
            ValueError: A negative or reversed range, events out of frame order,
                or an event outside the module.
            OSError: The file changed while being read.
        """
        if not 0 <= begin_idx <= end_idx:
            raise ValueError(f"invalid frame range [{begin_idx}, {end_idx})")
        if check_cancelled is not None:
            check_cancelled()  # an indexed range without events has no other check
        layout = self.layout
        self.assert_unchanged()
        index = _frame_index(self.fname, layout, self.revision, check_cancelled)
        begin, end = index.offset(begin_idx), index.offset(end_idx)
        rows, cols = self.det_size
        total = np.zeros(rows * cols, dtype=np.float64)
        with open(self.fname, "rb") as f:
            for lo in range(begin, end, _CHUNK_EVENTS):
                if check_cancelled is not None:
                    check_cancelled()
                words = _read_chunk(f, lo, min(_CHUNK_EVENTS, end - lo))
                pixel = words >> layout.index_shift
                pixel &= (1 << layout.index_bits) - 1
                if self.index_offset:
                    # an index below the offset wraps to a huge one
                    pixel -= self.index_offset
                if pixel.max() >= total.size:
                    self.assert_unchanged()  # a rewrite, not a bad file
                    raise ValueError(
                        f"{self.fname}: an event index is outside the "
                        f"{rows}x{cols} module"
                    )
                words &= (1 << layout.count_bits) - 1
                total += np.bincount(
                    pixel.view(np.int64), weights=words, minlength=total.size
                )
        self.assert_unchanged()
        return total

    def _mean(
        self,
        begin_idx: int,
        end_idx: int,
        check_cancelled: Callable[[], None] | None,
    ) -> np.ndarray:
        image = self.sum_frames(begin_idx, end_idx, check_cancelled=check_cancelled)
        image /= end_idx - begin_idx
        return image.reshape(self.det_size)


class Rigaku3MDataset(_RigakuStack):
    """Loader for a Rigaku 3M set: six 500k module files ``*.bin.000`` to ``.005``.

    ``fname`` is any one of the six. They are stitched into one image whose gaps
    are zero and marked invalid. All six are averaged over the frames of the
    longest one.
    """

    def __init__(self, fname: str, **kwargs: Any) -> None:
        super().__init__(fname)
        self.default_frame_average = _DEFAULT_FRAME_AVERAGE
        # the picked name with its last digit replaced, in file-number order
        # not abspath: it would drop a ".." that follows a symlinked folder
        stem = str(Path(fname).absolute())[:-1]
        self.backing_files = tuple(f"{stem}{n}" for n in range(6))
        missing = [path for path in self.backing_files if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(
                f"missing Rigaku 3M module files: {', '.join(missing)}"
            )
        self._modules = [RigakuDataset(path) for path in self.backing_files]
        total = max(module.last_frame_count for module in self._modules)
        self.frame_count = total
        for path, module in zip(self.backing_files, self._modules, strict=True):
            module.set_total_frames(total)
            name, last = os.path.basename(path), module.last_frame_count
            self.notes.extend(f"{name}: {note}" for note in module.notes)
            if last < total:
                empty = f"frames {last}-{total - 1} are"
                if last == total - 1:
                    empty = f"frame {last} is"
                self.notes.append(
                    f"{name} ends at frame {last - 1} of {total}; "
                    f"{empty} counted as empty"
                )

        (module_rows, module_cols), (gap_rows, gap_cols) = (
            LAYOUT_500K.module_shape,
            _GAP_3M,
        )
        rows, cols = _LAYOUT_3M
        self.det_size = (
            rows * module_rows + (rows - 1) * gap_rows,
            cols * module_cols + (cols - 1) * gap_cols,
        )
        # where each module goes, by file number
        self._slices: list[tuple[slice, slice]] = []
        self.valid_pixels = np.zeros(self.det_size, dtype=bool)
        for number in range(6):
            row, col = divmod(_MODULE_ORDER_3M.index(number), cols)
            top, left = row * (module_rows + gap_rows), col * (module_cols + gap_cols)
            where = slice(top, top + module_rows), slice(left, left + module_cols)
            self._slices.append(where)
            self.valid_pixels[where] = True

    def _mean(
        self,
        begin_idx: int,
        end_idx: int,
        check_cancelled: Callable[[], None] | None,
    ) -> np.ndarray:
        image = np.zeros(self.det_size, dtype=np.float64)
        for module, where in zip(self._modules, self._slices, strict=True):
            if check_cancelled is not None:
                check_cancelled()  # a module may have no event to read
            image[where] = module.sum_frames(
                begin_idx, end_idx, check_cancelled=check_cancelled
            ).reshape(module.det_size)
        # a module read early may have been replaced while the later ones were read
        for module in self._modules:
            module.assert_unchanged()
        image /= end_idx - begin_idx
        return image
