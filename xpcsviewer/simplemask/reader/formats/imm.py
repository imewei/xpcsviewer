"""IMM (legacy APS) scattering loader, supporting dense and sparse frames.

A file is a sequence of frames, each a 1024-byte header followed by ``dlen``
entries: ``uint16`` pixels (dense), or ``int32`` indices then ``int16`` counts
(sparse, compression 6). All little-endian.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from typing import Any, BinaryIO

import numpy as np

from ..io_utils import assert_unchanged, file_revision, resolve_frame_range
from .base import ScatteringDataset

_IMM_HEADER_FORMAT = (
    "ii32s16si16siiiiiiiiiiiiiddiiIiiI40sf40sf40sf40s"
    "f40sf40sf40sf40sf40sf40sfffiiifc295s84s12s"
)
IMM_HEADER = struct.Struct("<" + _IMM_HEADER_FORMAT)
_IMM_FIELDNAMES = (
    "mode",
    "compression",
    "date",
    "prefix",
    "number",
    "suffix",
    "monitor",
    "shutter",
    "row_beg",
    "row_end",
    "col_beg",
    "col_end",
    "row_bin",
    "col_bin",
    "rows",
    "cols",
    "bytes",
    "kinetics",
    "kinwinsize",
    "elapsed",
    "preset",
    "topup",
    "inject",
    "dlen",
    "roi_number",
    "buffer_number",
    "systick",
    "pv1",
    "pv1VAL",
    "pv2",
    "pv2VAL",
    "pv3",
    "pv3VAL",
    "pv4",
    "pv4VAL",
    "pv5",
    "pv5VAL",
    "pv6",
    "pv6VAL",
    "pv7",
    "pv7VAL",
    "pv8",
    "pv8VAL",
    "pv9",
    "pv9VAL",
    "pv10",
    "pv10VAL",
    "imageserver",
    "CPUspeed",
    "immversion",
    "corecotick",
    "cameratype",
    "threshhold",
    "byte632",
    "empty_space",
    "ZZZZ",
    "FFFF",
)
_SPARSE_COMPRESSION = 6  # every other value is a dense frame
_SPARSE_EVENT_BYTES = 6
_DENSE_PIXEL_BYTES = 2
_MAX_PIXELS = 2**26  # a larger detector means a corrupt header
_NEGATIVE_NOTE = "IMM file has negative sparse counts; they are included as stored."


class ImmDataset(ScatteringDataset):
    """Loader for ``.imm`` files (dense or compression-6 sparse)."""

    def __init__(self, fname: str, **kwargs: Any) -> None:
        super().__init__(fname)
        self._revision = file_revision(fname)
        # int64 (frames, 2): payload offset and dlen.
        self.toc, self.det_size, self.is_sparse = self._read_toc()
        self.frame_count = len(self.toc)

    def _read_toc(self) -> tuple[np.ndarray, tuple[int, int], bool]:
        """Index the frames from their headers, without reading any payload.

        Raises:
            OSError: The file is empty, truncated or inconsistent.
        """
        toc: list[tuple[int, int]] = []
        first: tuple[int, int, bool] | None = None
        with open(self.fname, "rb") as f:
            size = self._revision.identity.size
            pos = 0
            while pos < size:
                f.seek(pos)
                buf = f.read(IMM_HEADER.size)
                frame = f"IMM file is corrupted: frame {len(toc)}"
                if len(buf) < IMM_HEADER.size:
                    raise OSError(f"{frame} has a truncated header")
                header = dict(zip(_IMM_FIELDNAMES, IMM_HEADER.unpack(buf), strict=True))
                rows, cols = header["rows"], header["cols"]
                if rows <= 0 or cols <= 0 or rows * cols > _MAX_PIXELS:
                    raise OSError(f"{frame} has invalid dimensions {rows} x {cols}")
                shape = (rows, cols, header["compression"] == _SPARSE_COMPRESSION)
                first = first or shape
                if shape != first:
                    raise OSError(f"{frame} differs from frame 0 (rows, cols, sparse)")
                dlen = header["dlen"]
                if not shape[2] and dlen != rows * cols:
                    raise OSError(f"{frame} has dlen {dlen}, not rows * cols")
                start = pos + IMM_HEADER.size
                pos = start + dlen * (
                    _SPARSE_EVENT_BYTES if shape[2] else _DENSE_PIXEL_BYTES
                )
                if pos > size:
                    raise OSError(f"{frame} has a truncated payload")
                toc.append((start, dlen))

        if first is None:
            raise OSError(f"no frames found in IMM file {self.fname}")
        return np.array(toc, dtype=np.int64), first[:2], first[2]

    def _add_frame(self, f: BinaryIO, index: int, accum: np.ndarray) -> None:
        """Add frame ``index`` of the open file to the flat ``accum``."""
        start, dlen = (int(v) for v in self.toc[index])
        length = dlen * (_SPARSE_EVENT_BYTES if self.is_sparse else _DENSE_PIXEL_BYTES)
        f.seek(start)
        buf = f.read(length)
        if len(buf) != length:
            raise OSError(f"IMM file is truncated at frame {index}")
        if not self.is_sparse:
            accum += np.frombuffer(buf, "<u2")
            return
        if not dlen:
            return
        pixels = np.frombuffer(buf, "<i4", count=dlen)
        counts = np.frombuffer(buf, "<i2", offset=4 * dlen)
        if pixels.min() < 0 or pixels.max() >= accum.size:
            raise OSError(f"IMM frame {index} has a pixel index outside the detector")
        if counts.min() < 0 and _NEGATIVE_NOTE not in self.notes:
            self.notes.append(_NEGATIVE_NOTE)
        np.add.at(accum, pixels, counts)  # repeated indices add

    def _mean(
        self,
        begin_idx: int,
        end_idx: int,
        check_cancelled: Callable[[], None] | None,
    ) -> np.ndarray:
        """Return the float64 mean of the frames in ``[begin_idx, end_idx)``."""
        accum = np.zeros(self.det_size[0] * self.det_size[1], dtype=np.float64)
        with open(self.fname, "rb") as f:
            for index in range(begin_idx, end_idx):
                if check_cancelled is not None:
                    check_cancelled()
                self._add_frame(f, index, accum)
        assert_unchanged(self.fname, self._revision)
        accum /= end_idx - begin_idx
        return accum.reshape(self.det_size)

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
        total = len(self.toc)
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
