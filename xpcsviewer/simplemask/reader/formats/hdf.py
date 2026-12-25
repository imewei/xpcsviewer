"""HDF5 scattering loader (APS NeXus-style ``/entry/data/data``)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, cast

import h5py
import hdf5plugin  # noqa: F401  # registers HDF5 compression plugins
import numpy as np

from ..io_utils import (
    average_frames_parallel,
    dataset_inputs,
    decode_counts,
    link_files,
)
from .base import ScatteringDataset

logger = logging.getLogger(__name__)


class HdfDataset(ScatteringDataset):
    """Loader for 2-D or 3-D (frame, y, x) detector data stored in HDF5."""

    def __init__(
        self, fname: str, data_path: str = "/entry/data/data", **kwargs: Any
    ) -> None:
        super().__init__(fname)
        self.data_path: str = data_path
        with h5py.File(self.fname, "r") as f:
            if data_path not in f:
                raise KeyError(f"dataset {data_path!r} not found in {fname}")
            dataset = f[data_path]
            shape = dataset.shape
            self._note_dataset(dataset, f.filename)
            self._note_links(f, data_path)
        self.ndim: int = len(shape)
        self.frame_count: int | None = None
        # (begin, end, total) of the latest frame-stack average, from that read.
        self.read_range: tuple[int, int, int] | None = None
        if self.ndim == 2:
            self.det_size = cast(tuple[int, int], tuple(shape))
        elif self.ndim == 3:
            if shape[0] == 0:
                raise ValueError(f"empty frame stack for {data_path!r}")
            self.frame_count = shape[0]
            self.det_size = cast(tuple[int, int], tuple(shape[1:]))
        else:
            raise ValueError(f"unexpected dataset rank {self.ndim} for {data_path!r}")

    def _note_links(self, f: h5py.File, data_path: str) -> None:
        """Remember the files the external links on the way to the data lead through."""
        files, complete = link_files(f, data_path)
        self.backing_files = tuple(dict.fromkeys([*self.backing_files, *files]))
        if not complete:
            self.inputs_complete = False

    def _note_dataset(self, dataset: h5py.Dataset, opened: str) -> None:
        """Remember files other than ``opened`` the data is read from (links, VDS).

        External storage files are listed with the others. A virtual dataset's
        sources cannot be listed exhaustively: the inputs are then flagged
        incomplete.
        """
        files, found = dataset_inputs(dataset)
        extra = (p for p in files if p != opened)
        self.backing_files = tuple(dict.fromkeys([*self.backing_files, *extra]))
        if dataset.is_virtual or not found:
            self.inputs_complete = False

    def get_scattering(
        self,
        num_frames: int | None = -1,
        begin_idx: int = 0,
        num_processes: int | None = None,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Read a scattering image, checking cancellation before single-process reads."""
        # A 2-D dataset is already a single image; there is nothing to average.
        if self.ndim == 2:
            if begin_idx != 0 or num_frames not in (-1, 0, 1):
                raise ValueError(
                    f"frame range (begin_idx={begin_idx}, num_frames={num_frames}) "
                    "is outside a single 2-D image"
                )
            with h5py.File(self.fname, "r") as f:
                if check_cancelled is not None:
                    check_cancelled()
                dataset = f[self.data_path]
                self._note_dataset(dataset, f.filename)
                data = cast(np.ndarray, dataset[()])
            data = decode_counts(data)
            return data.astype(np.float64)
        self.read_range = None

        def record(begin: int, end: int, total: int) -> None:
            self.read_range = (begin, end, total)

        return average_frames_parallel(
            self.fname,
            dataset_name=self.data_path,
            start_frame=begin_idx,
            num_frames=num_frames,
            chunk_size=32,
            num_processes=num_processes,
            check_cancelled=check_cancelled,
            on_range=record,
            on_dataset=lambda dataset: self._note_dataset(dataset, self.fname),
        )

    def get_frames_mean(
        self,
        begin_idx: int,
        end_idx: int,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Return the mean of zero-based frames up to the exclusive, clamped end."""
        if self.frame_count is None:
            raise ValueError("frame ranges require a 3-D dataset")
        if end_idx <= begin_idx:
            raise ValueError("end_idx must be greater than begin_idx")
        return self.get_scattering(
            num_frames=end_idx - begin_idx,
            begin_idx=begin_idx,
            num_processes=1,
            check_cancelled=check_cancelled,
        )
