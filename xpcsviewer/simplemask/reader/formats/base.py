"""Abstract base class for low-level scattering-format loaders.

A format loader turns a raw detector file (HDF5 today; IMM/Rigaku land in
PR3) into a 2-D mean scattering image.
"""

from __future__ import annotations

import abc
import os
from collections.abc import Callable

import numpy as np


class ScatteringDataset(abc.ABC):
    """Minimal interface every format loader implements."""

    def __init__(self, fname: str) -> None:
        self.fname: str = fname
        # Other files the data lives in (HDF5 external links).
        self.backing_files: tuple[str, ...] = ()
        # False when the data comes from files that cannot all be listed (VDS,
        # unresolved links or external storage).
        self.inputs_complete: bool = True
        # Subclasses set the real detector shape during construction.
        self.det_size: tuple[int, int] = (0, 0)
        # Frames in the stack; None for a single image or when unknown.
        self.frame_count: int | None = None
        # (begin, end, total) of the latest average. A loader with a frame count
        # sets it in get_scattering.
        self.read_range: tuple[int, int, int] | None = None
        # Frames the preview offers to average at first.
        self.default_frame_average: int = 1
        # Boolean det_size array, False where the detector has no valid pixel.
        self.valid_pixels: np.ndarray | None = None
        # Messages for the user about what was read.
        self.notes: list[str] = []
        # Why no frame range is recorded; "" for a frame stack or a single image.
        self.frame_note: str = ""

    @property
    def file_size_mb(self) -> float:
        """Size of the backing file in MiB (0 if it cannot be determined)."""
        try:
            return os.path.getsize(self.fname) / (1024**2)
        except OSError:
            return 0.0

    @abc.abstractmethod
    def get_scattering(
        self,
        num_frames: int = -1,
        begin_idx: int = 0,
        num_processes: int | None = None,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Return the per-pixel mean scattering image over a frame range.

        Args:
            num_frames: See ``io_utils.resolve_frame_range`` for semantics.
            begin_idx: First frame index to include.
            num_processes: Optional worker count; ignored by loaders that
                don't parallelize.
            check_cancelled: Called between frames or chunks; raises to stop.

        Returns:
            np.ndarray: 2-D image of shape :attr:`det_size`.
        """
        raise NotImplementedError

    def get_frames_mean(
        self,
        begin_idx: int,
        end_idx: int,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Return the mean of zero-based frames up to the exclusive, clamped end.

        Raises:
            ValueError: If the loader cannot browse frames.
        """
        raise ValueError(f"{type(self).__name__} cannot browse frames")

    def _clamped_end(self, begin_idx: int, end_idx: int) -> int:
        """Check a frame range and return its end clamped to the frame count.

        Raises:
            ValueError: No frame count, ``begin_idx`` outside the stack, or an
                empty range.
        """
        if self.frame_count is None:
            raise ValueError(f"{type(self).__name__} cannot browse frames")
        if not 0 <= begin_idx < self.frame_count or end_idx <= begin_idx:
            raise ValueError(
                f"frame range [{begin_idx}, {end_idx}) is outside a stack of "
                f"{self.frame_count} frames"
            )
        return min(end_idx, self.frame_count)
