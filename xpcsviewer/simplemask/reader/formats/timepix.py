"""Adapter over the external ``timepix_dataset`` reader (optional package).

Tested only against a stand-in: neither the real package nor a real Timepix file
has been available.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import Any

import numpy as np

from ..exceptions import RawDataReadError
from ..io_utils import assert_unchanged, file_revision
from .base import ScatteringDataset


def _numbered_set(fname: str) -> tuple[str, ...]:
    """Every ``<stem>.tpx.NNN`` beside a ``.tpx.NNN`` file; ``()`` for a ``.tpx``."""
    folder, name = os.path.split(fname)
    stem, ending = os.path.splitext(name)
    number = re.compile(r"\.[0-9]{3}")
    if not number.fullmatch(ending):
        return ()
    # Only the numbers come from the listing. The names are spelled as the opened
    # one, so the file system applies its own rules for case and accents.
    listed = {os.path.splitext(other)[1] for other in os.listdir(folder or ".")}
    paths = (os.path.join(folder, stem + n) for n in listed if number.fullmatch(n))
    return tuple(sorted(filter(os.path.isfile, paths)))


class TimepixDataset(ScatteringDataset):
    """A Timepix file read by ``timepix_dataset.dataset.TimepixRawDataset``."""

    def __init__(self, fname: str, **kwargs: Any) -> None:
        """Open ``fname`` with the external package; ``kwargs`` are ignored.

        Raises:
            ImportError: ``timepix_dataset`` is not installed.
            RawDataReadError: Its reader lacks ``det_size`` or ``get_scattering``.
        """
        super().__init__(fname)
        try:
            from timepix_dataset.dataset import TimepixRawDataset
        except ImportError as err:
            raise ImportError(
                "Timepix files require the 'timepix_dataset' package to be installed "
                f"({err})"
            ) from err
        # The package may read the whole numbered set, and cannot be asked.
        self.backing_files = _numbered_set(fname)
        # taken before the package opens anything, so its whole read is covered
        self._revisions = {
            path: file_revision(path) for path in (fname, *self.backing_files)
        }
        self._inner = TimepixRawDataset(fname)
        for member in ("det_size", "get_scattering"):
            if not hasattr(self._inner, member):
                raise RawDataReadError(
                    fname, TypeError(f"TimepixRawDataset has no '{member}'")
                )
        self.det_size = tuple(self._inner.det_size)
        self.frame_note = "averaged frame range unknown"

    def get_scattering(
        self,
        num_frames: int | None = -1,
        begin_idx: int = 0,
        num_processes: int | None = None,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Return the package's mean image as float64. See the base class.

        ``num_processes`` is not passed on: upstream calls the package with the
        frame range alone, by name. The size of the image is the detector size.

        Raises:
            OSError: A file of the set changed while the package read it.
            RawDataReadError: The package did not return a real 2-D image.
        """
        if check_cancelled is not None:
            check_cancelled()
        image = self._inner.get_scattering(begin_idx=begin_idx, num_frames=num_frames)
        image = np.asarray(image)
        if image.ndim != 2 or not image.size or image.dtype.kind not in "biuf":
            raise RawDataReadError(
                self.fname,
                ValueError(
                    f"timepix_dataset returned {image.dtype} data of shape "
                    f"{image.shape}, expected a nonempty real 2-D image"
                ),
            )
        # copied before the check: the package may return a view of the file
        image = image.astype(np.float64)
        for path, revision in self._revisions.items():
            assert_unchanged(path, revision)
        if _numbered_set(self.fname) != self.backing_files:
            name = os.path.basename(self.fname)
            raise OSError(f"the files of {name} changed; reopen it")
        self.det_size = image.shape
        return image
