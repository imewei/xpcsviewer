"""App-facing reader base class shared by all beamline readers.

Trimmed relative to upstream pySimpleMask's ``FileReader`` — see Task 4's
rationale in the implementation plan for why the qmap/display/coordinate
helper methods are intentionally not ported here.
"""

from __future__ import annotations

import abc
import logging
import os
from typing import Any, ClassVar

import numpy as np

from .formats import ScatteringDataset
from .io_utils import file_ids, with_real_paths
from .metadata import sidecar_names

logger = logging.getLogger(__name__)


def get_fake_metadata() -> dict[str, Any]:
    """Return placeholder metadata used when real metadata cannot be read.

    Covers every field the adapter (Task 6) needs from the *metadata read*
    step specifically: energy, geometry, and beam center. It does NOT
    include ``detector_shape_x``/``detector_shape_y`` -- those are added
    afterward by :meth:`FileReader.prepare_data`, which derives them from
    the actual scattering-image shape regardless of whether the metadata
    read succeeded or fell back to this placeholder. ``prepare_data()`` is
    the actual guarantor that every field the adapter requires is present;
    this function alone is not.
    """
    return {
        "energy": 12.3,  # keV
        "detector_distance": 12.3456,  # meter
        "pixel_size": 75e-6,  # meter
        "beam_center_x": 512.0,  # pixel
        "beam_center_y": 256.0,  # pixel
    }


def _coerce_float(value: object) -> object:
    """Cast numeric scalars (incl. NumPy types) to float, leaving others as-is."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, np.ndarray) and value.size == 1:
        return float(value.reshape(-1)[0])
    return value


class FileReader(abc.ABC):
    """Produces a scattering image + metadata dict for one raw detector file.

    Abstract base class: subclasses must implement :meth:`get_scattering`
    and :meth:`_get_metadata` -- a subclass that misses either cannot be
    constructed at all (matches the sibling :class:`ScatteringDataset` ABC
    in ``reader/formats/base.py``, and turns a missing override into a
    construction-time ``TypeError`` instead of a call-time
    ``NotImplementedError`` a caller might not hit until much later).

    ``self.metadata`` uses upstream pySimpleMask's field names/units
    (``beam_center_x``/``beam_center_y`` in pixels, ``pixel_size``/
    ``detector_distance`` in meters) -- translated to this project's own
    schema by :mod:`xpcsviewer.simplemask.reader.adapter` (Task 6), not
    here.
    """

    #: False makes :meth:`get_metadata` raise instead of using placeholder geometry.
    allow_placeholder: ClassVar[bool] = True

    def __init__(self, fname: str) -> None:
        self.fname = fname
        self.ftype = "Base Class"
        self.stype = "Transmission"
        self.metadata: dict[str, Any] | None = None
        self.metadata_is_placeholder: bool = False
        #: For the user: why there is no metadata, or that its file has another name.
        self.metadata_note: str = ""
        self.shape: tuple[int, int] | None = None
        self.scat: np.ndarray | None = None
        # The format loader, for readers that have one.
        self.loader: ScatteringDataset | None = None
        # Metadata files inspected (beyond ``fname``), even those that failed.
        self._metadata_inputs: list[str] = []
        # Metadata fields whose source files cannot all be listed (virtual or
        # unresolved).
        self._metadata_unverified: list[str] = []
        # Identities taken before the frames were read.
        self._early_ids: tuple[tuple[int, int], ...] = ()

    @property
    def frame_count(self) -> int | None:
        """Return the size of the frame stack when the format supplies one."""
        return None

    @property
    def frame_note(self) -> str:
        """Why the averaged frame range is not recorded; ``""`` when it is known."""
        return ""

    @property
    def averaged_frames(self) -> tuple[int, int, int] | None:
        """``(begin, end, total)`` of the read that made :attr:`scat`, if verified."""
        return None

    @property
    def _data_inputs(self) -> tuple[str, ...]:
        """Files other than ``fname`` the image data was read from."""
        return ()

    @property
    def inputs_complete(self) -> bool:
        """Whether :attr:`input_paths` lists every file read.

        False for virtual datasets and unresolved links.
        """
        return not self._metadata_unverified

    @property
    def input_paths(self) -> tuple[str, ...]:
        """Absolute paths of every file read or inspected (after :meth:`prepare_data`).

        Spelled as opened (``..`` is not collapsed), so a path guard resolves
        symlinks the way the reader did, followed by the resolved real path of
        each existing file as of this call.
        """
        return with_real_paths([self.fname, *self._data_inputs, *self._sidecar_files()])

    def _sidecar_files(self) -> list[str]:
        """Metadata files read, listed once for :attr:`input_paths` and ids."""
        meta_fname = (self.metadata or {}).get("meta_fname")
        return [
            *self._metadata_inputs,
            *([meta_fname] if isinstance(meta_fname, str) else []),
        ]

    @property
    def input_ids(self) -> tuple[tuple[int, int], ...]:
        """Device and inode of every file read: data, backing files and metadata.

        Those known before :meth:`prepare_data` reads the frames are kept, so a
        file renamed since is still the input. A file the reader cannot name (an
        unresolved link) has none.
        """
        ids = file_ids([self.fname, *self._data_inputs, *self._sidecar_files()])
        return tuple(dict.fromkeys([*self._early_ids, *ids]))

    def prepare_data(
        self, *args: Any, metadata_fname: str | None = None, **kwargs: Any
    ) -> None:
        """Load metadata and the scattering image, deriving shape from the image."""
        self.metadata = self.get_metadata(metadata_fname=metadata_fname)
        self._early_ids = self.input_ids
        self.scat = self.get_scattering(*args, **kwargs).astype(np.float64)
        self.shape = self.scat.shape
        # Derive detector shape from the actual image, not from (possibly
        # stale or placeholder) metadata.
        self.metadata["detector_shape_x"] = self.shape[1]
        self.metadata["detector_shape_y"] = self.shape[0]

    @abc.abstractmethod
    def get_scattering(self, *args: Any, **kwargs: Any) -> np.ndarray:
        raise NotImplementedError

    def get_metadata(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Read real metadata, falling back to a placeholder on any failure.

        A reader with :attr:`allow_placeholder` False re-raises instead.

        Sets :attr:`metadata_is_placeholder` and :attr:`metadata_note` so callers
        can warn the user instead of silently proceeding with fabricated geometry.
        """
        self.metadata_note = ""
        try:
            metadata = self._get_metadata(*args, **kwargs)
            self.metadata_is_placeholder = False
            meta_fname = metadata.get("meta_fname")
            if (
                meta_fname != self.fname
                and meta_fname in self._metadata_inputs
                and not kwargs.get("metadata_fname")
            ):
                name = os.path.basename(meta_fname)
                if name not in sidecar_names(self.fname):
                    self.metadata_note = (
                        f"geometry from {name}, not named after "
                        f"{os.path.basename(self.fname)}"
                    )
        except Exception as exc:
            if not self.allow_placeholder:
                raise
            logger.warning(
                "failed to get the real metadata, using default values instead",
                exc_info=True,
            )
            metadata = get_fake_metadata()
            self.metadata_is_placeholder = True
            # the lookup's own message; the outer one lists every missing field
            cause = exc.__cause__
            reason = cause if isinstance(cause, FileNotFoundError) else exc
            self.metadata_note = f"no metadata read: {reason}"
        return {key: _coerce_float(value) for key, value in metadata.items()}

    @abc.abstractmethod
    def _get_metadata(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError


class LoaderReader(FileReader):
    """A :class:`FileReader` whose image comes from a format loader."""

    def __init__(self, fname: str, loader: ScatteringDataset) -> None:
        super().__init__(fname)
        self.loader: ScatteringDataset = loader
        # Detector shape from the format loader's inspected dataset shape
        # (not NeXus metadata). Provisional: FileReader.prepare_data()
        # overwrites this with the actual decoded scattering-image shape
        # once get_scattering() runs, so this value only matters if
        # something reads .shape before prepare_data() is called.
        self.shape = tuple(loader.det_size)  # type: ignore[assignment]

    @property
    def frame_count(self) -> int | None:
        """Return the number of frames in the loader's stack."""
        return self.loader.frame_count

    @property
    def frame_note(self) -> str:
        """The loader's reason for recording no frame range, or ``""``."""
        return self.loader.frame_note

    @property
    def _data_inputs(self) -> tuple[str, ...]:
        """External-link targets and virtual-dataset sources, as last read."""
        return self.loader.backing_files

    @property
    def inputs_complete(self) -> bool:
        """False when data or metadata come from virtual datasets or unresolved
        links (best effort)."""
        return self.loader.inputs_complete and super().inputs_complete

    @property
    def averaged_frames(self) -> tuple[int, int, int] | None:
        """Range of the stack average as the averaging read itself saw it."""
        return self.loader.read_range

    def get_scattering(self, **kwargs: Any) -> Any:
        """Get scattering data from the loader.

        Args:
            **kwargs: Additional arguments passed to the loader.

        Returns:
            Scattering data array.
        """
        return self.loader.get_scattering(**kwargs)
