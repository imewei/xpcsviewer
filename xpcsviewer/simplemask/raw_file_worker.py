"""Qt worker that loads a raw detector file off the GUI thread.

Runs in a QThreadPool via xpcsviewer.threading.async_workers.BaseAsyncWorker
-- see xpcsviewer/threading/async_workers.py:152-398 for the run()/signals
contract this relies on (signals.finished / signals.error are emitted
automatically by the base class; this file only implements do_work()).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

from xpcsviewer.simplemask.partition_file import PartitionFile
from xpcsviewer.simplemask.qmap import compute_qmap
from xpcsviewer.simplemask.reader.adapter import to_kernel_metadata
from xpcsviewer.simplemask.reader.beamlines.xpcs_result import (
    PartitionStatus,
    XPCSResultReader,
)
from xpcsviewer.simplemask.reader.exceptions import RawDataReadError
from xpcsviewer.simplemask.reader.file_handler import get_handler
from xpcsviewer.simplemask.reader.formats import get_format_loader
from xpcsviewer.threading.async_workers import BaseAsyncWorker

logger = logging.getLogger(__name__)


class RawLoad(TypedDict):
    """What :func:`load_raw_average` returns: one averaged raw detector image."""

    scattering: np.ndarray
    metadata: dict[str, Any]
    metadata_is_placeholder: bool
    source_path: str
    frame_count: int | None
    # Half-open averaged range; None for a 2-D image or when ``frame_note`` is set.
    frame_range: tuple[int, int] | None
    # "" when ``frame_range`` is accurate or the source is a single image.
    frame_note: str
    # Messages for the user: the metadata note, then the loader's, its frame note
    # included.
    notes: list[str]
    # Seeds the preview's frame-count box; the load itself does not use it.
    default_frame_average: int
    input_paths: tuple[str, ...]
    # (st_dev, st_ino) of the data file and metadata files, taken at read time.
    input_ids: tuple[tuple[int, int], ...]
    # False when ``input_paths`` may miss files read (virtual dataset sources,
    # unresolved links).
    inputs_complete: bool
    qmap_result: tuple[dict[str, np.ndarray], dict[str, str]]
    # The partition a result file carries; None, "absent", None, None otherwise.
    saved_partition: PartitionFile | None
    partition_status: PartitionStatus
    partition_problem: str | None
    # "/xpcs/qmap" or "/entry/instrument": where a result file's geometry came from.
    geometry_group: str | None


class RawFileLoadResult(RawLoad):
    """Shape of the dict RawFileLoadWorker.do_work() returns on success."""

    request_id: str


class RawFramePreviewResult(TypedDict):
    """Preview pixels and the zero-based, half-open range read from the source."""

    source_path: str
    request_id: int
    begin_idx: int
    end_idx: int
    image: np.ndarray


class RawFramePreviewWorker(BaseAsyncWorker):
    """Read an average of the requested detector frames without loading geometry."""

    def __init__(self, path: str, begin_idx: int, count: int, request_id: int) -> None:
        super().__init__(f"raw_preview_{request_id}")
        self.source_path = path
        self.begin_idx = begin_idx
        self.count = count
        self.request_id = request_id

    def do_work(self) -> RawFramePreviewResult:
        """Read the requested frames up to the last available frame."""
        self.check_cancelled()
        loader = get_format_loader(self.source_path)
        if loader.frame_count is None:
            raise ValueError("frame preview requires a frame stack")
        end_idx = min(self.begin_idx + self.count, loader.frame_count)
        image = loader.get_frames_mean(
            self.begin_idx, end_idx, check_cancelled=self.check_cancelled
        )
        return {
            "source_path": self.source_path,
            "request_id": self.request_id,
            "begin_idx": self.begin_idx,
            "end_idx": end_idx,
            "image": image,
        }


def load_raw_average(
    path: str,
    beamline: str,
    *,
    begin_idx: int = 0,
    num_frames: int = -1,
    check_cancelled: Callable[[], None] | None = None,
    label: str | None = None,
) -> RawLoad:
    """Load the requested average and validate its geometry before installation.

    ``num_frames``: ``> 0`` that many, ``0`` all from ``begin_idx``, ``< 0`` the
    first ``max(1000, total // 5)`` frames (the GUI default). ``label`` names the
    file in error messages (default ``path``).
    """
    cancelled = check_cancelled or (lambda: None)
    source_path = str(Path(path).absolute())
    try:
        cancelled()
        reader = get_handler(beamline, source_path)
        reader.prepare_data(
            begin_idx=begin_idx,
            num_frames=num_frames,
            num_processes=1,
            check_cancelled=check_cancelled,
        )
        # before the Q-map: a file renamed meanwhile must stay a protected input
        input_ids = reader.input_ids
        cancelled()
        assert reader.metadata is not None
        scattering = reader.scat
        if (
            not isinstance(scattering, np.ndarray)
            or scattering.ndim != 2
            or not scattering.size
        ):
            raise ValueError("expected a nonempty 2-D scattering image")
        if not np.isfinite(scattering).any():
            raise ValueError("the scattering image has no finite pixel")
        metadata = to_kernel_metadata(reader.metadata, reader.stype)
        if metadata["shape"] != scattering.shape:
            raise ValueError(
                f"geometry shape {metadata['shape']} does not match "
                f"scattering image shape {scattering.shape}"
            )
        for key, name in (
            ("det_dist", "detector_distance"),
            ("pix_dim", "pixel_size"),
            ("energy", "energy"),
        ):
            value = metadata[key]
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for key, name in (("bcx", "beam_center_x"), ("bcy", "beam_center_y")):
            if not np.isfinite(metadata[key]):
                raise ValueError(f"{name} must be finite")
        loader = reader.loader
        if loader is not None and loader.valid_pixels is not None:
            valid = np.asarray(loader.valid_pixels, dtype=bool)
            file_mask = np.asarray(metadata.get("mask", valid))
            # Checked here: the kernel only drops a mis-shaped mask with a warning,
            # and the AND would broadcast one.
            if not valid.shape == file_mask.shape == scattering.shape:
                raise ValueError(
                    f"mask shapes {valid.shape} and {file_mask.shape} do not match "
                    f"the scattering image shape {scattering.shape}"
                )
            # finite and > 0 is how the kernel reads a mask
            metadata["mask"] = valid & np.isfinite(file_mask) & (file_mask > 0)
        qmap_result = compute_qmap(reader.stype, metadata)
        frame_count = reader.frame_count
        frame_note = reader.frame_note
        frame_range = None
        # The range and total come from the read that made the average: a stack
        # that grew since the first inspection must not misreport what was averaged.
        read = reader.averaged_frames
        if read is not None:
            frame_count = read[2]
            if not frame_note:
                frame_range = (read[0], read[1])
        elif frame_count is not None and not frame_note:
            frame_note = "averaged frame range unverified"
        notes = [reader.metadata_note] if reader.metadata_note else []
        default_frame_average = 1
        if loader is not None:  # read after prepare_data: reading may add a note
            notes += [*loader.notes, *filter(None, [loader.frame_note])]
            default_frame_average = loader.default_frame_average
        input_paths = reader.input_paths
        inputs_complete = reader.inputs_complete
        saved_partition, partition_problem = None, None
        partition_status: PartitionStatus = "absent"
        geometry_group = None
        if isinstance(reader, XPCSResultReader):
            saved_partition = reader.saved_partition
            partition_status = reader.partition_status
            partition_problem = reader.partition_problem
            geometry_group = reader.metadata["geometry_group"]
    except InterruptedError:
        raise
    except RawDataReadError as exc:  # a loader's own: do not name the file twice
        raise RawDataReadError(label or path, exc.cause) from exc
    except Exception as exc:
        raise RawDataReadError(label or path, exc) from exc

    for note in notes:
        logger.warning(f"{label or path}: {note}")
    return {
        "scattering": scattering,
        "metadata": metadata,
        "metadata_is_placeholder": reader.metadata_is_placeholder,
        "source_path": source_path,
        "frame_count": frame_count,
        "frame_range": frame_range,
        "frame_note": frame_note,
        "notes": notes,
        "default_frame_average": default_frame_average,
        "input_paths": input_paths,
        "input_ids": input_ids,
        "inputs_complete": inputs_complete,
        "qmap_result": qmap_result,
        "saved_partition": saved_partition,
        "partition_status": partition_status,
        "partition_problem": partition_problem,
        "geometry_group": geometry_group,
    }


class RawFileLoadWorker(BaseAsyncWorker):
    """Loads a raw detector file and adapts it to SimpleMaskKernel's schema.

    On success, ``signals.finished`` carries a :class:`RawFileLoadResult`.
    On failure, ``signals.error`` carries the wrapped :class:`RawDataReadError`
    message and traceback (see ``BaseAsyncWorker.run()``).
    """

    def __init__(
        self,
        path: str,
        beamline: str,
        worker_id: str | None = None,
        *,
        begin_idx: int = 0,
        num_frames: int = -1,
    ) -> None:
        super().__init__(worker_id)
        self.path = path
        self.source_path = str(Path(path).absolute())
        self.beamline = beamline
        self.begin_idx = begin_idx
        self.num_frames = num_frames

    def do_work(self) -> RawFileLoadResult:
        """Load the requested average and validate its geometry before installation."""
        self.emit_status(f"Reading {self.path}...")
        load = load_raw_average(
            self.source_path,  # absolute since construction: a later chdir changes nothing
            self.beamline,
            label=self.path,
            begin_idx=self.begin_idx,
            num_frames=self.num_frames,
            check_cancelled=self.check_cancelled,
        )
        self.emit_status("Read complete")
        return {**load, "request_id": self.worker_id}
