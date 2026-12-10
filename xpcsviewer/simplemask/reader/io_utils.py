"""Raw-frame IO helpers shared across format loaders.

ponytail: HDF5-backed frame averaging. Upstream pySimpleMask adds a
free-threaded-Python (no-GIL) fast path that bypasses HDF5 entirely via
os.pread + a ctypes LZ4 binding for LZ4-chunked datasets. That optimization
is tied to their specific production filesystem and HDF5 filter setup; add
it here if profiling on this project's actual deployment shows the
process-pool path below is a real bottleneck.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import cast

import h5py
import hdf5plugin  # noqa: F401  # registers HDF5 compression plugins
import numpy as np

from xpcsviewer.utils.process_pool import create_pool, worker_count

logger = logging.getLogger(__name__)


def decode_counts(arr: np.ndarray) -> np.ndarray:
    """Decode raw detector counts without changing any ordinary count.

    Unsigned data is widened to ``int64`` (``float64`` for ``uint64``), which
    holds every count of the source dtype, so a count such as 40000 in a
    ``uint16`` frame stays 40000. Only the two reserved top codes of each
    unsigned dtype (2^N-1 and 2^N-2, e.g. 65535 and 65534 for ``uint16``) are
    the detector's bad-pixel / gap flags (ADEiger "Signed and unsigned data");
    they are decoded to -1 and -2, which the display and the thresholds treat
    as "no counts". Signed and floating-point data pass through unchanged.
    """
    if arr.dtype.kind != "u":
        return arr
    top = int(np.iinfo(arr.dtype).max)
    wide = arr.astype(np.float64 if arr.dtype.itemsize >= 8 else np.int64)
    wide[arr >= top - 1] -= top + 1
    return wide


def sum_counts(frames: np.ndarray) -> np.ndarray:
    """Per-pixel float64 sum over axis 0 of ``decode_counts(frames)``.

    Equal to ``decode_counts(frames).sum(axis=0, dtype=np.float64)`` without
    materialising a widened copy of the whole chunk: unsigned frames are summed
    as they are in float64 and each reserved top code (2^N-1, 2^N-2) is
    corrected to its decoded value (-1, -2), i.e. lowered by 2^N.
    """
    total = frames.sum(axis=0, dtype=np.float64)
    if frames.dtype.kind == "u":
        top = int(np.iinfo(frames.dtype).max)
        total -= (top + 1.0) * np.count_nonzero(frames >= top - 1, axis=0)
    return cast(np.ndarray, total)


def process_chunk(
    file_path: str, dataset_name: str, start_idx: int, end_idx: int
) -> np.ndarray:
    """Return the per-pixel float64 sum over ``[start_idx, end_idx)`` of a dataset."""
    with h5py.File(file_path, "r") as f:
        return sum_counts(f[dataset_name][start_idx:end_idx])


def resolve_frame_range(
    total_frames: int, start_frame: int, num_frames: int | None
) -> int:
    """Clamp a requested frame range to what the dataset contains.

    ``num_frames`` semantics, shared by every format loader:
      * ``> 0`` -- exactly that many frames (clamped to the end);
      * ``0`` / ``None`` -- all remaining frames from ``start_frame``;
      * ``< 0`` -- a representative subset (``max(1000, total_frames // 5)``).

    Returns the number of frames to read, starting at ``start_frame``.
    """
    if start_frame < 0 or start_frame >= total_frames:
        raise ValueError(f"start_frame must be between 0 and {total_frames - 1}")
    if num_frames is None or num_frames == 0:
        num_frames = total_frames - start_frame
    elif num_frames < 0:
        num_frames = max(1000, total_frames // 5)
    if start_frame + num_frames > total_frames:
        num_frames = total_frames - start_frame
    return num_frames


_VDS_DEPTH_CAP = 8


def _vds_candidates(name: str, home: str) -> list[str]:
    """Every file HDF5 may open for the virtual source ``name`` of a dataset in ``home``.

    A superset of HDF5's lookup (``HDF5_VDS_PREFIX``, the name as given, the
    holding file's directory, and the name's basename there, for a relocated
    source); a candidate that does not exist is harmless to a destination guard.
    Spelled without collapsing ``..``.
    """
    origin = os.path.dirname(home)
    found: list[str] = []
    env = os.environ.get("HDF5_VDS_PREFIX", "")
    for prefix in dict.fromkeys([env, *env.split(os.pathsep)]):
        if prefix:
            prefix = prefix.replace("${ORIGIN}", origin)
            found += [os.path.join(prefix, name), prefix + os.sep + name.lstrip(os.sep)]
    found += [
        os.path.join(os.getcwd(), name),
        os.path.join(origin, name),
        os.path.join(origin, os.path.basename(name)),
    ]
    return found


def _collect_files(
    dataset: h5py.Dataset, depth: int, seen: set[tuple[str, str]], out: list[str]
) -> None:
    home = dataset.file.filename
    out.append(home)
    if not dataset.is_virtual:
        return
    if depth >= _VDS_DEPTH_CAP:
        logger.warning("virtual dataset nesting deeper than %d: not followed", depth)
        return
    for mapping in dataset.virtual_sources():
        if mapping.file_name == ".":
            continue
        for candidate in _vds_candidates(mapping.file_name, home):
            if not os.path.isfile(candidate):
                continue  # known absent: a new output may take that name
            out.append(candidate)
            key = (os.path.abspath(candidate), mapping.dset_name)
            if key in seen:
                continue
            seen.add(key)
            try:
                with h5py.File(candidate, "r") as f:
                    if mapping.dset_name in f:
                        _collect_files(f[mapping.dset_name], depth + 1, seen, out)
            except Exception:
                logger.warning("could not inspect %s", candidate, exc_info=True)


def dataset_files(dataset: h5py.Dataset) -> tuple[str, ...]:
    """Files this open dataset is read from: its own and a virtual dataset's sources.

    Virtual sources are listed, best effort, from where HDF5 may look (see
    :func:`_vds_candidates`; only files that exist) and followed through nested
    virtual datasets. The list of a virtual dataset is not exhaustive (the
    caller must treat the inputs as incomplete); anything that cannot be listed
    is logged and skipped.
    """
    out: list[str] = []
    try:
        _collect_files(dataset, 0, set(), out)
    except Exception:
        logger.warning("could not list the sources of %s", dataset.name, exc_info=True)
        out.append(dataset.file.filename)
    return tuple(dict.fromkeys(out))


def average_frames_parallel(
    file_path: str,
    dataset_name: str = "/entry/data/data",
    start_frame: int = 0,
    num_frames: int = -1,
    chunk_size: int = 32,
    num_processes: int | None = None,
    *,
    check_cancelled: Callable[[], None] | None = None,
    on_range: Callable[[int, int, int], None] | None = None,
    on_dataset: Callable[[h5py.Dataset], None] | None = None,
) -> np.ndarray:
    """Return the per-pixel mean image over a range of frames in a 3-D HDF5 stack.

    See :func:`resolve_frame_range` for ``num_frames`` semantics. If provided,
    ``check_cancelled`` runs before each single-process chunk read, and
    ``on_range(begin, end, total)`` receives the range this call averages
    (``total`` is the stack length it saw, not an earlier inspection's), and
    ``on_dataset`` the open dataset it reads.

    Returns:
        np.ndarray: 2-D ``float32`` mean image.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    with h5py.File(file_path, "r") as f:
        dataset = f[dataset_name]
        if dataset.ndim != 3:
            raise ValueError("expected a 3-D (frame, y, x) dataset")

        if on_dataset is not None:
            on_dataset(dataset)
        total_frames = dataset.shape[0]
        logger.info("Total frames in dataset: %d", total_frames)
        num_frames = resolve_frame_range(total_frames, start_frame, num_frames)
        stop = start_frame + num_frames
        if on_range is not None:
            on_range(start_frame, stop, total_frames)
        logger.info(
            "Averaging frames [%d, %d) of %d%s",
            start_frame,
            stop,
            total_frames,
            " (partial range)" if num_frames < total_frames else "",
        )

        if num_processes == 1 or num_frames < chunk_size:
            total = np.zeros(dataset.shape[1:], dtype=np.float64)
            for start in range(start_frame, stop, chunk_size):
                if check_cancelled is not None:
                    check_cancelled()
                total += sum_counts(dataset[start : min(start + chunk_size, stop)])
            total /= num_frames
            return total.astype(np.float32)

        chunks = [
            (file_path, dataset_name, i, min(i + chunk_size, stop))
            for i in range(start_frame, stop, chunk_size)
        ]
    # h5py file is closed here; all needed metadata is in local variables.

    if num_processes is None:
        num_processes = worker_count(len(chunks))
    num_processes = min(len(chunks), num_processes)
    logger.info("using %d cores to load %d frames", num_processes, num_frames)
    with create_pool(num_processes) as pool:
        results = list(pool.map(process_chunk, *zip(*chunks, strict=True)))

    return (cast(np.ndarray, sum(results)) / num_frames).astype(np.float32)
