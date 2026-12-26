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
import posixpath
from collections.abc import Callable, Iterable
from typing import NamedTuple, cast

import h5py
import hdf5plugin  # noqa: F401  # registers HDF5 compression plugins
import numpy as np

from xpcsviewer.utils.atomic_publish import FileIdentity, file_identity
from xpcsviewer.utils.process_pool import create_pool, worker_count

logger = logging.getLogger(__name__)


class FileRevision(NamedTuple):
    """The package's file identity plus the first KiB of the file."""

    identity: FileIdentity
    head: bytes


def file_revision(path: str) -> FileRevision:
    """Return the revision of ``path`` that ``assert_unchanged`` compares with.

    The first KiB tells a file that grew from one overwritten by a longer file.
    """
    with open(path, "rb") as f:
        identity = file_identity(f.fileno())
        assert identity is not None  # the file is open
        head = f.read(min(1024, identity.size))  # not what was appended since
    return FileRevision(identity, head)


def assert_unchanged(path: str, revision: FileRevision) -> None:
    """Raise unless ``path`` still holds the data it had at ``revision``.

    Growth is allowed, so a file still being written can be read as indexed.
    shortcut: a grown file is compared by its first KiB only, hash the indexed part
    if some writer rewrites earlier frames while appending.

    Raises:
        OSError: The file is gone, replaced, shorter, or rewritten in place.
    """
    now = file_revision(path)
    new, old = now.identity, revision.identity
    grown = (new.dev, new.ino) == (old.dev, old.ino) and new.size > old.size
    if now != revision and not (grown and now.head.startswith(revision.head)):
        raise OSError(f"{os.path.basename(path)} changed while being read; reopen it")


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


def _vds_candidates(
    name: str, home: str, prefix_var: str = "HDF5_VDS_PREFIX"
) -> list[str]:
    """Every file HDF5 may open for the file ``name`` named by an object in ``home``.

    A superset of HDF5's lookup (the prefix environment variable ``prefix_var``:
    ``HDF5_VDS_PREFIX`` for virtual sources, ``HDF5_EXTFILE_PREFIX`` for external
    storage, ``HDF5_EXT_PREFIX`` for external links; the name as given, the
    holding file's directory, and the name's basename there, for a relocated
    source); a candidate that does not exist is harmless to a destination guard.
    Spelled without collapsing ``..``.
    """
    origin = os.path.dirname(home)
    found: list[str] = []
    env = os.environ.get(prefix_var, "")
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
    dataset: h5py.Dataset,
    depth: int,
    seen: set[tuple[str, str]],
    out: list[str],
    problems: list[str],
) -> None:
    home = dataset.file.filename
    out.append(home)
    # HDF5 external storage: raw bytes in other files, found like virtual sources.
    for name, *_ in dataset.external or ():
        name = os.fsdecode(name)
        found = [
            c
            for c in _vds_candidates(name, home, "HDF5_EXTFILE_PREFIX")
            if os.path.isfile(c)
        ]
        if not found:
            problems.append(f"external storage file {name!r} not found")
        out += found
    if not dataset.is_virtual:
        return
    if depth >= _VDS_DEPTH_CAP:
        logger.warning("virtual dataset nesting deeper than %d: not followed", depth)
        problems.append("virtual dataset nesting too deep")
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
                        _collect_files(
                            f[mapping.dset_name], depth + 1, seen, out, problems
                        )
            except Exception:
                logger.warning("could not inspect %s", candidate, exc_info=True)
                problems.append(f"could not inspect {candidate}")


def dataset_inputs(dataset: h5py.Dataset) -> tuple[tuple[str, ...], bool]:
    """Files this open dataset is read from, and whether every one was found.

    Its own file, the files of HDF5 external storage and a virtual dataset's
    sources are listed, best effort, from where HDF5 may look (see
    :func:`_vds_candidates`; only files that exist) and followed through nested
    virtual datasets. The flag is False when an external-storage file matches
    no candidate or an enumeration failed (logged, paths found so far kept).
    A virtual dataset itself is not flagged here: its list is never exhaustive
    and the caller checks ``is_virtual``.
    """
    out: list[str] = []
    problems: list[str] = []
    try:
        _collect_files(dataset, 0, set(), out, problems)
    except Exception:
        logger.warning("could not list the sources of %s", dataset.name, exc_info=True)
        out.append(dataset.file.filename)
        problems.append("enumeration failed")
    return tuple(dict.fromkeys(out)), not problems


def dataset_files(dataset: h5py.Dataset) -> tuple[str, ...]:
    """The files of :func:`dataset_inputs`, without the completeness flag."""
    return dataset_inputs(dataset)[0]


def link_files(
    f: h5py.File,
    path: str,
    depth: int = 0,
    *,
    _seen: dict[tuple[str, str, str], bool] | None = None,
    _via_link: bool = False,
) -> tuple[list[str], bool]:
    """Files HDF5 opens to reach ``path`` through links, and whether all were found.

    Walks the links on the way (soft links stay in their file, an external link
    continues in the file it names, looked up like :func:`_vds_candidates`).
    The files are the intermediate and final targets, not ``f`` itself. A
    candidate is opened under its own spelling, because HDF5 resolves a relative
    link against the directory of the name it opened (a symlink's, not its
    target's). Each (file, directory, path) is walked once. The flag is False
    when a link leads nowhere (no such file or object), a hop could not be
    followed (too deep, a cycle, an unreadable file) or the walk failed; the
    files found so far are kept. A plain path that does not exist is not a link
    problem (reading it fails by itself).
    """
    out: list[str] = []
    if depth > _VDS_DEPTH_CAP:
        logger.warning("link nesting deeper than %d: not followed", depth)
        return out, False
    seen = {} if _seen is None else _seen
    spelled = (
        f.filename
        if os.path.isabs(f.filename)
        else os.path.join(os.getcwd(), f.filename)
    )
    # HDF5 object paths: a group may be literally named "..", so no normalization.
    key = (
        os.path.realpath(f.filename),
        os.path.dirname(spelled),
        "/" + "/".join(p for p in path.split("/") if p),
    )
    if key in seen:
        # False: still being walked (a cycle HDF5 refuses itself). True: done, and
        # its files and flag already belong to the walk that finished it.
        return out, seen[key]
    seen[key] = False
    try:
        return _walk_links(f, path, depth, seen, _via_link, out)
    finally:
        seen[key] = True


def _walk_links(
    f: h5py.File,
    path: str,
    depth: int,
    seen: dict[tuple[str, str, str], bool],
    _via_link: bool,
    out: list[str],
) -> tuple[list[str], bool]:
    """The link walk of :func:`link_files` for one (file, path)."""
    try:
        parts = [p for p in path.split("/") if p]
        walked = ""
        for i, part in enumerate(parts):
            walked += "/" + part
            link = f.get(walked, getlink=True)
            rest = "/".join(parts[i + 1 :])
            if link is None:
                return out, not _via_link
            if isinstance(link, h5py.SoftLink):
                base = link.path
                if not base.startswith("/"):
                    base = posixpath.join(posixpath.dirname(walked), base)
                files, complete = link_files(
                    f,
                    posixpath.join(base, rest),
                    depth + 1,
                    _seen=seen,
                    _via_link=True,
                )
                return files, complete
            if isinstance(link, h5py.ExternalLink):
                target = posixpath.join(link.path, rest)
                candidates = [
                    c
                    for c in _vds_candidates(
                        link.filename, f.filename, "HDF5_EXT_PREFIX"
                    )
                    if os.path.isfile(c)
                ]
                complete = bool(candidates)
                out += candidates
                # One open per file and base directory, however it is spelled.
                for real in {
                    (os.path.realpath(c), os.path.dirname(c)): c for c in candidates
                }.values():
                    try:
                        with h5py.File(real, "r") as other:
                            files, ok = link_files(
                                other,
                                target,
                                depth + 1,
                                _seen=seen,
                                _via_link=True,
                            )
                    except Exception:
                        logger.warning("could not inspect %s", real, exc_info=True)
                        complete = False
                    else:
                        out += files
                        complete = complete and ok
                return out, complete
    except Exception:
        logger.warning("could not follow the links of %s", path, exc_info=True)
        return out, False
    return out, True


def hdf5_inputs(f: h5py.File, path: str) -> tuple[list[str], bool]:
    """Every file read when ``f[path]`` is read, and whether the list is complete.

    ``f`` itself is not listed unless the object lives in it. A virtual dataset
    makes the list incomplete (its sources are best effort).
    """
    files, complete = link_files(f, path)
    obj = f[path]
    if isinstance(obj, h5py.Dataset):
        more, found = dataset_inputs(obj)
        files += more
        complete = complete and found and not obj.is_virtual
    else:
        files.append(obj.file.filename)
    return files, complete


def with_real_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """``paths`` made absolute as spelled, then the real path of each existing file.

    A guard resolves symlinks as the reader did, and a link retargeted later
    must not unprotect what was read.
    """
    spelled = [p if os.path.isabs(p) else os.path.join(os.getcwd(), p) for p in paths]
    real = [os.path.realpath(p) for p in spelled if os.path.exists(p)]
    return tuple(dict.fromkeys([*spelled, *real]))


def file_ids(paths: Iterable[str]) -> tuple[tuple[int, int], ...]:
    """``(st_dev, st_ino)`` of each existing file in ``paths``, links followed.

    Identifies an input by itself, so a rename cannot unprotect it. A file
    that is gone, or whose file system has no inode numbers (inode 0), is left
    out: the paths protect it.
    """
    found: dict[tuple[int, int], None] = {}
    for path in paths:
        try:
            st = os.stat(path)
        except (OSError, ValueError):  # gone, or a name that is not a path
            continue
        if st.st_ino:
            found[st.st_dev, st.st_ino] = None
    return tuple(found)


def average_frames_parallel(
    file_path: str,
    dataset_name: str = "/entry/data/data",
    start_frame: int = 0,
    num_frames: int | None = -1,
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
        np.ndarray: 2-D ``float64`` mean image.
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
            return total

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

    return cast(np.ndarray, sum(results)) / num_frames
