# Standard library imports
import contextlib
import inspect
import multiprocessing
import os
import stat
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from shutil import copyfileobj

# Third-party imports
import numpy as np
import pyqtgraph as pg

# sklearn is imported lazily inside functions to avoid eager loading
from tqdm import tqdm, trange

# Qt imports via compatibility layer
from xpcsviewer.gui.qt_compat import QObject, QtCore, Slot
from xpcsviewer.utils.logging_config import get_logger
from xpcsviewer.utils.process_pool import create_pool, worker_count

# Local imports
from ..fileIO.aps_8idi import key as hdf_key
from ..fileIO.hdf_reader import evict_file, put
from ..fileIO.hdf_reader_enhanced import evict_cached_file
from ..helper.listmodel import ListDataModel
from ..utils.export_guard import ExportGuard
from ..xpcs_file import MemoryMonitor
from ..xpcs_file import XpcsFile as XF
from .average_checks import (
    accept_coords,
    assert_destinations_local,
    check_baseline,
    check_output_not_input,
    coords_of,
    fresh_file_mode,
    g2_partial_problem,
    note_rejection,
    resolve_entry,
)

logger = get_logger(__name__)

# GUI parallel route: files per batch, capped whatever the job size
_BATCH_FILES = 4
# jobs submitted but not yet merged, per worker; a job is one batch (GUI) or one
# file (do_average). Bounds memory on long jobs
_WINDOW_PER_WORKER = 2
# O_NONBLOCK (POSIX) lets a FIFO template be refused instead of blocking the open
_TEMPLATE_FLAGS = (
    os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
)


def _canonical_fields(fields: Iterable[str]) -> list[str]:
    """The datasets a request averages.

    IP and IF are channels of the NeXus ``G2`` dataset. Averaging it also
    averages ``g2``/``g2_err``: the output is a copy of one input, which would
    otherwise keep that input's curves beside the averaged ``G2``.
    """
    names = ["G2" if f in ("IP", "IF") else f for f in fields]
    if "G2" in names:
        names += ["g2", "g2_err"]
    return list(dict.fromkeys(names))


class WorkerSignal(QObject):
    progress = QtCore.Signal(tuple)
    values = QtCore.Signal(tuple)
    status = QtCore.Signal(tuple)
    finished = QtCore.Signal()
    ended = QtCore.Signal(object)  # jid; once on every exit of run()


class AverageToolbox(QtCore.QRunnable):
    """Thread-pool runnable for averaging multiple XPCS datasets.

    Manages a file list, baseline filtering, and progress signalling
    via Qt signals. Designed to run in a ``QThreadPool`` to keep the
    GUI responsive during long averaging operations.

    Args:
        work_dir: Directory containing the HDF5 files.
        flist: List of filenames to average.
        jid: Optional job identifier for tracking.
    """

    def __init__(self, work_dir=None, flist=None, jid=None) -> None:
        if flist is None:
            flist = ["hello"]
        super().__init__()
        self.file_list = flist.copy()
        self.model = ListDataModel(self.file_list)

        self.work_dir = work_dir
        self.signals = WorkerSignal()
        from typing import Any

        self.kwargs: dict[str, Any] = {}
        if jid is None:
            self.jid = uuid.uuid4()
        else:
            self.jid = jid
        self.submit_time = time.strftime("%H:%M:%S")
        self.stime = self.submit_time
        self.etime = "--:--:--"
        self.status = "wait"
        self.baseline = np.zeros(max(len(self.model), 10), dtype=np.float32)
        self.ptr = 0
        self.short_name = self.generate_avg_fname()
        self.eta = "..."
        self.size = len(self.model)
        self._progress = "0%"
        # axis to show the baseline;
        self.ax = None

        self.is_killed = threading.Event()
        # kill() and the final rename take it in turn: once kill() has returned,
        # the output was either already published or never will be
        self._commit_lock = threading.Lock()
        self._committed = False
        self.destination: str | None = None  # resolve_entry(save_path), at setup()
        self._save_path = None  # save_path as given to setup(), either spelling
        self.n_accepted = 0
        self.rejected: dict[str, str] = {}  # file name -> why it was left out
        # per input: its resolved operand, or the failed outcome when it has none
        self._inputs: list = []
        # the reference (first accepted) file: path, coords, signature; template
        self._ref: dict = {}

    def kill(self):
        with self._commit_lock:
            self.is_killed.set()

    def _commit(self, publish: Callable[[], None]) -> bool:
        """Run ``publish`` unless the job was killed; ``True`` when it ran."""
        with self._commit_lock:
            if self.is_killed.is_set():
                return False
            publish()
            return True

    def __str__(self) -> str:
        return str(self.jid)

    def generate_avg_fname(self):
        if len(self.model) == 0:
            return None
        fname = self.model[0]
        end = fname.rfind("_")
        if end == -1:
            end = len(fname)
        new_fname = "Avg" + fname[slice(0, end)]
        # if new_fname[-3:] not in ['.h5', 'hdf']:
        #     new_fname += '.hdf'
        return new_fname

    @Slot()
    def run(self):
        try:
            self.do_average(*self.args, **self.kwargs)
        except Exception:
            logger.exception(f"average job {self.jid} failed")
            # a published output outranks a later kill or failure
            if self._committed:
                self.status = "finished"
            elif self.is_killed.is_set():
                self.status = "killed"
            else:
                self.status = "failed"
            self.etime = time.strftime("%H:%M:%S")
            self.signals.finished.emit()
        finally:
            self.signals.ended.emit(self.jid)

    def setup(self, *args, **kwargs):
        """Store the job's arguments; resolve its destination (may raise OSError)."""
        # save_path may be positional or keyword; a bad call raises TypeError here
        bound = inspect.signature(self.do_average).bind_partial(*args, **kwargs)
        save_path = bound.arguments.get("save_path")
        self.destination = None if save_path is None else resolve_entry(save_path)
        self.args = args
        self.kwargs = kwargs
        self._save_path = save_path

    def do_average(
        self,
        chunk_size=256,
        save_path=None,
        avg_window=3,
        avg_qindex=0,
        avg_blmin=0.95,
        avg_blmax=1.05,
        fields=None,
        num_workers: int | None = None,
    ):
        """``num_workers`` caps the reader threads (1: no pool; None: automatic)."""
        if fields is None:
            fields = ["saxs_2d"]
        fields = _canonical_fields(fields)
        if self.is_killed.is_set():
            # killed while still queued: never open a file
            self.status = "killed"
            return
        if self.destination is None or save_path != self._save_path:
            self.destination = resolve_entry(save_path)  # called without setup()
        given, save_path = save_path, self.destination
        input_paths = [
            os.path.join(self.work_dir, self.model[i]) for i in range(len(self.model))
        ]
        self._inputs, guarded = _guard_inputs(self.model, input_paths, save_path)
        self.stime = time.strftime("%H:%M:%S")
        self.status = "running"
        self.n_accepted = 0
        self.rejected.clear()
        self._ref = {}
        logger.info("average job %s starts", self.jid)
        tot_num = len(self.model)
        steps = (tot_num + chunk_size - 1) // chunk_size
        mask = np.zeros(tot_num, dtype=np.int64)

        validate_g2_baseline = partial(
            check_baseline,
            avg_window=avg_window,
            avg_blmin=avg_blmin,
            avg_blmax=avg_blmax,
        )

        result = {}
        for key in fields:
            result[key] = None

        t0 = time.perf_counter()

        # Monitor memory before starting
        initial_memory_mb, _ = MemoryMonitor.get_memory_usage()
        logger.info(
            f"Starting average with {tot_num} files, initial memory: {initial_memory_mb:.1f}MB"
        )

        # Try parallel processing if we have enough files and cores
        n_workers = min(multiprocessing.cpu_count(), max(1, tot_num // 4))
        if num_workers is not None:
            n_workers = min(n_workers, num_workers)
        use_parallel = tot_num >= 8 and n_workers > 1

        # Check memory pressure - disable parallel processing if memory is tight
        if MemoryMonitor.is_memory_pressure_high(0.7):
            use_parallel = False
            logger.warning(
                "High memory pressure detected, forcing sequential processing"
            )

        if use_parallel:
            logger.info(f"Using parallel processing with {n_workers} workers")
            self._process_files_parallel(
                tot_num,
                fields,
                validate_g2_baseline,
                avg_qindex,
                result,
                mask,
                t0,
                num_workers,
            )
        else:
            logger.info("Using sequential processing")
            self._process_files_sequential(
                tot_num,
                chunk_size,
                steps,
                fields,
                validate_g2_baseline,
                avg_qindex,
                result,
                mask,
                t0,
                (avg_blmin, avg_blmax),
            )

        if self.is_killed.is_set():
            # a kill can arrive after the last file was merged, before the status was set
            self.status = "killed"
            return
        if np.sum(mask) == 0:
            logger.info("no dataset is valid; check the baseline criteria.")
            self._finish(0)
            return
        for key in fields:
            if key == "saxs_1d":
                # only keep the Iq component, put method doesn't accept dict
                result["saxs_1d"] = result["saxs_1d"] / np.sum(mask)
            elif key == "g2_err":
                result[key] = _error_of_mean(result[key], np.sum(mask))
            else:
                result[key] /= np.sum(mask)
            if key == "saxs_2d":
                # saxs_2d needs to be (1, height, width)
                saxs_2d = result[key]
                if saxs_2d.ndim == 2:
                    saxs_2d = np.expand_dims(saxs_2d, axis=0)
                result[key] = saxs_2d
        if "g2" in fields:
            _finish_partials(result, self._ref, np.sum(mask))

        logger.info(
            "the valid dataset number is %d / %d", int(np.sum(mask)), int(tot_num)
        )

        # Report final memory usage and peak memory reduction
        final_memory_mb, _ = MemoryMonitor.get_memory_usage()
        memory_delta = final_memory_mb - initial_memory_mb
        logger.info(
            f"Memory usage during averaging: {memory_delta:+.1f}MB "
            f"(final: {final_memory_mb:.1f}MB)"
        )

        logger.info(f"create file: {save_path}")
        if not _write_average(
            self._ref["path"],
            save_path,
            result,
            input_paths=guarded,
            publish_gate=self._commit,
            template_signature=self._ref.get("signature"),
        ):
            logger.info("average job %s killed before publishing", self.jid)
            self.status = "killed"
            return
        # published: from here on the job is "finished" whatever happens
        self._committed = True
        self.n_accepted = int(np.sum(mask))
        # the output as the user named it (the writer evicted the resolved path)
        _evict((given,))

        # Final cleanup to release memory
        del result
        self._ref = {}  # the reference's coordinates are no longer needed
        _final_cleanup("average_toolbox_final_cleanup")

        self._finish(self.n_accepted)
        return  # Return None since we deleted result to save memory

    def _finish(self, n_accepted: int) -> None:
        """Publish completion; count and end time precede the status flip."""
        self.n_accepted = n_accepted
        self.etime = time.strftime("%H:%M:%S")
        self.status = "finished"
        self.signals.status.emit((self.jid, self.status))
        QtCore.QMetaObject.invokeMethod(
            self.model, "layoutChanged", QtCore.Qt.ConnectionType.QueuedConnection
        )
        self.signals.progress.emit((self.jid, 100))
        self.signals.finished.emit()
        logger.info("average job %s finished", self.jid)

    def _process_files_sequential(
        self,
        tot_num,
        chunk_size,
        steps,
        fields,
        validate_g2_baseline,
        avg_qindex,
        result,
        mask,
        t0,
        baseline_window,
    ):
        """Sequential file processing (original implementation)"""
        prev_percentage = 0

        for n in range(steps):
            beg = chunk_size * (n + 0)
            end = chunk_size * (n + 1)
            end = min(tot_num, end)

            for m in range(beg, end):
                if self.is_killed.is_set():
                    logger.info("the averaging instance has been killed.")
                    self._progress = "killed"
                    self.status = "killed"
                    return

                curr_percentage = int((m + 1) * 100 / tot_num)
                if curr_percentage >= prev_percentage:
                    prev_percentage = curr_percentage
                    dt = (time.perf_counter() - t0) / (m + 1)
                    eta = dt * (tot_num - m - 1)
                    self.eta = eta
                    self._progress = f"{curr_percentage}%"

                fname = self.model[m]
                outcome = self._read(m, fields, validate_g2_baseline, avg_qindex)
                val = outcome.baseline
                if outcome.status != "failed":
                    self.baseline[self.ptr] = val
                    self.ptr += 1
                if outcome.status == "rejected" and (outcome.reason or "").startswith(
                    "baseline"
                ):
                    blmin, blmax = baseline_window
                    logger.warning(
                        f"file {fname} skipped: g2 baseline {val:.4f} "
                        f"is outside [{blmin}, {blmax}]"
                    )
                if self._merge(result, fields, m, outcome):
                    mask[m] = 1
                del outcome

                # Periodic memory cleanup every 10 files (gen0 only for speed)
                if m % 10 == 0:
                    try:
                        from ..threading.cleanup_optimized import smart_gc_collect

                        smart_gc_collect("average_toolbox_periodic_cleanup")
                    except ImportError:
                        import gc

                        gc.collect(0)
                    current_memory_mb, _ = MemoryMonitor.get_memory_usage()

                    # If memory pressure is too high, trigger more aggressive cleanup
                    if MemoryMonitor.is_memory_pressure_high(0.85):
                        logger.warning(
                            f"Memory pressure high during averaging (file {m + 1}/{tot_num}), "
                            f"current memory: {current_memory_mb:.1f}MB"
                        )
                        # Force more frequent garbage collection
                        try:
                            from ..threading.cleanup_optimized import smart_gc_collect

                            smart_gc_collect("average_toolbox_memory_pressure")
                        except ImportError:
                            import gc

                            gc.collect()

                self.signals.values.emit((self.jid, val))

    def _process_files_parallel(
        self,
        tot_num,
        fields,
        validate_g2_baseline,
        avg_qindex,
        result,
        mask,
        t0,
        num_workers=None,
    ):
        """Parallel file processing using ThreadPoolExecutor.

        Workers read; the calling thread merges in input order (so the first
        accepted file in the list, not thread timing, is the reference). At most
        ``window`` files are read but not yet merged.
        """
        # capped, so a long job does not grow its batches (and the window)
        batch_size = max(
            1, min(_BATCH_FILES, tot_num // (multiprocessing.cpu_count() * 2))
        )
        batches = [
            list(range(i, min(i + batch_size, tot_num)))
            for i in range(0, tot_num, batch_size)
        ]
        # Cap at 4 workers: h5py holds the GIL during reads so extra threads
        # add context-switch overhead rather than I/O concurrency.
        n_workers = min(len(batches), 4, num_workers or 4)
        window = _WINDOW_PER_WORKER * n_workers * batch_size
        progress = {"files": 0, "percent": 0}

        def consume(batch_indices, future):
            try:
                outcomes = future.result()
            except MemoryError:
                raise
            except Exception as e:
                logger.error(f"Batch processing failed: {e}")
                outcomes = None
            if self.is_killed.is_set():
                logger.info("the averaging instance has been killed.")
                self._progress = "killed"
                self.status = "killed"
                return False
            if outcomes is None:
                # mark the files invalid at their own index; the job goes on
                for m in batch_indices:
                    self.baseline[m] = 0
                    note_rejection(self.rejected, self.model[m], "batch failed")
                    self.signals.values.emit((self.jid, 0))
            else:
                for m, outcome in zip(batch_indices, outcomes, strict=True):
                    self.baseline[m] = outcome.baseline
                    if self._merge(result, fields, m, outcome):
                        mask[m] = 1
                    self.signals.values.emit((self.jid, outcome.baseline))
            del outcomes

            progress["files"] += len(batch_indices)
            curr_percentage = int(progress["files"] * 100 / tot_num)
            if curr_percentage >= progress["percent"]:
                progress["percent"] = curr_percentage
                dt = (time.perf_counter() - t0) / progress["files"]
                self.eta = dt * (tot_num - progress["files"])
                self._progress = f"{curr_percentage}%"
            return True

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            try:
                _consume_in_order(
                    lambda batch_indices: executor.submit(
                        self._process_batch,
                        batch_indices,
                        fields,
                        validate_g2_baseline,
                        avg_qindex,
                    ),
                    ((batch, len(batch)) for batch in batches),
                    consume,
                    window,
                )
            except BaseException:  # the job is failing: do not read the rest
                executor.shutdown(cancel_futures=True)
                raise

        # files are merged in order; after a kill the rest are unread, not plotted
        self.ptr = progress["files"]

    def _process_batch(self, batch_indices, fields, validate_g2_baseline, avg_qindex):
        """Read a batch of files: one ``_FileOutcome`` per index, in order
        (fewer if killed)."""
        outcomes = []
        for m in batch_indices:
            # check the kill flag once per file so a long batch can be interrupted
            if self.is_killed.is_set():
                break
            outcomes.append(self._read(m, fields, validate_g2_baseline, avg_qindex))
        return outcomes

    def _read(self, m, fields, validate_g2_baseline, avg_qindex):
        """Input ``m``'s outcome: its preset failure, else the file read."""
        operand = self._inputs[m]
        if isinstance(operand, _FileOutcome):
            return operand
        return _read_input(
            self.model[m], operand, fields, validate_g2_baseline, avg_qindex
        )

    def _merge(self, result, fields, m, outcome) -> bool:
        """``_merge_outcome`` of input ``m`` into this job's sums."""
        return _merge_outcome(
            result,
            self._ref,
            fields,
            self.model[m],
            self._inputs[m],
            outcome,
            self.rejected,
            _float64_copy,
        )

    def initialize_plot(self, hdl):
        hdl.clear()
        t = hdl.addPlot()
        t.setLabel("bottom", "Dataset Index")
        t.setLabel("left", "g2 baseline")
        self.ax = t.plot(symbol="o")
        if "avg_blmin" in self.kwargs:
            dn = pg.InfiniteLine(
                pos=self.kwargs["avg_blmin"], angle=0, pen=pg.mkPen("r")
            )
            t.addItem(dn)
        if "avg_blmax" in self.kwargs:
            up = pg.InfiniteLine(
                pos=self.kwargs["avg_blmax"], angle=0, pen=pg.mkPen("r")
            )
            # t.addItem(pg.FillBetweenItem(dn, up))
            t.addItem(up)
        t.setMouseEnabled(x=False, y=False)

    def update_plot(self):
        if self.ax is not None:
            self.ax.setData(self.baseline[: self.ptr])
            return

    def get_pg_tree(self):
        data = {}
        for key, val in self.kwargs.items():
            if isinstance(val, np.ndarray):
                if val.size > 4096:
                    data[key] = "data size is too large"
                # suqeeze one-element array
                if val.size == 1:
                    data[key] = float(val)
            else:
                data[key] = val

        # additional keys to describe the worker
        add_keys = ["submit_time", "etime", "status", "baseline", "ptr", "eta", "size"]

        for key in add_keys:
            data[key] = self.__dict__[key]
        data["rejected"] = dict(self.rejected)  # copy: the worker thread writes it

        if self.size > 20:
            data["first_10_datasets"] = self.model[0:10]
            data["last_10_datasets"] = self.model[-10:]
        else:
            data["input_datasets"] = self.model[:]

        tree = pg.DataTreeWidget(data=data)
        tree.setWindowTitle(f"Job_{self.jid}_{self.model[0]}")
        tree.resize(600, 800)
        return tree


def _write_average(
    template_path,
    save_path,
    result,
    input_paths=(),
    publish_gate=None,
    *,
    template_signature=None,
) -> bool:
    """Write the averaged result to ``save_path``, or leave ``save_path`` untouched.

    The result is written into a temporary sibling (same directory, so the final
    rename stays on one file system) and moved over ``save_path`` only on success.
    The sibling is created ``0o600`` before the template is copied into it, and
    every key ``put`` will write is checked to stay inside it (no write through an
    external link of the template). The published file keeps an existing
    output's permissions, else gets those of a freshly created file.
    ``save_path`` must not be one of ``input_paths``: that is checked before
    staging and again in ``publish()``, right before the rename.

    ``publish_gate(publish)``, when given, must either run ``publish`` itself and
    return ``True``, or not run it and return ``False`` (publish refused). Returns
    ``True`` once the output is published, ``False`` when the gate refused (the
    staged file is removed, nothing is evicted). A gate returning ``True``
    without having published raises ``RuntimeError``.

    Staging and the rename use one operand, ``resolve_entry(save_path)``: a
    missing parent raises before anything is written. Cache eviction covers
    ``save_path``, that operand and its realpath.

    The template is opened once and must be a regular file. With
    ``template_signature`` (``(st_dev, st_ino, st_size, st_mtime_ns)`` recorded
    when the reference was read), the open descriptor must still match it before
    and after the copy, else the write fails: the template would not be the
    file whose coordinates were accepted.
    """
    destination = resolve_entry(save_path)
    check_output_not_input(destination, input_paths)
    ExportGuard(input_paths).claim(destination)
    tmp_path = f"{destination}.{uuid.uuid4().hex}.tmp"
    staged = published = False

    def publish() -> None:
        nonlocal published
        # The mode follows a final symlink (the file the user sees at that
        # path), while os.replace replaces the link itself.
        try:
            mode = stat.S_IMODE(os.stat(destination).st_mode)
        except FileNotFoundError:
            mode = fresh_file_mode(os.path.dirname(destination))
        os.chmod(tmp_path, mode)
        # last, so nothing can repoint the output at an input before the rename
        check_output_not_input(destination, input_paths)
        ExportGuard(input_paths).claim(destination)  # the package's write gate
        try:
            os.replace(tmp_path, destination)
        except PermissionError:
            # Windows, target open: the one eviction under the commit lock
            _evict((save_path, destination, os.path.realpath(destination)))
            check_output_not_input(destination, input_paths)
            os.replace(tmp_path, destination)
        published = True

    try:
        src_fd = os.open(template_path, _TEMPLATE_FLAGS)
        # S_ISREG before fdopen: fdopen refuses a directory before any check
        with _own_fd(src_fd, "rb", template_path, template_signature) as src:
            # O_EXCL at 0600 before the first byte: never readable by others
            fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            staged = True
            with _own_fd(fd, "wb") as dst:
                copyfileobj(src, dst, 1 << 20)
            _check_template(src.fileno(), template_path, template_signature)
        assert_destinations_local(tmp_path, [hdf_key["nexus"][k] for k in result])
        put(tmp_path, result, ftype="nexus", mode="alias")
        if publish_gate is None:
            publish()
        elif publish_gate(publish) and not published:
            raise RuntimeError("publish_gate returned True without running publish")
    finally:
        if staged and not published:
            # the output's mode was copied: Windows cannot unlink a read-only file
            with contextlib.suppress(OSError):
                os.chmod(tmp_path, 0o600)
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
    if not published:
        return False
    _evict((save_path, destination, os.path.realpath(destination)))
    return True


def _evict(paths) -> None:
    """Drop pooled handles and cached reads of a replaced output, best effort.

    Readers may still hold the replaced file open or cached; the write itself
    succeeded, so a failure here is only logged.
    """
    for path in dict.fromkeys(paths):
        try:
            evict_file(path)
            evict_cached_file(path)
        except Exception:
            logger.warning("could not drop cached reads of %s", path, exc_info=True)


def _final_cleanup(tag) -> None:
    """Collect garbage and log memory; best effort, the output is published."""
    try:
        try:
            from ..threading.cleanup_optimized import smart_gc_collect

            smart_gc_collect(tag)
        except ImportError:
            import gc

            gc.collect()

        memory_mb, _ = MemoryMonitor.get_memory_usage()
        logger.info(f"Memory after cleanup: {memory_mb:.1f}MB")
    except Exception:
        logger.warning("cleanup after averaging failed", exc_info=True)


def _identity(st) -> tuple:
    """What identifies one version of a file: device, inode, size, mtime."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _check_template(fd, template_path, signature) -> None:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"template {template_path} is not a regular file")
    if signature is not None and _identity(st) != tuple(signature):
        raise RuntimeError(f"reference file changed during averaging: {template_path}")


def _own_fd(fd, mode, template_path=None, signature=None):
    """Return a file object owning ``fd``; on any failure ``fd`` is closed.

    With ``template_path``, the descriptor is first checked by
    ``_check_template`` (regular file, identity).
    """
    try:
        if template_path is not None:
            _check_template(fd, template_path, signature)
        return os.fdopen(fd, mode)
    except BaseException:
        os.close(fd)
        raise


@dataclass(frozen=True)
class _FileOutcome:
    """One file's read result (picklable: it crosses the process pool).

    ``status`` is ``"accepted"`` (``data`` holds the fields to sum, ``coords``
    the coordinates they depend on, ``signature`` the file's identity while it
    was read), ``"rejected"`` or ``"failed"`` (``reason`` says why).
    """

    status: str
    baseline: float
    scale: float = 1.0
    data: dict | None = None
    reason: str | None = None
    coords: dict | None = None
    signature: tuple | None = None
    partials: tuple | None = None  # as _read_partials returns it


def _resolve_inputs(names, paths) -> list:
    """Each input's operand (``resolve_entry``), or its ``failed`` outcome.

    A name that cannot be resolved fails alone; the job goes on without it.
    """
    inputs: list = []
    for name, path in zip(names, paths, strict=True):
        try:
            inputs.append(resolve_entry(path))
        except OSError as e:
            logger.error(f"file {name} failed processing: {e}")
            inputs.append(_FileOutcome("failed", 0.0, reason=f"cannot resolve: {e}"))
    return inputs


def _guard_inputs(names, paths, save_path) -> tuple[list, list]:
    """Resolve the inputs and refuse an output that is one of them.

    Returns ``(inputs, guarded)``: ``_resolve_inputs``' list, and the paths the
    writer must check the output against (the names as given, so their abspath
    and current resolution, and the operands actually read).
    """
    inputs = _resolve_inputs(names, paths)
    guarded = [*paths, *(p for p in inputs if isinstance(p, str))]
    check_output_not_input(save_path, guarded)
    return inputs, guarded


def _read_input(name, operand, fields, check, avg_qindex, standalone=False):
    """Read one input into a ``_FileOutcome``; only ``MemoryError`` is raised.

    ``operand`` must be a regular file (a FIFO would block the HDF5 open). Its
    identity is taken before and after the read; a file that changed meanwhile
    is rejected. ``standalone`` weights ``saxs_1d`` by the file's absolute
    cross-section scale and keeps the XpcsFile cache (the module-level route).
    """
    try:
        st = os.stat(operand)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"{operand} is not a regular file")
        xf = XF(operand, fields=fields)
        flag, val, why = check(xf.g2, avg_qindex)
        if flag:
            data = {}
            for key in fields:
                if key != "saxs_1d":
                    value = getattr(xf, key)
                else:
                    value = getattr(xf, "saxs_1d")["data_raw"]
                # reads a lazy array now, so the identity re-check below covers it
                data[key] = np.asarray(value)
            partials = _read_partials(xf, name) if "g2" in fields else None
            scale = 1.0
            if standalone and "saxs_1d" in fields:
                if xf.abs_cross_section_scale is not None:
                    scale = xf.abs_cross_section_scale
                data["saxs_1d"] = data["saxs_1d"] * scale
            outcome = _FileOutcome(
                "accepted",
                val,
                scale,
                data,
                coords=coords_of(xf, fields),
                signature=_identity(st),
                partials=partials,
            )
        else:
            outcome = _FileOutcome("rejected", val, reason=why)
        if not standalone:
            xf.clear_cache()  # release the XpcsFile's memory right away
        del xf
        if _identity(os.stat(operand)) != _identity(st):
            return _FileOutcome("rejected", val, reason="changed while being read")
        return outcome
    except MemoryError:
        raise  # not the file's fault: the job fails and publishes nothing
    except Exception as e:
        logger.exception(f"file {name} failed processing: {e}")
        return _FileOutcome("failed", 0.0, reason=str(e))


def _float64_copy(data):
    # GUI routes: float64, so an integer first file cannot truncate later sums
    return np.array(data, dtype=np.float64)


def _owned_copy(data):
    # standalone: owned (never aliases an input) and in the first file's dtype
    return np.array(data, copy=True)


def _candidates(result, fields, data, first):
    """Every field's completed sum, on copies: ``(None, sums)`` or ``(why, None)``.

    The live accumulators in ``result`` are not touched. Non-numeric data and
    shape mismatches are refused before anything is added. Only data errors are
    a reason to leave a file out; any other error propagates and fails the job.
    """
    key = None
    try:
        values = {key: np.asarray(data[key]) for key in fields}
        for key, value in values.items():
            if value.dtype.kind not in "biufc":
                return f"{key} is not numeric ({value.dtype})", None
        for key, value in values.items():
            acc = result[key]
            if acc is not None and acc.shape != value.shape:
                return f"{key} shape {value.shape} does not match {acc.shape}", None
        sums = {}
        for key, value in values.items():
            if key == "g2_err":  # errors add in quadrature, see _error_of_mean
                value = np.square(value, dtype=np.float64)
            if result[key] is None:
                sums[key] = first(value)
            else:
                sums[key] = result[key].copy()
                sums[key] += value  # the same in-place addition as before
        return None, sums
    except (TypeError, ValueError, ArithmeticError) as e:
        return f"{key} could not be added: {e}", None


def _error_of_mean(sum_of_squares, n):
    """Sigma of a mean of ``n`` independent values: sqrt(sum sigma_i^2) / n."""
    return np.sqrt(sum_of_squares) / n


def _read_partials(xf, name):
    """(g2_partial, g2_partial_err, labels) of one input.

    None if it has no curves, () if it has some that cannot be used. Optional data:
    what cannot be used leaves the file in the main average.
    """
    try:
        values = getattr(xf, "g2_partial", None)
        if values is None:  # errors of unreadable curves fail too, blaming them
            return None
        errors = getattr(xf, "g2_partial_err", None)
        labels = getattr(xf, "g2_partial_labels", None)
        why = g2_partial_problem(values, errors, labels, np.shape(xf.g2))
        if why is None and errors is None:
            why = "no partial errors"
        if why is None:
            values, errors = (np.asarray(p, np.float64) for p in (values, errors))
            return values, errors, labels
    except (TypeError, ValueError) as e:
        why = e
    logger.warning("partial g2 of %s left out: %s", name, why)
    return ()


def _add_partials(ref, partials, name) -> None:
    """Sum the partial g2 curves; None for good once one file cannot join."""
    if "partials" not in ref:  # first accepted file, the output's template
        ref["partials_name"] = name
        ref["partials_unsaid"] = partials is None  # no curves: nothing logged yet
        ref["partials"] = (
            [partials[0].copy(), np.square(partials[1]), partials[2]]
            if partials
            else None
        )
        return
    total = ref["partials"]
    # already left out: only a first file without curves is still to be reported
    if total is None and (partials is None or not ref.pop("partials_unsaid", False)):
        return
    if (
        total is None
        or not partials
        or any(p.shape != t.shape for p, t in zip(partials[:2], total[:2], strict=True))
    ):
        logger.warning("partial g2 is not in every input; leaving it out")
        ref["partials"] = None
        return
    first, labels = total[2], partials[2]
    if first is None or labels is None:
        same = first is labels
    else:
        try:
            same = np.array_equal(labels, first)
        except (TypeError, ValueError):  # e.g. a compound dataset
            same = False
    if not same:
        logger.warning(
            "partial g2 left out: segment labels differ between %s and %s",
            ref["partials_name"],
            name,
        )
        ref["partials"] = None
        return
    total[0] += partials[0]
    total[1] += np.square(partials[1])


def _finish_partials(result, ref, n) -> None:
    """Add the averaged partial g2 to ``result``.

    The output starts as a copy of one input, so a None entry removes that
    input's own data rather than let it pass for the average's.
    """
    total = ref.get("partials")
    for key in ("g2_partial", "g2_partial_err", "g2_partial_labels"):
        result[key] = result[f"{key}_segments"] = None
    if total is None:
        return
    result["g2_partial"] = total[0] / n
    result["g2_partial_err"] = _error_of_mean(total[1], n)
    if total[2] is None:
        logger.warning(
            "partial g2 averaged by segment position: inputs carry no labels"
        )
    else:
        result["g2_partial_labels"] = total[2]


def _merge_outcome(result, ref, fields, name, operand, outcome, rejected, first):
    """Fold one file into ``result`` all-or-nothing; ``True`` when it was accepted.

    Candidate sums are prepared on copies, then the coordinates are checked
    against the reference (the first accepted file sets it); only when every
    check passed are the sums swapped in. Otherwise ``result`` and ``ref`` are
    unchanged and the reason is recorded in ``rejected``.
    """
    why = outcome.reason or outcome.status
    if outcome.status == "accepted":
        why, sums = _candidates(result, fields, outcome.data, first)
        if why is None:
            why = accept_coords(ref, operand, outcome.coords)
        if why is None:
            ref.setdefault("signature", outcome.signature)
            result.update(sums)
            if "g2" in fields:
                _add_partials(ref, outcome.partials, name)
            return True
    note_rejection(rejected, name, why)
    return False


def _consume_in_order(submit, jobs, consume, window):
    """Run ``jobs`` and hand each future to ``consume`` in input order.

    ``jobs`` yields ``(job, n_files)``; ``submit(job)`` returns a future;
    ``consume(job, future)`` returns ``False`` to stop. At most ``window`` files
    are submitted but not yet consumed: a job is admitted only after the head
    was consumed, never on completion, so finished results cannot pile up.
    """
    pending: deque = deque()
    in_flight = 0
    for job, n_files in jobs:
        while pending and in_flight + n_files > window:
            in_flight -= pending[0][2]
            head_job, head, _ = pending.popleft()
            if not consume(head_job, head):
                return
            del head
        pending.append((job, submit(job), n_files))
        in_flight += n_files
    while pending:
        head_job, head, _ = pending.popleft()
        if not consume(head_job, head):
            return
        del head


def _done(outcome) -> Future:
    future: Future = Future()
    future.set_result(outcome)
    return future


def _process_file_for_average(args):
    """Read one file for the module-level ``do_average`` (runs in the pool)."""
    fname, operand, fields, avg_window, avg_qindex, avg_blmin, avg_blmax = args
    check = partial(
        check_baseline, avg_window=avg_window, avg_blmin=avg_blmin, avg_blmax=avg_blmax
    )
    return _read_input(fname, operand, fields, check, avg_qindex, standalone=True)


def do_average(
    flist,
    work_dir=None,
    save_path=None,
    avg_window=3,
    avg_qindex=0,
    avg_blmin=0.95,
    avg_blmax=1.05,
    fields=None,
    n_jobs=None,
    rejected=None,
):
    """Average multiple XPCS datasets with baseline filtering.

    Reads each file in *flist*, evaluates a baseline metric at the
    given Q-index, and includes the file in the average only when
    its baseline falls within ``[avg_blmin, avg_blmax]``. Uses
    parallel processing for large file lists.

    Args:
        flist: List of HDF5 filenames to average.
        work_dir: Directory containing the files. Defaults to ``"./"``
        save_path: Output file path. Defaults to ``"AVG" + flist[0]``.
        avg_window: Smoothing window size for baseline evaluation.
        avg_qindex: Q-bin index used for baseline computation.
        avg_blmin: Minimum acceptable baseline value for inclusion.
        avg_blmax: Maximum acceptable baseline value for inclusion.
        fields: List of HDF5 field keys to average. Defaults to
            ``["saxs_2d", "saxs_1d", "g2", "g2_err"]``.
        n_jobs: Number of parallel workers. Defaults to
            ``worker_count(len(flist))``: physical cores and available memory.
        rejected: Optional dict filled with ``{file name: reason}`` for every
            file left out of the average.

    Returns:
        numpy.ndarray | None: Per-file baseline values as a 1-D array,
        or ``None`` if no valid datasets pass the baseline filter.
    """
    if fields is None:
        fields = ["saxs_2d", "saxs_1d", "g2", "g2_err"]
    fields = _canonical_fields(fields)
    if work_dir is None:
        work_dir = "./"

    tot_num = len(flist)
    if save_path is None and tot_num:
        save_path = "AVG" + os.path.basename(flist[0])
    input_paths = [os.path.join(work_dir, name) for name in flist]
    inputs, guarded = _guard_inputs(flist, input_paths, save_path)

    # Monitor memory before starting
    initial_memory_mb, _ = MemoryMonitor.get_memory_usage()
    logger.info(
        f"Starting standalone average with {tot_num} files, initial memory: {initial_memory_mb:.1f}MB"
    )

    abs_cs_scale_tot = 0.0
    baseline = np.zeros(tot_num, dtype=np.float32)
    mask = np.zeros(tot_num, dtype=np.int64)
    left_out: dict[str, str] = {}  # what note_rejection records
    ref: dict = {}  # the reference (first accepted) file, the output's template

    result = {}
    for key in fields:
        result[key] = None

    def merge(m, outcome):
        nonlocal abs_cs_scale_tot
        baseline[m] = outcome.baseline
        if _merge_outcome(
            result, ref, fields, flist[m], inputs[m], outcome, left_out, _owned_copy
        ):
            mask[m] = 1
            if "saxs_1d" in fields:
                abs_cs_scale_tot += outcome.scale

    def args_for(m):
        return (
            flist[m],
            inputs[m],
            fields,
            avg_window,
            avg_qindex,
            avg_blmin,
            avg_blmax,
        )

    def read(m):
        if isinstance(inputs[m], _FileOutcome):
            return inputs[m]
        return _process_file_for_average(args_for(m))

    # Determine number of workers
    if n_jobs is None:
        n_jobs = worker_count(tot_num)

    # Use parallel processing for large datasets
    if tot_num >= 4 and n_jobs > 1:
        logger.info(f"Using parallel processing with {n_jobs} workers")
        merging = False

        try:
            with (
                create_pool(n_jobs) as executor,
                tqdm(total=tot_num, desc="Processing files") as bar,
            ):

                def submit(m):
                    if isinstance(inputs[m], _FileOutcome):
                        return _done(inputs[m])
                    return executor.submit(_process_file_for_average, args_for(m))

                def consume(m, future):
                    nonlocal merging
                    outcome = future.result()
                    merging = True
                    merge(m, outcome)
                    merging = False
                    bar.update(1)
                    return True

                _consume_in_order(
                    submit,
                    ((m, 1) for m in range(tot_num)),
                    consume,
                    _WINDOW_PER_WORKER * n_jobs,
                )

        except MemoryError:
            raise  # a serial replay could hide it
        except Exception as e:
            if merging:
                raise  # not a pool failure: a replay could hide it
            logger.warning(f"Parallel processing failed, falling back to serial: {e}")
            # The replay starts from scratch: drop what the pool pass already merged.
            result.update(dict.fromkeys(fields))
            mask[:] = 0
            baseline[:] = 0
            abs_cs_scale_tot = 0.0
            left_out.clear()
            ref.clear()
            for m in trange(tot_num):
                merge(m, read(m))
    else:
        # Sequential processing for small datasets
        logger.info("Using sequential processing")
        for m in trange(tot_num):
            merge(m, read(m))

    if rejected is not None:
        rejected.update(left_out)
    if np.sum(mask) == 0:
        logger.info("no dataset is valid; check the baseline criteria.")
        return None
    n_valid = np.sum(mask)
    for key in fields:
        if key == "saxs_1d":
            # abs_cs_scale_tot can be 0 if every file's scale was 0; fall back to
            # an unweighted mean instead of dividing by zero.
            if abs_cs_scale_tot > 0:
                result["saxs_1d"] /= abs_cs_scale_tot
            else:
                result["saxs_1d"] /= n_valid
        elif key == "g2_err":
            result[key] = _error_of_mean(result[key], n_valid)
        else:
            result[key] /= n_valid

    logger.info("the valid dataset number is %d / %d", int(np.sum(mask)), int(tot_num))

    if "g2" in fields:
        _finish_partials(result, ref, n_valid)

    # Report final memory usage and peak memory reduction
    final_memory_mb, _ = MemoryMonitor.get_memory_usage()
    memory_delta = final_memory_mb - initial_memory_mb
    logger.info(
        f"Memory usage during standalone averaging: {memory_delta:+.1f}MB "
        f"(final: {final_memory_mb:.1f}MB)"
    )

    logger.info(f"create file: {save_path}")
    _write_average(
        ref["path"],
        save_path,
        result,
        input_paths=guarded,
        template_signature=ref.get("signature"),
    )

    # Final cleanup
    result.clear()  # release the averaged arrays (merge still refers to the dict)
    _final_cleanup("average_files_final_cleanup")

    return baseline
