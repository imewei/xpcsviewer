"""A killed or removed job, or one replaced on the same destination, cannot publish."""

import logging
import os
import sys
import threading
import warnings
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest

from xpcsviewer.fileIO.aps_8idi import key as hdf_key
from xpcsviewer.fileIO.hdf_reader import get
from xpcsviewer.gui.qt_compat import QtCore
from xpcsviewer.module import average_toolbox
from xpcsviewer.module.average_checks import resolve_entry
from xpcsviewer.module.average_toolbox import AverageToolbox
from xpcsviewer.viewer_kernel import ViewerKernel
from xpcsviewer.xpcs_viewer import XpcsViewer

posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX mode/symlink semantics"
)

SAXS_2D = hdf_key["nexus"]["saxs_2d"]
TIMEOUT = 10  # seconds; every wait is on an event, never a sleep
DIRECT = QtCore.Qt.ConnectionType.DirectConnection


class _XF:
    """Reads saxs_2d from the real file; every baseline passes."""

    def __init__(self, path, fields=None):
        with h5py.File(path, "r") as f:
            self.saxs_2d = f[SAXS_2D][0]
        self.g2 = np.ones((5, 1))

    def clear_cache(self):
        pass


@pytest.fixture(autouse=True)
def _fake_reader(monkeypatch):
    monkeypatch.setattr(average_toolbox, "XF", _XF)
    monkeypatch.setattr(
        average_toolbox.MemoryMonitor, "is_memory_pressure_high", lambda *a: False
    )


def _inputs(tmp_path, prefix, value, n=2):
    names = [f"{prefix}{i}_0001.h5" for i in range(n)]
    for name in names:
        with h5py.File(tmp_path / name, "w") as f:
            f[SAXS_2D] = np.full((1, 2, 2), float(value))
    return names


def _watch(job):
    """Count ``finished`` and record ``ended`` on the emitting thread."""
    events = {"finished": 0, "ended": []}
    job.signals.finished.connect(
        lambda: events.__setitem__("finished", events["finished"] + 1), DIRECT
    )
    job.signals.ended.connect(events["ended"].append, DIRECT)
    return events


def _job(tmp_path, save_path, prefix="f", value=1.0):
    job = AverageToolbox(str(tmp_path), _inputs(tmp_path, prefix, value))
    job.setup(save_path=str(save_path), fields=["saxs_2d"])
    return job, _watch(job)


def _start(job):
    job.status = "queued"  # as start_avg_job does
    thread = threading.Thread(target=job.run, daemon=True)
    thread.start()
    return thread


def _pause_before_commit(job):
    """Hold ``job`` right before its commit gate until ``go`` is set."""
    at_gate, go = threading.Event(), threading.Event()
    commit = job._commit

    def gate(publish):
        at_gate.set()
        go.wait(TIMEOUT)
        return commit(publish)

    job._commit = gate
    return at_gate, go


def _value(path):
    with h5py.File(path, "r") as f:
        return float(f[SAXS_2D][0, 0, 0])


def _temps(tmp_path):
    return [n for n in os.listdir(tmp_path) if n.endswith(".tmp")]


# ---------------------------------------------------------------------------
# The commit gate: kill() and the rename share one lock.
# ---------------------------------------------------------------------------


def test_kill_after_the_last_file_publishes_nothing(tmp_path, monkeypatch):
    out = tmp_path / "out.h5"
    job, events = _job(tmp_path, out)
    real_put = average_toolbox.put

    def put_then_kill(*args, **kwargs):
        real_put(*args, **kwargs)
        job.kill()

    monkeypatch.setattr(average_toolbox, "put", put_then_kill)

    job.run()

    assert job.status == "killed"
    assert not out.exists()
    assert _temps(tmp_path) == []
    assert events == {"finished": 0, "ended": [job.jid]}


def test_kill_during_put_leaves_sources_and_the_old_output_unchanged(
    tmp_path, monkeypatch
):
    out = tmp_path / "out.h5"
    out.write_bytes(b"previous average")
    job, events = _job(tmp_path, out)
    before = {n: (tmp_path / n).read_bytes() for n in os.listdir(tmp_path)}
    in_put, go = threading.Event(), threading.Event()
    real_put = average_toolbox.put

    def paused_put(*args, **kwargs):
        in_put.set()
        go.wait(TIMEOUT)
        real_put(*args, **kwargs)

    monkeypatch.setattr(average_toolbox, "put", paused_put)
    thread = _start(job)
    assert in_put.wait(TIMEOUT)

    job.kill()
    go.set()
    thread.join(TIMEOUT)

    assert job.status == "killed"
    assert {n: (tmp_path / n).read_bytes() for n in os.listdir(tmp_path)} == before
    assert events == {"finished": 0, "ended": [job.jid]}


def test_kill_first_wins_the_race_and_nothing_is_published(tmp_path):
    out = tmp_path / "out.h5"
    job, events = _job(tmp_path, out)
    at_gate, go = _pause_before_commit(job)
    thread = _start(job)
    assert at_gate.wait(TIMEOUT)

    job.kill()  # returns before the commit takes the lock
    go.set()
    thread.join(TIMEOUT)

    assert job.status == "killed"
    assert not out.exists()
    assert _temps(tmp_path) == []
    assert events == {"finished": 0, "ended": [job.jid]}


class _SpyLock:
    """The job's commit lock; ``contended`` is set when an acquire had to wait."""

    def __init__(self, lock):
        self._lock = lock
        self.contended = threading.Event()

    def __enter__(self):
        if not self._lock.acquire(blocking=False):
            self.contended.set()
            self._lock.acquire()
        return self

    def __exit__(self, *exc):
        self._lock.release()


def test_commit_first_makes_kill_wait_and_the_job_ends_finished(tmp_path, monkeypatch):
    out = tmp_path / "out.h5"
    job, events = _job(tmp_path, out, value=3.0)
    job._commit_lock = spy = _SpyLock(job._commit_lock)
    replacing, release = threading.Event(), threading.Event()
    order = []
    real_replace = os.replace

    def slow_replace(src, dst):
        replacing.set()
        release.wait(TIMEOUT)
        real_replace(src, dst)
        order.append("replaced")

    monkeypatch.setattr(average_toolbox.os, "replace", slow_replace)
    thread = _start(job)
    assert replacing.wait(TIMEOUT)

    def kill():
        job.kill()
        order.append("kill returned")

    killer = threading.Thread(target=kill, daemon=True)
    killer.start()
    assert spy.contended.wait(TIMEOUT)  # kill() is waiting for the commit
    release.set()
    thread.join(TIMEOUT)
    killer.join(TIMEOUT)

    assert order == ["replaced", "kill returned"]
    assert job.status == "finished"
    assert job.n_accepted == 2
    assert _value(out) == 3.0
    assert events == {"finished": 1, "ended": [job.jid]}


def test_failed_cleanup_after_the_commit_still_ends_finished(tmp_path, monkeypatch):
    import xpcsviewer.threading.cleanup_optimized as cleanup

    out = tmp_path / "out.h5"
    job, events = _job(tmp_path, out, value=2.0)
    real_collect = cleanup.smart_gc_collect

    def collect(reason, *args, **kwargs):
        if reason == "average_toolbox_final_cleanup":
            raise RuntimeError("cleanup broke")
        return real_collect(reason, *args, **kwargs)

    monkeypatch.setattr(cleanup, "smart_gc_collect", collect)

    job.run()

    assert job.status == "finished"
    assert job.n_accepted == 2
    assert _value(out) == 2.0
    assert events == {"finished": 1, "ended": [job.jid]}


def test_an_exception_after_the_commit_ends_finished_even_when_killed(
    tmp_path, monkeypatch
):
    out = tmp_path / "out.h5"
    job, events = _job(tmp_path, out, value=2.0)

    def kill_then_raise(self, n_accepted):
        self.kill()
        raise RuntimeError("late failure")

    monkeypatch.setattr(AverageToolbox, "_finish", kill_then_raise)

    job.run()

    assert job.status == "finished"  # committed outranks the kill
    assert _value(out) == 2.0
    assert events == {"finished": 1, "ended": [job.jid]}


def test_a_job_killed_while_queued_ends_without_finished(tmp_path):
    job, events = _job(tmp_path, tmp_path / "out.h5")
    job.kill()

    job.run()

    assert job.status == "killed"
    assert events == {"finished": 0, "ended": [job.jid]}


def test_a_failed_job_emits_finished_and_ended_once(tmp_path):
    job, events = _job(tmp_path, tmp_path / "f1_0001.h5")  # output is an input

    job.run()

    assert job.status == "failed"
    assert events == {"finished": 1, "ended": [job.jid]}


@posix_only
def test_destination_is_the_resolved_entry(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    job = AverageToolbox(str(tmp_path), ["f0_0001.h5"])
    assert job.destination is None

    job.setup(save_path=str(tmp_path / "link" / "out.h5"))

    assert job.destination == str(tmp_path / "real" / "out.h5")


@posix_only
def test_a_viewer_job_evicts_its_output_as_named_through_a_linked_directory(
    tmp_path, clean_pool
):
    """A pooled reader keyed on ``link/out.h5`` sees the new average."""
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    named = tmp_path / "link" / "out.h5"
    with h5py.File(tmp_path / "real" / "out.h5", "w") as f:
        f[SAXS_2D] = np.zeros((1, 2, 2))

    def pooled_read():
        return get(str(named), ["saxs_2d"], "alias", use_pool=True)["saxs_2d"]

    np.testing.assert_allclose(pooled_read(), 0.0)
    job, _ = _job(tmp_path, named, value=5.0)

    job.run()

    assert job.status == "finished"
    np.testing.assert_allclose(pooled_read(), 5.0)


# ---------------------------------------------------------------------------
# The kernel kills a removed job and any live job writing the same file.
# ---------------------------------------------------------------------------


def _submit(kernel, tmp_path, prefix, value, save_path):
    kernel.target.clear()
    kernel.target.extend(_inputs(tmp_path, prefix, value))
    kernel.submit_job(save_path=str(save_path), fields=["saxs_2d"])
    return kernel.avg_worker


def test_remove_job_kills_a_running_job_and_nothing_is_written(tmp_path):
    kernel = ViewerKernel(str(tmp_path))
    out = tmp_path / "out.h5"
    job = _submit(kernel, tmp_path, "a", 1.0, out)
    kernel.avg_worker_active[job.jid] = None
    at_gate, go = _pause_before_commit(job)
    thread = _start(job)
    assert at_gate.wait(TIMEOUT)

    kernel.remove_job()
    go.set()
    thread.join(TIMEOUT)

    assert kernel.avg_worker is None
    assert job.jid not in kernel.avg_worker_active
    assert job.status == "killed"
    assert not out.exists()


def test_submit_to_the_same_destination_kills_the_old_job(tmp_path):
    kernel = ViewerKernel(str(tmp_path))
    out = tmp_path / "x.h5"
    old = _submit(kernel, tmp_path, "a", 1.0, out)
    at_gate, go = _pause_before_commit(old)
    thread = _start(old)
    assert at_gate.wait(TIMEOUT)

    new = _submit(kernel, tmp_path, "b", 2.0, out)
    go.set()
    thread.join(TIMEOUT)

    assert kernel.avg_worker is new
    assert old.status == "killed"
    assert not out.exists()


def test_submit_to_another_destination_detaches_the_old_job(tmp_path):
    kernel = ViewerKernel(str(tmp_path))
    x, y = tmp_path / "x.h5", tmp_path / "y.h5"
    old = _submit(kernel, tmp_path, "a", 1.0, x)
    at_gate, go = _pause_before_commit(old)
    thread = _start(old)
    assert at_gate.wait(TIMEOUT)

    _submit(kernel, tmp_path, "b", 2.0, y)
    assert kernel._detached_avg_workers == [old]
    go.set()
    thread.join(TIMEOUT)

    assert old.status == "finished"
    assert _value(x) == 1.0
    assert kernel.retire_avg_job(old.jid) is old
    assert kernel._detached_avg_workers == []


def test_a_job_that_never_started_is_dropped(tmp_path):
    kernel = ViewerKernel(str(tmp_path))
    waiting = _submit(kernel, tmp_path, "a", 1.0, tmp_path / "x.h5")

    _submit(kernel, tmp_path, "b", 2.0, tmp_path / "y.h5")

    assert waiting.status == "wait"
    assert kernel._detached_avg_workers == []


def test_replacing_a_job_that_never_started_raises_no_warning(tmp_path):
    """Nothing connected its ``values`` signal, so nothing is disconnected."""
    kernel = ViewerKernel(str(tmp_path))
    waiting = _submit(kernel, tmp_path, "a", 1.0, tmp_path / "x.h5")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _submit(kernel, tmp_path, "b", 2.0, tmp_path / "y.h5")

    assert waiting.status == "wait"


@pytest.mark.parametrize("symlink", [False, pytest.param(True, marks=posix_only)])
def test_a_b_c_sequence_kills_a_when_c_writes_its_file(tmp_path, symlink):
    """A to x, B to y, C to x: A is killed when C is submitted."""
    kernel = ViewerKernel(str(tmp_path))
    x, y = tmp_path / "x.h5", tmp_path / "y.h5"
    t1, t2 = tmp_path / "t1.h5", tmp_path / "t2.h5"
    if symlink:
        t1.write_bytes(b"t1")
        t2.write_bytes(b"t2")
        x.symlink_to(t1)
    a = _submit(kernel, tmp_path, "a", 1.0, x)
    a_at, a_go = _pause_before_commit(a)
    a_thread = _start(a)
    assert a_at.wait(TIMEOUT)
    b = _submit(kernel, tmp_path, "b", 2.0, y)
    b_at, b_go = _pause_before_commit(b)
    b_thread = _start(b)
    assert b_at.wait(TIMEOUT)
    if symlink:
        x.unlink()
        x.symlink_to(t2)  # x is repointed between A's and C's submission

    c = _submit(kernel, tmp_path, "c", 3.0, x)

    assert a.is_killed.is_set()
    assert not b.is_killed.is_set()
    assert kernel._detached_avg_workers == [a, b]
    c.run()  # C commits first
    a_go.set()
    b_go.set()
    a_thread.join(TIMEOUT)
    b_thread.join(TIMEOUT)
    assert (a.status, b.status, c.status) == ("killed", "finished", "finished")
    assert _value(x) == 3.0  # A did not publish after C
    assert _value(y) == 2.0
    if symlink:
        assert (t1.read_bytes(), t2.read_bytes()) == (b"t1", b"t2")


def test_retiring_a_detached_job_logs_its_end(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="xpcsviewer.viewer_kernel")
    kernel = ViewerKernel(str(tmp_path))
    job = _submit(kernel, tmp_path, "a", 1.0, tmp_path / "x.h5")
    job.status = "failed"
    kernel._detached_avg_workers.append(job)
    kernel.avg_worker_active[job.jid] = None

    assert kernel.retire_avg_job(job.jid) is job

    assert job.jid not in kernel.avg_worker_active
    assert any(
        r.levelno == logging.WARNING and str(job.destination) in r.getMessage()
        for r in caplog.records
    )
    assert kernel.retire_avg_job(job.jid) is None  # not detached any more


# ---------------------------------------------------------------------------
# Late signals on a real QThreadPool, delivered through queued connections.
# ---------------------------------------------------------------------------


class _Viewer(QtCore.QObject):
    """A QObject carrying the real XpcsViewer averaging slots."""

    start_avg_job = XpcsViewer.start_avg_job
    _on_avg_values = XpcsViewer._on_avg_values
    _on_avg_job_ended = XpcsViewer._on_avg_job_ended

    def __init__(self, kernel):
        super().__init__()
        self.vk = kernel
        self.thread_pool = QtCore.QThreadPool()
        self.statusbar = MagicMock()

    def update_avg_info(self):
        pass


def _run_on_pool(viewer):
    """Start the current job and wait for it; its queued signals stay pending."""
    viewer.start_avg_job()
    assert viewer.thread_pool.waitForDone(TIMEOUT * 1000)


@pytest.mark.parametrize("retire", ["replace", "remove"])
def test_late_values_of_a_retired_job_are_dropped(qapp, tmp_path, retire):
    kernel = ViewerKernel(str(tmp_path))
    viewer = _Viewer(kernel)
    old = _submit(kernel, tmp_path, "a", 1.0, tmp_path / "x.h5")
    _run_on_pool(viewer)  # emitted, not yet delivered

    if retire == "replace":
        new = _submit(kernel, tmp_path, "b", 2.0, tmp_path / "y.h5")
    else:
        kernel.remove_job()
    QtCore.QCoreApplication.processEvents()  # now deliver the old job's values

    assert old.jid not in kernel.avg_worker_active
    if retire == "replace":
        assert new.jid not in kernel.avg_worker_active
        _run_on_pool(viewer)
        QtCore.QCoreApplication.processEvents()
        assert kernel.avg_worker_active[new.jid][0] == 2  # the current job's own
    else:
        assert kernel.avg_worker_active == {}


@pytest.mark.parametrize(("second", "status"), [("y", "finished"), ("x", "killed")])
def test_a_detached_job_reports_its_end_in_the_status_bar(
    qapp, tmp_path, second, status
):
    kernel = ViewerKernel(str(tmp_path))
    viewer = _Viewer(kernel)
    old = _submit(kernel, tmp_path, "a", 1.0, tmp_path / "x.h5")
    at_gate, go = _pause_before_commit(old)
    viewer.start_avg_job()
    assert at_gate.wait(TIMEOUT)

    _submit(kernel, tmp_path, "b", 2.0, tmp_path / f"{second}.h5")
    go.set()
    assert viewer.thread_pool.waitForDone(TIMEOUT * 1000)
    QtCore.QCoreApplication.processEvents()

    assert old.status == status
    assert kernel._detached_avg_workers == []
    message = viewer.statusbar.showMessage.call_args.args[0]
    assert status in message
    assert old.destination in message


# ---------------------------------------------------------------------------
# save_path may be passed positionally or by keyword (same destination).
# ---------------------------------------------------------------------------


def _submit_spelled(kernel, tmp_path, prefix, value, save_path, positional):
    kernel.target.clear()
    kernel.target.extend(_inputs(tmp_path, prefix, value))
    if positional:
        kernel.submit_job(256, str(save_path), fields=["saxs_2d"])
    else:
        kernel.submit_job(save_path=str(save_path), fields=["saxs_2d"])
    return kernel.avg_worker


@pytest.mark.parametrize("first_positional", [True, False])
def test_either_spelling_of_save_path_kills_a_job_to_the_same_destination(
    tmp_path, first_positional
):
    kernel = ViewerKernel(str(tmp_path))
    out = tmp_path / "x.h5"
    old = _submit_spelled(kernel, tmp_path, "a", 1.0, out, first_positional)
    assert old.destination == resolve_entry(str(out))
    at_gate, go = _pause_before_commit(old)
    thread = _start(old)
    assert at_gate.wait(TIMEOUT)

    new = _submit_spelled(kernel, tmp_path, "b", 2.0, out, not first_positional)
    assert new.destination == resolve_entry(str(out))
    go.set()
    thread.join(TIMEOUT)

    assert kernel.avg_worker is new
    assert old.status == "killed"
    assert not out.exists()


# ---------------------------------------------------------------------------
# A refused output is reported; the job already there stays as it was.
# ---------------------------------------------------------------------------


def test_a_refused_output_is_returned_and_keeps_the_current_job(tmp_path):
    kernel = ViewerKernel(str(tmp_path))
    first = _submit(kernel, tmp_path, "a", 1.0, tmp_path / "x.h5")
    names = _inputs(tmp_path, "b", 2.0)
    kernel.target.extend(names)

    error = kernel.submit_job(
        save_path=str(tmp_path / "nodir" / "x.h5"), fields=["saxs_2d"]
    )

    assert "nodir" in error
    assert kernel.avg_worker is first
    assert not first.is_killed.is_set()
    assert kernel.target[:] == names
    assert not (tmp_path / "x.h5").exists()
    assert not (tmp_path / "nodir").exists()


def test_a_refused_output_is_the_last_status_bar_message(tmp_path):
    kernel = ViewerKernel(str(tmp_path))
    kernel.target.extend(_inputs(tmp_path, "b", 2.0))
    viewer = MagicMock()
    viewer.vk = kernel
    viewer.avg_save_path.text.return_value = str(tmp_path)
    viewer.avg_save_name.text.return_value = os.path.join("nodir", "x.h5")
    viewer.cb_avg_chunk_size.currentText.return_value = "256"
    viewer.avg_blmin.value.return_value = 0.95
    viewer.avg_blmax.value.return_value = 1.05
    # the real update_box writes to the status bar too
    viewer.update_box.side_effect = lambda *a, **k: viewer.statusbar.showMessage(
        "Target file list updated.", 1000
    )

    XpcsViewer.submit_job(viewer)

    message = viewer.statusbar.showMessage.call_args.args[0]
    save_path = os.path.join(str(tmp_path), "nodir", "x.h5")
    assert message.startswith(f"Cannot use the average output {save_path}: ")


def test_an_output_folder_that_cannot_be_made_is_reported(tmp_path):
    save_dir = tmp_path / "missing" / "out"  # os.mkdir makes one level only
    viewer = MagicMock()
    viewer.vk.target = ["a.h5", "b.h5"]
    viewer.avg_save_path.text.return_value = str(save_dir)
    viewer.avg_save_name.text.return_value = "x.h5"

    XpcsViewer.submit_job(viewer)

    message = viewer.statusbar.showMessage.call_args.args[0]
    assert message.startswith(f"Cannot use the average output {save_dir / 'x.h5'}: ")
    viewer.vk.submit_job.assert_not_called()
