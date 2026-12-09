"""A failing average job must be released: logged, marked, and signalled."""

import functools
import logging
import os
import re
import stat
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest

from xpcsviewer.fileIO.aps_8idi import key as hdf_key
from xpcsviewer.fileIO.hdf_reader import _connection_pool, batch_read_fields, get
from xpcsviewer.fileIO.hdf_reader_enhanced import ReadAheadCache
from xpcsviewer.module import average_toolbox
from xpcsviewer.module.average_checks import check_baseline, resolve_entry, same_coord
from xpcsviewer.module.average_toolbox import AverageToolbox
from xpcsviewer.xpcs_viewer import XpcsViewer

posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX mode/symlink semantics"
)

JID = 7
LOGGER = "xpcsviewer.module.average_toolbox"


def _make(tmp_path, n_files=2):
    toolbox = AverageToolbox(
        work_dir=str(tmp_path),
        flist=[f"f{i}_0001.h5" for i in range(n_files)],
        jid=JID,
    )
    events = {"finished": 0}
    toolbox.signals.finished.connect(
        lambda: events.__setitem__("finished", events["finished"] + 1)
    )
    toolbox.setup(save_path=str(tmp_path / "out.h5"))
    return toolbox, events


def _raising_do_average(status_when_raised):
    def do_average(self, *args, **kwargs):
        self.status = status_when_raised
        raise RuntimeError("boom")

    return do_average


def test_exception_in_the_job_marks_it_failed_and_emits_finished(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setattr(AverageToolbox, "do_average", _raising_do_average("running"))
    toolbox, events = _make(tmp_path)

    toolbox.run()

    assert toolbox.status == "failed"
    assert events["finished"] == 1
    assert "average job 7 failed" in caplog.text
    assert "boom" in caplog.text
    assert "Traceback" in caplog.text  # logged with the traceback


def test_failed_job_records_an_end_time(tmp_path, monkeypatch):
    monkeypatch.setattr(AverageToolbox, "do_average", _raising_do_average("running"))
    toolbox, _ = _make(tmp_path)

    toolbox.run()

    assert re.fullmatch(r"\d\d:\d\d:\d\d", toolbox.etime), toolbox.etime


@pytest.mark.parametrize("status_when_raised", ["wait", "running"])
def test_exception_after_a_kill_ends_killed(tmp_path, monkeypatch, status_when_raised):
    monkeypatch.setattr(
        AverageToolbox, "do_average", _raising_do_average(status_when_raised)
    )
    toolbox, events = _make(tmp_path)
    toolbox.kill()

    toolbox.run()

    assert toolbox.status == "killed"
    assert events["finished"] == 1


def test_normal_cancellation_still_emits_no_finished(tmp_path):
    toolbox, events = _make(tmp_path)
    toolbox.kill()

    toolbox.run()  # real do_average: killed while queued

    assert toolbox.status == "killed"
    assert events["finished"] == 0


class _FailedWorker:
    """Strict stub: reading n_accepted raises AttributeError."""

    status = "failed"


def test_poll_stops_on_failed_and_tells_the_user():
    viewer = MagicMock()
    viewer.vk.avg_worker = _FailedWorker()

    XpcsViewer._poll_avg_job(viewer)

    viewer.timer.stop.assert_called_once()
    messages = [c.args[0] for c in viewer.statusbar.showMessage.call_args_list]
    assert len(messages) == 1
    assert "Averaging failed" in messages[0]
    assert "see the log" in messages[0]


class _FakeXF:
    def __init__(self, g2):
        self.g2 = g2
        self.saxs_2d = np.ones((2, 2))

    def clear_cache(self):
        pass


def _run_sequential(toolbox, monkeypatch, window=(0.95, 1.05)):
    """Two files: f0 has baseline 1.5 (outside the window), f1 cannot be read."""

    def fake_xf(path, fields=None):
        if "f1_" in path:
            raise OSError("disk exploded")
        return _FakeXF(np.full((5, 1), 1.5))

    monkeypatch.setattr(average_toolbox, "XF", fake_xf)
    paths = [os.path.join(toolbox.work_dir, name) for name in toolbox.model]
    for path in paths:
        open(path, "wb").close()  # real regular inputs (the reader stats them)
    toolbox._inputs = average_toolbox._resolve_inputs(toolbox.model, paths)
    blmin, blmax = window
    validate = functools.partial(
        check_baseline, avg_window=3, avg_blmin=blmin, avg_blmax=blmax
    )

    mask = np.zeros(2, dtype=np.int64)
    toolbox._process_files_sequential(
        2,
        256,
        1,
        ["saxs_2d"],
        validate,
        0,
        {"saxs_2d": None},
        mask,
        time.perf_counter(),
        window,
    )
    return mask


# ---------------------------------------------------------------------------
# The result file is written atomically: a failed write keeps the old output.
# ---------------------------------------------------------------------------

SAXS_2D = hdf_key["nexus"]["saxs_2d"]


def _average_job(tmp_path, monkeypatch, save_path):
    """A two-file job whose files pass the baseline; the first is a real HDF5."""
    for name in ("f0_0001.h5", "f1_0001.h5"):
        with h5py.File(tmp_path / name, "w") as f:
            f[SAXS_2D] = np.zeros((1, 2, 2))
    monkeypatch.setattr(
        average_toolbox, "XF", lambda path, fields=None: _FakeXF(np.ones((5, 1)))
    )
    toolbox, events = _make(tmp_path)
    toolbox.setup(save_path=str(save_path), fields=["saxs_2d"])
    return toolbox, events


def _failing_put(*args, **kwargs):
    raise OSError("disk full")


def test_successful_average_writes_the_result(tmp_path, monkeypatch):
    save_path = tmp_path / "out.h5"
    toolbox, events = _average_job(tmp_path, monkeypatch, save_path)

    toolbox.run()

    assert toolbox.status == "finished"
    assert events["finished"] == 1
    with h5py.File(save_path, "r") as f:
        np.testing.assert_allclose(f[SAXS_2D][()], np.ones((1, 2, 2)))
    assert sorted(os.listdir(tmp_path)) == ["f0_0001.h5", "f1_0001.h5", "out.h5"]


def test_failed_write_leaves_no_output_file(tmp_path, monkeypatch):
    save_path = tmp_path / "out.h5"
    toolbox, events = _average_job(tmp_path, monkeypatch, save_path)
    monkeypatch.setattr(average_toolbox, "put", _failing_put)

    toolbox.run()

    assert toolbox.status == "failed"
    assert events["finished"] == 1
    assert sorted(os.listdir(tmp_path)) == ["f0_0001.h5", "f1_0001.h5"]


def test_failed_write_keeps_the_previous_output(tmp_path, monkeypatch):
    save_path = tmp_path / "out.h5"
    save_path.write_bytes(b"previous average")
    toolbox, events = _average_job(tmp_path, monkeypatch, save_path)
    monkeypatch.setattr(average_toolbox, "put", _failing_put)

    toolbox.run()

    assert toolbox.status == "failed"
    assert events["finished"] == 1
    assert save_path.read_bytes() == b"previous average"
    assert sorted(os.listdir(tmp_path)) == ["f0_0001.h5", "f1_0001.h5", "out.h5"]


def test_standalone_failed_write_keeps_the_previous_output(tmp_path, monkeypatch):
    with h5py.File(tmp_path / "f0.h5", "w") as f:
        f[SAXS_2D] = np.zeros((1, 2, 2))
    save_path = tmp_path / "out.h5"
    save_path.write_bytes(b"previous average")
    monkeypatch.setattr(
        average_toolbox,
        "_process_file_for_average",
        lambda args: average_toolbox._FileOutcome(
            "accepted", 1.0, 1.0, {"saxs_2d": np.ones((2, 2))}
        ),
    )
    monkeypatch.setattr(average_toolbox, "put", _failing_put)

    with pytest.raises(OSError, match="disk full"):
        average_toolbox.do_average(
            ["f0.h5"],
            work_dir=str(tmp_path),
            save_path=str(save_path),
            fields=["saxs_2d"],
            n_jobs=1,
        )

    assert save_path.read_bytes() == b"previous average"
    assert sorted(os.listdir(tmp_path)) == ["f0.h5", "out.h5"]


def _records(caplog, needle):
    return [r.getMessage() for r in caplog.records if needle in r.getMessage()]


def test_rejected_file_log_names_the_baseline_and_window(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    toolbox, _ = _make(tmp_path)
    mask = _run_sequential(toolbox, monkeypatch)

    assert mask.sum() == 0
    skipped = _records(caplog, "f0_0001.h5")
    assert any(
        "skipped" in m and "1.5000" in m and "0.95" in m and "1.05" in m
        for m in skipped
    ), skipped
    assert not any("failed processing" in m for m in skipped)


def test_unreadable_file_log_names_the_error(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    toolbox, _ = _make(tmp_path)
    _run_sequential(toolbox, monkeypatch)

    failed = _records(caplog, "f1_0001.h5")
    assert any("failed processing" in m and "disk exploded" in m for m in failed), (
        failed
    )
    assert not any("skipped" in m for m in failed)


def test_unreadable_file_log_carries_the_traceback(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    toolbox, _ = _make(tmp_path)
    _run_sequential(toolbox, monkeypatch)

    failed = [r for r in caplog.records if "failed processing" in r.getMessage()]
    assert len(failed) == 1
    assert "disk exploded" in failed[0].getMessage()
    assert failed[0].exc_info
    assert isinstance(failed[0].exc_info[1], OSError)


def test_do_average_logs_the_configured_window(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setattr(
        average_toolbox, "XF", lambda path, fields=None: _FakeXF(np.full((5, 1), 1.5))
    )
    toolbox, events = _make(tmp_path)
    for name in toolbox.model:
        open(tmp_path / name, "wb").close()
    toolbox.setup(
        save_path=str(tmp_path / "out.h5"),
        avg_blmin=0.95,
        avg_blmax=1.05,
        fields=["saxs_2d"],
    )

    toolbox.run()

    assert toolbox.status == "finished"
    skipped = _records(caplog, "skipped")
    assert len(skipped) == 2, skipped
    assert all("1.5000 is outside [0.95, 1.05]" in m for m in skipped), skipped


# ---------------------------------------------------------------------------
# Replacing an output that is already open: readers must see the new file.
# ---------------------------------------------------------------------------


def _pooled_reads(path):
    """saxs_2d through the pooled get() and the pooled (cached) batch read."""
    return (
        get(str(path), ["saxs_2d"], "alias", use_pool=True)["saxs_2d"],
        batch_read_fields(str(path), ["saxs_2d"], "alias", use_pool=True)["saxs_2d"],
    )


def _open_output(tmp_path):
    origin = tmp_path / "origin.h5"
    save_path = tmp_path / "out.h5"
    for path in (origin, save_path):
        with h5py.File(path, "w") as f:
            f[SAXS_2D] = np.zeros((1, 2, 2))
    for value in _pooled_reads(save_path):
        np.testing.assert_allclose(value, np.zeros((2, 2)))
    return origin, save_path, _connection_pool._pool[str(save_path)].file_handle


def test_replacing_an_open_output_serves_the_new_data(tmp_path, clean_pool):
    origin, save_path, old_handle = _open_output(tmp_path)

    average_toolbox._write_average(
        str(origin), str(save_path), {"saxs_2d": np.ones((1, 2, 2))}
    )

    for value in _pooled_reads(save_path):
        np.testing.assert_allclose(value, np.ones((2, 2)))
    assert not old_handle.id.valid  # the replaced file's handle was closed


def test_failed_write_keeps_the_open_output_and_its_handle(
    tmp_path, clean_pool, monkeypatch
):
    origin, save_path, old_handle = _open_output(tmp_path)
    monkeypatch.setattr(average_toolbox, "put", _failing_put)

    with pytest.raises(OSError, match="disk full"):
        average_toolbox._write_average(
            str(origin), str(save_path), {"saxs_2d": np.ones((1, 2, 2))}
        )

    # nothing was replaced, so nothing is evicted: the same handle still serves
    assert _connection_pool._pool[str(save_path)].file_handle is old_handle
    for value in _pooled_reads(save_path):
        np.testing.assert_allclose(value, np.zeros((2, 2)))


@posix_only  # Windows cannot replace an open file when eviction is broken
def test_eviction_failure_does_not_fail_the_write(
    tmp_path, clean_pool, monkeypatch, caplog
):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    origin, save_path, _ = _open_output(tmp_path)

    def broken_evict(path):
        raise RuntimeError("evict broke")

    monkeypatch.setattr(average_toolbox, "evict_file", broken_evict)

    average_toolbox._write_average(
        str(origin), str(save_path), {"saxs_2d": np.ones((1, 2, 2))}
    )

    with h5py.File(save_path, "r") as f:
        np.testing.assert_allclose(f[SAXS_2D][()], np.ones((1, 2, 2)))
    assert any(
        "could not drop cached reads" in r.getMessage() and r.exc_info
        for r in caplog.records
    )


def _refuse_replace(monkeypatch, save_path, while_open=None):
    """Windows' answer to replacing ``save_path``: always, or while the handle
    ``while_open`` is still open."""
    real_replace = os.replace
    destination = resolve_entry(str(save_path))

    def replace(src, dst):
        if str(dst) == destination and (while_open is None or while_open.id.valid):
            raise PermissionError(13, "Access is denied", destination)
        real_replace(src, dst)

    monkeypatch.setattr(average_toolbox.os, "replace", replace)


def test_a_refused_rename_closes_the_pooled_handle_and_retries(
    tmp_path, clean_pool, monkeypatch
):
    origin, save_path, old_handle = _open_output(tmp_path)
    _refuse_replace(monkeypatch, save_path, while_open=old_handle)

    assert average_toolbox._write_average(
        str(origin), str(save_path), {"saxs_2d": np.ones((1, 2, 2))}
    )

    assert not old_handle.id.valid
    for value in _pooled_reads(save_path):
        np.testing.assert_allclose(value, np.ones((2, 2)))


def test_a_rename_refused_twice_raises_and_leaves_the_output(
    tmp_path, clean_pool, monkeypatch
):
    origin, save_path, _ = _open_output(tmp_path)
    _refuse_replace(monkeypatch, save_path)

    with pytest.raises(PermissionError):
        average_toolbox._write_average(
            str(origin), str(save_path), {"saxs_2d": np.ones((1, 2, 2))}
        )

    with h5py.File(save_path, "r") as f:
        np.testing.assert_allclose(f[SAXS_2D][()], np.zeros((1, 2, 2)))
    assert not list(tmp_path.glob("*.tmp"))


def test_a_read_only_output_leaves_no_staging_file_behind(
    tmp_path, clean_pool, monkeypatch
):
    """The staging file takes the output's mode; Windows cannot unlink it then."""
    origin, save_path, _ = _open_output(tmp_path)
    os.chmod(save_path, 0o400)
    _refuse_replace(monkeypatch, save_path)
    real_unlink = os.unlink

    def unlink(path, *args, **kwargs):
        if str(path).endswith(".tmp") and not os.stat(path).st_mode & stat.S_IWUSR:
            raise PermissionError(13, "Access is denied", str(path))
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(average_toolbox.os, "unlink", unlink)

    with pytest.raises(PermissionError):
        average_toolbox._write_average(
            str(origin), str(save_path), {"saxs_2d": np.ones((1, 2, 2))}
        )

    assert not list(tmp_path.glob("*.tmp"))


def test_enhanced_reader_cache_drops_only_the_replaced_file(tmp_path):
    cache = ReadAheadCache()
    kept, replaced = str(tmp_path / "kept.h5"), str(tmp_path / "out.h5")
    for path in (kept, replaced):
        cache.cache_data(path, SAXS_2D, None, np.zeros(3))

    cache.evict_file(replaced)

    assert cache.get_cached_data(replaced, SAXS_2D, None) is None
    assert cache.get_cached_data(kept, SAXS_2D, None) is not None


# ---------------------------------------------------------------------------
# The output is never an input: refused before staging and again at publish.
# ---------------------------------------------------------------------------


def test_write_average_refuses_an_output_that_is_an_input(tmp_path, monkeypatch):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    a.write_bytes(b"template")
    b.write_bytes(b"second input")
    puts = []
    monkeypatch.setattr(average_toolbox, "put", lambda *a, **k: puts.append(a))

    with pytest.raises(ValueError, match="is an input file"):
        average_toolbox._write_average(str(a), str(b), {}, input_paths=[str(a), str(b)])

    assert puts == []  # refused before anything was staged
    assert b.read_bytes() == b"second input"
    assert sorted(os.listdir(tmp_path)) == ["a.h5", "b.h5"]


def test_job_whose_output_is_an_input_fails_without_reading(tmp_path):
    toolbox, events = _make(tmp_path)
    toolbox.setup(save_path=str(tmp_path / "f1_0001.h5"))

    toolbox.run()

    assert toolbox.status == "failed"
    assert events["finished"] == 1
    assert toolbox.n_accepted == 0


def _rejecting_xf(path, fields=None):
    """f0 passes the baseline, f1 does not."""
    return _FakeXF(np.full((5, 1), 1.5 if "f1_" in path else 1.0))


def _link_output_to_input_during_put(monkeypatch, save_path, target):
    real_put = average_toolbox.put

    def put_then_repoint(*args, **kwargs):
        real_put(*args, **kwargs)
        os.link(target, save_path)  # the output now is the input

    monkeypatch.setattr(average_toolbox, "put", put_then_repoint)


@pytest.mark.parametrize("target", ["f0_0001.h5", "f1_0001.h5"])
def test_viewer_job_refuses_an_output_that_became_an_input_during_put(
    tmp_path, monkeypatch, target
):
    """The second check catches the new input, accepted (f0) or rejected (f1)."""
    for name in ("f0_0001.h5", "f1_0001.h5"):
        with h5py.File(tmp_path / name, "w") as f:
            f[SAXS_2D] = np.zeros((1, 2, 2))
    monkeypatch.setattr(average_toolbox, "XF", _rejecting_xf)
    save_path = tmp_path / "out.h5"
    toolbox, events = _make(tmp_path)
    toolbox.setup(save_path=str(save_path), fields=["saxs_2d"])
    before = (tmp_path / target).read_bytes()
    _link_output_to_input_during_put(monkeypatch, save_path, tmp_path / target)

    toolbox.run()

    assert toolbox.status == "failed"
    assert events["finished"] == 1
    assert (tmp_path / target).read_bytes() == before
    assert not [n for n in os.listdir(tmp_path) if n.endswith(".tmp")]


@pytest.mark.parametrize("target", ["f0.h5", "f1.h5"])
def test_standalone_refuses_an_output_that_became_an_input_during_put(
    tmp_path, monkeypatch, target
):
    for name in ("f0.h5", "f1.h5"):
        with h5py.File(tmp_path / name, "w") as f:
            f[SAXS_2D] = np.zeros((1, 2, 2))
    monkeypatch.setattr(
        average_toolbox,
        "_process_file_for_average",
        lambda args: (
            average_toolbox._FileOutcome(
                "accepted", 1.0, 1.0, {"saxs_2d": np.ones((2, 2))}
            )
            if args[0] == "f0.h5"
            else average_toolbox._FileOutcome(
                "rejected", 1.5, reason="baseline 1.5 is outside [0.95, 1.05]"
            )
        ),
    )
    save_path = tmp_path / "out.h5"
    before = (tmp_path / target).read_bytes()
    _link_output_to_input_during_put(monkeypatch, save_path, tmp_path / target)

    with pytest.raises(ValueError, match="is an input file"):
        average_toolbox.do_average(
            ["f0.h5", "f1.h5"],
            work_dir=str(tmp_path),
            save_path=str(save_path),
            fields=["saxs_2d"],
            n_jobs=1,
        )

    assert (tmp_path / target).read_bytes() == before
    assert not [n for n in os.listdir(tmp_path) if n.endswith(".tmp")]


def test_standalone_cleanup_failure_after_the_publish_still_returns_the_baseline(
    tmp_path, monkeypatch, caplog
):
    from xpcsviewer.threading import cleanup_optimized

    for name in ("f0.h5", "f1.h5"):
        with h5py.File(tmp_path / name, "w") as f:
            f[SAXS_2D] = np.zeros((1, 2, 2))
    monkeypatch.setattr(
        average_toolbox,
        "_process_file_for_average",
        lambda args: average_toolbox._FileOutcome(
            "accepted", 1.0, 1.0, {"saxs_2d": np.ones((2, 2))}
        ),
    )

    def boom(*args, **kwargs):
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(cleanup_optimized, "smart_gc_collect", boom)
    out = tmp_path / "out.h5"

    baseline = average_toolbox.do_average(
        ["f0.h5", "f1.h5"],
        work_dir=str(tmp_path),
        save_path=str(out),
        fields=["saxs_2d"],
        n_jobs=1,
    )

    assert baseline is not None
    with h5py.File(out, "r") as f:
        np.testing.assert_allclose(f[SAXS_2D][()], np.ones((2, 2)))
    assert "cleanup after averaging failed" in caplog.text


@posix_only
def test_output_repointed_at_an_input_during_the_mode_preparation_is_refused(
    tmp_path, monkeypatch
):
    """The last input check sits right before the rename, after the chmod."""
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    with h5py.File(a, "w") as f:
        f[SAXS_2D] = np.zeros((1, 2, 2))
    b.write_bytes(b"second input")
    out, other = tmp_path / "out.h5", tmp_path / "other.h5"
    other.write_bytes(b"unrelated")
    out.symlink_to(other)
    before = a.read_bytes()
    real_chmod = average_toolbox.os.chmod

    def chmod_then_repoint(path, mode):
        real_chmod(path, mode)
        out.unlink()
        out.symlink_to(a)  # the output now is the input

    monkeypatch.setattr(average_toolbox.os, "chmod", chmod_then_repoint)

    with pytest.raises(ValueError, match="is an input file"):
        average_toolbox._write_average(
            str(a),
            str(out),
            {"saxs_2d": np.ones((1, 2, 2))},
            input_paths=[str(a), str(b)],
        )

    assert a.read_bytes() == before
    assert out.is_symlink()  # never replaced
    assert not [n for n in os.listdir(tmp_path) if n.endswith(".tmp")]


# ---------------------------------------------------------------------------
# Staging is private, never writes through a source link, keeps permissions.
# ---------------------------------------------------------------------------

RESULT = {"saxs_2d": np.ones((1, 2, 2))}
TEMPORAL_MEAN = "/xpcs/temporal_mean"


def _mode(path):
    return os.stat(path).st_mode & 0o7777


def _template(tmp_path):
    path = tmp_path / "origin.h5"
    with h5py.File(path, "w") as f:
        f[SAXS_2D] = np.zeros((1, 2, 2))
    return path


def _linked_template(tmp_path, link):
    """origin.h5 whose saxs_2d parent is linked by ``link(f, external_path)``."""
    external = tmp_path / "external.h5"
    with h5py.File(external, "w") as f:
        f["grp/scattering_2d"] = np.full((1, 2, 2), 7.0)
    origin = tmp_path / "origin.h5"
    with h5py.File(origin, "w") as f:
        f.create_group("xpcs")
        f.create_group("local")
        f["other"] = h5py.ExternalLink(str(external), "/grp")  # not a destination
        link(f, external)
    return origin, external


def _spying_put(monkeypatch):
    """Record the staging file's mode when put runs, then run the real put."""
    modes = []
    real_put = average_toolbox.put

    def spy(path, result, **kwargs):
        modes.append(_mode(path))
        return real_put(path, result, **kwargs)

    monkeypatch.setattr(average_toolbox, "put", spy)
    return modes


@posix_only
def test_existing_output_keeps_its_permissions(tmp_path):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"
    save_path.write_bytes(b"previous average")
    os.chmod(save_path, 0o640)

    average_toolbox._write_average(str(origin), str(save_path), RESULT)

    assert _mode(save_path) == 0o640
    with h5py.File(save_path, "r") as f:
        np.testing.assert_allclose(f[SAXS_2D][()], np.ones((1, 2, 2)))


@posix_only
def test_new_output_gets_the_mode_of_a_freshly_created_file(tmp_path):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"
    old = os.umask(0o027)
    try:
        probe = tmp_path / "probe"
        os.close(os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
        fresh = _mode(probe)
        os.unlink(probe)
        average_toolbox._write_average(str(origin), str(save_path), RESULT)
    finally:
        os.umask(old)

    assert fresh == 0o640
    assert _mode(save_path) == fresh
    assert sorted(os.listdir(tmp_path)) == ["origin.h5", "out.h5"]


@posix_only
def test_staging_file_is_private_from_the_first_byte_of_the_copy(tmp_path, monkeypatch):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"
    during_copy = []
    real_copy = average_toolbox.copyfileobj

    def spy_copy(src, dst, *args, **kwargs):
        during_copy.append(os.fstat(dst.fileno()).st_mode & 0o7777)
        real_copy(src, dst, *args, **kwargs)
        during_copy.append(os.fstat(dst.fileno()).st_mode & 0o7777)

    monkeypatch.setattr(average_toolbox, "copyfileobj", spy_copy)
    during_put = _spying_put(monkeypatch)
    old = os.umask(0)  # the umask must not be what keeps the staging file private
    try:
        average_toolbox._write_average(str(origin), str(save_path), RESULT)
    finally:
        os.umask(old)

    assert during_copy == [0o600, 0o600]
    assert during_put == [0o600]


@posix_only
def test_failed_write_leaves_the_old_files_mode_and_bytes(tmp_path, monkeypatch):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"
    save_path.write_bytes(b"previous average")
    os.chmod(save_path, 0o640)
    monkeypatch.setattr(average_toolbox, "put", _failing_put)

    with pytest.raises(OSError, match="disk full"):
        average_toolbox._write_average(str(origin), str(save_path), RESULT)

    assert save_path.read_bytes() == b"previous average"
    assert _mode(save_path) == 0o640
    assert sorted(os.listdir(tmp_path)) == ["origin.h5", "out.h5"]


def _direct_link(f, external):
    f[TEMPORAL_MEAN] = h5py.ExternalLink(str(external), "/grp")


def _soft_to_external(f, external):
    f["hidden"] = h5py.ExternalLink(str(external), "/grp")
    f[TEMPORAL_MEAN] = h5py.SoftLink("/hidden")


@pytest.mark.parametrize("link", [_direct_link, _soft_to_external])
def test_external_link_parent_fails_before_put_and_touches_nothing(
    tmp_path, monkeypatch, link
):
    origin, external = _linked_template(tmp_path, link)
    save_path = tmp_path / "out.h5"
    save_path.write_bytes(b"previous average")
    puts = []
    monkeypatch.setattr(average_toolbox, "put", lambda *a, **k: puts.append(a))
    files = (origin, external, save_path)
    before = [p.read_bytes() for p in files]

    with pytest.raises(ValueError):
        average_toolbox._write_average(str(origin), str(save_path), RESULT)

    assert puts == []  # the alias was validated at its translated path
    assert [p.read_bytes() for p in files] == before
    assert sorted(os.listdir(tmp_path)) == ["external.h5", "origin.h5", "out.h5"]


def test_local_soft_link_parent_is_written_inside_the_staged_file(tmp_path):
    def link(f, external):
        f[TEMPORAL_MEAN] = h5py.SoftLink("/local")

    origin, external = _linked_template(tmp_path, link)
    save_path = tmp_path / "out.h5"
    before = (origin.read_bytes(), external.read_bytes())

    average_toolbox._write_average(str(origin), str(save_path), RESULT)

    with h5py.File(save_path, "r") as f:
        np.testing.assert_allclose(f["/local/scattering_2d"][()], np.ones((1, 2, 2)))
    assert (origin.read_bytes(), external.read_bytes()) == before


def test_failing_put_leaves_every_file_byte_identical(tmp_path, monkeypatch):
    origin, external = _linked_template(tmp_path, _direct_link_elsewhere)
    save_path = tmp_path / "out.h5"
    save_path.write_bytes(b"previous average")
    files = (origin, external, save_path)
    before = [p.read_bytes() for p in files]
    monkeypatch.setattr(average_toolbox, "put", _failing_put)

    with pytest.raises(OSError, match="disk full"):
        average_toolbox._write_average(str(origin), str(save_path), RESULT)

    assert [p.read_bytes() for p in files] == before
    assert sorted(os.listdir(tmp_path)) == ["external.h5", "origin.h5", "out.h5"]


def _direct_link_elsewhere(f, external):
    f["xpcs/own_dataset"] = np.zeros(2)  # saxs_2d's parent stays an ordinary group


# ---------------------------------------------------------------------------
# A file lacking the chosen Q bin is rejected on every route (never bin 0).
# ---------------------------------------------------------------------------

CHECKS_LOGGER = "xpcsviewer.module.average_checks"
Q_BIN = 2
NO_BIN = f"has no Q bin {Q_BIN} (the file has 1 Q bins)"


def _file_index(path):
    return int(os.path.basename(path)[1:].split("_")[0].split(".")[0])


def _qbin_xf(short):
    """Fake XpcsFile: g2 == 1 (inside the window); file ``short`` has 1 Q bin.

    Field values are ``index + 1`` and the SAXS scale is ``index + 1``, so the
    averaged numbers show which files were counted and how often.
    """

    class _XF:
        def __init__(self, path, fields=None):
            k = _file_index(path)
            self.g2 = np.ones((5, 1 if k == short else 3))
            self.saxs_2d = np.full((2, 2), float(k + 1))
            self.saxs_1d = {"data_raw": np.full(3, float(k + 1))}
            self.abs_cross_section_scale = float(k + 1)

        def clear_cache(self):
            pass

    return _XF


def _capture_put(monkeypatch):
    written = {}
    monkeypatch.setattr(
        average_toolbox, "put", lambda path, result, **k: written.update(result)
    )
    return written


def _gui_qbin_job(tmp_path, monkeypatch, caplog, n_files, short, parallel):
    caplog.set_level(logging.INFO, logger=LOGGER)
    caplog.set_level(logging.INFO, logger=CHECKS_LOGGER)
    monkeypatch.setattr(average_toolbox, "XF", _qbin_xf(short))
    monkeypatch.setattr(
        average_toolbox.multiprocessing, "cpu_count", lambda: 4 if parallel else 1
    )
    monkeypatch.setattr(
        average_toolbox.MemoryMonitor,
        "is_memory_pressure_high",
        staticmethod(lambda *a, **k: False),
    )
    written = _capture_put(monkeypatch)
    toolbox, events = _make(tmp_path, n_files=n_files)
    for name in toolbox.model:  # real inputs; the first is the metadata template
        h5py.File(tmp_path / name, "w").close()
    toolbox.setup(
        save_path=str(tmp_path / "out.h5"), avg_qindex=Q_BIN, fields=["saxs_2d"]
    )
    toolbox.rejected["stale"] = "from an earlier job"

    toolbox.run()

    route = "parallel" if parallel else "sequential"
    assert f"Using {route} processing" in caplog.text
    return toolbox, written


@pytest.mark.parametrize(
    "n_files, short, parallel",
    [(3, 0, False), (3, 1, False), (8, 0, True), (8, 5, True)],
)
def test_viewer_job_rejects_a_file_without_the_q_bin(
    tmp_path, monkeypatch, caplog, n_files, short, parallel
):
    toolbox, written = _gui_qbin_job(
        tmp_path, monkeypatch, caplog, n_files, short, parallel
    )
    name = toolbox.model[short]
    accepted = [k for k in range(n_files) if k != short]

    assert toolbox.status == "finished"
    assert toolbox.n_accepted == n_files - 1
    assert toolbox.rejected == {name: NO_BIN}
    expected = np.mean([k + 1 for k in accepted])
    np.testing.assert_allclose(written["saxs_2d"], np.full((1, 2, 2), expected))
    assert f"average: {name} left out: {NO_BIN}" in caplog.text
    assert not _records(caplog, "skipped")  # never tested on another bin


def _standalone_qbin(tmp_path, monkeypatch, caplog, route, short, n_files=4):
    """Run the module-level do_average through ``route``; return its outputs."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    caplog.set_level(logging.INFO, logger=CHECKS_LOGGER)
    monkeypatch.setattr(average_toolbox, "XF", _qbin_xf(short))
    written = _capture_put(monkeypatch)
    pools = []

    def fake_create_pool(max_workers):
        pools.append(max_workers)
        return _FakePool(broken=route == "fallback")

    monkeypatch.setattr(average_toolbox, "create_pool", fake_create_pool)
    names = [f"f{k}.h5" for k in range(n_files)]
    for name in names:  # real inputs; the first is the metadata template
        h5py.File(tmp_path / name, "w").close()

    baseline = average_toolbox.do_average(
        names,
        work_dir=str(tmp_path),
        save_path=str(tmp_path / "out.h5"),
        avg_qindex=Q_BIN,
        fields=["saxs_2d", "saxs_1d"],
        n_jobs=1 if route == "serial" else 2,
    )

    if route == "serial":
        assert pools == []
        assert "Using sequential processing" in caplog.text
    else:
        assert pools == [2]
    assert ("falling back to serial" in caplog.text) == (route == "fallback")
    return names, baseline, written


@pytest.mark.parametrize("short", [0, 2])
@pytest.mark.parametrize("route", ["pool", "fallback", "serial"])
def test_standalone_rejects_a_file_without_the_q_bin(
    tmp_path, monkeypatch, caplog, route, short
):
    names, baseline, written = _standalone_qbin(
        tmp_path, monkeypatch, caplog, route, short
    )
    accepted = [k + 1 for k in range(len(names)) if k != short]

    assert np.isnan(baseline[short])
    np.testing.assert_array_equal(np.delete(baseline, short), np.ones(3))
    assert f"average: {names[short]} left out: {NO_BIN}" in caplog.text
    assert "the valid dataset number is 3 / 4" in caplog.text
    np.testing.assert_allclose(written["saxs_2d"], np.full((2, 2), np.mean(accepted)))
    # saxs_1d is weighted by each accepted file's scale (index + 1)
    weighted = sum(v * v for v in accepted) / sum(accepted)
    np.testing.assert_allclose(written["saxs_1d"], np.full(3, weighted))


def test_standalone_fallback_after_a_merge_counts_each_file_once(
    tmp_path, monkeypatch, caplog
):
    """The pool's second result raises after the first outcome was merged."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    caplog.set_level(logging.INFO, logger=CHECKS_LOGGER)
    monkeypatch.setattr(average_toolbox, "XF", _qbin_xf(short=3))
    written = _capture_put(monkeypatch)

    monkeypatch.setattr(average_toolbox, "create_pool", lambda n: _FakePool(dies_at=1))
    names = [f"f{k}.h5" for k in range(4)]
    for name in names:
        h5py.File(tmp_path / name, "w").close()

    baseline = average_toolbox.do_average(
        names,
        work_dir=str(tmp_path),
        save_path=str(tmp_path / "out.h5"),
        avg_qindex=Q_BIN,
        fields=["saxs_2d", "saxs_1d"],
        n_jobs=2,
    )

    assert "falling back to serial" in caplog.text
    assert "the valid dataset number is 3 / 4" in caplog.text
    left_out = [r for r in caplog.records if "left out" in r.getMessage()]
    assert len(left_out) == 1  # the dead worker stopped the merge before file 3
    assert np.isnan(baseline[3])
    np.testing.assert_array_equal(baseline[:3], np.ones(3))
    np.testing.assert_allclose(written["saxs_2d"], np.full((2, 2), 2.0))
    np.testing.assert_allclose(written["saxs_1d"], np.full(3, 14 / 6))


@pytest.mark.parametrize(
    "outcome",
    [
        average_toolbox._FileOutcome("accepted", 1.0, 2.0, {"g2": np.ones(3)}),
        average_toolbox._FileOutcome(
            "accepted",
            1.0,
            2.0,
            {"g2": np.ones(3)},
            coords={"t_el": np.arange(3.0), "map_names": ["q", "phi"], "bcx": None},
            signature=(1, 2, 3, 4),
        ),
        average_toolbox._FileOutcome("rejected", float("nan"), reason=NO_BIN),
        average_toolbox._FileOutcome("failed", 0.0, reason="disk exploded"),
    ],
)
def test_standalone_outcome_survives_the_process_boundary(outcome):
    import pickle

    back = pickle.loads(pickle.dumps(outcome))

    assert (back.status, back.scale, back.reason) == (
        outcome.status,
        outcome.scale,
        outcome.reason,
    )
    np.testing.assert_array_equal(back.baseline, outcome.baseline)
    assert (back.data is None) == (outcome.data is None)
    assert back.signature == outcome.signature
    assert (back.coords or {}).keys() == (outcome.coords or {}).keys()
    for name, value in (outcome.coords or {}).items():
        assert same_coord(name, back.coords[name], value)


def _run_standalone_keeping_inputs(tmp_path, monkeypatch, route, planes):
    """Run the module-level do_average over fake files whose arrays the test keeps.

    ``planes[k]`` is file k's ``saxs_2d`` (float32); ``g2`` is 1 so every file
    passes the baseline. Needs >= 4 planes for the pool routes (do_average pools
    only from 4 files). Returns (kept arrays per file, written result, probe),
    where ``probe`` counts pools created, files submitted and ``XF`` constructions.
    """
    probe = {"pool": 0, "submitted": 0, "xf": 0}
    kept = [
        {"saxs_2d": plane, "g2": np.ones((5, 3), dtype=np.float32)} for plane in planes
    ]

    class _XF:
        def __init__(self, path, fields=None):
            probe["xf"] += 1
            for key, array in kept[_file_index(path)].items():
                setattr(self, key, array)  # the very arrays the test holds

    monkeypatch.setattr(average_toolbox, "XF", _XF)
    written = _capture_put(monkeypatch)

    class _CountingPool(_FakePool):  # in-process: the arrays are not pickled
        def submit(self, fn, *args):
            future = super().submit(fn, *args)
            probe["submitted"] += 1
            return future

    def fake_create_pool(n):
        probe["pool"] += 1
        return _CountingPool(broken=route == "fallback")

    monkeypatch.setattr(average_toolbox, "create_pool", fake_create_pool)
    names = [f"f{k}.h5" for k in range(len(planes))]
    for name in names:  # real inputs; the first is the metadata template
        h5py.File(tmp_path / name, "w").close()

    average_toolbox.do_average(
        names,
        work_dir=str(tmp_path),
        save_path=str(tmp_path / "out.h5"),
        fields=["saxs_2d", "g2"],
        n_jobs=1 if route == "serial" else 2,
    )
    return kept, written, probe


def _assert_route_taken(route, probe, n_files):
    """Pin that the parametrization really ran its route (not silently serial)."""
    # pool: every file went through the pool; fallback: the pool refused, then
    # the serial replay ran every file; serial: the pool was never reached
    assert probe["pool"] == (0 if route == "serial" else 1)
    assert probe["submitted"] == (n_files if route == "pool" else 0)
    assert probe["xf"] == n_files


@pytest.mark.parametrize("route", ["pool", "fallback", "serial"])
def test_standalone_average_leaves_its_input_arrays_unchanged(
    tmp_path, monkeypatch, route
):
    planes = [np.full((2, 2), v, dtype=np.float32) for v in (1.0, 2.0, 6.0, 3.0)]
    before = [p.copy() for p in planes]

    kept, written, probe = _run_standalone_keeping_inputs(
        tmp_path, monkeypatch, route, planes
    )

    _assert_route_taken(route, probe, len(planes))
    for k, plane in enumerate(planes):
        np.testing.assert_array_equal(plane, before[k])
        np.testing.assert_array_equal(kept[k]["g2"], np.ones((5, 3), dtype=np.float32))
    assert written["saxs_2d"].dtype == np.float32
    np.testing.assert_array_equal(written["saxs_2d"], np.full((2, 2), 3.0))
    assert written["g2"].dtype == np.float32
    assert all(
        not np.shares_memory(written[k], kept[0][k])
        for k in written
        if written[k] is not None  # None only removes a dataset
    )


@pytest.mark.parametrize("route", ["pool", "fallback", "serial"])
def test_standalone_float32_accumulator_keeps_float32_rounding(
    tmp_path, monkeypatch, route
):
    """The copy is dtype-preserving: float32 [2**24, 1, -2**24] still sums to 0.0."""
    values = (2.0**24, 1.0, -(2.0**24), 0.0)  # float32 sum is 0.0, a float64 one 1.0
    planes = [np.full(1, v, dtype=np.float32) for v in values]

    _, written, probe = _run_standalone_keeping_inputs(
        tmp_path, monkeypatch, route, planes
    )

    _assert_route_taken(route, probe, len(planes))
    assert written["saxs_2d"].dtype == np.float32
    np.testing.assert_array_equal(written["saxs_2d"], np.zeros(1, dtype=np.float32))


# ---------------------------------------------------------------------------
# Mismatched inputs are not averaged together; the reference (first accepted
# file in input order) is the output's template; merging is all-or-nothing.
# ---------------------------------------------------------------------------

SAXS_1D = hdf_key["nexus"]["saxs_1d"]
N8 = 8
# "job", not "gui": conftest would mark such ids and PR CI would skip them
ROUTES = ["job-seq", "job-par", "pool", "serial"]
_DEFAULT_IN = {
    "g2": np.ones((5, 3)),
    "saxs_2d": np.ones((2, 2)),
    "saxs_1d": np.ones(3),
    "scale": 1.0,
    "t_el": np.array([1e-6, 2e-6, 4e-6]),
    "dim": np.arange(3),
    "units": [b"1/A", b"degree"],
    "bcx": 10.0,
}


def _write_input(path, **values):
    """A real HDF5 input. ``/in/*`` is what ``_H5XF`` reads; ``/in/marker`` names
    the file, so the output (a copy of its template) shows which file that was."""
    spec = {**_DEFAULT_IN, **values}
    with h5py.File(path, "w") as f:
        f["in/marker"] = os.path.basename(path)
        for key, value in spec.items():
            f[f"in/{key}"] = value
    return str(path)


class _H5XF:
    """XpcsFile stand-in that reads its fields and coordinates from the file."""

    opened: list = []

    def __init__(self, path, fields=None):
        _H5XF.opened.append(path)
        with h5py.File(path, "r") as f:
            values = {key: f[f"in/{key}"][()] for key in f["in"]}
        self.g2 = values["g2"]
        self.saxs_2d = values["saxs_2d"]
        self.saxs_1d = {"data_raw": values["saxs_1d"]}
        self.abs_cross_section_scale = float(values["scale"])
        self.t_el = values["t_el"]
        self.bcx = float(values["bcx"])
        self.map_units = [u.decode() for u in values["units"]]
        self.qmap = type("QMap", (), {"dynamic_index_mapping": values["dim"]})()

    def clear_cache(self):
        pass


class _Deferred(Future):
    def __init__(self, pool):
        super().__init__()
        self._pool = pool

    def result(self, timeout=None):
        self._pool.drain()
        return super().result(timeout)


class _FakePool:
    """In-process stand-in for an executor: ``submit`` defers each call until a
    result is wanted, then runs every pending call (newest first when
    ``reverse``). ``broken`` refuses every submit; ``dies_at`` names the call
    (0-based submit index) whose ``result()`` raises."""

    def __init__(self, broken=False, reverse=False, dies_at=None):
        self.broken, self.reverse, self.dies_at = broken, reverse, dies_at
        self.pending, self.ran, self.submitted, self.running = [], [], [], False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def shutdown(self, wait=True, cancel_futures=False):
        if cancel_futures:
            self.pending = []

    def submit(self, fn, *args):
        if self.broken:
            raise RuntimeError("pool broke")
        future = _Deferred(self)
        self.pending.append((len(self.submitted), future, fn, args))
        self.submitted.append(args)
        return future

    def drain(self):
        jobs, self.pending = self.pending, []
        for index, future, fn, args in reversed(jobs) if self.reverse else jobs:
            self.ran.append(index)
            self.running = True
            try:
                if index == self.dies_at:
                    raise RuntimeError("worker died")
                future.set_result(fn(*args))
            except Exception as err:
                future.set_exception(err)
            finally:
                self.running = False


def _no_memory_pressure(monkeypatch):
    monkeypatch.setattr(
        average_toolbox.MemoryMonitor,
        "is_memory_pressure_high",
        staticmethod(lambda *a, **k: False),
    )


def _run(route, tmp_path, monkeypatch, names, fields=("saxs_2d",), pool=None):
    """Average ``names`` (in tmp_path) through ``route``.

    Returns ``(published, rejected)``: whether the job published, and the
    ``{name: reason}`` of every file left out, in the order they were noted.
    """
    out = tmp_path / "out.h5"
    noted = {}
    real_note = average_toolbox.note_rejection

    def spy(rejected, name, why):
        noted[str(name)] = why
        real_note(rejected, name, why)

    monkeypatch.setattr(average_toolbox, "note_rejection", spy)
    _no_memory_pressure(monkeypatch)
    pool = pool or _FakePool()
    if route.startswith("job"):
        monkeypatch.setattr(
            average_toolbox.multiprocessing,
            "cpu_count",
            lambda: 4 if route == "job-par" else 1,
        )
        monkeypatch.setattr(average_toolbox, "ThreadPoolExecutor", lambda **k: pool)
        toolbox = AverageToolbox(work_dir=str(tmp_path), flist=names, jid=JID)
        toolbox.setup(save_path=str(out), fields=list(fields))
        toolbox.run()
        assert (toolbox.status == "failed") or toolbox.rejected == noted
        if route == "job-par" and toolbox.status != "failed":
            assert pool.submitted, "the parallel route did not run"
        return toolbox.status == "finished" and out.exists(), noted
    monkeypatch.setattr(average_toolbox, "create_pool", lambda n: pool)
    try:
        average_toolbox.do_average(
            names,
            work_dir=str(tmp_path),
            save_path=str(out),
            fields=list(fields),
            n_jobs=1 if route == "serial" else 2,
        )
    except Exception as err:
        noted["<job>"] = str(err)
        return False, noted
    if route == "pool":
        assert pool.submitted, "the pool route did not run"
    return out.exists(), noted


def _inputs(tmp_path, monkeypatch, n=N8, **per_file):
    """``n`` real inputs ``f{k}.h5``; ``per_file[k]`` overrides file k's values."""
    monkeypatch.setattr(average_toolbox, "XF", _H5XF)
    names = [f"f{k}.h5" for k in range(n)]
    for k, name in enumerate(names):
        values = {
            "saxs_2d": np.full((2, 2), float(k + 1)),
            "saxs_1d": np.full(3, k + 1.0),
        }
        values.update(per_file.get(f"f{k}", {}))
        _write_input(tmp_path / name, **values)
    return names


def _out(tmp_path, key):
    with h5py.File(tmp_path / "out.h5", "r") as f:
        value = f[key][()]
    return value.decode() if isinstance(value, bytes) else value


def _assert_out(tmp_path, key, value):
    """Every element of the output's ``key`` is ``value`` (the GUI and the
    standalone routes store the averaged arrays with different leading axes)."""
    out = _out(tmp_path, key)
    np.testing.assert_allclose(out, np.full(out.shape, value))


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "coord, value",
    [
        ("t_el", np.array([1e-6, 2e-6, 8e-6])),
        ("dim", np.array([0, 2, 1])),  # dynamic_index_mapping, via the qmap
        ("units", [b"1/nm", b"degree"]),  # map_units
        ("bcx", 11.0),
    ],
)
def test_a_file_whose_coordinate_differs_is_left_out(
    tmp_path, monkeypatch, route, coord, value
):
    names = _inputs(tmp_path, monkeypatch, f3={coord: value})

    published, rejected = _run(route, tmp_path, monkeypatch, names, ("saxs_2d", "g2"))

    name = {"dim": "dynamic_index_mapping", "units": "map_units"}.get(coord, coord)
    assert published
    assert list(rejected) == ["f3.h5"]
    assert f"coordinate {name} " in rejected["f3.h5"]
    expected = np.mean([k + 1 for k in range(N8) if k != 3])
    _assert_out(tmp_path, SAXS_2D, expected)


@pytest.mark.parametrize("route", ROUTES)
def test_nan_and_roundoff_in_coordinates_do_not_reject(tmp_path, monkeypatch, route):
    t_el = np.array([1e-6, np.nan, 4e-6])
    per_file = {f"f{k}": {"t_el": t_el * (1 + 1e-9 * k)} for k in range(N8)}
    names = _inputs(tmp_path, monkeypatch, **per_file)

    published, rejected = _run(route, tmp_path, monkeypatch, names, ("saxs_2d", "g2"))

    assert published
    assert rejected == {}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "g2, reason",
    [(np.full((5, 3), 1.5), "baseline"), (np.ones((5, 0)), "has no Q bin 0")],
    ids=["baseline", "no-q-bin"],
)
def test_first_file_failing_the_baseline_hands_the_template_to_the_next(
    tmp_path, monkeypatch, route, g2, reason
):
    """f0 fails the baseline (or lacks the Q bin) and carries other coordinates:
    f1 is the reference, so later files are checked against f1 and the output
    is a copy of f1."""
    names = _inputs(
        tmp_path,
        monkeypatch,
        f0={"g2": g2, "t_el": np.array([9.0, 9.0, 9.0])},
    )

    published, rejected = _run(
        route, tmp_path, monkeypatch, names, ("saxs_2d", "saxs_1d", "g2")
    )

    assert published
    assert list(rejected) == ["f0.h5"] and rejected["f0.h5"].startswith(reason)
    assert _out(tmp_path, "in/marker") == "f1.h5"
    np.testing.assert_array_equal(_out(tmp_path, "in/t_el"), _DEFAULT_IN["t_el"])
    accepted = [k + 1.0 for k in range(1, N8)]
    _assert_out(tmp_path, SAXS_2D, np.mean(accepted))
    _assert_out(tmp_path, SAXS_1D, np.mean(accepted))


def _bad_entry(tmp_path, kind):
    if kind == "missing-parent":
        return "missing/../f0.h5"
    if kind == "directory":
        (tmp_path / "f0.h5").mkdir()
        return "f0.h5"
    os.mkfifo(tmp_path / "f0.h5")
    return "f0.h5"


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "kind",
    [
        "missing-parent",
        "directory",
        pytest.param(
            "fifo",
            marks=pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO"),
        ),
    ],
)
def test_bad_first_input_fails_alone_and_the_next_file_is_the_template(
    tmp_path, monkeypatch, caplog, route, kind
):
    caplog.set_level(logging.INFO, logger=LOGGER)
    names = _inputs(tmp_path, monkeypatch)[1:]
    os.unlink(tmp_path / "f0.h5")
    bad = _bad_entry(tmp_path, kind)

    published, rejected = _run(route, tmp_path, monkeypatch, [bad, *names])

    assert published
    assert list(rejected) == [bad]
    assert any(
        f"file {bad} failed processing" in r.getMessage() for r in caplog.records
    )
    assert _out(tmp_path, "in/marker") == "f1.h5"
    expected = np.mean([k + 1 for k in range(1, N8)])
    _assert_out(tmp_path, SAXS_2D, expected)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("bad", [0, 3])
def test_non_numeric_second_field_leaves_the_file_out_whole(
    tmp_path, monkeypatch, route, bad
):
    names = _inputs(
        tmp_path,
        monkeypatch,
        **{f"f{bad}": {"saxs_2d": np.array([[b"a", b"b"], [b"c", b"d"]])}},
    )

    published, rejected = _run(
        route, tmp_path, monkeypatch, names, ("saxs_1d", "saxs_2d")
    )

    accepted = [k + 1.0 for k in range(N8) if k != bad]
    assert published
    assert list(rejected) == [f"f{bad}.h5"]
    assert "saxs_2d" in rejected[f"f{bad}.h5"]
    _assert_out(tmp_path, SAXS_1D, np.mean(accepted))
    _assert_out(tmp_path, SAXS_2D, np.mean(accepted))
    assert _out(tmp_path, "in/marker") == ("f1.h5" if bad == 0 else "f0.h5")


@pytest.mark.parametrize("route", ROUTES)
def test_failing_addition_on_the_second_field_leaves_the_file_out_whole(
    tmp_path, monkeypatch, route
):
    big = np.full((2, 2), 1e308)
    names = _inputs(tmp_path, monkeypatch, f2={"saxs_2d": big}, f3={"saxs_2d": big})

    with np.errstate(over="raise"):
        published, rejected = _run(
            route, tmp_path, monkeypatch, names, ("saxs_1d", "saxs_2d")
        )

    assert published
    assert list(rejected) == ["f3.h5"]
    assert "saxs_2d" in rejected["f3.h5"]
    accepted = [k + 1.0 for k in range(N8) if k != 3]
    _assert_out(tmp_path, SAXS_1D, np.mean(accepted))


@pytest.mark.parametrize("route", ["job-seq", "job-par"])
def test_viewer_boolean_inputs_still_average(tmp_path, monkeypatch, route):
    per_file = {f"f{k}": {"saxs_2d": np.array([k % 2 == 0])} for k in range(N8)}
    names = _inputs(tmp_path, monkeypatch, **per_file)

    published, rejected = _run(route, tmp_path, monkeypatch, names)

    assert published and rejected == {}
    _assert_out(tmp_path, SAXS_2D, 0.5)


@pytest.mark.parametrize("route", ["pool", "serial"])
def test_standalone_complex_inputs_still_average(tmp_path, monkeypatch, route):
    values = [2 + 4j, 4 + 2j]
    per_file = {f"f{k}": {"saxs_2d": np.array([values[k % 2]])} for k in range(4)}
    names = _inputs(tmp_path, monkeypatch, n=4, **per_file)

    published, rejected = _run(route, tmp_path, monkeypatch, names)

    assert published and rejected == {}
    _assert_out(tmp_path, SAXS_2D, 3 + 3j)


@pytest.mark.parametrize("route", ["job-par", "pool"])
def test_reference_is_first_in_input_order_when_work_finishes_in_reverse(
    tmp_path, monkeypatch, route
):
    """f0 and f1 disagree on t_el: f0 (first in the list) is the reference."""
    names = _inputs(tmp_path, monkeypatch, f1={"t_el": np.array([7.0, 8.0, 9.0])})
    pool = _FakePool(reverse=True)

    published, rejected = _run(
        route, tmp_path, monkeypatch, names, ("saxs_2d", "g2"), pool
    )

    assert pool.ran[0] != 0  # really completed out of order
    assert published
    assert list(rejected) == ["f1.h5"]
    assert _out(tmp_path, "in/marker") == "f0.h5"


def _replace_with_another_file(path):
    tmp = f"{path}.new"
    _write_input(tmp, saxs_2d=np.full((2, 2), 99.0))
    os.replace(tmp, path)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("when", ["before-acceptance", "after-acceptance", "at-copy"])
def test_reference_replaced_during_the_job_fails_it_without_output(
    tmp_path, monkeypatch, route, when
):
    names = _inputs(tmp_path, monkeypatch)
    ref = str(tmp_path / "f0.h5")
    real_accept = average_toolbox.accept_coords
    real_check = average_toolbox.check_output_not_input
    calls = {"accept": 0, "writing": False}

    def accept(*args):
        calls["accept"] += 1
        if when == "before-acceptance" and calls["accept"] == 1:
            _replace_with_another_file(ref)
        why = real_accept(*args)
        if when == "after-acceptance" and calls["accept"] == 1:
            _replace_with_another_file(ref)
        return why

    real_write = average_toolbox._write_average

    def write(*args, **kwargs):
        calls["writing"] = True
        return real_write(*args, **kwargs)

    def check(*args):
        real_check(*args)
        if when == "at-copy" and calls["writing"] and calls["writing"] != "done":
            calls["writing"] = "done"
            _replace_with_another_file(ref)

    monkeypatch.setattr(average_toolbox, "accept_coords", accept)
    monkeypatch.setattr(average_toolbox, "_write_average", write)
    monkeypatch.setattr(average_toolbox, "check_output_not_input", check)

    published, rejected = _run(route, tmp_path, monkeypatch, names)

    assert not published
    assert not (tmp_path / "out.h5").exists()
    assert not [n for n in os.listdir(tmp_path) if n.endswith(".tmp")]
    if "<job>" in rejected:
        assert "reference file changed during averaging" in rejected["<job>"]


@pytest.mark.parametrize("route", ROUTES)
def test_file_changed_while_being_read_is_left_out(tmp_path, monkeypatch, route):
    names = _inputs(tmp_path, monkeypatch)

    class _ChangingXF(_H5XF):
        def __init__(self, path, fields=None):
            super().__init__(path, fields)
            if os.path.basename(path) == "f0.h5" and not hasattr(_ChangingXF, "done"):
                _ChangingXF.done = True
                _replace_with_another_file(path)

    monkeypatch.setattr(average_toolbox, "XF", _ChangingXF)

    published, rejected = _run(route, tmp_path, monkeypatch, names)

    assert published
    assert rejected == {"f0.h5": "changed while being read"}
    assert _out(tmp_path, "in/marker") == "f1.h5"


# --- the template copy reads one descriptor and checks its identity ---------


def _identity(path):
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def test_template_copy_of_a_regular_file_with_its_identity(tmp_path):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"

    assert average_toolbox._write_average(
        str(origin), str(save_path), RESULT, template_signature=_identity(origin)
    )

    with h5py.File(save_path, "r") as f:
        np.testing.assert_allclose(f[SAXS_2D][()], np.ones((1, 2, 2)))


def test_template_whose_identity_changed_fails_without_output(tmp_path):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"
    stale = _identity(origin)
    _replace_with_another_file(origin)

    with pytest.raises(RuntimeError, match="reference file changed during averaging"):
        average_toolbox._write_average(
            str(origin), str(save_path), RESULT, template_signature=stale
        )

    assert sorted(os.listdir(tmp_path)) == ["origin.h5"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO")
def test_fifo_template_is_refused_without_blocking(tmp_path):
    import threading

    fifo, save_path = tmp_path / "origin.h5", tmp_path / "out.h5"
    os.mkfifo(fifo)
    errors = []

    def write():
        try:
            average_toolbox._write_average(str(fifo), str(save_path), RESULT)
        except Exception as err:
            errors.append(err)

    worker = threading.Thread(target=write, daemon=True)
    worker.start()
    worker.join(timeout=10)
    if worker.is_alive():  # unblock the reader so the test process can exit
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
    assert not worker.is_alive(), "opening the FIFO blocked"
    assert errors and "not a regular file" in str(errors[0])
    assert sorted(os.listdir(tmp_path)) == ["origin.h5"]


def _open_fds():
    return len(os.listdir("/proc/self/fd"))


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_directory_template_is_refused_and_its_descriptor_closed(tmp_path):
    """On Linux ``os.open`` accepts a directory; the S_ISREG check on that
    descriptor must refuse it and the descriptor must be closed."""
    template, save_path = tmp_path / "origin.h5", tmp_path / "out.h5"
    template.mkdir()
    before = _open_fds()

    with pytest.raises(ValueError, match="not a regular file"):
        average_toolbox._write_average(str(template), str(save_path), RESULT)

    assert _open_fds() == before
    assert sorted(os.listdir(tmp_path)) == ["origin.h5"]


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_staging_descriptor_is_closed_when_it_cannot_be_wrapped(tmp_path, monkeypatch):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"
    real_fdopen = os.fdopen

    def fdopen(fd, mode="r", *args, **kwargs):
        if "w" in mode:
            raise OSError("cannot wrap the staging descriptor")
        return real_fdopen(fd, mode, *args, **kwargs)

    monkeypatch.setattr(average_toolbox.os, "fdopen", fdopen)
    before = _open_fds()

    with pytest.raises(OSError, match="cannot wrap"):
        average_toolbox._write_average(str(origin), str(save_path), RESULT)

    assert _open_fds() == before
    assert sorted(os.listdir(tmp_path)) == ["origin.h5"]


# --- the reader resolves each operand once: read, stamp and copy agree ------


@posix_only
@pytest.mark.parametrize("route", ["job-seq", "serial"])
def test_symlinked_parent_operand_is_the_file_read_stamped_and_copied(
    tmp_path, monkeypatch, clean_pool, route
):
    """``a/via -> b/inside``; ``a/via/../source.h5`` is ``b/source.h5`` on disk
    (lexically it would be ``a/source.h5``). The pooled read, the identity and
    the template copy must all be ``b/source.h5``."""
    a, b = tmp_path / "a", tmp_path / "b"
    (b / "inside").mkdir(parents=True)
    a.mkdir()
    (a / "via").symlink_to(b / "inside", target_is_directory=True)
    for where, value in ((a, 1.0), (b, 5.0)):
        _write_input(where / "source.h5", saxs_2d=np.full((2, 2), value))
        with h5py.File(where / "source.h5", "a") as f:
            f[SAXS_2D] = np.full((1, 2, 2), value)

    class _PooledXF(_H5XF):
        def __init__(self, path, fields=None):
            super().__init__(path, fields)
            self.saxs_2d = get(path, ["saxs_2d"], "alias", use_pool=True)["saxs_2d"]

    monkeypatch.setattr(average_toolbox, "XF", _PooledXF)
    _H5XF.opened = []
    names = ["via/../source.h5"]
    _no_memory_pressure(monkeypatch)
    out = tmp_path / "out.h5"
    if route == "serial":
        average_toolbox.do_average(
            names, work_dir=str(a), save_path=str(out), fields=["saxs_2d"], n_jobs=1
        )
    else:
        monkeypatch.setattr(average_toolbox.multiprocessing, "cpu_count", lambda: 1)
        toolbox = AverageToolbox(work_dir=str(a), flist=names, jid=JID)
        toolbox.setup(save_path=str(out), fields=["saxs_2d"])
        toolbox.run()
        assert toolbox.status == "finished"

    assert _H5XF.opened == [os.path.join(os.path.realpath(b), "source.h5")]
    with h5py.File(out, "r") as f:
        assert f["in/marker"][()].decode() == "source.h5"
        np.testing.assert_allclose(f["in/saxs_2d"][()], np.full((2, 2), 5.0))
        np.testing.assert_allclose(f[SAXS_2D][()], np.full(f[SAXS_2D].shape, 5.0))


# --- outstanding outcomes are bounded by a file-count window ----------------


@pytest.mark.parametrize("route", ["job-par", "pool"])
def test_outstanding_files_never_exceed_the_window(tmp_path, monkeypatch, route):
    """f0 blocks; later files admitted in the first window finish meanwhile. No
    further file is admitted until the blocked head is consumed, and the files
    read but not yet merged never exceed ``window_files``."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    n = 40
    names = _inputs(tmp_path, monkeypatch, n=n)
    release, lock = threading.Event(), threading.Lock()
    count = {"started": 0, "done": 0, "merged": 0, "peak": 0}
    windows = []

    class _BlockingXF(_H5XF):
        def __init__(self, path, fields=None):
            with lock:
                count["started"] += 1
                count["peak"] = max(count["peak"], count["started"] - count["merged"])
            if os.path.basename(path) == "f0.h5":
                assert release.wait(30), "the head was never released"
            super().__init__(path, fields)
            with lock:
                count["done"] += 1

    real_accept = average_toolbox.accept_coords

    def accept(*args):
        with lock:
            count["merged"] += 1
        return real_accept(*args)

    real_consume = average_toolbox._consume_in_order

    def spy_consume(submit, jobs, consume, window):
        windows.append(window)
        return real_consume(submit, jobs, consume, window)

    monkeypatch.setattr(average_toolbox, "XF", _BlockingXF)
    monkeypatch.setattr(average_toolbox, "accept_coords", accept)
    monkeypatch.setattr(average_toolbox, "_consume_in_order", spy_consume)
    monkeypatch.setattr(average_toolbox, "_BATCH_FILES", 1)
    seen = {}

    def releaser():
        # wait only for the work admitted with the head, then free the head
        deadline = time.monotonic() + 30
        while not windows or count["done"] < windows[0] - 1:
            if time.monotonic() > deadline:
                break
            time.sleep(0.01)
        time.sleep(0.2)  # a wrongly admitted file would start now
        seen["started"] = count["started"]
        release.set()

    helper = threading.Thread(target=releaser, daemon=True)
    helper.start()
    pool = ThreadPoolExecutor(max_workers=2) if route == "pool" else None
    if route == "pool":
        monkeypatch.setattr(average_toolbox, "create_pool", lambda n: pool)
    _no_memory_pressure(monkeypatch)
    out = tmp_path / "out.h5"
    if route == "pool":
        average_toolbox.do_average(
            names,
            work_dir=str(tmp_path),
            save_path=str(out),
            fields=["saxs_2d"],
            n_jobs=2,
        )
    else:
        monkeypatch.setattr(average_toolbox.multiprocessing, "cpu_count", lambda: 4)
        toolbox = AverageToolbox(work_dir=str(tmp_path), flist=names, jid=JID)
        toolbox.setup(save_path=str(out), fields=["saxs_2d"])
        toolbox.run()
        assert toolbox.status == "finished"
        assert toolbox.n_accepted == n
    helper.join(5)

    window = windows[0]
    assert window < n  # the test admits more files than one window
    assert seen["started"] == window  # nothing beyond the first window while blocked
    assert count["peak"] <= window
    assert count["merged"] == n
    _assert_out(tmp_path, SAXS_2D, np.mean(np.arange(1, n + 1)))


# --- a failed GUI batch is left out and the job goes on ----------------------


def test_viewer_batch_that_raises_is_left_out_and_the_job_finishes(
    tmp_path, monkeypatch
):
    names = _inputs(tmp_path, monkeypatch)
    real_batch = AverageToolbox._process_batch

    def batch(self, batch_indices, *args):
        if 3 in batch_indices:
            raise RuntimeError("worker crashed")
        return real_batch(self, batch_indices, *args)

    monkeypatch.setattr(AverageToolbox, "_process_batch", batch)

    published, rejected = _run("job-par", tmp_path, monkeypatch, names)

    assert published
    assert rejected == {"f3.h5": "batch failed"}
    expected = np.mean([k + 1 for k in range(N8) if k != 3])
    _assert_out(tmp_path, SAXS_2D, expected)


# --- the reference is reset with the accumulators ---------------------------


def test_standalone_fallback_replay_resets_the_reference(tmp_path, monkeypatch):
    """f0 is accepted in the pool pass, a worker dies, and the replay rejects
    f0 (its baseline changed): the template must then be f1, not f0."""
    names = _inputs(tmp_path, monkeypatch, n=4)
    reads = {"f0": 0}

    class _SecondReadFailsXF(_H5XF):
        def __init__(self, path, fields=None):
            super().__init__(path, fields)
            if os.path.basename(path) == "f0.h5":
                reads["f0"] += 1
                if reads["f0"] > 1:
                    self.g2 = np.full((5, 3), 1.5)

    monkeypatch.setattr(average_toolbox, "XF", _SecondReadFailsXF)

    published, rejected = _run(
        "pool", tmp_path, monkeypatch, names, pool=_FakePool(dies_at=1)
    )

    assert reads["f0"] == 2  # read by the pool pass, then by the replay
    assert published
    assert list(rejected) == ["f0.h5"]
    assert _out(tmp_path, "in/marker") == "f1.h5"
    _assert_out(tmp_path, SAXS_2D, np.mean([2.0, 3.0, 4.0]))


@pytest.mark.parametrize("route", ["job-seq", "job-par"])
def test_viewer_job_starts_from_an_empty_reference(tmp_path, monkeypatch, route):
    """A reference left on the job object (an earlier run) is not reused."""
    names = _inputs(tmp_path, monkeypatch)
    stale = _write_input(tmp_path / "stale.h5", t_el=np.array([9.0, 9.0, 9.0]))
    real_init = AverageToolbox.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        self._ref = {
            "path": stale,
            "coords": {"t_el": np.array([9.0, 9.0, 9.0])},
            "signature": None,
        }

    monkeypatch.setattr(AverageToolbox, "__init__", init)

    published, rejected = _run(route, tmp_path, monkeypatch, names, ("saxs_2d", "g2"))

    assert published and rejected == {}
    assert _out(tmp_path, "in/marker") == "f0.h5"


# --- real XpcsFile inputs: coordinates resolve, the real process pool runs ---

NEXUS = hdf_key["nexus"]


def _nexus_input(path, t0=1e-3, saxs=1.0):
    """A small NeXus file a real ``XpcsFile`` loads (multitau + qmap)."""
    with h5py.File(path, "w") as f:
        for name in ("mask", "dqmap", "sqmap"):
            f[NEXUS[name]] = np.ones((8, 8), dtype=np.int32)
        for name in ("dqlist", "sqlist"):
            f[NEXUS[name]] = np.array([0.01, 0.02, 0.03])
        for name in ("dplist", "splist"):
            f[NEXUS[name]] = np.array([0.0])
        for name in ("dynamic_index_mapping", "static_index_mapping"):
            f[NEXUS[name]] = np.arange(3)
        for name in ("dynamic_num_pts", "static_num_pts"):
            f[NEXUS[name]] = np.array([3, 1])
        f[NEXUS["map_names"]] = [b"q", b"phi"]
        f[NEXUS["map_units"]] = [b"1/A", b"degree"]
        for name, value in (
            ("bcx", 4.0),
            ("bcy", 4.0),
            ("X_energy", 10.0),
            ("pixel_size", 75e-6),
            ("det_dist", 5.0),
        ):
            f[NEXUS[name]] = value
        f[NEXUS["g2"]] = np.ones((5, 3))
        f[NEXUS["g2_err"]] = np.full((5, 3), 0.01)
        f[NEXUS["tau"]] = np.arange(1, 6, dtype=float)
        for name, value in (("t0", t0), ("t1", t0), ("stride_frame", 1)):
            f[NEXUS[name]] = value
        f[NEXUS["avg_frame"]] = 1
        f[NEXUS["saxs_2d"]] = np.full((1, 8, 8), saxs)
        f[NEXUS["saxs_1d"]] = np.ones((1, 3))
        f[NEXUS["Int_t"]] = np.ones((2, 3))
        f[NEXUS["Iqp"]] = np.ones((2, 3))
    return str(path)


def test_real_xpcs_file_exposes_every_compared_coordinate(tmp_path, clean_pool):
    from xpcsviewer.module.average_checks import coords_of
    from xpcsviewer.xpcs_file import XpcsFile

    fields = ["saxs_2d", "saxs_1d", "g2", "g2_err"]
    xf = XpcsFile(_nexus_input(tmp_path / "f0.h5"), fields=fields)

    coords = coords_of(xf, fields)

    assert getattr(xf.qmap, "is_loaded", False)  # the file's qmap, not a fallback
    assert [name for name, value in coords.items() if value is None] == []
    np.testing.assert_allclose(coords["t_el"], 1e-3 * np.arange(1, 6))


@pytest.mark.parametrize("route", ["job-seq", "process-pool"])
def test_real_files_with_another_delay_axis_are_left_out(
    tmp_path, monkeypatch, caplog, clean_pool, route
):
    """Real XpcsFile reads; on ``process-pool`` the real process pool runs it."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    caplog.set_level(logging.INFO, logger=CHECKS_LOGGER)
    names = [f"f{k}.h5" for k in range(4)]
    for k, name in enumerate(names):
        _nexus_input(tmp_path / name, t0=2e-3 if k == 2 else 1e-3, saxs=k + 1.0)
    out = tmp_path / "out.h5"
    fields = ["saxs_2d", "g2"]
    if route == "process-pool":
        average_toolbox.do_average(
            names, work_dir=str(tmp_path), save_path=str(out), fields=fields, n_jobs=2
        )
        assert "Using parallel processing with 2 workers" in caplog.text
        assert "falling back to serial" not in caplog.text
    else:
        _no_memory_pressure(monkeypatch)
        monkeypatch.setattr(average_toolbox.multiprocessing, "cpu_count", lambda: 1)
        toolbox = AverageToolbox(work_dir=str(tmp_path), flist=names, jid=JID)
        toolbox.setup(save_path=str(out), fields=fields)
        toolbox.run()
        assert toolbox.status == "finished"
        assert list(toolbox.rejected) == ["f2.h5"]

    assert "average: f2.h5 left out: coordinate t_el does not match" in caplog.text
    with h5py.File(out, "r") as f:
        saxs = f[SAXS_2D][()]
    np.testing.assert_allclose(saxs, np.full(saxs.shape, np.mean([1.0, 2.0, 4.0])))


# ---------------------------------------------------------------------------
# The publish gate, the resolved destination and the staging file's owner.
# ---------------------------------------------------------------------------


def _recording_evictions(monkeypatch):
    evicted = []
    monkeypatch.setattr(average_toolbox, "evict_file", evicted.append)
    monkeypatch.setattr(average_toolbox, "evict_cached_file", lambda path: None)
    return evicted


def test_a_refusing_gate_publishes_nothing_and_evicts_nothing(tmp_path, monkeypatch):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"
    save_path.write_bytes(b"previous average")
    evicted = _recording_evictions(monkeypatch)

    published = average_toolbox._write_average(
        str(origin), str(save_path), RESULT, publish_gate=lambda publish: False
    )

    assert published is False
    assert evicted == []
    assert save_path.read_bytes() == b"previous average"
    assert sorted(os.listdir(tmp_path)) == ["origin.h5", "out.h5"]


def test_a_raising_gate_leaves_no_staging_file(tmp_path):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"

    def gate(publish):
        raise RuntimeError("gate broke")

    with pytest.raises(RuntimeError, match="gate broke"):
        average_toolbox._write_average(
            str(origin), str(save_path), RESULT, publish_gate=gate
        )

    assert sorted(os.listdir(tmp_path)) == ["origin.h5"]


def test_a_gate_claiming_success_without_publishing_is_an_error(tmp_path, monkeypatch):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"
    evicted = _recording_evictions(monkeypatch)

    with pytest.raises(RuntimeError, match="publish"):
        average_toolbox._write_average(
            str(origin), str(save_path), RESULT, publish_gate=lambda publish: True
        )

    assert evicted == []
    assert sorted(os.listdir(tmp_path)) == ["origin.h5"]


def test_a_gate_that_runs_publish_reports_it(tmp_path):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"

    def gate(publish):
        publish()
        return True

    assert average_toolbox._write_average(
        str(origin), str(save_path), RESULT, publish_gate=gate
    )
    with h5py.File(save_path, "r") as f:
        np.testing.assert_allclose(f[SAXS_2D][()], RESULT["saxs_2d"])


@posix_only
def test_symlinked_parent_then_dotdot_stages_renames_and_evicts_one_entry(
    tmp_path, monkeypatch
):
    """``link/../out.h5`` is ``real/out.h5`` on disk, never ``tmp/out.h5``."""
    origin = _template(tmp_path)
    (tmp_path / "real" / "sub").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "real" / "sub")
    evicted = _recording_evictions(monkeypatch)
    entry = str(tmp_path / "real" / "out.h5")
    staged = []
    real_put = average_toolbox.put

    def spy(path, result, **kwargs):
        staged.append(os.path.dirname(path))
        return real_put(path, result, **kwargs)

    monkeypatch.setattr(average_toolbox, "put", spy)

    average_toolbox._write_average(
        str(origin), str(tmp_path / "link" / ".." / "out.h5"), RESULT
    )

    assert staged == [str(tmp_path / "real")]
    assert os.path.exists(entry)
    assert not (tmp_path / "out.h5").exists()
    assert entry in evicted


@posix_only
def test_a_symlinked_output_is_replaced_as_a_link_and_its_entry_evicted(
    tmp_path, monkeypatch
):
    """os.replace swaps the link itself; its old target stays as it was."""
    origin = _template(tmp_path)
    target = tmp_path / "target.h5"
    target.write_bytes(b"old")
    os.chmod(target, 0o640)
    out = tmp_path / "out.h5"
    out.symlink_to(target)
    evicted = _recording_evictions(monkeypatch)

    average_toolbox._write_average(str(origin), str(out), RESULT)

    assert not out.is_symlink()
    assert _mode(out) == 0o640  # the mode of the file the link showed
    assert target.read_bytes() == b"old"
    assert str(out) in evicted


@posix_only  # Windows collapses ".." lexically, so the path is valid there
def test_missing_parent_then_dotdot_is_refused_and_writes_nothing(tmp_path):
    origin = _template(tmp_path)

    with pytest.raises(FileNotFoundError):
        average_toolbox._write_average(
            str(origin), str(tmp_path / "missing" / ".." / "out.h5"), RESULT
        )

    assert sorted(os.listdir(tmp_path)) == ["origin.h5"]


def test_a_staging_name_already_taken_is_not_removed(tmp_path, monkeypatch):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"
    token = MagicMock(hex="feedface")
    monkeypatch.setattr(average_toolbox.uuid, "uuid4", lambda: token)
    squatter = tmp_path / "out.h5.feedface.tmp"
    squatter.write_bytes(b"someone else's file")

    with pytest.raises(FileExistsError):
        average_toolbox._write_average(str(origin), str(save_path), RESULT)

    assert squatter.read_bytes() == b"someone else's file"
    assert not save_path.exists()


@pytest.mark.parametrize("route", ROUTES)
def test_an_unexpected_error_while_summing_publishes_nothing(
    tmp_path, monkeypatch, route
):
    """Not a data error, so no file is left out for it: the whole job fails.
    Raised once, so that a replay would succeed and hide it."""
    names = _inputs(tmp_path, monkeypatch)
    copier = "_float64_copy" if route.startswith("job") else "_owned_copy"
    real_copy = getattr(average_toolbox, copier)
    calls = []

    def fail_once(data):
        calls.append(data)
        if len(calls) == 1:
            raise MemoryError("no room for the sums")
        return real_copy(data)

    monkeypatch.setattr(average_toolbox, copier, fail_once)
    jobs = []
    real_run = AverageToolbox.run
    monkeypatch.setattr(
        AverageToolbox, "run", lambda self: (jobs.append(self), real_run(self))
    )

    published, noted = _run(route, tmp_path, monkeypatch, names)

    assert not published
    assert not (tmp_path / "out.h5").exists()
    if route.startswith("job"):
        assert [job.status for job in jobs] == ["failed"]
        assert noted == {}
    else:
        assert noted == {"<job>": "no room for the sums"}


def test_a_killed_parallel_job_plots_only_the_files_it_merged(tmp_path, monkeypatch):
    names = _inputs(tmp_path, monkeypatch)
    _no_memory_pressure(monkeypatch)
    monkeypatch.setattr(average_toolbox.multiprocessing, "cpu_count", lambda: 4)
    pool = _FakePool()
    monkeypatch.setattr(average_toolbox, "ThreadPoolExecutor", lambda **k: pool)
    toolbox = AverageToolbox(work_dir=str(tmp_path), flist=names, jid=JID)
    toolbox.setup(save_path=str(tmp_path / "out.h5"), fields=["saxs_2d"])
    merged = []

    def kill_after_three(data):
        merged.append(data)
        if len(merged) == 3:
            toolbox.kill()

    toolbox.signals.values.connect(kill_after_three)

    toolbox.run()

    assert pool.submitted, "the parallel route did not run"
    assert toolbox.status == "killed"
    assert toolbox.ptr == 3


# ---------------------------------------------------------------------------
# Too little RAM to read an input is not the file's fault: the job fails. Each
# error is raised once, so that a retry or a fallback would succeed and hide it
# (except SAXS 2D, which the reader itself retries: there it keeps failing).
# ---------------------------------------------------------------------------


def _record_jobs(monkeypatch):
    jobs = []
    real_run = AverageToolbox.run
    monkeypatch.setattr(
        AverageToolbox, "run", lambda self: (jobs.append(self), real_run(self))
    )
    return jobs


@pytest.mark.parametrize("route", [*ROUTES, "fallback"])
def test_an_input_too_large_to_read_publishes_nothing(tmp_path, monkeypatch, route):
    names = _inputs(tmp_path, monkeypatch)
    raised = []

    class _TooLargeOnceXF(_H5XF):
        def __init__(self, path, fields=None):
            if path.endswith("f2.h5") and not raised:
                raised.append(path)
                raise MemoryError("no room to read")
            super().__init__(path, fields)

    monkeypatch.setattr(average_toolbox, "XF", _TooLargeOnceXF)
    jobs = _record_jobs(monkeypatch)
    pool = _FakePool(broken=route == "fallback")

    published, noted = _run(
        "pool" if route == "fallback" else route,
        tmp_path,
        monkeypatch,
        names,
        pool=pool,
    )

    assert raised and not published
    assert not (tmp_path / "out.h5").exists()
    if route.startswith("job"):
        assert [job.status for job in jobs] == ["failed"]
        assert noted == {}
    else:
        assert noted == {"<job>": "no room to read"}


@pytest.mark.parametrize("route", ["job-seq", "serial"])
# the field, qmap and lazy SAXS 2D readers
@pytest.mark.parametrize("dataset", ["g2", "dqlist", "saxs_2d"])
def test_the_real_readers_do_not_hide_an_input_too_large_to_read(
    tmp_path, monkeypatch, clean_pool, route, dataset
):
    names = [f"f{k}.h5" for k in range(4)]
    for k, name in enumerate(names):
        _nexus_input(tmp_path / name, saxs=k + 1.0)
    target = "/" + NEXUS[dataset].lstrip("/")
    raised = []
    real_getitem = h5py.Dataset.__getitem__

    def getitem(self, *args, **kwargs):
        again = dataset == "saxs_2d" or not raised
        if again and self.name == target and self.file.filename.endswith("f2.h5"):
            raised.append(self.name)
            raise MemoryError("no room to read")
        return real_getitem(self, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", getitem)
    jobs = _record_jobs(monkeypatch)

    published, noted = _run(route, tmp_path, monkeypatch, names, ("saxs_2d", "g2"))

    assert raised and not published
    assert not (tmp_path / "out.h5").exists()
    if route == "job-seq":
        assert [job.status for job in jobs] == ["failed"]
        assert noted == {}
    else:
        assert noted == {"<job>": "no room to read"}


def test_a_pool_route_merge_error_is_not_replayed(tmp_path, monkeypatch):
    """Raised once and not a MemoryError: a serial replay would publish."""
    names = _inputs(tmp_path, monkeypatch)
    real_accept = average_toolbox.accept_coords
    calls = []

    def fail_once(*args):
        calls.append(args)
        if len(calls) == 2:
            raise RuntimeError("merge bug")
        return real_accept(*args)

    monkeypatch.setattr(average_toolbox, "accept_coords", fail_once)

    published, noted = _run("pool", tmp_path, monkeypatch, names)

    assert not published
    assert not (tmp_path / "out.h5").exists()
    assert noted == {"<job>": "merge bug"}


# ---------------------------------------------------------------------------
# A lazy array is read by the reader, inside its identity check, not at merge.
# ---------------------------------------------------------------------------


def _lazy_saxs_2d(monkeypatch, on_read):
    """f2's ``saxs_2d`` is only read when converted; ``on_read(path)`` runs then."""

    class _Lazy:
        def __init__(self, path, data):
            self.path, self.data = path, data

        def __array__(self, dtype=None, copy=None):
            on_read(self.path)
            return self.data

    class _LazyXF(_H5XF):
        def __init__(self, path, fields=None):
            super().__init__(path, fields)
            if path.endswith("f2.h5"):
                self.saxs_2d = _Lazy(path, self.saxs_2d)

    monkeypatch.setattr(average_toolbox, "XF", _LazyXF)


@pytest.mark.parametrize("route", ROUTES)
def test_a_file_replaced_during_a_lazy_read_is_left_out(tmp_path, monkeypatch, route):
    names = _inputs(tmp_path, monkeypatch)

    def replace_file(path):
        _write_input(tmp_path / "new", saxs_2d=np.full((2, 2), 100.0))
        os.replace(tmp_path / "new", path)

    _lazy_saxs_2d(monkeypatch, replace_file)

    published, rejected = _run(route, tmp_path, monkeypatch, names)

    assert published
    assert rejected == {"f2.h5": "changed while being read"}
    _assert_out(tmp_path, SAXS_2D, np.mean([1, 2, 4, 5, 6, 7, 8]))


@pytest.mark.parametrize("route", ROUTES)
def test_a_lazy_array_too_large_to_read_publishes_nothing(tmp_path, monkeypatch, route):
    names = _inputs(tmp_path, monkeypatch)
    raised = []

    def too_large_once(path):
        if not raised:
            raised.append(path)
            raise MemoryError("no room to read")

    _lazy_saxs_2d(monkeypatch, too_large_once)

    published, noted = _run(route, tmp_path, monkeypatch, names)

    assert raised and not published
    assert not (tmp_path / "out.h5").exists()
    assert noted == ({} if route.startswith("job") else {"<job>": "no room to read"})


def test_a_failed_parallel_job_cancels_the_batches_still_queued(tmp_path, monkeypatch):
    names = _inputs(tmp_path, monkeypatch)
    _no_memory_pressure(monkeypatch)
    monkeypatch.setattr(average_toolbox.multiprocessing, "cpu_count", lambda: 4)
    release = threading.Event()
    read = []

    class _HeldXF(_H5XF):
        def __init__(self, path, fields=None):
            read.append(os.path.basename(path))
            if path.endswith("f0.h5"):
                raise MemoryError("no room to read")
            release.wait(10)  # keeps the four workers busy, the rest queued
            super().__init__(path, fields)

    class _Executor(ThreadPoolExecutor):
        def shutdown(self, wait=True, *, cancel_futures=False):
            super().shutdown(wait=False, cancel_futures=cancel_futures)
            release.set()
            super().shutdown(wait=wait)

    monkeypatch.setattr(average_toolbox, "XF", _HeldXF)
    monkeypatch.setattr(average_toolbox, "ThreadPoolExecutor", _Executor)
    toolbox = AverageToolbox(work_dir=str(tmp_path), flist=names, jid=JID)
    toolbox.setup(save_path=str(tmp_path / "out.h5"), fields=["saxs_2d"])

    toolbox.run()

    assert toolbox.status == "failed"
    assert not {"f5.h5", "f6.h5", "f7.h5"} & set(read), read
