"""A failing average job must be released: logged, marked, and signalled."""

import functools
import logging
import os
import re
import time
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest

from xpcsviewer.fileIO.aps_8idi import key as hdf_key
from xpcsviewer.fileIO.hdf_reader import _connection_pool, batch_read_fields, get
from xpcsviewer.fileIO.hdf_reader_enhanced import ReadAheadCache
from xpcsviewer.module import average_toolbox
from xpcsviewer.module.average_checks import check_baseline
from xpcsviewer.module.average_toolbox import AverageToolbox
from xpcsviewer.xpcs_viewer import XpcsViewer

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
    with h5py.File(tmp_path / "f0_0001.h5", "w") as f:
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
    assert sorted(os.listdir(tmp_path)) == ["f0_0001.h5", "out.h5"]


def test_failed_write_leaves_no_output_file(tmp_path, monkeypatch):
    save_path = tmp_path / "out.h5"
    toolbox, events = _average_job(tmp_path, monkeypatch, save_path)
    monkeypatch.setattr(average_toolbox, "put", _failing_put)

    toolbox.run()

    assert toolbox.status == "failed"
    assert events["finished"] == 1
    assert sorted(os.listdir(tmp_path)) == ["f0_0001.h5"]


def test_failed_write_keeps_the_previous_output(tmp_path, monkeypatch):
    save_path = tmp_path / "out.h5"
    save_path.write_bytes(b"previous average")
    toolbox, events = _average_job(tmp_path, monkeypatch, save_path)
    monkeypatch.setattr(average_toolbox, "put", _failing_put)

    toolbox.run()

    assert toolbox.status == "failed"
    assert events["finished"] == 1
    assert save_path.read_bytes() == b"previous average"
    assert sorted(os.listdir(tmp_path)) == ["f0_0001.h5", "out.h5"]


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
def test_gui_job_refuses_an_output_that_became_an_input_during_put(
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


def test_existing_output_keeps_its_permissions(tmp_path):
    origin, save_path = _template(tmp_path), tmp_path / "out.h5"
    save_path.write_bytes(b"previous average")
    os.chmod(save_path, 0o640)

    average_toolbox._write_average(str(origin), str(save_path), RESULT)

    assert _mode(save_path) == 0o640
    with h5py.File(save_path, "r") as f:
        np.testing.assert_allclose(f[SAXS_2D][()], np.ones((1, 2, 2)))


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
    h5py.File(tmp_path / toolbox.model[0], "w").close()  # the metadata template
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
def test_gui_job_rejects_a_file_without_the_q_bin(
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

    class _Executor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, it):
            if route == "fallback":
                raise RuntimeError("pool broke")
            return [fn(x) for x in it]

    def fake_create_pool(max_workers):
        pools.append(max_workers)
        return _Executor()

    monkeypatch.setattr(average_toolbox, "create_pool", fake_create_pool)
    names = [f"f{k}.h5" for k in range(n_files)]
    h5py.File(tmp_path / names[0], "w").close()  # the metadata template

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
    """The pool's second outcome breaks the merge after the first was summed."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    caplog.set_level(logging.INFO, logger=CHECKS_LOGGER)
    monkeypatch.setattr(average_toolbox, "XF", _qbin_xf(short=3))
    written = _capture_put(monkeypatch)

    class _Executor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, it):
            outcomes = [fn(x) for x in it]
            outcomes[1] = average_toolbox._FileOutcome("accepted", 1.0, 1.0, {})
            return outcomes

    monkeypatch.setattr(average_toolbox, "create_pool", lambda n: _Executor())
    names = [f"f{k}.h5" for k in range(4)]
    h5py.File(tmp_path / names[0], "w").close()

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
    assert len(left_out) == 1  # the broken merge stopped before file 3
    assert np.isnan(baseline[3])
    np.testing.assert_array_equal(baseline[:3], np.ones(3))
    np.testing.assert_allclose(written["saxs_2d"], np.full((2, 2), 2.0))
    np.testing.assert_allclose(written["saxs_1d"], np.full(3, 14 / 6))


@pytest.mark.parametrize(
    "outcome",
    [
        average_toolbox._FileOutcome("accepted", 1.0, 2.0, {"g2": np.ones(3)}),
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


def _run_standalone_keeping_inputs(tmp_path, monkeypatch, route, planes):
    """Run the module-level do_average over fake files whose arrays the test keeps.

    ``planes[k]`` is file k's ``saxs_2d`` (float32); ``g2`` is 1 so every file
    passes the baseline. Needs >= 4 planes for the pool routes (do_average pools
    only from 4 files). Returns (kept arrays per file, written result, probe),
    where ``probe`` counts fake-executor ``map`` calls and ``XF`` constructions.
    """
    probe = {"map": 0, "xf": 0}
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

    class _Executor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, it):
            probe["map"] += 1
            if route == "fallback":
                raise RuntimeError("pool broke")
            return [fn(x) for x in it]  # in-process: the arrays are not pickled

    monkeypatch.setattr(average_toolbox, "create_pool", lambda n: _Executor())
    names = [f"f{k}.h5" for k in range(len(planes))]
    h5py.File(tmp_path / names[0], "w").close()  # the metadata template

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
    # pool: map ran every file; fallback: map raised, then the serial replay ran
    # every file; serial: the pool was never reached
    assert probe["map"] == (0 if route == "serial" else 1)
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
    assert all(not np.shares_memory(written[k], kept[0][k]) for k in written)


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
