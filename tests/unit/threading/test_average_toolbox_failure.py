"""A failing average job must be released: logged, marked, and signalled."""

import logging
import os
import re
import time
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest

from xpcsviewer.fileIO.aps_8idi import key as hdf_key
from xpcsviewer.module import average_toolbox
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

    def validate(g2, q_idx):
        val = float(np.mean(g2[-3:, q_idx]))
        return blmax >= val >= blmin, val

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
        lambda args: (True, 1.0, {"saxs_2d": np.ones((2, 2))}, 1.0),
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
