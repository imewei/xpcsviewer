"""The status bar says how many inputs an average used when some were left out."""

from types import SimpleNamespace

import pytest

from xpcsviewer.xpcs_viewer import XpcsViewer


class _StatusBar:
    message = ""

    def showMessage(self, text, timeout=0):
        self.message = text


def _viewer(vk):
    """The state the real XpcsViewer averaging slots read, without a window."""
    return SimpleNamespace(
        vk=vk, statusbar=_StatusBar(), timer=SimpleNamespace(stop=lambda: None)
    )


def _poll(n_accepted, rejected, n_files=3, status="finished"):
    worker = SimpleNamespace(
        status=status,
        n_accepted=n_accepted,
        rejected=rejected,
        model=[f"f{k}.h5" for k in range(n_files)],
    )
    viewer = _viewer(SimpleNamespace(avg_worker=worker, update_avg_info=lambda: None))
    XpcsViewer._poll_avg_job(viewer)
    return viewer.statusbar.message


def test_rejections_are_counted_in_the_status_bar():
    message = _poll(2, {"f1.h5": "baseline 1.5 is outside [0.95, 1.05]"})

    assert message == "Averaging finished: 2 of 3 files used; see the log"


def test_no_rejection_leaves_the_status_bar_alone():
    assert _poll(3, {}) == ""


def test_zero_accepted_shows_only_the_no_valid_dataset_message():
    message = _poll(0, {f"f{k}.h5": "failed" for k in range(3)})

    assert message == "Averaging finished: no valid dataset; no output written"


@pytest.mark.parametrize("status", ["killed", "running"])
def test_other_states_do_not_count_files(status):
    assert _poll(1, {"f1.h5": "x"}, status=status) == ""


def _job(jid, status="finished", n_accepted=2, rejected=None):
    return SimpleNamespace(
        jid=jid,
        status=status,
        destination="/data/AvgA.h5",
        n_accepted=n_accepted,
        rejected=rejected or {},
        model=["f0.h5", "f1.h5", "f2.h5"],
    )


def _ended(job, detached=True):
    retired = []

    def retire_avg_job(jid):
        retired.append(jid)
        return job if detached else None

    viewer = _viewer(SimpleNamespace(retire_avg_job=retire_avg_job))
    XpcsViewer._on_avg_job_ended(viewer, job.jid)
    assert retired == [job.jid]
    return viewer.statusbar.message


@pytest.mark.parametrize("status", ["finished", "failed", "killed"])
def test_a_detached_job_names_its_output_file(status):
    message = _ended(_job("j1", status))

    assert message == f"Averaging job for /data/AvgA.h5 {status}"


def test_a_detached_job_counts_the_files_it_left_out():
    job = _job("j5", rejected={"f1.h5": "x"})

    assert _ended(job) == (
        "Averaging job for /data/AvgA.h5 finished: 2 of 3 files used; see the log"
    )


def test_a_detached_job_without_valid_data_says_nothing_was_written():
    job = _job("j4", n_accepted=0, rejected={"f0.h5": "x"})

    assert _ended(job) == (
        "Averaging job for /data/AvgA.h5 finished: no valid dataset; no output written"
    )


def test_the_current_job_ending_leaves_the_status_bar_to_the_poll():
    assert _ended(_job("j2"), detached=False) == ""


def test_a_job_ending_after_the_kernel_is_gone_is_ignored():
    viewer = _viewer(None)
    XpcsViewer._on_avg_job_ended(viewer, "j3")
    XpcsViewer._on_avg_values(viewer, ("j3", 1.0))
    assert viewer.statusbar.message == ""
