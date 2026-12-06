"""The status bar says how many inputs an average used when some were left out."""

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gui


def _poll(viewer, n_accepted, rejected, n_files=3, status="finished"):
    worker = SimpleNamespace(
        status=status,
        n_accepted=n_accepted,
        rejected=rejected,
        model=[f"f{k}.h5" for k in range(n_files)],
    )
    viewer.vk = SimpleNamespace(avg_worker=worker, update_avg_info=lambda: None)
    viewer.statusbar.clearMessage()
    viewer._poll_avg_job()
    return viewer.statusbar.currentMessage()


def test_rejections_are_counted_in_the_status_bar(shared_viewer):
    message = _poll(shared_viewer, 2, {"f1.h5": "baseline 1.5 is outside [0.95, 1.05]"})

    assert message == "Averaging finished: 2 of 3 files used; see the log"


def test_no_rejection_leaves_the_status_bar_alone(shared_viewer):
    assert _poll(shared_viewer, 3, {}) == ""


def test_zero_accepted_shows_only_the_no_valid_dataset_message(shared_viewer):
    message = _poll(shared_viewer, 0, {f"f{k}.h5": "failed" for k in range(3)})

    assert message == "Averaging finished: no valid dataset; no output written"


@pytest.mark.parametrize("status", ["killed", "running"])
def test_other_states_do_not_count_files(shared_viewer, status):
    assert _poll(shared_viewer, 1, {"f1.h5": "x"}, status=status) == ""


def _ended(viewer, job, detached=True):
    retired = []

    def retire_avg_job(jid):
        retired.append(jid)
        return job if detached else None

    viewer.vk = SimpleNamespace(retire_avg_job=retire_avg_job)
    viewer.statusbar.clearMessage()
    viewer._on_avg_job_ended(job.jid)
    assert retired == [job.jid]
    return viewer.statusbar.currentMessage()


@pytest.mark.parametrize("status", ["finished", "failed", "killed"])
def test_a_detached_job_names_its_output_file(shared_viewer, status):
    job = SimpleNamespace(
        jid="j1", status=status, destination="/data/AvgA.h5", n_accepted=2
    )

    message = _ended(shared_viewer, job)

    assert message == f"Averaging job for /data/AvgA.h5 {status}"


def test_a_detached_job_without_valid_data_says_nothing_was_written(shared_viewer):
    job = SimpleNamespace(
        jid="j4", status="finished", destination="/data/AvgA.h5", n_accepted=0
    )

    assert _ended(shared_viewer, job) == (
        "Averaging job for /data/AvgA.h5 finished: no valid dataset; no output written"
    )


def test_the_current_job_ending_leaves_the_status_bar_to_the_poll(shared_viewer):
    job = SimpleNamespace(
        jid="j2", status="finished", destination="/data/AvgB.h5", n_accepted=2
    )

    assert _ended(shared_viewer, job, detached=False) == ""


def test_a_job_ending_after_the_kernel_is_gone_is_ignored(shared_viewer):
    shared_viewer.vk = None
    shared_viewer._on_avg_job_ended("j3")
    shared_viewer._on_avg_values(("j3", 1.0))
