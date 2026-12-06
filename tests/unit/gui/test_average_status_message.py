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
