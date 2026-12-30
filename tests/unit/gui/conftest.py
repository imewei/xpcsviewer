"""Shared GUI fixtures: one real viewer per test module, reset for every test."""

import pytest

from xpcsviewer.xpcs_viewer import XpcsViewer

# viewers whose workers did not finish: freeing one waits for them with no timeout
_held = []


@pytest.fixture(scope="module")
def _module_viewer(qapp, destroy_window):
    """Build the real viewer once per module (about 30 s each time)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(XpcsViewer, "_restore_session", lambda self: None)
        patch.setattr(XpcsViewer, "closeEvent", lambda self, event: event.accept())
        window = XpcsViewer()
        initial = {
            "start_wd": window.start_wd,
            "work_dir": window.work_dir.text(),
            "avg_save_path": window.avg_save_path.text(),
            "avg_save_name": window.avg_save_name.text(),
        }
        yield window, initial
        window.close()
        # deleteLater() alone is never dispatched outside an event loop, and a
        # live viewer is restyled by every later theme switch in the process
        if window.thread_pool.waitForDone(5000):
            # the unit conftest then collects, once the test has let go of it
            destroy_window(qapp, window)
        else:
            _held.append(window)


@pytest.fixture
def shared_viewer(_module_viewer):
    """The module's viewer, put back to its start-up state."""
    window, initial = _module_viewer
    window.vk = None
    window.start_wd = initial["start_wd"]
    window.avg_save_path.setText(initial["avg_save_path"])
    window.avg_save_name.setText(initial["avg_save_name"])
    window.tabWidget.blockSignals(True)  # no update_plot against a stale kernel
    window.tabWidget.setCurrentIndex(0)
    window.tabWidget.blockSignals(False)
    window.work_dir.setText(initial["work_dir"])
    return window
