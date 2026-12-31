"""Shared GUI fixtures: one real viewer per test module, reset for every test."""

import pytest

from tests.unit.gui.helpers import GOOD_G2, _file_with_g2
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


@pytest.fixture
def open_folder(shared_viewer, monkeypatch):
    """``open_folder(folder, targets)``: the shared viewer on ``folder`` with ``targets`` loaded (not preloaded)."""
    window = shared_viewer
    monkeypatch.setattr(window.recent_paths_manager, "add_path", lambda path: None)
    monkeypatch.setattr(window, "init_async_kernel", lambda: None)
    # the timer of a toast keeps the closed window alive for later test modules
    monkeypatch.setattr(window.toast_manager, "show_success", lambda *_, **__: None)

    def _open(folder, targets):
        window.load_path(str(folder))  # sets work_dir, vk.path and the source list
        window.vk.add_target(list(targets), preload=False)
        window.update_box(window.vk.target, mode="target")
        assert (
            window.work_dir.text() == window.vk.path
        )  # reload_source needs this (else it calls load_path)
        return window

    return _open


def _viewer_on(open_folder, folder, names):
    for name in names:
        _file_with_g2(folder, GOOD_G2, name)  # real files: every one loads
    return open_folder(folder, names)


@pytest.fixture
def viewer3(open_folder, tmp_path):
    """Three targets a.hdf, b.hdf, c.hdf (also the source list)."""
    return _viewer_on(open_folder, tmp_path, ["a.hdf", "b.hdf", "c.hdf"])


@pytest.fixture
def viewer1(open_folder, tmp_path):
    return _viewer_on(open_folder, tmp_path, ["a.hdf"])


@pytest.fixture
def viewer0(open_folder, tmp_path):
    """No target; a.hdf is in the source list."""
    _file_with_g2(tmp_path, GOOD_G2, "a.hdf")
    return open_folder(tmp_path, [])
