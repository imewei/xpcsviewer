"""Fixtures shared by the unit tests."""

import gc
import os
import sys
import warnings

import pytest
import shiboken6
from qtpy import QtCore, QtWidgets
from qtpy.compat import isalive

from xpcsviewer.fileIO.hdf_reader import clear_connection_pool


@pytest.fixture
def clean_pool():
    """Drop pooled handles and cached batch reads around each real-file test."""
    clear_connection_pool()
    yield
    clear_connection_pool()


def _main_windows():
    # main windows only: code keeps using its parentless dialogs after a test
    # (pending timers on the progress dialog)
    app = QtWidgets.QApplication.instance()
    if app is None:
        return []
    return [w for w in app.topLevelWidgets() if isinstance(w, QtWidgets.QMainWindow)]


# windows whose workers did not finish. Never destroyed: freeing one runs
# ~QThreadPool, which waits for them with no timeout
_held = []
_deleted = []  # set when the running test's windows were destroyed


def _destroy_window(app, window):
    # pyqtgraph's ParameterTree holds a wrapper for Qt's own root item. PySide does
    # not see Qt free that item, so the wrapper stays registered at its address and
    # comes back for a later object (CI: QMenu.addMenu gave a QTreeWidgetItem).
    for tree in window.findChildren(QtWidgets.QTreeWidget):
        root = getattr(tree, "_invRootItem", None)
        if root is not None:
            shiboken6.invalidate(root._real_item)
    window.deleteLater()
    app.sendPostedEvents(window, QtCore.QEvent.Type.DeferredDelete)
    _deleted.append(True)


@pytest.fixture(scope="session")
def destroy_window():
    return _destroy_window


def pytest_runtest_logfinish():
    # Destroying a window leaves widgets as garbage once the test drops its
    # references. Free them here: a gc.collect() on a worker thread (clear_cache,
    # in averaging) would destroy them off the GUI thread and hang the process.
    if _deleted:
        _deleted.clear()
        gc.collect()


@pytest.fixture(autouse=True)
def _delete_test_windows():
    """Destroy the windows a test leaves behind, or every later test in the
    process gets slower. Two ways they survive: pytest-qt's deleteLater() is
    never dispatched by processEvents() outside an event loop, and a window the
    viewer opened itself (the mask editor) is closed only by the closeEvent that
    tests stub out; it then keeps the dead viewer alive."""
    before = set(_main_windows())
    yield  # by now pytest-qt has closed the widgets registered with qtbot
    app = QtWidgets.QApplication.instance()
    windows = [w for w in _main_windows() if w not in _held]
    if app is None or not windows:
        return
    pools = [getattr(w, "thread_pool", None) for w in windows]
    # the mask editor works on the global pool and may already be gone
    pools = [p for p in pools if isinstance(p, QtCore.QThreadPool)]
    pools.append(QtCore.QThreadPool.globalInstance())
    # the stubbed closeEvent is also what waits for a viewer's workers
    finished = all([p.waitForDone(5000) for p in pools])
    # not one a wider-scoped fixture still holds
    new = [w for w in windows if w not in before]
    if not finished:
        for window in new:
            # pytest-qt has already posted a deleteLater(); cancel it
            app.removePostedEvents(window, QtCore.QEvent.Type.DeferredDelete)
        _held.extend(new)
        # base Warning: tests/conftest.py silences the usual categories
        warnings.warn(f"workers still running; kept {new}", Warning, 2)
        return
    for window in new:
        if isalive(window):  # not already gone with its parent window
            _destroy_window(app, window)


if sys.platform == "win32":

    @pytest.fixture(autouse=True)
    def _skip_review_tests_that_swap_an_open_file(monkeypatch):
        """Windows refuses to replace a file that is open. A review test that does
        so to simulate an outside rewrite cannot run there; the same refusal from
        package code still fails."""
        real = os.replace

        def replace(src, dst, *args, **kwargs):
            try:
                return real(src, dst, *args, **kwargs)
            except PermissionError:
                caller = os.path.basename(sys._getframe(1).f_code.co_filename)
                if caller.startswith("test_review_"):
                    pytest.skip("Windows cannot replace a file that is open")
                raise

        monkeypatch.setattr(os, "replace", replace)
