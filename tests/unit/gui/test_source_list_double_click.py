"""Double-clicking a file in the source list adds it to the target list."""

import pytest

from xpcsviewer import file_locator
from xpcsviewer.gui.qt_compat import QtCore

G2_TAB = 4
AVERAGE_TAB = 10


class RecordingKernel(file_locator.FileLocator):
    """Real target list; add_target only records its arguments."""

    def __init__(self, path):
        super().__init__(path)
        self.calls = []

    def add_target(self, alist, **kwargs):
        self.calls.append((list(alist), kwargs))
        return {}


@pytest.fixture
def viewer(shared_viewer, monkeypatch, tmp_path):
    """The shared viewer (see conftest.py) with a recording kernel."""
    window = shared_viewer
    window.vk = RecordingKernel(str(tmp_path))
    for name in ("update_box", "update_tab_availability", "init_average"):
        monkeypatch.setattr(window, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(window, "update_plot", lambda *args, **kwargs: None)
    window.list_view_source.setModel(QtCore.QStringListModel(["a.h5", "b.h5"]))
    return window


def _select_row(viewer, row):
    index = viewer.list_view_source.model().index(row, 0)
    viewer.list_view_source.selectionModel().select(
        index, QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect
    )
    return index


@pytest.mark.parametrize(
    ("tab", "preload"), [(G2_TAB, True), (AVERAGE_TAB, False)], ids=["g2", "average"]
)
def test_double_click_adds_the_row_to_the_target(viewer, tab, preload):
    viewer.tabWidget.setCurrentIndex(tab)
    index = _select_row(viewer, 0)

    viewer.list_view_source.doubleClicked.emit(index)

    assert viewer.vk.calls == [(["a.h5"], {"preload": preload})]


def test_double_click_matches_the_add_button(viewer):
    viewer.tabWidget.setCurrentIndex(G2_TAB)
    index = _select_row(viewer, 0)
    viewer.add_target()
    expected = list(viewer.vk.calls)
    viewer.vk.calls.clear()
    _select_row(viewer, 0)

    viewer.list_view_source.doubleClicked.emit(index)

    assert expected and viewer.vk.calls == expected


def test_double_click_with_nothing_selected_does_nothing(viewer, capfd):
    viewer.list_view_source.clearSelection()
    capfd.readouterr()

    viewer.list_view_source.doubleClicked.emit(QtCore.QModelIndex())

    assert viewer.vk.calls == []
    # PySide6 prints a slot's exception to stderr instead of raising it
    assert "Traceback" not in capfd.readouterr().err
