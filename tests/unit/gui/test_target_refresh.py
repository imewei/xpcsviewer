"""One replot per change of the target selection or list."""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.gui.helpers import _select, _select_rows, _tab_index
from xpcsviewer.gui.qt_compat import QtCore
from xpcsviewer.helper.listmodel import ListDataModel


class _Count:
    count = 0

    def reset(self):
        self.count = 0


@pytest.fixture
def replots(viewer3, monkeypatch):
    """Counts the calls of ``viewer3.update_plot``; the real one does not run. ``_request_replot`` must call it as an attribute."""
    counter = _Count()
    monkeypatch.setattr(
        viewer3, "update_plot", lambda: setattr(counter, "count", counter.count + 1)
    )
    return counter


def _select_source(viewer, rows):
    _select_rows(viewer.list_view_source, rows)


def _copy_of_model(model):
    """A new target model object holding the same names (``update_box`` may be handed a replaced model)."""
    return ListDataModel(model.copy())


def test_keyboard_move_replots(viewer3, qtbot, replots):
    _select(viewer3, [0])
    qtbot.wait(20)
    replots.reset()  # _select also sets the current row
    qtbot.keyClick(viewer3.list_view_target, QtCore.Qt.Key.Key_Down)
    qtbot.waitUntil(lambda: replots.count == 1)
    assert viewer3.get_selected_rows() == [1]


def test_range_selection_replots_once(viewer3, qtbot, replots):
    _select(viewer3, [0])
    qtbot.wait(10)
    replots.reset()
    _select(viewer3, [0, 1, 2], extend=True)  # emits several selectionChanged
    qtbot.wait(20)
    assert replots.count == 1


def test_remove_selected_replots_remaining_once(viewer3, qtbot, replots):
    _select(viewer3, [1])
    qtbot.wait(10)
    replots.reset()
    viewer3.remove_target()
    qtbot.wait(20)
    assert replots.count == 1 and viewer3.get_selected_rows() == [0, 1]


def test_reorder_replots_once(viewer3, qtbot, replots):
    _select(viewer3, [0])
    qtbot.wait(10)
    replots.reset()
    viewer3.reorder_target("down")
    qtbot.wait(20)  # setCurrentIndex also selects
    assert replots.count == 1


def test_add_target_replots_once_and_keeps_the_failure_toast(
    viewer3, qtbot, replots, monkeypatch
):
    toasts = []
    monkeypatch.setattr(viewer3.toast_manager, "show_warning", toasts.append)
    monkeypatch.setattr(
        viewer3.vk, "add_target", lambda names, preload: {"x.hdf": "bad"}
    )
    _select_source(viewer3, [0])
    replots.reset()
    viewer3.add_target()
    qtbot.wait(20)
    assert replots.count == 1 and toasts and "x.hdf" in toasts[0]


def test_add_target_on_average_tab_runs_init_average(viewer3, qtbot, monkeypatch):
    calls = []
    monkeypatch.setattr(viewer3, "init_average", lambda: calls.append(1))
    viewer3.tabWidget.setCurrentIndex(_tab_index("average"))
    qtbot.wait(20)
    calls.clear()  # entering the tab may refresh as well
    _select_source(viewer3, [0])
    viewer3.add_target()
    qtbot.wait(20)
    assert calls == [1]


def test_wiring_is_not_duplicated_on_refresh(viewer3):
    # counted at the signal: a second connection would be coalesced into one replot
    signal = QtCore.SIGNAL("selectionChanged(QItemSelection,QItemSelection)")
    selection = viewer3.list_view_target.selectionModel()
    connected = selection.receivers(signal)
    for _ in range(3):
        viewer3.update_box(viewer3.vk.target, mode="target")
    assert viewer3.list_view_target.selectionModel() is selection
    assert selection.receivers(signal) == connected


def test_replaced_model_is_disconnected(viewer3, qtbot, replots):
    old_model = viewer3.vk.target  # keeps the old selection model alive
    old_selection = viewer3.list_view_target.selectionModel()
    viewer3.update_box(_copy_of_model(old_model), mode="target")
    qtbot.wait(20)
    replots.reset()
    old_selection.select(
        old_model.index(0, 0), QtCore.QItemSelectionModel.SelectionFlag.Select
    )
    qtbot.wait(20)
    assert replots.count == 0  # the old model no longer drives plots
    _select(viewer3, [1])
    qtbot.wait(20)
    assert replots.count == 1  # the new one does


def _click(viewer, qtbot, row):
    view = viewer.list_view_target
    where = view.visualRect(view.model().index(row, 0)).center()
    qtbot.mouseClick(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=where)
    qtbot.wait(20)


def test_click_on_another_row_replots_once(viewer3, qtbot, replots):
    _click(viewer3, qtbot, 0)
    replots.reset()
    _click(viewer3, qtbot, 1)
    assert viewer3.get_selected_rows() == [1]
    assert replots.count == 1


def test_click_on_the_highlighted_row_replots_once(viewer3, qtbot, replots):
    # SAXS-2D: brings the highlighted file back after the spinbox showed another
    _click(viewer3, qtbot, 0)
    replots.reset()
    _click(viewer3, qtbot, 0)
    assert replots.count == 1


def test_press_and_release_in_separate_turns_replot_once(viewer3, qtbot, replots):
    view = viewer3.list_view_target
    where = view.visualRect(view.model().index(2, 0)).center()
    button = QtCore.Qt.MouseButton.LeftButton
    qtbot.mousePress(view.viewport(), button, pos=where)
    qtbot.wait(20)
    qtbot.mouseRelease(view.viewport(), button, pos=where)
    qtbot.wait(20)
    assert replots.count == 1


def test_removing_the_last_target_updates_the_tab_once(viewer1, qtbot, monkeypatch):
    counter = _Count()
    monkeypatch.setattr(
        viewer1, "update_plot", lambda: setattr(counter, "count", counter.count + 1)
    )
    _select(viewer1, [0])
    qtbot.wait(20)
    counter.reset()
    viewer1.remove_target()
    qtbot.wait(20)
    assert counter.count == 1
    assert viewer1.get_selected_rows() == []


def _only_two_time(viewer, monkeypatch):
    """Every target now looks like a two-time file, which disables the g2 tabs."""
    files = [SimpleNamespace(atype=["Twotime"])]
    monkeypatch.setattr(viewer.vk, "get_xf_list", lambda *args, **kwargs: files)


@pytest.mark.parametrize("change", ["add", "remove"])
def test_format_driven_tab_switch_replots_once(
    viewer3, qtbot, replots, monkeypatch, change
):
    viewer3.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(viewer3, [0])
    _select_source(viewer3, [0])
    qtbot.wait(20)
    replots.reset()
    _only_two_time(viewer3, monkeypatch)
    viewer3.add_target() if change == "add" else viewer3.remove_target()
    qtbot.wait(20)
    assert viewer3.tabWidget.currentIndex() == _tab_index("twotime")
    assert replots.count == 1


def test_tab_switch_plots_at_once(viewer3, replots):
    viewer3.tabWidget.setCurrentIndex(_tab_index("metadata"))
    assert replots.count == 1


def _show(viewer, name, qtbot):
    viewer.tabWidget.blockSignals(True)  # the widgets are filled by hand
    viewer.tabWidget.setCurrentIndex(_tab_index(name))
    viewer.tabWidget.blockSignals(False)
    _select(viewer, [0])
    qtbot.wait(20)


def test_removing_the_last_target_clears_two_time(viewer1, qtbot, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(viewer1, "update_plot", lambda: None)
        _show(viewer1, "twotime", qtbot)
    handles = viewer1.mp_2t_hdls
    keys = set(handles)
    handles["saxs"].setImage(np.full((4, 4), 7.0))
    handles["dqmap"].setImage(np.full((4, 4), 7.0))
    handles["tt"].setImage(np.full((4, 4), 7.0))
    handles["c2g2"].plot([1.0, 2.0], [1.0, 2.0])
    viewer1.remove_target()
    qtbot.wait(20)
    handles = viewer1.mp_2t_hdls
    assert set(handles) == keys  # the next file is drawn through these
    assert not np.any(handles["saxs"].image == 7.0)
    assert not np.any(handles["dqmap"].image == 7.0)
    assert handles["tt"].image is None
    assert handles["c2g2"].listDataItems() == []


def test_removing_the_last_target_clears_the_g2_map_tab(viewer1, qtbot, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(viewer1, "update_plot", lambda: None)
        _show(viewer1, "g2_map", qtbot)
    viewer1.pg_g2map.setImage(np.ones((4, 4)))
    viewer1.pg_g2map_qmap.setImage(np.ones((4, 4)))
    viewer1.pg_g2map_profile.plot([1.0, 2.0], [1.0, 2.0])
    viewer1.remove_target()
    qtbot.wait(20)
    assert viewer1.pg_g2map.image is None
    assert viewer1.pg_g2map_qmap.image is None
    assert viewer1.pg_g2map_profile.getPlotItem().listDataItems() == []


def test_drag_reorder_replots_once(viewer3, qtbot, replots):
    _select(viewer3, [0])
    qtbot.wait(20)
    replots.reset()
    _select(viewer3, [2])
    viewer3.list_view_target.items_reordered.emit(0, 2)
    qtbot.wait(20)
    assert list(viewer3.vk.target) == ["b.hdf", "c.hdf", "a.hdf"]
    assert replots.count == 1


def _draw_a_fit(viewer):
    curves = viewer.mp_g2_fitting.addPlot().plot([1, 2], [1, 2])
    assert curves in viewer.mp_g2_fitting.scene().items()
    viewer.tabWidget.setCurrentIndex(_tab_index("saxs_1d"))
    return lambda: list(viewer.mp_g2_fitting.ci.items)


def test_removing_the_last_target_elsewhere_clears_the_fit(viewer1, qtbot):
    fit_panels = _draw_a_fit(viewer1)
    _select(viewer1, [0])
    viewer1.remove_target()
    qtbot.wait(20)
    assert fit_panels() == []


def test_opening_another_folder_clears_the_fit(viewer1, tmp_path):
    fit_panels = _draw_a_fit(viewer1)
    other = tmp_path / "other"
    other.mkdir()
    viewer1.load_path(str(other))
    assert fit_panels() == []
