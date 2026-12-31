"""One replot per change of the target selection or list."""

from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from tests.unit.gui.helpers import (
    GOOD_G2,
    _file_with_g2,
    _select,
    _select_rows,
    _tab_index,
)
from tests.unit.test_review_r3_average import K
from tests.unit.test_review_r4_cli_average import _write_twotime
from xpcsviewer.fileIO.hdf_reader import clear_connection_pool
from xpcsviewer.gui.qt_compat import QtCore, QtWidgets
from xpcsviewer.helper.listmodel import ListDataModel
from xpcsviewer.module import g2mod
from xpcsviewer.threading.async_kernel import AsyncViewerKernel
from xpcsviewer.xpcs_viewer import _same_g2_fit


class _Count:
    count = 0

    def reset(self):
        self.count = 0


@pytest.fixture(autouse=True)
def controls(shared_viewer):
    """Puts back the controls the tests change: every test shares one viewer."""
    w = shared_viewer
    boxes = [w.g2_qmin, w.g2_qmax, w.g2_marker_size, w.spinBox_g2map_qbin]
    boxes += [w.g2_bmin, w.g2_bmax]
    bounds_set = w._g2_fit_bounds_initialized
    values = [box.value() for box in boxes]
    q_auto, func = w.g2_qauto.isChecked(), w.g2_fitting_function.currentIndex()
    t_auto, t_range = w.g2_tauto.isChecked(), (w.g2_tmin.text(), w.g2_tmax.text())
    cmap = w.cb_g2map_cmap.currentIndex()
    yield
    for box, value in zip(boxes, values, strict=True):
        with QtCore.QSignalBlocker(box):
            box.setValue(value)
    w._g2_fit_bounds_initialized = bounds_set
    w.g2_qauto.setChecked(q_auto)
    w.g2_fitting_function.setCurrentIndex(func)
    w.g2_tauto.setChecked(t_auto)
    w.g2_tmin.setText(t_range[0])
    w.g2_tmax.setText(t_range[1])
    with QtCore.QSignalBlocker(w.cb_g2map_cmap):
        w.cb_g2map_cmap.setCurrentIndex(cmap)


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


def _g2_fit(viewer):
    viewer.refit_g2()
    return lambda: bool(viewer.mp_g2_fitting.ci.items)


def _diffusion_fit(viewer, monkeypatch):
    def draw(hdl, **_kwargs):  # these files have too few q to fit
        hdl.subplots(1, 1)
        return {"status": "ok"}

    monkeypatch.setattr(viewer.vk, "plot_tauq", draw)
    viewer.plot_diffusion()
    return lambda: bool(viewer.mp_tauq.hdl.fig.axes)


@pytest.fixture(params=["g2_fitting", "diffusion"])
def fitted(request, viewer3, monkeypatch):
    """The viewer with a fit of a.hdf on screen, its tab, and "is a fit shown?"."""
    viewer3.tabWidget.setCurrentIndex(_tab_index(request.param))
    _select(viewer3, [0])
    if request.param == "g2_fitting":
        shown = _g2_fit(viewer3)
    else:
        shown = _diffusion_fit(viewer3, monkeypatch)
    assert shown()
    return viewer3, _tab_index(request.param), shown


def test_a_fit_goes_when_other_files_are_selected(fitted, qtbot):
    viewer, _, shown = fitted
    _select(viewer, [1])
    qtbot.waitUntil(lambda: not shown())


def test_a_fit_stays_while_its_files_are_selected(fitted, qtbot):
    viewer, tab, shown = fitted
    viewer.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(viewer, [1])
    qtbot.wait(20)
    _select(viewer, [0])
    qtbot.wait(20)
    viewer.tabWidget.setCurrentIndex(tab)
    assert shown()


@pytest.mark.parametrize("removed", [[0], [0, 1, 2]])
def test_a_fit_goes_with_its_file_removed_on_another_tab(fitted, qtbot, removed):
    viewer, tab, shown = fitted
    viewer.tabWidget.setCurrentIndex(_tab_index("saxs_1d"))
    _select(viewer, removed)
    viewer.remove_target()
    qtbot.wait(20)
    viewer.tabWidget.setCurrentIndex(tab)
    assert not shown()


def test_a_fit_goes_when_another_folder_is_opened(fitted, tmp_path):
    viewer, tab, shown = fitted
    viewer.tabWidget.setCurrentIndex(_tab_index("saxs_1d"))
    (tmp_path / "other").mkdir()
    viewer.load_path(str(tmp_path / "other"))
    viewer.tabWidget.setCurrentIndex(tab)
    assert not shown()


def test_a_fit_goes_when_its_file_is_sent_to_the_average(fitted, qtbot):
    viewer, tab, shown = fitted
    viewer.tabWidget.setCurrentIndex(_tab_index("average"))
    viewer.vk.remove_target(["a.hdf", "b.hdf", "c.hdf"])  # as submit_job does
    viewer.update_box(viewer.vk.target, mode="target")
    qtbot.wait(20)
    viewer.tabWidget.setCurrentIndex(tab)
    assert not shown()


def test_two_time_is_cleared_for_a_file_without_it(open_folder, tmp_path, qtbot):
    _write_twotime(tmp_path / "a.hdf", [0.01, 0.02])
    _file_with_g2(tmp_path, GOOD_G2, "b.hdf")
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    _select(viewer, [0])
    viewer.tabWidget.setCurrentIndex(_tab_index("twotime"))
    bins = viewer.comboBox_twotime_selection
    qtbot.waitUntil(lambda: bins.count() == 2)
    bins.setCurrentIndex(1)
    g2_curves = viewer.mp_2t_g2_plot.listDataItems
    assert g2_curves()
    _select(viewer, [1])
    qtbot.waitUntil(lambda: not g2_curves())
    _select(viewer, [0])
    qtbot.waitUntil(lambda: bool(g2_curves()))
    assert bins.currentIndex() == 1  # as the user left it


#: tab -> its canvases; pyqtgraph and Matplotlib ones, see _is_blank
CANVASES = {
    "saxs_2d": ["pg_saxs"],
    "g2": ["mp_g2"],
    "stability": ["mp_stab"],
    "intensity_t": ["pg_intt"],
    "qmap": ["pg_qmap"],
    "g2_map": ["pg_g2map", "pg_g2map_qmap", "pg_g2map_profile"],
}


@pytest.fixture
def cleared(viewer3, monkeypatch):
    """Records which of the viewer's canvases were cleared."""
    seen = []
    for name in {n for names in CANVASES.values() for n in names}:
        canvas = getattr(viewer3, name)
        monkeypatch.setattr(
            canvas,
            "clear",
            lambda name=name, clear=canvas.clear: (seen.append(name), clear()),
        )
    return seen


@pytest.mark.parametrize("tab", CANVASES)
def test_an_unreadable_selection_clears_the_tab(viewer3, qtbot, cleared, tab):
    _break_file(viewer3, "b.hdf")
    _select(viewer3, [0])
    viewer3.tabWidget.setCurrentIndex(_tab_index(tab))
    qtbot.wait(20)
    cleared.clear()
    _select(viewer3, [1])
    qtbot.wait(20)
    assert set(CANVASES[tab]) <= set(cleared)
    assert "b.hdf" in viewer3.statusbar.currentMessage()


@pytest.mark.parametrize("tab", ["saxs_2d", "g2", "stability", "intensity_t", "qmap"])
@pytest.mark.parametrize("result", [None, {"type": "info", "message": "why"}])
def test_a_worker_without_data_clears_the_tab(
    viewer3, monkeypatch, cleared, tab, result
):
    toasts = []
    monkeypatch.setattr(viewer3.toast_manager, "show_success", toasts.append)
    monkeypatch.setitem(viewer3.active_plot_operations, "op", tab)
    viewer3.on_async_plot_ready("op", result)
    assert set(CANVASES[tab]) <= set(cleared)
    assert not toasts
    if result:
        assert "why" in viewer3.statusbar.currentMessage()


def test_a_fit_without_data_does_not_adopt_the_old_curves(mixed):
    mixed.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    _select(mixed, [0])
    shown = _g2_fit(mixed)
    assert shown()
    _select(mixed, [1])
    mixed.refit_g2()  # before the queued replot
    assert not shown()
    assert "nothing to draw from b.hdf" in mixed.statusbar.currentMessage()


def test_a_diffusion_fit_that_draws_nothing_drops_the_old_one(viewer3, monkeypatch):
    viewer3.tabWidget.setCurrentIndex(_tab_index("diffusion"))
    _select(viewer3, [0])
    shown = _diffusion_fit(viewer3, monkeypatch)
    assert shown()
    _select(viewer3, [1])
    monkeypatch.setattr(viewer3.vk, "plot_tauq", lambda hdl, **_kwargs: {})
    viewer3.plot_diffusion()  # before the queued replot
    assert not shown()


def _break_file(viewer, name):
    clear_connection_pool()
    (Path(viewer.vk.path) / name).write_bytes(b"not an HDF5 file")


@pytest.fixture
def use_workers():
    """``use_workers(viewer)``: the real background plot workers, run at once."""
    used = []

    def use(viewer):
        kernel = AsyncViewerKernel(viewer.vk, SimpleNamespace(start=lambda w: w.run()))
        kernel.plot_ready.connect(viewer.on_async_plot_ready)
        kernel.operation_error.connect(viewer.on_async_operation_error)
        viewer.async_vk = kernel
        used.append(viewer)

    yield use
    for viewer in used:
        viewer.async_vk = None


@pytest.fixture
def workers3(viewer3, use_workers):
    use_workers(viewer3)
    return viewer3


@pytest.mark.parametrize("tab", ["saxs_2d", "g2", "stability", "intensity_t", "qmap"])
def test_the_real_workers_clear_an_unreadable_selection(workers3, qtbot, cleared, tab):
    _break_file(workers3, "b.hdf")
    _select(workers3, [0])
    workers3.tabWidget.setCurrentIndex(_tab_index(tab))
    qtbot.wait(50)
    cleared.clear()
    _select(workers3, [1])
    qtbot.waitUntil(lambda: set(CANVASES[tab]) <= set(cleared))
    message = workers3.statusbar.currentMessage()
    assert "nothing to draw from b.hdf" in message  # not "completed"


def test_a_worker_that_fails_clears_the_tab(workers3, qtbot, cleared, monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("bad data")

    monkeypatch.setattr("xpcsviewer.module.g2mod.get_data", fail)
    workers3.tabWidget.setCurrentIndex(_tab_index("g2"))
    qtbot.waitUntil(lambda: "mp_g2" in cleared)
    assert "bad data" in workers3.statusbar.currentMessage()


@pytest.mark.parametrize("tab", ["g2", "g2_map", "stability"])
def test_a_plot_that_fails_clears_the_tab(viewer3, qtbot, cleared, monkeypatch, tab):
    def fail(*_args, **_kwargs):
        raise RuntimeError("bad data")

    kernel_method = {"g2_map": "plot_g2map"}.get(tab, f"plot_{tab}")
    monkeypatch.setattr(viewer3.vk, kernel_method, fail)
    viewer3.tabWidget.setCurrentIndex(_tab_index(tab))
    qtbot.waitUntil(lambda: set(CANVASES[tab]) <= set(cleared))
    assert "bad data" in viewer3.statusbar.currentMessage()


def test_the_saxs2d_selector_checks_its_own_file(viewer3, qtbot, monkeypatch):
    _break_file(viewer3, "b.hdf")
    viewer3.tabWidget.setCurrentIndex(_tab_index("saxs_2d"))
    drawn = []
    monkeypatch.setattr(
        viewer3.vk, "plot_saxs_2d", lambda rows, **_kwargs: drawn.append(rows)
    )
    _select(viewer3, [0])
    qtbot.wait(20)
    drawn.clear()
    viewer3.plot_saxs_2d(selection=1)
    assert not drawn
    assert "nothing to draw from b.hdf" in viewer3.statusbar.currentMessage()
    _select(viewer3, [1])
    qtbot.wait(20)
    viewer3.plot_saxs_2d(selection=2)
    assert drawn == [[2]]


@pytest.fixture
def mixed(open_folder, tmp_path):
    """a.hdf with multi-tau data, b.hdf with two-time data only."""
    _file_with_g2(tmp_path, GOOD_G2, "a.hdf")
    _write_twotime(tmp_path / "b.hdf", [0.01, 0.02])
    with h5py.File(tmp_path / "b.hdf", "a") as f:
        del f["/xpcs/multitau"]
    return open_folder(tmp_path, ["a.hdf", "b.hdf"])


def test_g2_map_is_cleared_for_a_two_time_file(mixed, qtbot):
    _select(mixed, [0])
    mixed.tabWidget.setCurrentIndex(_tab_index("g2_map"))
    qtbot.waitUntil(lambda: bool(mixed.pg_g2map_profile.listDataItems()))
    _select(mixed, [1])
    qtbot.waitUntil(lambda: not mixed.pg_g2map_profile.listDataItems())
    assert "nothing to draw from b.hdf" in mixed.statusbar.currentMessage()


def test_g2_map_names_its_file_and_those_left_out(mixed, open_folder, tmp_path, qtbot):
    """One file is drawn, which need not be the first one selected."""
    viewer = open_folder(tmp_path, ["b.hdf", "a.hdf"])
    viewer.tabWidget.setCurrentIndex(_tab_index("g2_map"))
    _select(viewer, [0, 1])
    qtbot.waitUntil(lambda: bool(viewer.pg_g2map_profile.listDataItems()))
    message = viewer.statusbar.currentMessage()
    assert "G2 map of a;" in message
    assert "b (no Multitau data)" in message


def test_the_g2_of_a_two_time_file_is_drawn_but_not_exported(
    mixed, qtbot, monkeypatch, tmp_path
):
    _select(mixed, [1])
    mixed.tabWidget.setCurrentIndex(_tab_index("g2"))
    qtbot.wait(20)
    assert mixed.mp_g2.ci.items  # as the background worker draws it
    mixed.clear_target_selection()
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getExistingDirectory", lambda *_args: str(tmp_path)
    )
    mixed.export_g2()
    assert list(tmp_path.glob("*a*_g2_data.txt"))
    assert "left out b (no Multitau data)" in mixed.statusbar.currentMessage()


@pytest.mark.parametrize("selected", [[0], [0, 1]])
def test_g2_export_never_writes_through_a_link_to_a_target(mixed, tmp_path, selected):
    before = (tmp_path / "b.hdf").read_bytes()
    out = tmp_path / "out"
    out.mkdir()
    (out / "a_g2_data.txt").symlink_to(tmp_path / "b.hdf")
    with pytest.raises(ValueError, match=r"no file was written.*a \(refusing to write"):
        mixed.vk.export_g2(str(out), selected)
    assert (tmp_path / "b.hdf").read_bytes() == before


def test_diffusion_export_never_writes_through_a_link_to_a_target(
    mixed, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "xpcsviewer.viewer_kernel._diffusion_fit",
        lambda _xf: ({"tauq_success": True}, "nlsq"),
    )
    before = (tmp_path / "b.hdf").read_bytes()
    out = tmp_path / "out"
    out.mkdir()
    (out / "a_diffusion_fitting.txt").symlink_to(tmp_path / "b.hdf")
    with pytest.raises(ValueError, match=r"no file was written.*a \(refusing to write"):
        mixed.vk.export_diffusion(str(out), [0])
    assert (tmp_path / "b.hdf").read_bytes() == before


def test_g2_export_names_the_file_it_could_not_write(viewer3, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "a_g2_data.txt").symlink_to(tmp_path / "c.hdf")
    left_out = viewer3.vk.export_g2(str(out), [0, 1])
    assert list(left_out) == ["a"]
    assert (out / "b_g2_data.txt").is_file()
    assert "G2 export: left out a (" in viewer3.statusbar.currentMessage()


@pytest.mark.parametrize(
    "tab, renderer",
    [
        ("g2", "g2mod.pg_plot_from_data"),
        ("intensity_t", "intt.plot"),
        ("stability", "stability.plot"),
    ],
)
def test_a_result_that_cannot_be_drawn_clears_the_tab(
    workers3, qtbot, cleared, monkeypatch, tab, renderer
):
    def fail(*_args, **_kwargs):
        raise RuntimeError("bad canvas")

    monkeypatch.setattr(f"xpcsviewer.module.{renderer}", fail)
    toasts = []
    monkeypatch.setattr(workers3.toast_manager, "show_success", toasts.append)
    workers3.tabWidget.setCurrentIndex(_tab_index(tab))
    qtbot.waitUntil(lambda: set(CANVASES[tab]) <= set(cleared))
    assert "bad canvas" in workers3.statusbar.currentMessage()
    assert not toasts
    assert workers3.plot_kwargs_record[tab] == {}  # the same request may try again


def test_the_direct_plot_replaces_a_worker_that_does_not_start(
    workers3, qtbot, monkeypatch
):
    def fail(*_args, **_kwargs):
        raise RuntimeError("no worker")

    drawn = []
    monkeypatch.setattr(workers3.async_vk, "plot_g2_async", fail)
    monkeypatch.setattr(workers3, "init_g2", lambda *_args: drawn.append(True))
    workers3.tabWidget.setCurrentIndex(_tab_index("g2"))
    qtbot.waitUntil(lambda: bool(drawn))


def _profile_name(viewer):
    (curve,) = viewer.pg_g2map_profile.listDataItems()
    return curve.name()


def test_g2_map_bin_beyond_the_files_last_one(viewer3, qtbot):
    viewer3.tabWidget.setCurrentIndex(_tab_index("g2_map"))
    qtbot.wait(20)
    viewer3.spinBox_g2map_qbin.setValue(10)  # redraws the profile only
    assert viewer3.spinBox_g2map_qbin.value() == 1  # these files have two bins
    assert _profile_name(viewer3) == "qbin=1"
    with QtCore.QSignalBlocker(viewer3.spinBox_g2map_qbin):
        viewer3.spinBox_g2map_qbin.setValue(10)
    _select(viewer3, [1])  # redraws the whole tab
    qtbot.waitUntil(lambda: viewer3.spinBox_g2map_qbin.value() == 1)
    assert _profile_name(viewer3) == "qbin=1"


def test_g2_map_profile_is_of_the_file_on_the_maps(open_folder, tmp_path, qtbot):
    _write_twotime(tmp_path / "a.hdf", [0.01, 0.02])
    with h5py.File(tmp_path / "a.hdf", "a") as f:
        del f["/xpcs/multitau"]
    _file_with_g2(tmp_path, GOOD_G2, "b.hdf")
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    viewer.tabWidget.setCurrentIndex(_tab_index("g2_map"))
    qtbot.wait(20)
    viewer.spinBox_g2map_qbin.setValue(1)
    assert _profile_name(viewer) == "qbin=1"


def test_only_multi_tau_files_are_fitted_without_fit_flags(mixed, monkeypatch):
    asked = []
    monkeypatch.setattr(
        mixed.vk, "get_xf_list", lambda **kwargs: asked.append(kwargs) or []
    )
    mixed.vk.plot_g2(None, None, None, None, show_fit=True)
    assert asked[0]["filter_atype"] == "Multitau"


@pytest.mark.parametrize(
    "cancel", ["cancel_async_operation", "on_async_operation_cancelled"]
)
def test_a_cancelled_plot_clears_the_tab(workers3, qtbot, cleared, cancel):
    workers3.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(workers3, [0])
    qtbot.wait(50)
    waiting = []
    workers3.async_vk.worker_manager.thread_pool.start = waiting.append
    cleared.clear()
    _select(workers3, [1])
    qtbot.waitUntil(lambda: bool(waiting))
    assert "mp_g2" not in cleared
    (operation,) = workers3.active_plot_operations
    getattr(workers3, cancel)(operation)
    assert "mp_g2" in cleared
    assert "Cancelled" in workers3.statusbar.currentMessage()


@pytest.mark.parametrize("tab", ["g2", "g2_map", "stability", "metadata"])
def test_a_failed_plot_is_tried_again(viewer3, qtbot, monkeypatch, tab):
    calls = []

    def fail(*_args, **_kwargs):
        calls.append(True)
        raise RuntimeError("bad data")

    if tab == "metadata":
        monkeypatch.setattr("xpcsviewer.xpcs_viewer.create_param_tree", fail)
    else:
        method = "plot_g2map" if tab == "g2_map" else f"plot_{tab}"
        monkeypatch.setattr(viewer3.vk, method, fail)
    viewer3.tabWidget.setCurrentIndex(_tab_index(tab))
    qtbot.waitUntil(lambda: len(calls) == 1)
    viewer3.update_plot()
    assert len(calls) == 2


def test_metadata_that_cannot_be_read_is_not_the_old_one(viewer3, qtbot, monkeypatch):
    def rows():
        return viewer3.hdf_info.invisibleRootItem().child(0).childCount()

    def fail(*_args):
        raise RuntimeError("bad data")

    viewer3.tabWidget.setCurrentIndex(_tab_index("metadata"))
    _select(viewer3, [0])
    qtbot.waitUntil(lambda: rows() > 0)
    monkeypatch.setattr("xpcsviewer.xpcs_viewer.create_param_tree", fail)
    _select(viewer3, [1])
    qtbot.waitUntil(lambda: rows() == 0)
    assert "bad data" in viewer3.statusbar.currentMessage()


def test_a_new_selection_beats_a_file_picked_just_before(viewer3, qtbot, monkeypatch):
    viewer3.tabWidget.setCurrentIndex(_tab_index("saxs_2d"))
    _select(viewer3, [0])
    qtbot.wait(20)
    drawn = []
    monkeypatch.setattr(
        viewer3.vk, "plot_saxs_2d", lambda rows, **_kwargs: drawn.append(rows)
    )
    viewer3.spinBox_saxs2d_selection.setValue(1)  # drawn after 120 ms
    _select(viewer3, [2])
    qtbot.wait(200)
    assert drawn == [[2]]


def test_a_worker_failure_is_not_a_completed_operation(workers3, qtbot):
    _break_file(workers3, "b.hdf")
    workers3.tabWidget.setCurrentIndex(_tab_index("saxs_2d"))
    done = []
    workers3.progress_manager.operation_completed.connect(
        lambda _operation, success: done.append(success)
    )
    _select(workers3, [1])
    qtbot.waitUntil(lambda: bool(done))
    assert done == [False]


def test_a_left_out_file_is_still_named_after_the_plot(workers3, qtbot, monkeypatch):
    monkeypatch.setattr(
        "xpcsviewer.module.g2mod.left_out_files", lambda *_args: {"c": "other Q axis"}
    )
    workers3.tabWidget.setCurrentIndex(_tab_index("g2"))
    qtbot.waitUntil(lambda: not workers3.active_plot_operations)
    qtbot.wait(20)
    assert "c (other Q axis)" in workers3.statusbar.currentMessage()


def test_a_fit_does_not_come_back_with_its_file(fitted, qtbot):
    viewer, tab, shown = fitted
    viewer.tabWidget.setCurrentIndex(_tab_index("saxs_1d"))
    viewer.remove_target()  # a.hdf; its fit results go with it
    viewer.vk.add_target(["a.hdf"], preload=False)
    viewer.update_box(viewer.vk.target, mode="target")
    _select(viewer, [list(viewer.vk.target).index("a.hdf")])
    qtbot.wait(20)
    viewer.tabWidget.setCurrentIndex(tab)
    qtbot.wait(20)
    assert not shown()


def test_a_picked_file_that_cannot_be_drawn_clears_saxs2d(
    viewer3, qtbot, cleared, monkeypatch
):
    def fail(*_args, **_kwargs):
        raise RuntimeError("bad frame")

    viewer3.tabWidget.setCurrentIndex(_tab_index("saxs_2d"))
    _select(viewer3, [0])
    qtbot.wait(20)
    cleared.clear()
    monkeypatch.setattr("xpcsviewer.module.saxs2d.render_frame", fail)
    viewer3.spinBox_saxs2d_selection.setValue(1)
    qtbot.waitUntil(lambda: "pg_saxs" in cleared)
    message = viewer3.statusbar.currentMessage()
    assert "from b.hdf" in message and "bad frame" in message


@pytest.mark.parametrize("kind", ["g2", "diffusion"])
def test_a_file_that_cannot_be_written_does_not_stop_the_export(
    viewer3, tmp_path, monkeypatch, kind
):
    fit = {
        "tauq_success": True,
        "tauq_fit_val": np.array([[2.0, -1.0], [0.1, 0.2]]),
    }
    monkeypatch.setattr(
        "xpcsviewer.viewer_kernel._diffusion_fit", lambda _xf: (fit, "nlsq")
    )
    output = {"g2": "g2_data", "diffusion": "diffusion_fitting"}[kind]
    out = tmp_path / "out"
    (out / f"a_{output}.txt").mkdir(parents=True)
    left_out = getattr(viewer3.vk, f"export_{kind}")(str(out), [0, 1])
    assert list(left_out) == ["a"] and "directory" in left_out["a"].lower()
    assert (out / f"b_{output}.txt").is_file()


def test_the_status_bar_says_why_nothing_was_exported(viewer3, tmp_path, monkeypatch):
    (tmp_path / "out" / "a_g2_data.txt").mkdir(parents=True)
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getExistingDirectory",
        lambda *_args: str(tmp_path / "out"),
    )
    _select(viewer3, [0])
    viewer3.export_g2()
    message = viewer3.statusbar.currentMessage()
    assert (
        "no file was written. Left out: a (" in message
        and "directory" in message.lower()
    )


def test_a_picked_saxs2d_file_beats_the_plot_still_running(
    workers3, qtbot, monkeypatch
):
    workers3.tabWidget.setCurrentIndex(_tab_index("saxs_2d"))
    _select(workers3, [1])
    qtbot.wait(20)
    waiting = []
    workers3.async_vk.worker_manager.thread_pool.start = waiting.append
    _select(workers3, [0])
    qtbot.waitUntil(lambda: bool(waiting))
    drawn = []
    monkeypatch.setattr(
        workers3.vk, "plot_saxs_2d", lambda rows, **_kwargs: drawn.append(rows)
    )
    workers3.spinBox_saxs2d_selection.setValue(2)
    waiting[0].run()  # its result comes before the 120 ms are over
    assert workers3.spinBox_saxs2d_selection.value() == 2
    qtbot.waitUntil(lambda: bool(drawn))
    assert drawn == [[2]]


def test_g2_map_of_a_replaced_file_is_drawn_anew(viewer3, qtbot, monkeypatch):
    viewer3.tabWidget.setCurrentIndex(_tab_index("g2_map"))
    _select(viewer3, [0])
    qtbot.wait(20)
    full = []
    draw = viewer3.vk.plot_g2map
    monkeypatch.setattr(
        viewer3.vk, "plot_g2map", lambda **kwargs: full.append(True) or draw(**kwargs)
    )
    viewer3.spinBox_g2map_qbin.setValue(1)
    assert not full
    clear_connection_pool()
    path = Path(viewer3.vk.path)
    (path / "a.hdf").unlink()
    _file_with_g2(path, GOOD_G2, "a.hdf")
    viewer3.spinBox_g2map_qbin.setValue(0)
    assert full


@pytest.mark.parametrize("kind", ["g2", "diffusion"])
def test_an_export_of_unusable_files_names_each(mixed, tmp_path, monkeypatch, kind):
    _file_with_g2(tmp_path, GOOD_G2, "c.hdf")
    mixed.vk.add_target(["c.hdf"], preload=False)
    mixed.update_box(mixed.vk.target, mode="target")
    _break_file(mixed, "c.hdf")
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getExistingDirectory", lambda *_args: str(tmp_path)
    )
    _select(mixed, [1, 2])  # two-time only, and unreadable
    getattr(mixed, f"export_{kind}")()
    message = mixed.statusbar.currentMessage()
    why = {"g2": "no Multitau data", "diffusion": "no g2 fit"}[kind]
    assert f"b ({why})" in message
    assert "c.hdf (the file could not be loaded)" in message


def test_diffusion_export_names_failed_and_missing_fits(viewer3, tmp_path, monkeypatch):
    fits = {"a": {"tauq_success": False}, "b": None}
    monkeypatch.setattr(
        "xpcsviewer.viewer_kernel._diffusion_fit", lambda xf: (fits[xf.label], "nlsq")
    )
    with pytest.raises(ValueError, match="tau-q") as caught:
        viewer3.vk.export_diffusion(str(tmp_path), [0, 1])
    assert "b (no g2 fit)" in str(caught.value)
    assert "a (tau-q fit failed)" in str(caught.value)


@pytest.fixture
def two_axes(open_folder, tmp_path):
    """a.hdf on a q axis and b.hdf on an x axis: one plot cannot show both."""
    for name in ("a.hdf", "b.hdf"):
        _file_with_g2(tmp_path, GOOD_G2, name)
    with h5py.File(tmp_path / "b.hdf", "r+") as f:
        for key, values in (("map_names", [b"x", b"y"]), ("map_units", [b"px", b"px"])):
            if K[key] in f:
                del f[K[key]]
            f[K[key]] = np.array(values)
    return open_folder(tmp_path, ["a.hdf", "b.hdf"])


def test_g2_is_drawn_without_a_file_on_another_axis(two_axes, qtbot):
    two_axes.g2_qauto.setChecked(True)
    two_axes.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(two_axes, [0, 1])
    qtbot.wait(20)
    two_axes.plot_g2()
    assert two_axes.mp_g2.ci.items
    assert "Plot error" not in two_axes.statusbar.currentMessage()


def test_a_fit_goes_when_its_files_change_order(viewer3, qtbot):
    tab = _tab_index("g2_fitting")
    viewer3.tabWidget.setCurrentIndex(tab)
    _select(viewer3, [0, 1])
    shown = _g2_fit(viewer3)
    assert shown()
    viewer3.tabWidget.setCurrentIndex(_tab_index("saxs_1d"))
    _select(viewer3, [0])
    viewer3.reorder_target("down")  # b.hdf now sets the axis
    _select(viewer3, [0, 1])
    qtbot.wait(20)
    viewer3.tabWidget.setCurrentIndex(tab)
    qtbot.wait(20)
    assert not shown()


def test_a_diffusion_fit_goes_with_the_g2_fit_it_used(viewer3, qtbot, monkeypatch):
    tab = _tab_index("diffusion")
    viewer3.tabWidget.setCurrentIndex(tab)
    _select(viewer3, [0])
    shown = _diffusion_fit(viewer3, monkeypatch)
    viewer3.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    viewer3.tabWidget.setCurrentIndex(tab)
    assert shown()
    viewer3.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    viewer3.refit_g2()
    viewer3.tabWidget.setCurrentIndex(tab)
    qtbot.wait(20)
    assert not shown()


def test_a_g2_fit_stays_after_the_diffusion_fit_made_from_it(
    viewer3, qtbot, monkeypatch
):
    tab = _tab_index("g2_fitting")
    viewer3.tabWidget.setCurrentIndex(tab)
    _select(viewer3, [0])
    shown = _g2_fit(viewer3)
    viewer3.tabWidget.setCurrentIndex(_tab_index("diffusion"))
    _diffusion_fit(viewer3, monkeypatch)
    viewer3.tabWidget.setCurrentIndex(tab)
    qtbot.wait(20)
    assert shown()


def test_g2_export_names_what_it_wrote_of_a_failed_file(viewer3, tmp_path):
    _select(viewer3, [0])
    viewer3.refit_g2()
    out = tmp_path / "out"
    (out / "a_g2_fitting.txt").mkdir(parents=True)
    left_out = viewer3.vk.export_g2(str(out), [0])
    assert (out / "a_g2_data.txt").is_file()
    assert "only a_g2_data.txt was written" in left_out["a"]


def test_a_g2_fit_goes_when_a_diffusion_fit_replaced_it(viewer3, qtbot, monkeypatch):
    tab = _tab_index("g2_fitting")
    viewer3.tabWidget.setCurrentIndex(tab)
    _select(viewer3, [0])
    shown = _g2_fit(viewer3)
    fit_func = viewer3.g2_fitting_function
    fit_func.setCurrentIndex(1 - fit_func.currentIndex())
    viewer3.tabWidget.setCurrentIndex(_tab_index("diffusion"))
    _diffusion_fit(viewer3, monkeypatch)
    viewer3.tabWidget.setCurrentIndex(tab)
    qtbot.wait(20)
    assert not shown()  # an export would write the other fit


def test_the_plot_button_records_what_it_drew(viewer3, qtbot, monkeypatch):
    drawn = []
    draw = viewer3.vk.plot_g2
    monkeypatch.setattr(
        viewer3.vk,
        "plot_g2",
        lambda **kwargs: drawn.append(kwargs["marker_size"]) or draw(**kwargs),
    )
    size = viewer3.g2_marker_size
    size.setValue(5)
    viewer3.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(viewer3, [0])
    qtbot.wait(20)
    drawn.clear()

    def come_back():
        viewer3.tabWidget.setCurrentIndex(_tab_index("saxs_1d"))
        viewer3.tabWidget.setCurrentIndex(_tab_index("g2"))
        qtbot.wait(20)

    size.setValue(6)
    viewer3.pushButton_4.click()
    come_back()
    assert drawn == [6]  # not drawn twice
    size.setValue(5)
    come_back()
    assert drawn == [6, 5]  # not taken for the plot before the button


def test_a_g2_fit_names_the_file_it_leaves_out(two_axes):
    two_axes.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    _select(two_axes, [0, 1])
    two_axes.refit_g2()
    message = two_axes.statusbar.currentMessage()
    assert "left out" in message and "b (" in message


def test_a_failed_g2_fit_of_other_bins_is_another_fit():
    fit = {
        "fit_func": "single",
        "q_val": np.array([0.01]),
        "t_el": np.array([0.1, 0.2]),
        "fit_val": np.full((1, 2, 4), np.nan),
    }
    assert _same_g2_fit(fit, {**fit, "fit_val": fit["fit_val"].copy()})
    assert not _same_g2_fit(fit, {**fit, "q_val": np.array([0.02])})
    assert not _same_g2_fit(fit, {**fit, "t_el": np.array([0.1, 0.3])})


def test_diffusion_reads_the_q_range_as_g2_fit_does(open_folder, tmp_path, monkeypatch):
    """A two-time file on 1/nm comes first; the fitted file is on 1/A."""
    _write_twotime(tmp_path / "a.hdf", [0.01, 0.02])
    with h5py.File(tmp_path / "a.hdf", "a") as f:
        del f["/xpcs/multitau"]
        if K["map_units"] in f:
            del f[K["map_units"]]
        f[K["map_units"]] = np.array([b"1/nm", b"deg"])
    _file_with_g2(tmp_path, GOOD_G2, "b.hdf")
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    viewer.g2_qauto.setChecked(False)
    viewer.g2_qmin.setValue(0.05)
    viewer.g2_qmax.setValue(0.15)  # one of the two bins, in 1/nm like the g2 plot
    _select(viewer, [0, 1])
    viewer.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    returned = []
    plot = viewer.vk.plot_g2
    monkeypatch.setattr(
        viewer.vk, "plot_g2", lambda **kw: returned.append(plot(**kw)) or returned[-1]
    )
    viewer.refit_g2()
    ((q, _tel),) = returned
    np.testing.assert_allclose(q[0], [0.1, 0.2])  # in 1/nm, like the boxes
    (fitted_file,) = viewer.vk.get_xf_list(filter_atype="Multitau")
    before = fitted_file.fit_summary
    assert before["q_val"].size == 1
    viewer.tabWidget.setCurrentIndex(_tab_index("diffusion"))
    _diffusion_fit(viewer, monkeypatch)
    assert fitted_file.fit_summary is before  # the same bin: no other fit


def test_a_g2_map_bin_that_cannot_be_drawn_clears_the_tab(viewer3, qtbot, monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("bad profile")

    viewer3.tabWidget.setCurrentIndex(_tab_index("g2_map"))
    _select(viewer3, [0])
    qtbot.wait(20)  # the redraw for the selection
    assert viewer3.pg_g2map_profile.listDataItems()
    monkeypatch.setattr(viewer3.vk, "plot_g2map_profile", fail)
    viewer3.spinBox_g2map_qbin.setValue(1)
    assert not viewer3.pg_g2map_profile.listDataItems()
    assert "bad profile" in viewer3.statusbar.currentMessage()


def test_a_g2_fit_without_q_bins_says_so(viewer3):
    viewer3.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    _select(viewer3, [0])
    shown = _g2_fit(viewer3)
    viewer3.g2_qauto.setChecked(False)
    viewer3.g2_qmin.setValue(0.5)
    viewer3.g2_qmax.setValue(0.6)
    viewer3.refit_g2()
    assert not shown()
    message = viewer3.statusbar.currentMessage()
    assert "no Q bins" in message and "no new fit was made" in message
    viewer3.statusbar.clearMessage()
    viewer3.plot_g2_fitting()  # the redraw after a Bayesian fit
    assert "no Q bins" in viewer3.statusbar.currentMessage()


def test_g2_without_q_bins_says_so(workers3, qtbot):
    workers3.g2_qauto.setChecked(False)
    workers3.g2_qmin.setValue(0.5)
    workers3.g2_qmax.setValue(0.6)
    workers3.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(workers3, [0])
    qtbot.waitUntil(lambda: "no Q bins" in workers3.statusbar.currentMessage())
    assert not workers3.mp_g2.ci.items


def test_diffusion_fits_g2_with_the_solver_of_g2_fit(viewer3, monkeypatch):
    viewer3.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    _select(viewer3, [0])
    _g2_fit(viewer3)
    xf = viewer3.vk.get_xf_list([0])[0]
    fit, robust = xf.fit_summary, []
    solve = xf.fit_g2_robust
    monkeypatch.setattr(
        xf, "fit_g2_robust", lambda *a, **k: robust.append(a[-1]) or solve(*a, **k)
    )
    _diffusion_fit(viewer3, monkeypatch)
    assert xf.fit_summary is fit and not robust  # the fit on screen is used
    func = viewer3.g2_fitting_function
    func.setCurrentIndex(1 - func.currentIndex())
    viewer3.plot_diffusion()
    assert robust == ["double"]
    assert xf.fit_summary["fit_func"] == "double"


def test_a_g2_map_bin_without_data_is_named(viewer3, qtbot):
    viewer3.tabWidget.setCurrentIndex(_tab_index("g2_map"))
    _select(viewer3, [0])
    qtbot.wait(20)
    xf = viewer3.vk.get_xf_list([0])[0]
    g2 = np.array(xf.g2, dtype=np.float64)
    g2[:, 1] = np.nan
    xf.g2 = g2
    viewer3.spinBox_g2map_qbin.setValue(1)
    assert not viewer3.pg_g2map_profile.listDataItems()
    assert "Q bin 1 has no valid g2" in viewer3.statusbar.currentMessage()
    viewer3.spinBox_g2map_qbin.setValue(0)
    assert viewer3.pg_g2map_profile.listDataItems()


@pytest.mark.parametrize(
    ("kind", "output"),
    [
        ("saxs_1d", "saxs1d"),
        ("g2", "g2_data"),
        ("diffusion", "diffusion_fitting"),
    ],
)
def test_no_export_writes_the_saxs_background(
    viewer3, tmp_path, monkeypatch, kind, output
):
    """The background is an input although it is not on the target list."""
    fit = {"tauq_success": True, "tauq_fit_val": np.array([[2.0, -1.0], [0.1, 0.2]])}
    monkeypatch.setattr(
        "xpcsviewer.viewer_kernel._diffusion_fit", lambda _xf: (fit, "nlsq")
    )
    background = Path(_file_with_g2(tmp_path, GOOD_G2, "background.hdf"))
    viewer3.vk.select_bkgfile(str(background))
    content = background.read_bytes()
    out = tmp_path / "out"
    out.mkdir()
    (out / f"a_{output}.txt").symlink_to(background)
    args = (viewer3.pg_saxs,) if kind == "saxs_1d" else ()
    with pytest.raises(ValueError, match=r"refusing to write|0/1"):
        getattr(viewer3.vk, f"export_{kind}")(*args, str(out), [0])
    assert background.read_bytes() == content


def _decaying_file(folder, name, *, first_delay=1.0, q=(0.01, 0.02), flat_bin=None):
    """A file whose g2 can be fitted (``flat_bin``: all its values are NaN)."""
    _file_with_g2(folder, GOOD_G2, name)
    delays = np.logspace(0, 4, 40)
    g2 = np.stack([1 + 0.2 * np.exp(-0.2 * delays / tau) for tau in (3, 40)], axis=1)
    delays[0] = first_delay
    if flat_bin is not None:
        g2[:, flat_bin] = np.nan
    with h5py.File(folder / name, "r+") as f:
        for key, values in (
            ("tau", delays),
            ("g2", g2),
            ("g2_err", np.full_like(g2, 1e-3)),
            ("dqlist", np.array(q)),
        ):
            del f[K[key]]
            f[K[key]] = values


def _fit_message(viewer, rows):
    viewer.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    _select(viewer, rows)
    viewer.refit_g2()
    return viewer.statusbar.currentMessage()


def test_the_fit_message_counts_the_failed_bins(open_folder, tmp_path):
    _decaying_file(tmp_path, "a.hdf")
    _decaying_file(tmp_path, "b.hdf", flat_bin=1)
    _file_with_g2(tmp_path, GOOD_G2, "c.hdf")  # too few delays to fit
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf", "c.hdf"])
    assert _fit_message(viewer, [0]) == "G2 fitting completed successfully"
    assert _fit_message(viewer, [1]) == "G2 fitting failed for 1 of 2 Q bins"
    assert _fit_message(viewer, [2]) == "G2 fitting failed for all 2 Q bins"


def test_the_fit_message_names_a_file_without_q_bins(open_folder, tmp_path):
    _decaying_file(tmp_path, "a.hdf")
    _decaying_file(tmp_path, "b.hdf", q=(0.5, 0.6))
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    viewer.g2_qauto.setChecked(False)
    viewer.g2_qmin.setValue(0.005)
    viewer.g2_qmax.setValue(0.03)
    message = _fit_message(viewer, [0, 1])
    assert "completed successfully" in message
    assert "b (no Q bins in the selected Q range)" in message


def test_diffusion_uses_the_shown_fit_of_a_file_with_delay_zero(
    open_folder, tmp_path, monkeypatch
):
    _decaying_file(tmp_path, "a.hdf", first_delay=0.0)
    viewer = open_folder(tmp_path, ["a.hdf"])
    _fit_message(viewer, [0])  # the first g2 shown sets the bounds of tau
    _fit_message(viewer, [0])
    xf = viewer.vk.get_xf_list([0])[0]
    assert np.min(xf.t_el) == 0
    fit = xf.fit_summary
    assert np.all(fit["fit_success"])
    _diffusion_fit(viewer, monkeypatch)
    assert xf.fit_summary is fit


@pytest.mark.parametrize("change", ["fixed baseline", "delay range"])
def test_diffusion_fits_again_when_a_setting_changed(
    open_folder, tmp_path, monkeypatch, change
):
    _decaying_file(tmp_path, "a.hdf")
    viewer = open_folder(tmp_path, ["a.hdf"])
    _fit_message(viewer, [0])  # the first g2 shown sets the bounds of tau
    _fit_message(viewer, [0])
    xf = viewer.vk.get_xf_list([0])[0]
    fit = xf.fit_summary
    if change == "fixed baseline":
        monkeypatch.setattr(viewer.g2_dfit, "isChecked", lambda: False)
    else:
        viewer.g2_tauto.setChecked(False)
        viewer.g2_tmin.setText("1")
        viewer.g2_tmax.setText("500")
    _diffusion_fit(viewer, monkeypatch)
    assert xf.fit_summary is not fit
    if change == "fixed baseline":
        assert xf.fit_summary["fit_flag"] != fit["fit_flag"]
    else:
        assert xf.fit_summary["t_el"].max() <= 500 < fit["t_el"].max()


def test_an_equal_g2_fit_drops_the_diffusion_fit(
    open_folder, tmp_path, qtbot, monkeypatch
):
    """A new g2 fit drops the tau-q results, also when it has the same values."""
    _decaying_file(tmp_path, "a.hdf")
    viewer = open_folder(tmp_path, ["a.hdf"])
    _fit_message(viewer, [0])
    _fit_message(viewer, [0])
    xf = viewer.vk.get_xf_list([0])[0]
    viewer.tabWidget.setCurrentIndex(_tab_index("diffusion"))
    shown = _diffusion_fit(viewer, monkeypatch)
    before = xf.fit_summary["fit_val"]
    viewer.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    viewer.refit_g2()
    np.testing.assert_array_equal(xf.fit_summary["fit_val"], before)
    viewer.tabWidget.setCurrentIndex(_tab_index("diffusion"))
    qtbot.wait(20)
    assert not shown()


def test_the_fit_message_names_files_it_cannot_use(open_folder, tmp_path):
    _decaying_file(tmp_path, "a.hdf")
    _decaying_file(tmp_path, "b.hdf")
    _write_twotime(tmp_path / "c.hdf", [0.01, 0.02])
    with h5py.File(tmp_path / "c.hdf", "a") as f:
        del f["/xpcs/multitau"]
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf", "c.hdf"])
    _break_file(viewer, "b.hdf")
    message = _fit_message(viewer, [0, 1, 2])
    assert "completed successfully" in message
    assert "b.hdf (the file could not be loaded)" in message
    assert "c (no Multitau data)" in message


def test_two_left_out_files_with_one_label_are_both_named(open_folder, tmp_path):
    _decaying_file(tmp_path, "a.hdf")
    for name in ("b.hdf", "c.hdf"):
        _decaying_file(tmp_path, name, q=(0.5, 0.6))
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf", "c.hdf"])
    files = viewer.vk.get_xf_list()
    files[1].label = files[2].label = "sample"
    left_out = g2mod.left_out_files(files, (0.005, 0.03))
    assert g2mod.left_out_files(files, np.array([0.005, 0.03])) == left_out
    assert list(left_out) == ["sample", f"sample ({files[2].fname})"]


def _delays(viewer, t_min, t_max):
    viewer.g2_tauto.setChecked(False)
    viewer.g2_tmin.setText(str(t_min))
    viewer.g2_tmax.setText(str(t_max))


def test_the_fit_message_names_a_file_without_delays(open_folder, tmp_path):
    _decaying_file(tmp_path, "a.hdf")
    _file_with_g2(tmp_path, GOOD_G2, "b.hdf")  # delays up to 0.4 s only
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    _delays(viewer, 0.45, 2000)
    message = _fit_message(viewer, [0, 1])
    assert "completed successfully" in message
    assert "b (no delays in the selected delay range)" in message
    _delays(viewer, 5000, 6000)
    message = _fit_message(viewer, [0, 1])
    assert "no Q bins" not in message
    assert "a (no delays in the selected delay range)" in message


def test_g2_without_delays_says_so(workers3, qtbot):
    _delays(workers3, 5000, 6000)
    workers3.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(workers3, [0])
    why = "a (no delays in the selected delay range)"
    qtbot.waitUntil(lambda: why in workers3.statusbar.currentMessage())


def test_the_g2_worker_names_a_file_it_cannot_read(workers3, qtbot):
    _break_file(workers3, "b.hdf")
    workers3.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(workers3, [0, 1])
    why = "b.hdf (the file could not be loaded)"
    qtbot.waitUntil(lambda: why in workers3.statusbar.currentMessage())


@pytest.mark.parametrize("change", ["bin", "colormap", "file"])
def test_g2_map_is_not_drawn_twice(viewer3, qtbot, monkeypatch, change):
    viewer3.tabWidget.setCurrentIndex(_tab_index("g2_map"))
    _select(viewer3, [0])
    qtbot.wait(20)
    full = []
    draw = viewer3.vk.plot_g2map
    monkeypatch.setattr(
        viewer3.vk, "plot_g2map", lambda **kwargs: full.append(True) or draw(**kwargs)
    )
    if change == "colormap":
        viewer3.cb_g2map_cmap.setCurrentIndex(1)
    elif change == "file":
        clear_connection_pool()
        path = Path(viewer3.vk.path)
        (path / "a.hdf").unlink()
        _file_with_g2(path, GOOD_G2, "a.hdf")
    if change != "colormap":
        viewer3.spinBox_g2map_qbin.setValue(1)
    drawn = len(full)
    assert drawn == (change != "bin")
    viewer3.update_plot()
    assert len(full) == drawn


def test_a_file_with_delay_zero_only_does_not_stop_the_fit(open_folder, tmp_path):
    _decaying_file(tmp_path, "a.hdf")
    _decaying_file(tmp_path, "b.hdf")
    for name, scale in (("a.hdf", 1.0), ("b.hdf", 1e-4)):
        with h5py.File(tmp_path / name, "r+") as f:
            f[K["tau"]][...] = np.r_[0.0, np.logspace(1, 4, 39)] * scale
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    _delays(viewer, 0, 0.5)
    why = "a (no positive delays to fit in the selected delay range)"
    message = _fit_message(viewer, [0, 1])
    fits = [xf.fit_summary for xf in viewer.vk.get_xf_list()]
    assert fits[0] is None and fits[1] is not None
    assert why in message
    message = _fit_message(viewer, [0])
    assert "no new fit was made" in message and why in message


@pytest.mark.parametrize("grid", [{"q": (0.5, 0.6)}, {"q": (0.01, 0.5), "flat_bin": 0}])
@pytest.mark.parametrize("worker", [False, True])
def test_a_file_that_matches_no_g2_panel_is_named(
    use_workers, open_folder, tmp_path, qtbot, worker, grid
):
    _decaying_file(tmp_path, "a.hdf")
    _decaying_file(tmp_path, "b.hdf", **grid)
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    index = viewer.g2_plot_type.findText("multiple")
    viewer.g2_plot_type.setCurrentIndex(index)
    if worker:
        use_workers(viewer)
    viewer.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(viewer, [0, 1])
    why = "b (no Q bin with data matches a panel of the plot)"
    qtbot.waitUntil(lambda: why in viewer.statusbar.currentMessage())


def test_a_fit_of_unusable_files_only_names_each(open_folder, tmp_path):
    _decaying_file(tmp_path, "a.hdf")
    _write_twotime(tmp_path / "b.hdf", [0.01, 0.02])
    with h5py.File(tmp_path / "b.hdf", "a") as f:
        del f["/xpcs/multitau"]
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    _break_file(viewer, "a.hdf")
    message = _fit_message(viewer, [0, 1])
    assert "a.hdf (the file could not be loaded)" in message
    assert "b (no Multitau data)" in message


@pytest.mark.parametrize("bad", ["delay zero", "not finite"])
@pytest.mark.parametrize("worker", [False, True])
def test_a_g2_file_without_points_does_not_set_the_panels(
    use_workers, open_folder, tmp_path, qtbot, bad, worker
):
    """a.hdf has nothing a log axis can show; b.hdf has another Q grid."""
    _decaying_file(tmp_path, "a.hdf")
    _decaying_file(tmp_path, "b.hdf", q=(0.5, 0.6))
    with h5py.File(tmp_path / "a.hdf", "r+") as f:
        if bad == "delay zero":
            f[K["tau"]][...] = 0.0
        else:
            f[K["g2"]][...] = np.nan
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    viewer.g2_plot_type.setCurrentIndex(viewer.g2_plot_type.findText("multiple"))
    if worker:
        use_workers(viewer)
    viewer.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(viewer, [0, 1])
    why = "a (no g2 value at a positive delay)"
    qtbot.waitUntil(lambda: why in viewer.statusbar.currentMessage())
    assert "b (" not in viewer.statusbar.currentMessage()
    panels = [p for p in viewer.mp_g2.ci.items if hasattr(p, "listDataItems")]
    assert any(p.listDataItems() for p in panels)


@pytest.mark.parametrize("tab", ["saxs_2d", "g2", "stability", "intensity_t", "qmap"])
def test_a_worker_names_every_unreadable_file(workers3, qtbot, tab):
    for name in ("a.hdf", "b.hdf"):
        _break_file(workers3, name)
    workers3.tabWidget.setCurrentIndex(_tab_index(tab))
    _select(workers3, [0, 1])
    names = ["a.hdf"] if tab in ("saxs_2d", "qmap") else ["a.hdf", "b.hdf"]
    qtbot.waitUntil(
        lambda: all(
            f"{name} (the file could not be loaded)"
            in workers3.statusbar.currentMessage()
            for name in names
        )
    )


def test_diffusion_export_keeps_both_reasons_of_one_label(
    viewer3, tmp_path, monkeypatch
):
    good = {"tauq_success": True, "tauq_fit_val": np.array([[2.0, -1.0], [0.1, 0.2]])}
    files = viewer3.vk.get_xf_list()
    files[1].label = files[2].label = "sample"
    monkeypatch.setattr(
        "xpcsviewer.viewer_kernel._diffusion_fit",
        lambda xf: (None if xf is files[1] else good, "nlsq"),
    )
    monkeypatch.setattr(
        "xpcsviewer.viewer_kernel._diffusion_axis_problem",
        lambda xf: "not a q axis" if xf is files[2] else None,
    )
    left_out = viewer3.vk.export_diffusion(str(tmp_path), [0, 1, 2])
    assert left_out == {
        "sample": "no g2 fit",
        f"sample ({files[2].fname})": "not a q axis",
    }


@pytest.mark.parametrize("first_is_empty", [False, True])
def test_only_a_panel_of_the_first_file_is_highlighted(
    open_folder, tmp_path, first_is_empty
):
    """The Q bin control counts the bins of the first file."""
    _decaying_file(tmp_path, "a.hdf")
    _decaying_file(tmp_path, "b.hdf", q=(0.5, 0.6))
    if first_is_empty:
        with h5py.File(tmp_path / "a.hdf", "r+") as f:
            f[K["g2"]][...] = np.nan
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    viewer.g2_plot_type.setCurrentIndex(viewer.g2_plot_type.findText("multiple"))
    _fit_message(viewer, [0, 1])
    assert viewer.mp_g2_fitting.ci.rows
    assert viewer._highlight_g2_subplot(1) is not first_is_empty


def _twotime_only(path, dqlist, processed=None):
    _write_twotime(path, dqlist)
    with h5py.File(path, "a") as f:
        if "/xpcs/multitau" in f:
            del f["/xpcs/multitau"]
        if processed is not None:
            for key in ("c2_processed_bins", "c2_g2", "c2_g2_segments"):
                del f[K[key]]
            n = len(processed)
            f[K["c2_processed_bins"]] = np.array(processed)
            f[K["c2_g2"]] = np.ones((5, n))
            f[K["c2_g2_segments"]] = np.ones((5, n, 2))


def _marked_panels(viewer):
    """Titles of the panels of the fit tab that carry the highlight."""
    boxes = [i for i in viewer.mp_g2_fitting.ci.items if hasattr(i, "getViewBox")]
    return [i.titleLabel.text for i in boxes if i.getViewBox().border.widthF() == 4]


@pytest.mark.parametrize("worker", [False, True])
def test_an_unprocessed_twotime_bin_does_not_stop_the_g2_plot(
    use_workers, open_folder, tmp_path, qtbot, worker
):
    _decaying_file(tmp_path, "a.hdf")
    _twotime_only(tmp_path / "b.hdf", [0.01, 0.02], processed=[1])
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    viewer.g2_qauto.setChecked(False)
    viewer.g2_qmin.setValue(0.015)
    viewer.g2_qmax.setValue(0.025)
    if worker:
        use_workers(viewer)
    viewer.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(viewer, [0, 1])
    why = "b (no g2 data for the selected Q range)"
    qtbot.waitUntil(lambda: why in viewer.statusbar.currentMessage())
    panels = [p for p in viewer.mp_g2.ci.items if hasattr(p, "listDataItems")]
    assert any(p.listDataItems() for p in panels)


def test_a_twotime_file_first_does_not_mark_another_files_bin(open_folder, tmp_path):
    """The Bayesian fit uses the bins of a.hdf; the grid shows those of b.hdf."""
    _twotime_only(tmp_path / "a.hdf", [0.5, 0.6])
    _decaying_file(tmp_path, "b.hdf")
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    viewer.g2_plot_type.setCurrentIndex(viewer.g2_plot_type.findText("multiple"))
    _fit_message(viewer, [0, 1])
    assert viewer.mp_g2_fitting.ci.rows
    assert not viewer._highlight_g2_subplot(1)
    assert _marked_panels(viewer) == []


def test_the_highlight_follows_the_bin_not_the_layout(open_folder, tmp_path):
    _decaying_file(tmp_path, "a.hdf")
    with h5py.File(tmp_path / "a.hdf", "r+") as f:
        for key, value in (
            ("g2", np.repeat(f[K["g2"]][()][:, :1], 6, axis=1)),
            ("g2_err", np.repeat(f[K["g2_err"]][()][:, :1], 6, axis=1)),
            ("dqlist", np.arange(1, 7) * 0.01),
            ("dynamic_index_mapping", np.arange(6)),
            ("dynamic_num_pts", np.array([6, 1])),
        ):
            del f[K[key]]
            f[K[key]] = value
    viewer = open_folder(tmp_path, ["a.hdf"])
    viewer.g2_plot_type.setCurrentIndex(viewer.g2_plot_type.findText("multiple"))
    columns = viewer.sb_g2_column.value()
    try:
        viewer.sb_g2_column.setValue(4)
        _fit_message(viewer, [0])
        assert viewer._highlight_g2_subplot(2)
        assert ["q=0.03000" in title for title in _marked_panels(viewer)] == [True]
        viewer.sb_g2_column.setValue(2)
        viewer.plot_g2()
        assert viewer._highlight_g2_subplot(2)
        assert ["q=0.03000" in title for title in _marked_panels(viewer)] == [True]
        # position 1 of the narrower range is the bin at 0.04
        viewer.g2_qauto.setChecked(False)
        viewer.g2_qmin.setValue(0.025)
        viewer.g2_qmax.setValue(0.065)
        assert viewer._highlight_g2_subplot(1)
        assert ["q=0.04000" in title for title in _marked_panels(viewer)] == [True]
    finally:
        viewer.sb_g2_column.setValue(columns)


def _in_nm(path):
    with h5py.File(path, "r+") as f:
        if K["map_units"] in f:
            del f[K["map_units"]]
        f[K["map_units"]] = [b"1/nm", b"deg"]


def test_a_fit_reads_the_q_range_in_the_unit_of_the_g2_plot(open_folder, tmp_path):
    """The first file sets the unit of the Q boxes, even if it cannot be fitted."""
    _twotime_only(tmp_path / "a.hdf", [0.1, 0.2])
    _in_nm(tmp_path / "a.hdf")
    _decaying_file(tmp_path, "b.hdf")  # 0.01 and 0.02 in inverse Angstrom
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    viewer.g2_qauto.setChecked(False)
    viewer.g2_qmin.setValue(0.15)
    viewer.g2_qmax.setValue(0.25)
    _fit_message(viewer, [0, 1])
    fitted = viewer.vk.get_xf_list([1])[0]
    np.testing.assert_allclose(fitted.fit_summary["q_val"], [0.02])
    # Diffusion takes the same range: the shown fit is used, not made again
    shown = fitted.fit_summary
    viewer.tabWidget.setCurrentIndex(_tab_index("diffusion"))
    viewer.plot_diffusion()
    assert fitted.fit_summary["fit_val"] is shown["fit_val"]


def test_the_bayesian_bin_control_follows_file_and_range(open_folder, tmp_path, qtbot):
    _twotime_only(tmp_path / "a.hdf", [0.01, 0.02, 0.03, 0.04])
    _decaying_file(tmp_path, "b.hdf")
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    viewer.g2_plot_type.setCurrentIndex(viewer.g2_plot_type.findText("multiple"))
    control = viewer.sb_g2_bayesian_qidx
    _fit_message(viewer, [0, 1])
    assert control.maximum() == 3  # the bins of a.hdf, which the fit uses
    _fit_message(viewer, [1])
    qtbot.wait(20)  # the redraw for the selection
    assert control.maximum() == 1
    control.setValue(1)
    try:
        viewer._on_g2_qbin_changed(1)
        assert ["q=0.02000" in title for title in _marked_panels(viewer)] == [True]
        viewer.tabWidget.setCurrentIndex(_tab_index("g2"))
        viewer.g2_qauto.setChecked(False)
        viewer.g2_qmin.setValue(0.005)
        viewer.g2_qmax.setValue(0.015)
        viewer.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
        assert (control.maximum(), control.value()) == (0, 0)
        assert ["q=0.01000" in title for title in _marked_panels(viewer)] == [True]
        # the same position is another bin after the range moved
        viewer.tabWidget.setCurrentIndex(_tab_index("g2"))
        viewer.g2_qmax.setValue(0.025)
        viewer.g2_qmin.setValue(0.015)
        viewer.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
        assert control.value() == 0
        assert ["q=0.02000" in title for title in _marked_panels(viewer)] == [True]
    finally:
        control.setValue(0)


@pytest.mark.parametrize("batch", [False, True])
def test_a_bayesian_fit_takes_every_delay_under_auto(
    open_folder, tmp_path, monkeypatch, batch
):
    """The delay boxes can be those of a file plotted before."""
    _decaying_file(tmp_path, "a.hdf")
    viewer = open_folder(tmp_path, ["a.hdf"])
    viewer.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    _select(viewer, [0])
    viewer.g2_tauto.setChecked(True)
    viewer.g2_tmin.setText("1")
    viewer.g2_tmax.setText("10")
    ranges = []
    get_data = g2mod.get_data

    def spy(files, q_range=None, t_range=None):
        ranges.append(t_range)
        return get_data(files, q_range=q_range, t_range=t_range)

    monkeypatch.setattr(g2mod, "get_data", spy)
    if batch:
        assert viewer._extract_g2_all_for_bayesian()["t_range"] is None
    else:
        assert viewer._extract_g2_for_bayesian() is not None
    assert ranges == [None]


@pytest.mark.parametrize("q_auto", [False, True])
def test_a_file_on_another_axis_does_not_stop_the_fit(open_folder, tmp_path, q_auto):
    """a.hdf sets the axis but has no fit; b.hdf is on another one."""
    _twotime_only(tmp_path / "a.hdf", [0.01, 0.02])
    _decaying_file(tmp_path, "b.hdf")
    with h5py.File(tmp_path / "b.hdf", "r+") as f:
        for key, value in (("map_names", [b"x", b"y"]), ("map_units", [b"px", b"px"])):
            if K[key] in f:
                del f[K[key]]
            f[K[key]] = value
    _decaying_file(tmp_path, "c.hdf")
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf", "c.hdf"])
    viewer.g2_qauto.setChecked(q_auto)
    viewer.g2_qmin.setValue(0.005)
    viewer.g2_qmax.setValue(0.025)
    message = _fit_message(viewer, [0, 1, 2])
    fits = [xf.fit_summary for xf in viewer.vk.get_xf_list(filter_atype="Multitau")]
    assert fits[0] is None and fits[1]["q_val"].size == 2
    assert "a (no Multitau data)" in message and "b (" in message
    message = _fit_message(viewer, [0, 1])
    assert "no new fit was made" in message and "b (" in message


def test_g2_export_leaves_out_a_file_without_g2_columns(viewer3, tmp_path):
    files = viewer3.vk.get_xf_list()
    files[1].g2 = files[1].g2[:, :0]
    out = tmp_path / "out"
    out.mkdir()
    left_out = viewer3.vk.export_g2(str(out), [0, 1, 2])
    assert left_out == {files[1].label: "no g2 data for any Q bin"}
    names = sorted(p.name for p in out.glob("*_g2_data.txt"))
    assert len(names) == 2 and not any(n.startswith("b") for n in names)


@pytest.mark.parametrize("worker", [False, True])
def test_the_first_fit_bounds_come_from_the_files_that_can_be_fitted(
    use_workers, open_folder, tmp_path, qtbot, monkeypatch, worker
):
    _twotime_only(tmp_path / "a.hdf", [0.01, 0.02])
    _decaying_file(tmp_path, "b.hdf")
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    twotime, fitted = viewer.vk.get_xf_list()
    twotime.c2_delay = np.asarray([1e-3, 1e-2, 1.0, 1e2, 1e6])
    extents = []
    monkeypatch.setattr(viewer, "_initialize_g2_fit_bounds", extents.append)
    if worker:
        use_workers(viewer)
    viewer.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(viewer, [0, 1])
    qtbot.waitUntil(lambda: bool(extents))
    assert set(extents) == {(fitted.t_el.min(), fitted.t_el.max())}


def test_a_partly_processed_twotime_file_keeps_its_azimuths(open_folder, tmp_path):
    """10.01 and 10.04 degree have the same label, not the same bin."""
    for name, processed in (("a.hdf", None), ("b.hdf", [2])):
        _write_twotime(tmp_path / name, [0.01], [10.01, 10.04])
        if processed:
            with h5py.File(tmp_path / name, "a") as f:
                for key, value in (
                    ("c2_processed_bins", np.array(processed)),
                    ("c2_g2", np.ones((5, 1))),
                    ("c2_g2_segments", np.ones((5, 1, 2))),
                ):
                    del f[K[key]]
                    f[K[key]] = value
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    files = viewer.vk.get_xf_list()
    for xf in files:
        xf.atype = ["Twotime"]
    q, _tel, g2, _err, labels = g2mod.get_data(files)
    assert [file_g2.shape[1] for file_g2 in g2] == [2, 1]
    assert g2mod._q_panel_indices(q, 1, 1, labels, 0) == [1]


@pytest.mark.parametrize("layout", ["multiple", "single", "single-combined"])
def test_the_g2_worker_names_the_curves_as_the_direct_plot(
    use_workers, open_folder, tmp_path, layout
):
    for name in ("a.hdf", "b.hdf"):
        _decaying_file(tmp_path, name)
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])
    viewer.g2_plot_type.setCurrentIndex(viewer.g2_plot_type.findText(layout))
    viewer.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(viewer, [0, 1])

    def shown():
        panels = [p for p in viewer.mp_g2.ci.items if hasattr(p, "listDataItems")]
        return [
            (p.titleLabel.text, [i.name() for i in p.listDataItems() if i.name()])
            for p in panels
        ]

    viewer.plot_g2()
    direct = shown()
    assert "a" in str(direct)
    use_workers(viewer)
    viewer.mp_g2.clear()
    viewer._invalidate_plots()
    viewer.update_plot_async("g2")
    assert shown() == direct


def test_a_cancelled_plot_is_not_started_again(workers3, qtbot):
    waiting = []
    _select(workers3, [1])
    qtbot.wait(20)
    workers3.async_vk.worker_manager.thread_pool.start = waiting.append
    workers3.tabWidget.setCurrentIndex(_tab_index("g2"))
    qtbot.waitUntil(lambda: len(waiting) == 1)
    qtbot.wait(20)
    workers3.update_plot()  # the tab is shown again, the selection is the same
    (operation,) = workers3.active_plot_operations
    workers3.cancel_async_operation(operation)
    assert len(waiting) == 1 and not workers3.active_plot_operations


@pytest.fixture
def new_session(open_folder):
    """Opens files like a new session: no g2 plot has set the tau bounds yet."""

    def open_new(folder, names):
        viewer = open_folder(folder, names)
        viewer.g2_bmin.setValue(1e-5)
        viewer.g2_bmax.setValue(100.0)
        viewer._reset_g2_fit_bounds()
        return viewer

    return open_new


def _tau_bounds(viewer):
    return viewer.g2_bmin.value(), viewer.g2_bmax.value()


def test_the_first_fit_uses_the_bounds_it_shows(new_session, tmp_path):
    """No g2 plot before; one fit, then Diffusion takes it as it is."""
    _decaying_file(tmp_path, "a.hdf")
    viewer = new_session(tmp_path, ["a.hdf"])
    viewer.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    _select(viewer, [0])
    used = []
    plot = viewer.vk.plot_g2
    viewer.vk.plot_g2 = lambda **kw: used.append(kw["bounds"]) or plot(**kw)
    viewer.refit_g2()
    assert _tau_bounds(viewer) != (1e-5, 100.0)  # set from the delays
    assert (used[0][0][1], used[0][1][1]) == _tau_bounds(viewer)
    (file,) = viewer.vk.get_xf_list()
    shown = file.fit_summary["fit_val"]
    viewer.tabWidget.setCurrentIndex(_tab_index("diffusion"))
    viewer.plot_diffusion()
    assert file.fit_summary["fit_val"] is shown


def test_the_first_fit_keeps_typed_bounds(new_session, tmp_path):
    _decaying_file(tmp_path, "a.hdf")
    viewer = new_session(tmp_path, ["a.hdf"])
    viewer.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    _select(viewer, [0])
    viewer.g2_bmin.setValue(0.5)
    viewer.g2_bmax.setValue(80.0)
    viewer.refit_g2()
    assert _tau_bounds(viewer) == (0.5, 80.0)


def test_the_first_fit_holds_tau_at_the_shown_value(new_session, tmp_path, monkeypatch):
    """A tau that is not fitted is the middle of the boxes, as shown before."""
    _decaying_file(tmp_path, "a.hdf")
    viewer = new_session(tmp_path, ["a.hdf"])
    viewer.tabWidget.setCurrentIndex(_tab_index("g2_fitting"))
    _select(viewer, [0])
    monkeypatch.setattr(viewer.g2_bfit, "isChecked", lambda: False)
    shown = _tau_bounds(viewer)
    viewer.refit_g2()
    (file,) = viewer.vk.get_xf_list()
    tau = file.fit_summary["fit_val"][:, 0, 1]
    np.testing.assert_allclose(tau, np.sqrt(shown[0] * shown[1]))
    assert _tau_bounds(viewer) == shown  # nor does the plot of the fit change them


@pytest.mark.parametrize("worker", [False, True])
def test_a_file_on_another_axis_does_not_set_the_fit_bounds(
    use_workers, new_session, tmp_path, qtbot, monkeypatch, worker
):
    _decaying_file(tmp_path, "a.hdf")
    _decaying_file(tmp_path, "b.hdf")
    with h5py.File(tmp_path / "b.hdf", "r+") as f:
        f[K["tau"]][...] = f[K["tau"]][()] * 1000
        for key, value in (("map_names", [b"x", b"y"]), ("map_units", [b"px", b"px"])):
            if K[key] in f:
                del f[K[key]]
            f[K[key]] = value
    viewer = new_session(tmp_path, ["a.hdf", "b.hdf"])
    extents = []
    monkeypatch.setattr(viewer, "_initialize_g2_fit_bounds", extents.append)
    _select(viewer, [0, 1])
    qtbot.wait(20)
    if worker:
        use_workers(viewer)
    viewer.tabWidget.setCurrentIndex(_tab_index("g2"))
    qtbot.waitUntil(lambda: bool(extents))
    delays = viewer.vk.get_xf_list()[0].t_el
    assert set(extents) == {(delays.min(), delays.max())}


def test_a_background_g2_plot_fills_the_auto_ranges(
    use_workers, open_folder, tmp_path, qtbot
):
    _decaying_file(tmp_path, "a.hdf")
    _decaying_file(tmp_path, "b.hdf", q=(0.5, 0.6))
    with h5py.File(tmp_path / "b.hdf", "r+") as f:
        f[K["tau"]][...] = f[K["tau"]][()] * 1000
    viewer = open_folder(tmp_path, ["a.hdf", "b.hdf"])

    def ranges():
        boxes = (viewer.g2_qmin.value(), viewer.g2_qmax.value())
        return boxes, viewer.g2_tmin.text(), viewer.g2_tmax.text()

    viewer.g2_tauto.setChecked(True)
    viewer.tabWidget.setCurrentIndex(_tab_index("g2"))
    _select(viewer, [1])
    viewer.plot_g2()
    direct = ranges()
    _select(viewer, [0])
    viewer.plot_g2()
    qtbot.wait(20)
    assert ranges() != direct
    use_workers(viewer)
    _select(viewer, [1])
    qtbot.waitUntil(lambda: ranges() == direct)
