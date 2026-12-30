"""The g2 stability tab: index 12, its own controls, sync rendering, status."""

from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
import pytest

from xpcsviewer.file_locator import FileLocator
from xpcsviewer.gui.qt_compat import QtCore
from xpcsviewer.gui.widgets.category_tab_bar import TAB_INDEX_CATEGORY
from xpcsviewer.module import g2mod
from xpcsviewer.plothandler import PlotWidgetDev
from xpcsviewer.viewer_kernel import ViewerKernel
from xpcsviewer.xpcs_viewer import g2_stability_status, tab_mapping

TAB = 12
OLD_MAPPING = {
    0: "saxs_2d",
    1: "saxs_1d",
    2: "stability",
    3: "intensity_t",
    4: "g2",
    5: "g2_fitting",
    6: "g2_map",
    7: "diffusion",
    8: "twotime",
    9: "qmap",
    10: "average",
    11: "metadata",
}
KEYS = {
    "rows",
    "q_range",
    "t_range",
    "y_range",
    "q_auto",
    "t_auto",
    "y_auto",
    "num_col",
    "offset",
    "show_label",
    "plot_type",
    "marker_size",
}
PLOTTED = {
    "status": "plotted",
    "fname": "/d/a.hdf",
    "reason": None,
    "missing_errors": False,
    "unlabeled": False,
}


class StabilityKernel:
    """What update_plot_sync and plot_g2_stability read from the kernel."""

    def __init__(self):
        self.target = ["a.hdf", "b.hdf"]
        self.timestamp = 0
        self.calls = []
        self.outcome = dict(PLOTTED)

    def file_revision(self, name):
        return 0

    def background_revision(self):
        return None

    def plot_g2_stability(self, handler, **kwargs):
        self.calls.append(kwargs)
        return dict(self.outcome)


@pytest.fixture
def viewer(shared_viewer, monkeypatch):
    window = shared_viewer
    window.vk = StabilityKernel()
    monkeypatch.setattr(window, "_update_placeholder_qmap_notice", lambda: None)
    monkeypatch.setattr(
        window, "update_plot_async", lambda tab: pytest.fail(f"async path for {tab}")
    )
    window.list_view_target.setModel(QtCore.QStringListModel(window.vk.target))
    window.plot_kwargs_record["g2_stability"] = {}
    window.tabWidget.blockSignals(True)
    window.tabWidget.setCurrentIndex(TAB)
    window.tabWidget.blockSignals(False)
    yield window
    window._enable_all_tabs()  # the shared viewer outlives this test


def _select(window, row):
    index = window.list_view_target.model().index(row, 0)
    window.list_view_target.selectionModel().select(
        index, QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect
    )


def test_tab_is_appended_and_old_indices_are_unchanged():
    assert tab_mapping[TAB] == "g2_stability"
    assert {i: n for i, n in tab_mapping.items() if i < TAB} == OLD_MAPPING
    assert TAB_INDEX_CATEGORY[TAB] == "Diagnostics"


def test_tab_exists_with_a_plot_widget_dev(viewer):
    assert viewer.tabWidget.count() == 13
    assert viewer.tabWidget.tabText(TAB).endswith("Stability")
    assert isinstance(viewer.mp_g2_stab, PlotWidgetDev)


def test_dryrun_has_exactly_the_renderer_keys(viewer):
    assert set(viewer.plot_g2_stability(dryrun=True)) == KEYS


def test_columns_spinbox_cannot_go_below_one(viewer):
    box = viewer.spin_g2stab_columns
    box.setValue(0)
    assert box.minimum() == 1 and box.value() == 1
    assert viewer.plot_g2_stability(dryrun=True)["num_col"] == 1


def test_selected_row_reaches_the_kernel_on_the_sync_path(viewer):
    _select(viewer, 1)
    viewer.update_plot()
    assert [c["rows"] for c in viewer.vk.calls] == [[1]]


def test_no_selection_sends_every_row(viewer):
    viewer.list_view_target.clearSelection()
    viewer.update_plot()
    assert [c["rows"] for c in viewer.vk.calls] == [[0, 1]]


@pytest.mark.parametrize(
    ("outcome", "message"),
    [
        (
            {"status": "no_multitau", "fname": None},
            "g2 stability: no Multitau file selected",
        ),
        ({"status": "no_partials"}, "a.hdf: no partial g2 (segments) in this file"),
        (
            {"status": "invalid_partials", "reason": "3 labels for 2 segments"},
            "a.hdf: partial g2 unusable: 3 labels for 2 segments",
        ),
        (
            {"status": "empty_selection"},
            "a.hdf: no plottable data in the selected ranges",
        ),
        (
            {"missing_errors": True, "unlabeled": True},
            "segments of a.hdf; no error data; unlabeled segments",
        ),
    ],
)
def test_status_names_file_and_missing_data(viewer, outcome, message):
    viewer.vk.outcome = {**PLOTTED, **outcome}
    viewer.plot_g2_stability()
    assert viewer.statusbar.currentMessage() == message
    assert g2_stability_status({**PLOTTED, **outcome}) == message


def test_real_render_in_the_tab_widget(viewer):
    t = np.logspace(-3, 0, 4)
    g2 = np.full((2, t.size, 3), 1.2)
    xf = SimpleNamespace(
        atype=["Multitau"],
        g2_partial=g2,
        get_g2_stability_data=lambda qrange=None, trange=None: (
            np.arange(3),
            t,
            g2,
            None,
            ["q1", "q2", "q3"],
            None,
        ),
    )
    info = g2mod.pg_plot_stability(viewer.mp_g2_stab, xf, None, None, None, num_col=2)
    plots = [i for i in viewer.mp_g2_stab.ci.items if isinstance(i, pg.PlotItem)]
    assert info["status"] == "plotted" and len(plots) == 3


def test_twotime_only_files_disable_the_tab(viewer):
    viewer._configure_for_twotime()
    assert not viewer.tabWidget.isTabEnabled(TAB)
    assert "multi-tau" in viewer.tabWidget.tabToolTip(TAB)
    viewer._configure_for_multitau()
    assert viewer.tabWidget.isTabEnabled(TAB)


@pytest.mark.parametrize(("start", "end"), [(TAB, 8), (4, 8), (0, 0)])
def test_two_time_only_files_move_off_a_disabled_tab_to_two_time(
    viewer, monkeypatch, start, end
):
    monkeypatch.setattr(
        viewer.vk,
        "get_xf_list",
        lambda *args, **kwargs: [SimpleNamespace(atype=["Twotime"])],
        raising=False,
    )
    viewer.tabWidget.blockSignals(True)
    viewer.tabWidget.setCurrentIndex(start)
    viewer.tabWidget.blockSignals(False)
    viewer.update_tab_availability()
    assert viewer.tabWidget.currentIndex() == end


def test_no_target_clears_the_tab(viewer):
    viewer.vk.target = []
    viewer.update_plot()
    assert viewer.vk.calls == []
    assert [i for i in viewer.mp_g2_stab.ci.items] == []


def _controls(window):
    return (
        (window.sb_g2stab_qmin, window.sb_g2stab_qmax, window.cb_g2stab_qauto),
        (window.sb_g2stab_tmin, window.sb_g2stab_tmax, window.cb_g2stab_tauto),
        (window.sb_g2stab_ymin, window.sb_g2stab_ymax, window.cb_g2stab_yauto),
    )


def test_every_control_reaches_its_own_request_key(viewer):
    (qmin, qmax, qauto), (tmin, tmax, tauto), (ymin, ymax, yauto) = _controls(viewer)
    values = {
        qmin: 0.0012,
        qmax: 0.5,
        tmin: 1.5e-6,
        tmax: 1000.0,
        ymin: 0.9,
        ymax: 1.4,
        viewer.spin_g2stab_columns: 16,
        viewer.sb_g2stab_offset: 0.05,
        viewer.sb_g2stab_marker_size: 7,
    }
    boxes = (qauto, tauto, yauto, viewer.cb_g2stab_show_label)
    before = {box: box.value() for box in values}
    checked = {box: box.isChecked() for box in boxes}
    try:
        for box, value in values.items():
            box.setValue(value)
        for box in boxes:
            box.setChecked(not checked[box])
        viewer.cb_g2stab_plot_type.setCurrentText("single-combined")
        request = viewer.plot_g2_stability(dryrun=True)
    finally:
        for box, value in before.items():
            box.setValue(value)
        for box, value in checked.items():
            box.setChecked(value)
        viewer.cb_g2stab_plot_type.setCurrentText("multiple")
    assert request == {
        "rows": [0, 1],
        "q_range": pytest.approx((0.0012, 0.5)),
        "t_range": pytest.approx((1.5e-6, 1000.0)),
        "y_range": pytest.approx((0.9, 1.4)),
        "q_auto": not checked[qauto],
        "t_auto": not checked[tauto],
        "y_auto": not checked[yauto],
        "num_col": 16,
        "offset": pytest.approx(0.05),
        "show_label": not checked[viewer.cb_g2stab_show_label],
        "plot_type": "single-combined",
        "marker_size": 7,
    }


def test_range_boxes_are_disabled_while_auto(viewer):
    for low, high, auto in _controls(viewer):
        assert auto.isChecked()  # no point is cut off unless the user asks
        assert not low.isEnabled() and not high.isEnabled()
        auto.setChecked(False)
        assert low.isEnabled() and high.isEnabled()
        auto.setChecked(True)


def test_tab_switch_skips_an_unchanged_request(viewer):
    viewer.update_plot()
    viewer.update_plot()
    assert len(viewer.vk.calls) == 1


def _leave_and_return(window):
    window.tabWidget.setCurrentIndex(10)  # Average: draws nothing on a switch
    window.statusbar.showMessage("something from another tab")
    window.tabWidget.setCurrentIndex(TAB)


def test_returning_to_the_tab_shows_its_status_again(viewer):
    viewer.update_plot()
    _leave_and_return(viewer)
    assert viewer.statusbar.currentMessage() == "segments of a.hdf"
    assert len(viewer.vk.calls) == 1


def test_returning_after_a_failed_draw_shows_the_error_again(viewer, monkeypatch):
    def fail(handler, **kwargs):
        raise OSError("busy")

    monkeypatch.setattr(viewer.vk, "plot_g2_stability", fail)
    viewer.update_plot()
    _leave_and_return(viewer)
    assert viewer.statusbar.currentMessage() == "Error plotting g2 stability: busy"


def test_update_button_always_redraws(viewer):
    viewer.update_plot()
    viewer.statusbar.showMessage("something from another tab")
    viewer.btn_g2stab_update.click()
    assert len(viewer.vk.calls) == 2
    assert viewer.statusbar.currentMessage() == "segments of a.hdf"


def test_update_button_retries_a_failed_draw(viewer, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(
            viewer.vk,
            "plot_g2_stability",
            lambda handler, **kwargs: (_ for _ in ()).throw(OSError("busy")),
        )
        viewer.update_plot()
    viewer.btn_g2stab_update.click()
    assert len(viewer.vk.calls) == 1
    assert viewer.statusbar.currentMessage() == "segments of a.hdf"


def test_update_button_without_targets_clears_the_plot(viewer):
    viewer.mp_g2_stab.addPlot()
    viewer.vk.target = []
    viewer.btn_g2stab_update.click()
    assert viewer.vk.calls == []
    assert list(viewer.mp_g2_stab.ci.items) == []
    assert viewer.statusbar.currentMessage() == (
        "g2 stability: no Multitau file selected"
    )


def test_update_button_records_what_it_drew(viewer):
    viewer.update_plot()  # request A
    try:
        viewer.sb_g2stab_qmax.setValue(0.5)
        viewer.btn_g2stab_update.click()  # request B
    finally:
        viewer.sb_g2stab_qmax.setValue(1.0)
    viewer.tabWidget.setCurrentIndex(10)  # Average: draws nothing on a switch
    viewer.tabWidget.setCurrentIndex(TAB)
    assert [c["q_range"][1] for c in viewer.vk.calls] == [1.0, 0.5, 1.0]


def test_changing_the_layout_redraws(viewer):
    viewer.cb_g2stab_plot_type.setCurrentText("single")
    viewer.cb_g2stab_plot_type.setCurrentText("multiple")
    assert [c["plot_type"] for c in viewer.vk.calls] == ["single", "multiple"]


def test_layout_boxes_and_labels_redraw_at_once(viewer):
    viewer.update_plot()
    boxes = (
        (viewer.spin_g2stab_columns, 2, "num_col"),
        (viewer.sb_g2stab_offset, 0.5, "offset"),
    )
    for box, value, key in boxes:
        before = box.value()
        try:
            box.setValue(value)
            box.editingFinished.emit()
            assert viewer.vk.calls[-1][key] == value
        finally:  # the window is shared
            box.setValue(before)
    label = viewer.cb_g2stab_show_label
    shown = label.isChecked()
    label.toggle()
    assert viewer.vk.calls[-1]["show_label"] is not shown
    label.toggle()


def test_a_failed_draw_clears_and_says_so(viewer, monkeypatch):
    def fail(handler, **kwargs):
        raise OSError("file went away")

    monkeypatch.setattr(viewer.vk, "plot_g2_stability", fail)
    viewer.mp_g2_stab.addPlot()
    viewer.update_plot()
    assert list(viewer.mp_g2_stab.ci.items) == []
    assert viewer.statusbar.currentMessage() == (
        "Error plotting g2 stability: file went away"
    )


def test_no_target_clears_a_drawn_plot(viewer):
    viewer.mp_g2_stab.addPlot()
    viewer.vk.target = []
    viewer.update_plot()
    assert list(viewer.mp_g2_stab.ci.items) == []


def test_toolbar_plot_action_reaches_the_tab(viewer):
    viewer._plot_current_tab()
    assert len(viewer.vk.calls) == 1


def test_theme_change_recolors_the_plot(viewer):
    try:
        viewer._on_theme_changed("dark")
        dark = viewer.mp_g2_stab.backgroundBrush().color().name()
    finally:
        viewer._on_theme_changed("light")
    assert dark != viewer.mp_g2_stab.backgroundBrush().color().name()


class TargetKernel(FileLocator):
    """The real target list and stability renderer over fake Multitau files."""

    reset_kernel = FileLocator.clear_target
    plot_g2_stability = ViewerKernel.plot_g2_stability

    def __init__(self, path, n_q):
        super().__init__(path)
        self.n_q = n_q  # Q bins per file, so the panel count tells files apart

    def background_revision(self):
        return None

    def get_module(self, name):
        return g2mod

    def get_xf_list(self, rows=None, **kwargs):
        rows = range(len(self.target)) if rows is None else rows
        return [self._xf(self.target[row]) for row in rows]

    def _xf(self, name):
        t = np.logspace(-3, 0, 4)
        n_q = self.n_q[name]
        g2 = np.full((2, t.size, n_q), 1.2)
        data = (np.arange(n_q), t, g2, g2 / 100, ["q"] * n_q, np.array([1, 2]))
        return SimpleNamespace(
            atype=["Multitau"],
            fname=name,
            g2_partial=g2,
            get_g2_stability_data=lambda qrange=None, trange=None: data,
        )


def _panels(window):
    return [i for i in window.mp_g2_stab.ci.items if isinstance(i, pg.PlotItem)]


@pytest.fixture
def two_targets(viewer, tmp_path):
    viewer.vk = TargetKernel(str(tmp_path), {"a.hdf": 2, "b.hdf": 3})
    viewer.vk.add_target(["a.hdf", "b.hdf"], preload=False)
    viewer.update_box(viewer.vk.target, mode="target")
    viewer.update_plot()
    assert len(_panels(viewer)) == 2  # a.hdf is drawn
    assert getattr(viewer.pg_saxs, "rendered_frame", None) is None
    return viewer


def test_removing_the_drawn_file_shows_the_next_one(two_targets):
    _select(two_targets, 0)
    two_targets.remove_target()
    assert list(two_targets.vk.target) == ["b.hdf"]
    assert len(_panels(two_targets)) == 3
    assert two_targets.statusbar.currentMessage() == "segments of b.hdf"


def test_removing_every_target_empties_the_plot(two_targets):
    two_targets.list_view_target.selectAll()
    two_targets.remove_target()
    assert list(two_targets.vk.target) == []
    assert _panels(two_targets) == []


def test_removing_a_file_on_another_tab_does_not_redraw(two_targets, monkeypatch):
    two_targets.tabWidget.blockSignals(True)
    two_targets.tabWidget.setCurrentIndex(10)
    two_targets.tabWidget.blockSignals(False)
    redraws = []
    monkeypatch.setattr(two_targets, "update_plot", lambda: redraws.append(1))
    _select(two_targets, 0)
    two_targets.remove_target()
    assert redraws == []


def test_no_kernel_clears_the_plot_and_says_so(viewer):
    viewer.vk = None
    viewer.mp_g2_stab.addPlot()
    viewer.plot_g2_stability()
    assert _panels(viewer) == []
    assert viewer.statusbar.currentMessage() == (
        "g2 stability: no Multitau file selected"
    )
