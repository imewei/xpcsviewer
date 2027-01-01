"""Redrawing g2 panels: light curve items, and panels kept between redraws."""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.exporters import CSVExporter, MatplotlibExporter
from pyqtgraph.Qt import QtCore

from xpcsviewer.module import g2mod
from xpcsviewer.plothandler.pyqtgraph_handler import PlotWidgetDev

TAU = np.array([1e-3, 1e-2, 1e-1])
G2 = np.array([1.3, 1.2, 1.1])


@pytest.fixture
def panel(qtbot):
    w = PlotWidgetDev()
    qtbot.addWidget(w)
    ax = w.addPlot()
    g2mod._prepare_panel(ax)
    yield ax  # not return: the widget must outlive the test


def _draw(ax, dy=None, size=5):
    g2mod.pg_plot_one_g2(ax, TAU, G2, dy, (255, 0, 0), "run A", "o", size)
    (curve,) = ax.listDataItems()
    return curve


def test_curve_follows_the_log_switches(panel):
    curve = _draw(panel)
    assert isinstance(curve, g2mod.G2CurveItem) and curve.name() == "run A"
    np.testing.assert_allclose(curve.getData(), [[-3, -2, -1], G2])
    panel.ctrl.logXCheck.setChecked(False)
    np.testing.assert_allclose(curve.getData(), [TAU, G2])
    panel.ctrl.logYCheck.setChecked(True)
    np.testing.assert_allclose(curve.getData(), [TAU, np.log10(G2)])


def test_curve_keeps_the_marker_size_and_is_hollow(panel):
    curve = _draw(panel, size=9)
    assert curve.opts["size"] == 9
    assert curve.opts["brush"].color().alpha() == 0


def test_log_y_ranges_over_the_positive_points(panel):
    g2 = np.array([0.0, 1.0, 10.0])
    g2mod.pg_plot_one_g2(panel, TAU, g2, None, (255, 0, 0), "run A", "o")
    (curve,) = panel.listDataItems()
    panel.ctrl.logYCheck.setChecked(True)
    np.testing.assert_allclose(curve.getData()[1], [np.nan, 0, 1])
    assert curve.dataBounds(1) == (0, 1)
    np.testing.assert_array_equal(curve.getOriginalDataset()[1], g2)


def test_float32_data_is_mapped_in_float64(panel):
    tau, g2 = TAU.astype(np.float32), G2.astype(np.float32)
    err = np.full(3, 0.02, np.float32)
    g2mod.pg_plot_one_g2(panel, tau, g2, err, (255, 0, 0), "run A", "o")
    (curve,) = panel.listDataItems()
    (bars,) = [i for i in panel.items if isinstance(i, pg.ErrorBarItem)]
    log_tau = np.log10(tau.astype(float))
    np.testing.assert_array_equal(curve.getData()[0], log_tau)
    np.testing.assert_array_equal(bars.opts["x"], log_tau)
    panel.ctrl.logYCheck.setChecked(True)
    np.testing.assert_array_equal(curve.getData()[1], np.log10(g2.astype(float)))


def test_curve_exports_delays_in_seconds(panel, tmp_path):
    _draw(panel)
    CSVExporter(panel).export(str(tmp_path / "g2.csv"))
    rows = np.genfromtxt(tmp_path / "g2.csv", delimiter=",", skip_header=1)
    np.testing.assert_allclose(rows[:, :2], np.column_stack([TAU, G2]))


def test_matplotlib_export_draws_markers_without_a_line(panel, qtbot):
    _draw(panel, size=9)
    panel.ctrl.logYCheck.setChecked(True)
    exporter = MatplotlibExporter(panel)
    exporter.export()
    window = exporter.windows[-1]
    qtbot.addWidget(window)
    (line,) = window.getFigure().axes[0].lines
    np.testing.assert_allclose(line.get_xydata(), np.log10(np.column_stack([TAU, G2])))
    assert line.get_markeredgecolor() == (1, 0, 0, 1)
    assert line.get_markerfacecolor()[3] == 0  # hollow
    assert (line.get_marker(), line.get_markersize()) == ("o", 9)
    assert line.get_linewidth() == 0


@pytest.mark.parametrize("dy, bars", [(None, 0), (np.full(3, 0.02), 1)])
def test_error_bars_only_with_errors(panel, dy, bars):
    _draw(panel, dy)
    assert sum(isinstance(i, pg.ErrorBarItem) for i in panel.items) == bars


def test_menu_offers_only_what_works(panel):
    _draw(panel)
    shown = {a.text() for a in panel.ctrlMenu.actions() if a.isVisible()}
    assert shown == {"Transforms", "Grid", "Points"}
    c = panel.ctrl
    hidden = (c.fftCheck, c.derivativeCheck, c.phasemapCheck, c.subtractMeanCheck)
    assert all(box.isHidden() for box in hidden)
    assert not c.logXCheck.isHidden() and not c.logYCheck.isHidden()


@pytest.fixture
def hdl(qtbot):
    w = PlotWidgetDev()
    qtbot.addWidget(w)
    return w


def _plot(hdl, q=(0.01, 0.02, 0.03), files=1, **kw):
    n = len(q)
    args = dict(
        q=[np.array(q)] * files,
        tel=[TAU] * files,
        g2=[np.tile(G2[:, None], (1, n))] * files,
        g2_err=[np.full((3, n), 0.02)] * files,
        labels=[[f"q={v}" for v in q]] * files,
        names=["run A", "run B"][:files],
        num_figs=n,
        y_auto=True,
        t_auto=True,
    )
    g2mod.pg_plot_from_data(hdl, **(args | kw))
    return list(hdl.ci.items)


def test_same_layout_keeps_the_panels(hdl):
    first = _plot(hdl)
    again = _plot(hdl, files=2)
    assert all(a is b for a, b in zip(first, again, strict=True))
    assert [len(ax.listDataItems()) for ax in again] == [2, 2, 2]
    assert [len(ax.listDataItems()) for ax in _plot(hdl)] == [1, 1, 1]


def test_reused_panels_show_the_new_bins(hdl):
    _plot(hdl)
    panels = _plot(hdl, q=(0.04, 0.05, 0.06))
    assert [ax.titleLabel.text for ax in panels] == ["q=0.04", "q=0.05", "q=0.06"]


def test_reused_panel_without_a_curve_has_no_title(hdl):
    one_per_file = dict(files=2, plot_type="single", num_figs=2)
    assert all(ax.titleLabel.isVisible() for ax in _plot(hdl, **one_per_file))
    g2 = [np.tile(G2[:, None], (1, 3)), np.empty((3, 0))]  # run B has no Q bins
    first, second = _plot(hdl, g2=g2, **one_per_file)
    assert first.titleLabel.text == "run A"
    assert not second.titleLabel.isVisible()


def test_reused_panel_starts_clean(hdl):
    ax = _plot(hdl, show_label=True)[0]
    fresh = ax.saveState()
    ax.getViewBox().setBorder(pg.mkPen("#FF5722", width=4))
    ax.ctrl.logYCheck.setChecked(True)
    ax.showGrid(x=True)
    ax.addItem(pg.TextItem("tau = 1"))
    ax.setRange(xRange=(0, 1), yRange=(0, 1))
    assert _plot(hdl, show_label=True)[0] is ax
    state = ax.saveState()
    assert {k for k in fresh if k != "view" and state[k] != fresh[k]} == set()
    assert ax.getViewBox().border.style() == QtCore.Qt.PenStyle.NoPen
    assert not [i for i in ax.items if isinstance(i, pg.TextItem)]
    assert len(ax.legend.items) == 1
    assert ax.getViewBox().autoRangeEnabled() == [True, True]


def test_reused_panels_do_not_share_their_view(hdl):
    _plot(hdl)
    first, second, _ = _plot(hdl)
    before = second.vb.getState()
    first.vb.setYRange(5, 6)
    first.ctrl.logYCheck.setChecked(True)
    assert second.vb.getState() == before
    for ax in _plot(hdl):
        assert ax.vb.autoRangeEnabled() == [True, True]
        assert ax.vb.state["logMode"] == [True, False]


def test_reused_panel_follows_the_y_auto_switch(hdl):
    ax = _plot(hdl)[0]
    assert ax.vb.mouseEnabled() == [False, True]
    assert _plot(hdl, y_auto=False, y_range=(0.9, 1.4))[0] is ax
    assert ax.vb.mouseEnabled() == [False, False]
    low, high = ax.vb.viewRange()[1]
    assert low < 0.9 < 1.4 < high < 1.5
    _plot(hdl)
    assert ax.vb.mouseEnabled() == [False, True]
    assert ax.vb.autoRangeEnabled() == [True, True]


def test_legend_returns_to_its_corner(hdl):
    hdl.resize(1200, 400)
    legend = _plot(hdl, show_label=True)[0].legend
    corner = legend.pos()
    legend.autoAnchor(corner + pg.Point(-150, 120))  # what dragging it does
    assert legend.pos() != corner
    assert _plot(hdl, show_label=True)[0].legend is legend
    assert legend.pos() == corner


@pytest.mark.parametrize("y_auto, show_label", [(True, False), (False, True)])
def test_pg_plot_passes_its_layout_options_on(hdl, y_auto, show_label):
    data = (np.array([0.01, 0.02, 0.03]), TAU, np.tile(G2[:, None], (1, 3)))
    data += (np.full((3, 3), 0.02), ["q1", "q2", "q3"])
    xf = SimpleNamespace(
        atype=["Multitau"], label="run A", get_g2_data=lambda **_: data
    )
    kw = dict(num_col=2, y_auto=y_auto, show_label=show_label, t_auto=True)
    g2mod.pg_plot(hdl, [xf], None, None, (0.9, 1.4), **kw)
    first = list(hdl.ci.items)
    g2mod.pg_plot(hdl, [xf], None, None, (0.9, 1.4), **kw)
    assert list(hdl.ci.items) == first
    assert [hdl.ci.items[ax][0] for ax in first] == [(0, 0), (0, 1), (1, 0)]
    for ax in first:
        assert ax.vb.mouseEnabled() == [False, y_auto]
        assert (ax.legend is not None) == show_label


CHANGES = ["count", "columns", "legend", "theme", "cleared", "replaced"]


@pytest.mark.parametrize("change", CHANGES)
def test_new_grid_when(hdl, change):
    first = _plot(hdl, num_col=2)
    kw = dict(num_col=2)
    old = pg.getConfigOption("foreground")
    try:
        if change == "count":
            kw["q"] = (0.01, 0.02, 0.03, 0.04)  # still two columns
        elif change == "columns":
            kw["num_col"] = 1
        elif change == "legend":
            kw["show_label"] = True
        elif change == "theme":
            pg.setConfigOption("foreground", "#123456")
        else:
            hdl.clear()
            if change == "replaced":  # as many panels, but not ours
                for n in range(3):
                    hdl.addPlot(row=0, col=n)
        second = _plot(hdl, **kw)
    finally:
        pg.setConfigOption("foreground", old)
    assert second and not set(second) & set(first)
    assert all(len(ax.listDataItems()) == 1 for ax in second)


def test_reused_panels_follow_the_width_of_the_window(hdl):
    hdl.resize(1600, 400)
    first = _plot(hdl, num_col=1)
    height = hdl.minimumHeight()
    hdl.resize(600, 400)
    assert _plot(hdl, num_col=1) == first
    assert hdl.minimumHeight() < height


def test_handler_without_a_layout_gets_new_panels():
    class Handler:
        def adjust_canvas_size(self, num_col, num_row):
            pass

        def clear(self):
            pass

        def addPlot(self, row, col):  # noqa: N802
            return MagicMock()

    handler = Handler()
    first = g2mod._panel_grid(handler, 1, 1, True, False)
    second = g2mod._panel_grid(handler, 1, 1, True, False)
    assert first[0] is not second[0]


def test_cleared_panels_are_released(hdl):
    panels = [weakref.ref(ax) for ax in _plot(hdl)]
    hdl.clear()
    gc.collect()
    assert [ref() for ref in panels] == [None] * 3
