"""Redrawing g2 panels: light curve items, and panels kept between redraws."""

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.exporters import CSVExporter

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


def _draw(ax, dy=None):
    g2mod.pg_plot_one_g2(ax, TAU, G2, dy, (255, 0, 0), "run A", "o")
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
