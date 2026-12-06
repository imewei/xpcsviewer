"""Tests for the intensity-vs-time plot: region/zoom link and plot lifetime."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
import pytest
import shiboken6

from xpcsviewer.module import intt


@pytest.fixture(scope="module", autouse=True)
def _qapp():
    return pg.mkQApp()


def _make_xf(n: int = 50) -> SimpleNamespace:
    y = np.linspace(1.0, 2.0, n)
    return SimpleNamespace(
        Int_t=(np.arange(n), y),
        Int_t_fft=(np.linspace(0.0, 1.0, n // 2), y[: n // 2]),
        label="f0",
        t0=1.0,
    )


def _plot_items(hdl: pg.GraphicsLayoutWidget) -> list[pg.PlotItem]:
    return [i for i in hdl.ci.items if isinstance(i, pg.PlotItem)]


def _region(hdl: pg.GraphicsLayoutWidget) -> pg.LinearRegionItem:
    return next(
        i
        for p in _plot_items(hdl)
        for i in p.items
        if isinstance(i, pg.LinearRegionItem)
    )


def _zoom(hdl: pg.GraphicsLayoutWidget) -> pg.PlotItem:
    return next(p for p in _plot_items(hdl) if p.titleLabel.text == "Zoom In")


def test_region_and_zoom_follow_each_other():
    hdl = pg.GraphicsLayoutWidget()
    intt.plot([_make_xf()], hdl)
    lr, tz = _region(hdl), _zoom(hdl)

    lr.setRegion((10.0, 20.0))
    assert tz.getViewBox().viewRange()[0] == pytest.approx([10.0, 20.0])

    tz.setXRange(30.0, 40.0, padding=0)
    assert lr.getRegion() == pytest.approx((30.0, 40.0))


def test_earlier_plots_are_freed_after_replotting():
    hdl = pg.GraphicsLayoutWidget()
    xf = _make_xf()
    intt.plot([xf], hdl)
    old = [weakref.ref(p) for p in _plot_items(hdl)]
    assert len(old) == 3

    intt.plot([xf], hdl)
    gc.collect()

    assert [r() for r in old] == [None, None, None]


def test_a_signal_after_a_wrapper_is_collected_is_harmless(capfd):
    lr = pg.LinearRegionItem([0.0, 1.0])
    tz = pg.PlotItem()
    intt._link_region_to_zoom(lr, tz)
    before = tz.getViewBox().viewRange()[0]
    capfd.readouterr()

    del lr
    gc.collect()
    tz.sigXRangeChanged.emit(tz, (0.0, 1.0))

    # PySide6 prints a slot's exception to stderr instead of raising it
    assert "Traceback" not in capfd.readouterr().err
    assert tz.getViewBox().viewRange()[0] == before


def test_a_signal_after_the_qt_object_is_deleted_is_harmless(capfd):
    lr = pg.LinearRegionItem([0.0, 1.0])
    zoom = pg.PlotItem()
    intt._link_region_to_zoom(lr, zoom)
    capfd.readouterr()

    shiboken6.delete(zoom)
    lr.setRegion((2.0, 3.0))

    assert "Traceback" not in capfd.readouterr().err
    assert lr.getRegion() == pytest.approx((2.0, 3.0))


def test_disabled_zoom_creates_no_link():
    hdl = pg.GraphicsLayoutWidget()
    intt.plot([_make_xf()], hdl, enable_zoom=False)

    assert not any(
        isinstance(i, pg.LinearRegionItem) for p in _plot_items(hdl) for i in p.items
    )


def test_one_point_input_creates_no_link():
    hdl = pg.GraphicsLayoutWidget()
    intt.plot([_make_xf(n=1)], hdl)

    assert not any(
        isinstance(i, pg.LinearRegionItem) for p in _plot_items(hdl) for i in p.items
    )
