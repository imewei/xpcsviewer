"""Tests for ``set_image`` and its gesture-time zoom-out floor.

Gestures are delivered as real ``QWheelEvent`` / ``QMouseEvent`` objects to the
``GraphicsView`` viewport so pyqtgraph's own ``wheelEvent`` / ``mouseDragEvent``
code runs (``QTest`` helpers do not reliably start a pyqtgraph drag offscreen).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from xpcsviewer.plothandler.view_utils import (
    MIN_ZOOM,
    _image_geometry,
    clip_pan,
    set_image,
)

Qt = QtCore.Qt
SHAPES = [(100, 100), (10, 100), (100, 10), (30, 600), (600, 30)]


@pytest.fixture(autouse=True, scope="module")
def row_major() -> Iterator[None]:
    old = pg.getConfigOption("imageAxisOrder")
    pg.setConfigOptions(imageAxisOrder="row-major")
    yield
    pg.setConfigOptions(imageAxisOrder=old)


@pytest.fixture(autouse=True)
def destroy_views() -> Iterator[None]:
    """Free each test's views: later theme switches restyle every live widget."""
    yield  # by now pytest-qt has called deleteLater(), which only an event loop runs
    for widget in QtWidgets.QApplication.topLevelWidgets():
        if isinstance(widget, (pg.ImageView, QtWidgets.QSplitter)):
            QtCore.QCoreApplication.sendPostedEvents(
                widget, QtCore.QEvent.Type.DeferredDelete
            )


@pytest.fixture
def no_rate_limit() -> Iterator[None]:
    # pyqtgraph's default 100 Hz limit drops closely spaced offscreen moves.
    old = pg.getConfigOption("mouseRateLimit")
    pg.setConfigOptions(mouseRateLimit=0)
    yield
    pg.setConfigOptions(mouseRateLimit=old)


# ---------------------------------------------------------------- helpers


def pe() -> None:
    for _ in range(3):
        QtWidgets.QApplication.processEvents()


def vbof(view: Any) -> Any:
    v = view.getView()
    return getattr(v, "vb", v)


def spans(view: Any) -> tuple[float, float]:
    (x0, x1), (y0, y1) = vbof(view).viewRange()
    return (x1 - x0, y1 - y0)


def ratio(view: Any, fit: tuple[float, float]) -> tuple[float, float]:
    s = spans(view)
    return (s[0] / fit[0], s[1] / fit[1])


# Measured end ratios are 3.46-3.70x the fit (cap = 1 / MIN_ZOOM = 4x).
def in_band(r: tuple[float, float], lo: float = 3.0, hi: float = 4.1) -> bool:
    return all(lo <= v <= hi for v in r)


def covers(view: Any, h: int, w: int) -> bool:
    sx, sy = spans(view)
    return sx >= w * 0.999 and sy >= h * 0.999


def visible(view: Any, h: int, w: int) -> bool:
    (x0, x1), (y0, y1) = vbof(view).viewRange()
    return x0 < w and x1 > 0 and y0 < h and y1 > 0


def zoom_out(
    view: Any, notches: int = 40, at: tuple[float, float] = (0.5, 0.5)
) -> None:
    vp = view.ui.graphicsView.viewport()
    p = QtCore.QPointF(vp.width() * at[0], vp.height() * at[1])
    gp = QtCore.QPointF(vp.mapToGlobal(p.toPoint()))
    for _ in range(notches):
        ev = QtGui.QWheelEvent(
            p,
            gp,
            QtCore.QPoint(0, 0),
            QtCore.QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QtWidgets.QApplication.sendEvent(vp, ev)
        pe()


def drag(
    view: Any,
    button: Any,
    start: tuple[float, float],
    end: tuple[float, float],
    steps: int,
) -> None:
    vp = view.ui.graphicsView.viewport()

    def send(kind: Any, p: tuple[float, float], b: Any, held: Any) -> None:
        pt = QtCore.QPointF(*p)
        ev = QtGui.QMouseEvent(
            kind,
            pt,
            QtCore.QPointF(vp.mapToGlobal(pt.toPoint())),
            b,
            held,
            Qt.KeyboardModifier.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(vp, ev)
        pe()

    send(QtCore.QEvent.Type.MouseButtonPress, start, button, button)
    for i in range(1, steps + 1):
        p = (
            start[0] + (end[0] - start[0]) * i / steps,
            start[1] + (end[1] - start[1]) * i / steps,
        )
        send(QtCore.QEvent.Type.MouseMove, p, Qt.MouseButton.NoButton, button)
    send(QtCore.QEvent.Type.MouseButtonRelease, end, button, Qt.MouseButton.NoButton)


def spy(view: Any) -> list[float]:
    """Wrap the installed ``scaleBy``; record each requested effective factor."""
    rec: list[float] = []
    vb = vbof(view)
    inner = vb.scaleBy

    def wrapper(s: Any = None, center: Any = None, x: Any = None, y: Any = None) -> Any:
        sx, sy = (s[0], s[1]) if s is not None else (x, y)
        rec.append(sy if sy is not None else sx)
        return inner(s, center, x, y)

    vb.scaleBy = wrapper
    return rec


def make_view(
    qtbot: Any,
    plot: bool = False,
    size: tuple[int, int] = (400, 400),
    show: bool = True,
) -> Any:
    view = pg.ImageView(view=pg.PlotItem()) if plot else pg.ImageView()
    qtbot.addWidget(view)
    if plot:
        # else the tick labels, so the font, decide how wide the image area is
        view.getView().getAxis("left").setWidth(50)
    view.resize(*size)
    if show:
        view.show()
        pe()
    return view


# ---------------------------------------------------------------- gestures


@pytest.mark.parametrize("at", [(0.5, 0.5), (0.03, 0.03)])
@pytest.mark.parametrize("size", [(400, 400), (465, 600)])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("plot", [False, True])
def test_zoom_out_stops_near_a_quarter_of_the_fit(
    qtbot: Any, plot: bool, shape: tuple[int, int], size: tuple[int, int], at: Any
) -> None:
    view = make_view(qtbot, plot, size)
    set_image(view, np.zeros(shape), autoRange=True)
    pe()
    fit = spans(view)
    assert covers(view, *shape), fit
    zoom_out(view, at=at)
    assert in_band(ratio(view, fit)), ratio(view, fit)
    assert visible(view, *shape)
    view.autoRange()
    pe()
    assert spans(view) == pytest.approx(fit, rel=0.02)


def test_long_image_after_short_covers(qtbot: Any) -> None:
    view = make_view(qtbot)
    set_image(view, np.zeros((50, 50)), autoRange=True)
    pe()
    zoom_out(view)
    set_image(view, np.zeros((500, 500)), autoRange=True)
    pe()
    assert covers(view, 500, 500), spans(view)


def test_view_shown_after_install_still_covers(qtbot: Any) -> None:
    view = make_view(qtbot, show=False)
    set_image(view, np.zeros((30, 600)), autoRange=True)
    view.show()
    pe()
    assert covers(view, 30, 600), spans(view)


def test_three_pane_splitter_view_all(qtbot: Any) -> None:
    splitter = QtWidgets.QSplitter()
    qtbot.addWidget(splitter)
    view = pg.ImageView(view=pg.PlotItem())
    view.ui.histogram.hide()
    view.ui.roiBtn.hide()
    view.ui.menuBtn.hide()
    splitter.addWidget(view)
    splitter.addWidget(QtWidgets.QWidget())
    splitter.addWidget(QtWidgets.QWidget())
    splitter.resize(1220, 820)
    splitter.setSizes([198, 496, 496])
    splitter.show()
    pe()
    set_image(view, np.zeros((30, 600)))
    pe()
    assert covers(view, 30, 600), spans(view)
    view.autoRange()
    pe()
    fit = spans(view)
    zoom_out(view)
    assert in_band(ratio(view, fit)), ratio(view, fit)
    splitter.setSizes([496, 198, 496])
    pe()
    view.autoRange()
    pe()
    assert covers(view, 30, 600), spans(view)


def test_overlay_does_not_crop_view_all(qtbot: Any) -> None:
    view = make_view(qtbot)
    vbof(view).addItem(pg.ScatterPlotItem([550], [50]))
    set_image(view, np.zeros((100, 100)))
    view.autoRange()
    pe()
    fit = spans(view)
    assert fit[0] >= 550, fit
    zoom_out(view)
    assert in_band(ratio(view, fit)), ratio(view, fit)


@pytest.mark.parametrize("shape", [(5, 60, 80), (60, 80, 3)])
def test_stack_and_colour_arrays_fit_and_clamp(
    qtbot: Any, shape: tuple[int, ...]
) -> None:
    view = make_view(qtbot)
    set_image(view, np.zeros((10, 10)))
    pe()
    set_image(view, np.zeros(shape))
    pe()
    assert covers(view, 60, 80), spans(view)
    fit = spans(view)
    zoom_out(view)
    assert in_band(ratio(view, fit)), ratio(view, fit)


def test_off_centre_zoom_out_keeps_the_image_visible(qtbot: Any) -> None:
    view = make_view(qtbot)
    set_image(view, np.zeros((100, 100)), autoRange=True)
    pe()
    fit = spans(view)
    zoom_out(view, 40, at=(0.03, 0.03))
    assert visible(view, 100, 100), vbof(view).viewRange()
    assert in_band(ratio(view, fit)), ratio(view, fit)


@pytest.mark.parametrize("plot", [False, True])
def test_right_drag_zoom_out_is_clamped_and_keeps_the_image_visible(
    qtbot: Any, no_rate_limit: None, plot: bool
) -> None:
    view = make_view(qtbot, plot)
    set_image(view, np.zeros((100, 100)), autoRange=True)
    pe()
    fit = spans(view)
    rec = spy(view)
    drag(view, Qt.MouseButton.RightButton, (200, 100), (200, 340), steps=60)
    assert any(f > 1 for f in rec), rec[:5]  # input actually delivered
    assert in_band(ratio(view, fit)), ratio(view, fit)
    assert visible(view, 100, 100)


def test_pan_from_an_oversized_range_is_not_rescaled(
    qtbot: Any, no_rate_limit: None
) -> None:
    view = make_view(qtbot)
    set_image(view, np.zeros((100, 100)), autoRange=True)
    pe()
    vb = vbof(view)
    vb.setRange(xRange=(-5000.333, 5000.21), yRange=(-8000.2, 8000.99), padding=0)
    pe()
    r0 = vb.viewRange()
    s0 = spans(view)
    drag(view, Qt.MouseButton.LeftButton, (150, 150), (210, 185), steps=5)
    assert vb.viewRange()[0][0] != r0[0][0]
    assert spans(view) == pytest.approx(s0, abs=1e-6)
    before = vb.viewRange()
    rec = spy(view)
    zoom_out(view, 1, at=(0.1, 0.1))
    assert rec and rec[0] > 1, rec
    assert np.allclose(vb.viewRange(), before, rtol=0, atol=1e-9)


# ---------------------------------------------------------- direct scaleBy


def caps(view: Any) -> tuple[float, float]:
    vb = vbof(view)
    (x0, x1), (y0, y1) = vb.childrenBounds()
    w, h = x1 - x0, y1 - y0
    a = vb.width() / vb.height()
    return max(w, h * a) / MIN_ZOOM, max(h, w / a) / MIN_ZOOM


def set_spans(views: list[Any], mult: float) -> None:
    """``setRange`` every view to ``mult`` x cap about the first view's centre."""
    cap_x, cap_y = caps(views[0])
    (x0, x1), (y0, y1) = vbof(views[0]).viewRange()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = mult * cap_x / 2, mult * cap_y / 2
    for v in views:
        vbof(v).setRange(
            xRange=(cx - hx, cx + hx), yRange=(cy - hy, cy + hy), padding=0
        )
    pe()


def twins(qtbot: Any) -> tuple[Any, Any]:
    a = make_view(qtbot)
    set_image(a, np.zeros((100, 100)), autoRange=True)
    b = make_view(qtbot)
    b.setImage(np.zeros((100, 100)), autoRange=True)
    pe()
    return a, b


def _bounds(value: Any) -> Callable[..., Any]:
    return lambda *_a, **_k: value


NAN, INF = float("nan"), float("inf")
GROW = ((1.5, 1.5),)
PASS_CASES: dict[str, dict[str, Any]] = {
    "zoom_in": {"args": ((0.5, 0.5),)},
    "under_cap_effective_sy": {"args": ((0.8, 1.3),), "end": 0.975},
    "mixed_zoom_in": {"args": ((1.2, 0.5),)},
    "mixed_zoom_in_over_cap": {"args": ((1.2, 0.5),), "start": 1.5},
    "keywords": {"kwargs": {"x": 1.2, "y": 1.2}},
    "redundant_keywords": {"kwargs": {"s": (0.8, 0.8), "x": 9.0, "y": 9.0}},
    "bounds_none": {"args": GROW, "patch": "bounds", "value": [None, None]},
    "bounds_partial": {"args": GROW, "patch": "bounds", "value": [[0, None], [0, 100]]},
    "bounds_nan": {"args": GROW, "patch": "bounds", "value": [[0, NAN], [0, 100]]},
    "width_zero": {"args": GROW, "patch": "width"},
    "span_zero": {"args": GROW, "patch": "span", "value": 0.0},
    "span_nan": {"args": GROW, "patch": "span", "value": NAN},
    "span_inf": {"args": GROW, "patch": "span", "value": INF},
    "unlocked": {"args": GROW, "patch": "unlocked"},
    "ratio2": {"args": GROW, "patch": "ratio2"},
}


@pytest.mark.parametrize("case", list(PASS_CASES))
def test_scale_by_passes_through_or_clips(qtbot: Any, case: str) -> None:
    spec = PASS_CASES[case]
    a, b = twins(qtbot)
    va, vb_ = vbof(a), vbof(b)
    real_range = va.viewRange  # bound method saved before any patching
    cap_x, _ = caps(a)
    set_spans([a, b], spec.get("start", 0.75))
    patch = spec.get("patch")
    if patch == "bounds":
        va.childrenBounds = _bounds(spec["value"])
    elif patch == "width":
        va.width = lambda: 0
    elif patch == "span":
        (x0, _x1), y_rng = real_range()
        bad = x0 + spec["value"] if math.isfinite(spec["value"]) else spec["value"]
        va.viewRange = lambda: [[x0, bad], list(y_rng)]
    elif patch == "unlocked":
        va.setAspectLocked(False)
        vb_.setAspectLocked(False)
    elif patch == "ratio2":
        va.setAspectLocked(True, ratio=2)
        vb_.setAspectLocked(True, ratio=2)
        pe()
        assert np.allclose(real_range(), vb_.viewRange(), rtol=0, atol=1e-9)
    x_before = np.diff(real_range()[0])[0]
    for vb in (va, vb_):
        vb.scaleBy(*spec.get("args", ()), **spec.get("kwargs", {}))
    pe()
    assert np.allclose(real_range(), vb_.viewRange(), rtol=0, atol=1e-9), (
        real_range(),
        vb_.viewRange(),
    )
    x_after = np.diff(real_range()[0])[0]
    if patch is not None:
        assert x_after > x_before  # the guard let the call through unclipped
    if "end" in spec:
        assert x_after / cap_x == pytest.approx(spec["end"], rel=1e-9)


def test_scale_by_passes_through_or_clips_clip(qtbot: Any) -> None:
    view = make_view(qtbot)
    set_image(view, np.zeros((100, 100)), autoRange=True)
    pe()
    cap_x, cap_y = caps(view)
    set_spans([view], 0.75)
    x_before = spans(view)[0]
    vbof(view).scaleBy((1.5, 1.5))
    pe()
    x_after, y_after = spans(view)
    assert max(x_after / cap_x, y_after / cap_y) == pytest.approx(1.0, rel=1e-9)
    assert x_after > x_before


def _off_centre(view: Any) -> QtCore.QPointF:
    (x0, x1), (y0, y1) = vbof(view).viewRange()
    return QtCore.QPointF(x0 + 0.2 * (x1 - x0), y0 + 0.7 * (y1 - y0))


def _fraction(view: Any, p: QtCore.QPointF) -> tuple[float, float]:
    (x0, x1), (y0, y1) = vbof(view).viewRange()
    return ((p.x() - x0) / (x1 - x0), (p.y() - y0) / (y1 - y0))


def test_clipped_zoom_out_keeps_the_anchor_point(qtbot: Any) -> None:
    view = make_view(qtbot)  # plain ImageView: no axes relayout mid-gesture
    set_image(view, np.zeros((100, 100)), autoRange=True)
    pe()
    cap_x, cap_y = caps(view)
    set_spans([view], 0.75)
    anchor = _off_centre(view)
    before = _fraction(view, anchor)
    vbof(view).scaleBy((1.5, 1.5), center=anchor)
    pe()
    x_after, y_after = spans(view)
    assert max(x_after / cap_x, y_after / cap_y) == pytest.approx(1.0, rel=1e-9)
    assert np.allclose(_fraction(view, anchor), before, rtol=0, atol=1e-9)


def test_clipped_zoom_out_forwards_the_center(qtbot: Any) -> None:
    view = make_view(qtbot)
    vb = vbof(view)
    real = vb.scaleBy
    calls: list[tuple[Any, Any, Any, Any]] = []

    def stub(s: Any = None, center: Any = None, x: Any = None, y: Any = None) -> Any:
        calls.append((s, center, x, y))
        return real(s, center, x, y)

    vb.scaleBy = stub  # before set_image: the installer wraps it as the original
    set_image(view, np.zeros((100, 100)), autoRange=True)
    pe()
    set_spans([view], 0.75)
    anchor = _off_centre(view)
    calls.clear()
    vb.scaleBy((1.5, 1.5), center=anchor)
    assert len(calls) == 1, calls
    _s, center, x, _y = calls[0]
    assert x == pytest.approx(1 / 0.75, rel=1e-9)  # the call was clipped
    assert center is anchor


@pytest.mark.parametrize("pair", [(1.5, None), (None, 1.5)])
def test_scale_by_passes_through_or_clips_masked_clip(
    qtbot: Any, pair: tuple[Any, Any]
) -> None:
    view = make_view(qtbot)
    vb = vbof(view)
    real = vb.scaleBy
    calls: list[tuple[Any, Any, Any, Any]] = []

    def stub(s: Any = None, center: Any = None, x: Any = None, y: Any = None) -> Any:
        calls.append((s, center, x, y))
        return real(s, center, x, y)

    vb.scaleBy = stub  # before set_image: the installer wraps it as the original
    set_image(view, np.zeros((100, 100)), autoRange=True)
    pe()
    cap_x, cap_y = caps(view)
    set_spans([view], 0.75)
    calls.clear()
    vb.scaleBy(pair)
    pe()
    assert len(calls) == 1, calls
    s, _center, x, y = calls[0]
    assert s is None
    room = 1 / 0.75
    if pair[0] is not None:
        assert x == pytest.approx(room, rel=1e-9) and y is None
    else:
        assert y == pytest.approx(room, rel=1e-9) and x is None
    x_after, y_after = spans(view)
    assert max(x_after / cap_x, y_after / cap_y) == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("mult", [1.0, 1.5])
def test_scale_by_passes_through_or_clips_drop(qtbot: Any, mult: float) -> None:
    view = make_view(qtbot)
    set_image(view, np.zeros((100, 100)), autoRange=True)
    pe()
    set_spans([view], mult)
    before = vbof(view).viewRange()
    vbof(view).scaleBy((1.5, 1.5))
    pe()
    assert np.allclose(vbof(view).viewRange(), before, rtol=0, atol=1e-9)


# ---------------------------------------------------------- misc behaviour


def test_clamp_is_reevaluated_after_resize(qtbot: Any) -> None:
    view = make_view(qtbot)
    set_image(view, np.zeros((100, 100)), autoRange=True)
    pe()
    view.resize(800, 400)
    pe()
    zoom_out(view)
    s = spans(view)
    # The end span must sit at the cap of the CURRENT viewport, not an old one.
    cap_x, cap_y = caps(view)
    assert max(s[0] / cap_x, s[1] / cap_y) == pytest.approx(1.0, rel=1e-6), (
        s,
        (cap_x, cap_y),
    )
    view.autoRange()
    pe()
    fit = spans(view)
    assert in_band((s[0] / fit[0], s[1] / fit[1])), (s, fit)


def test_no_setlimits_and_single_hook(qtbot: Any) -> None:
    view = make_view(qtbot)
    vb = vbof(view)
    limit_calls: list[Any] = []
    vb.setLimits = lambda *a, **k: limit_calls.append((a, k))
    hooks = []
    for shape in [(10, 10), (30, 60), (5, 5)]:
        set_image(view, np.zeros(shape))
        hooks.append(vb.scaleBy)
        assert vb._xpcs_zoom_floor is True
    stub = type("Stub", (), {})()
    stub.getView = lambda: vb
    stub.setImage = lambda *_a, **_k: None
    set_image(stub, np.zeros((3, 3)))
    hooks.append(vb.scaleBy)
    assert limit_calls == []
    assert all(h is hooks[0] for h in hooks)
    assert getattr(hooks[0], "__func__", None) is not type(vb).scaleBy


def test_degenerate_inputs_and_errors(qtbot: Any) -> None:
    view = make_view(qtbot)
    with pytest.raises(Exception, match="dimensions"):
        set_image(view, np.zeros(5))
    # No assertion by design: pytest-qt fails the test on any exception raised
    # inside a Qt event handler, so surviving these wheel events is the check.
    set_image(view, np.zeros((0, 5)))
    pe()
    zoom_out(view, 3)


def test_kwargs_reach_set_image(qtbot: Any) -> None:
    view = make_view(qtbot)
    set_image(view, np.random.default_rng(0).random((10, 10)), levels=(0.0, 1.0))
    assert view.getLevels() == pytest.approx((0.0, 1.0))


@pytest.mark.parametrize("name", ["childrenBounds", "viewRange"])
def test_type_error_from_a_view_query_is_not_swallowed(qtbot: Any, name: str) -> None:
    view = make_view(qtbot)
    set_image(view, np.zeros((100, 100)), autoRange=True)
    pe()
    vb = vbof(view)

    def boom(*_a: Any, **_k: Any) -> Any:
        raise TypeError("from the query itself")

    setattr(vb, name, boom)
    with pytest.raises(TypeError, match="from the query itself"):
        vb.scaleBy((1.5, 1.5))


def test_set_image_calls_set_image_once_with_kwargs() -> None:
    calls: list[tuple[Any, dict[str, Any]]] = []
    vb = type("Stub", (), {"scaleBy": lambda self, *a, **k: None})()
    stub = type("StubView", (), {})()
    stub.getView = lambda: vb
    stub.setImage = lambda img, **kw: calls.append((img, kw))
    img = np.zeros((3, 3))
    set_image(stub, img, autoRange=False, levels=(0.0, 1.0))
    assert len(calls) == 1
    assert calls[0][0] is img
    assert calls[0][1] == {"autoRange": False, "levels": (0.0, 1.0)}
    set_image(stub, img)
    assert len(calls) == 2
    assert calls[1][1] == {}


def test_works_with_clear_on_image_view_dev(qtbot: Any) -> None:
    from xpcsviewer.plothandler.pyqtgraph_handler import ImageViewDev

    view = ImageViewDev()
    qtbot.addWidget(view)
    view.resize(400, 400)
    view.show()
    pe()
    set_image(view, np.zeros((10, 10)), autoRange=True)
    pe()
    view.clear()
    set_image(view, np.zeros((300, 500)), autoRange=True)
    pe()
    assert covers(view, 300, 500), spans(view)


# ---------------------------------------- SAXS-2D: zoom-in limit and pan bound


@pytest.fixture
def image_view_100x50(qtbot):
    """A 100-wide, 50-tall image (row-major: shape is (rows, columns)) in a shown ImageView, bounded pan on."""
    view = make_view(qtbot)
    set_image(view, np.zeros((50, 100)), autoRange=True, bounded_pan=True)
    pe()
    return view


def _wheel(view, notches):
    """Send ``abs(notches)`` wheel steps at the view centre: positive zooms in, negative zooms out (as ``zoom_out`` does)."""
    vp = view.ui.graphicsView.viewport()
    p = QtCore.QPointF(vp.width() / 2, vp.height() / 2)
    gp = QtCore.QPointF(vp.mapToGlobal(p.toPoint()))
    step = QtCore.QPoint(0, 120 if notches > 0 else -120)
    for _ in range(abs(notches)):
        ev = QtGui.QWheelEvent(
            p,
            gp,
            QtCore.QPoint(0, 0),
            step,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QtWidgets.QApplication.sendEvent(vp, ev)
        pe()


def _view_shows_whole_image(view):
    (x0, x1), (y0, y1) = vbof(view).viewRange()
    return x0 <= 1e-6 and y0 <= 1e-6 and x1 >= 100 - 1e-6 and y1 >= 50 - 1e-6


def test_narrow_view_stays_inside_image():
    assert clip_pan(((0, 100), (0, 100)), ((90, 100), (0, 10)), 50, 0) == (0, 0)


def test_wide_view_keeps_image_inside():
    assert clip_pan(((0, 10), (0, 10)), ((-5, 15), (-5, 15)), -20, 0) == (-5, 0)


def test_mixed_axes_pan_rule():
    dx, dy = clip_pan(((0, 10), (0, 100)), ((-5, 15), (0, 20)), 30, -30)
    assert (dx, dy) == (5, 0)


def test_pan_from_outside_never_moves_further_out():
    img = ((0, 100), (0, 100))
    assert clip_pan(img, ((-20, -10), (0, 10)), -5, 0) == (0, 0)  # away: refused
    assert clip_pan(img, ((-20, -10), (0, 10)), 5, 0) == (5, 0)  # toward: allowed


def test_zoom_in_stops_at_four_pixels(image_view_100x50, qtbot):
    _wheel(image_view_100x50, notches=+60)
    (x0, x1), (y0, y1) = image_view_100x50.getView().viewRange()
    assert min(x1 - x0, y1 - y0) == pytest.approx(4, rel=1e-6)


def test_zoom_in_floor_counts_image_pixels_under_a_transform(image_view_100x50, qtbot):
    image_view_100x50.getImageItem().setTransform(QtGui.QTransform.fromScale(0.5, 0.5))
    _wheel(image_view_100x50, notches=+60)  # one image pixel is now 0.5 view units
    (x0, x1), (y0, y1) = image_view_100x50.getView().viewRange()
    assert min(x1 - x0, y1 - y0) == pytest.approx(4 * 0.5, rel=1e-6)


def test_displaced_overlay_does_not_widen_the_pan_bound(image_view_100x50, qtbot):
    iv = image_view_100x50
    iv.getView().addItem(
        pg.ROI((5000, 5000), (10, 10))
    )  # inflates childrenBounds, not the image
    vb = vbof(iv)
    vb.setRange(xRange=(40, 60), yRange=(10, 20), padding=0)
    vb.translateBy(x=1e6, y=0)
    (x0, x1), _ = vb.viewRange()
    assert x1 <= 100 + 1e-6 or (x1 - x0) > 100  # inside the image unless wider than it


def test_auto_range_is_not_clamped(image_view_100x50):
    image_view_100x50.getView().autoRange()
    assert _view_shows_whole_image(image_view_100x50)


def test_typed_range_is_not_clamped(image_view_100x50):
    vb = vbof(image_view_100x50)
    vb.setRange(xRange=(-500, -400), yRange=(0, 10), padding=0)
    assert vb.viewRange()[0][0] == pytest.approx(-500, abs=1.0)


@pytest.mark.usefixtures("no_rate_limit")
def test_drag_keeps_the_image_in_view(image_view_100x50):
    vb = vbof(image_view_100x50)
    for button in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
        vb.autoRange()
        pe()
        drag(image_view_100x50, button, (200, 200), (5, 200), steps=20)
        (x0, x1), (y0, y1) = vb.viewRange()
        assert x0 <= 1e-6 and x1 >= 100 - 1e-6 and y0 <= 1e-6 and y1 >= 50 - 1e-6


def test_other_views_keep_free_zoom_in_and_pan(qtbot):
    view = make_view(qtbot)
    set_image(view, np.zeros((50, 100)), autoRange=True)
    pe()
    vbof(view).translateBy(x=1e6, y=0)
    assert vbof(view).viewRange()[0][0] > 1e5
    view.autoRange()
    _wheel(view, notches=+60)
    assert min(spans(view)) < 1


def test_zoom_in_floor_on_a_rotated_rectangular_image(image_view_100x50):
    # as SAXS-2D shows a detector image turned by 90 degrees
    turned = QtGui.QTransform(0, 1, -1, 0, 50, 0)
    set_image(
        image_view_100x50, np.zeros((50, 100)), transform=turned, bounded_pan=True
    )
    pe()
    _wheel(image_view_100x50, notches=+60)
    assert min(spans(image_view_100x50)) == pytest.approx(4, rel=1e-6)


def test_set_image_without_bounded_pan_lifts_the_limits(image_view_100x50):
    set_image(image_view_100x50, np.zeros((50, 100)), autoRange=True)
    pe()
    vbof(image_view_100x50).translateBy(x=1e6, y=0)
    assert vbof(image_view_100x50).viewRange()[0][0] > 1e5


def test_non_finite_image_position_gives_no_bounds(image_view_100x50):
    item = image_view_100x50.getImageItem()
    item.mapRectToParent = lambda rect: QtCore.QRectF(math.inf, 0, 100, 50)
    assert _image_geometry(item) is None
