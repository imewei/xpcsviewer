"""Wiring tests: SAXS 2D and q-map displays go through ``set_image``."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtWidgets

from xpcsviewer.module import saxs2d
from xpcsviewer.viewer_kernel import ViewerKernel
from xpcsviewer.xpcs_viewer import XpcsViewer


@pytest.fixture(autouse=True, scope="module")
def row_major() -> Iterator[None]:
    old = pg.getConfigOption("imageAxisOrder")
    pg.setConfigOptions(imageAxisOrder="row-major")
    yield
    pg.setConfigOptions(imageAxisOrder=old)


def pe() -> None:
    for _ in range(3):
        QtWidgets.QApplication.processEvents()


class FakeView:
    """Stand-in image view: any direct ``setImage`` call is recorded."""

    def __init__(
        self,
        image: np.ndarray | None = None,
        view_range: list[list[float]] | None = None,
    ) -> None:
        self.image = image
        self.direct_set_image: list[Any] = []
        self.range_calls: list[Any] = []
        self.levels: list[Any] = []
        self.rois: list[Any] = []
        self.colormaps: list[Any] = []
        self.view = SimpleNamespace(
            viewRange=lambda: view_range or [[0, 1], [0, 1]],
            setRange=lambda **kw: self.range_calls.append(kw),
        )

    def setImage(self, *args: Any, **kwargs: Any) -> None:
        self.direct_set_image.append((args, kwargs))

    def set_colormap(self, cmap: Any) -> None:
        self.colormaps.append(cmap)

    def setColorMap(self, cmap: Any) -> None:
        self.colormaps.append(cmap)

    def setLevels(self, lo: float, hi: float) -> None:
        self.levels.append((lo, hi))

    def add_roi(self, **kwargs: Any) -> None:
        self.rois.append(kwargs)


@pytest.fixture
def calls() -> list[tuple[Any, Any, dict[str, Any]]]:
    return []


# Every module that imports ``set_image`` by name; patched in one place.
_SET_IMAGE_SITES = (
    "xpcsviewer.module.saxs2d",
    "xpcsviewer.module.twotime",
    "xpcsviewer.xpcs_viewer",
    "xpcsviewer.viewer_kernel",
)


def _patch_set_image(monkeypatch: pytest.MonkeyPatch, fake: Any) -> None:
    for mod in _SET_IMAGE_SITES:
        monkeypatch.setattr(f"{mod}.set_image", fake)


@pytest.fixture
def recorder(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple[Any, Any, dict[str, Any]]]
) -> None:
    def fake(view: Any, img: Any, **kwargs: Any) -> None:
        calls.append((view, img, kwargs))

    _patch_set_image(monkeypatch, fake)


@pytest.mark.usefixtures("recorder")
@pytest.mark.parametrize("autolevel", [False, True])
def test_saxs2d_plot_uses_set_image(calls: list[Any], autolevel: bool) -> None:
    fake = FakeView(image=None)
    xfile = SimpleNamespace(
        bcx=3.0,
        bcy=4.0,
        saxs_2d=np.ones((6, 10)),
        saxs_2d_log=np.zeros((6, 10)),
        label="f",
    )
    saxs2d.plot(xfile, pg_hdl=fake, autolevel=autolevel, autorange=False)
    assert len(calls) == 1
    view, img, kwargs = calls[0]
    assert view is fake
    assert img.shape == (6, 10)
    assert kwargs == {
        "autoLevels": autolevel,
        "autoRange": True,
        "bounded_pan": True,
    }
    assert fake.direct_set_image == []
    assert fake.range_calls == []  # autoRange covers it; nothing to restore
    assert fake.levels == []
    assert [r["sl_type"] for r in fake.rois] == ["Center"]


@pytest.mark.usefixtures("recorder")
def test_saxs2d_same_shape_passes_autorange_false_and_restores_range(
    calls: list[Any],
) -> None:
    saved_range = [[2.5, 7.25], [1.5, 4.75]]  # test-specific, not a default
    fake = FakeView(image=np.zeros((6, 10)), view_range=saved_range)
    xfile = SimpleNamespace(
        bcx=3.0,
        bcy=4.0,
        saxs_2d=np.ones((6, 10)),
        saxs_2d_log=np.zeros((6, 10)),
        label="f",
    )
    saxs2d.plot(xfile, pg_hdl=fake, autolevel=False, autorange=False, vmin=1, vmax=2)
    assert len(calls) == 1
    view, _, kwargs = calls[0]
    assert view is fake
    assert kwargs["autoRange"] is False
    assert kwargs["bounded_pan"] is True
    assert kwargs["autoLevels"] is False
    assert fake.range_calls == [
        {"xRange": [2.5, 7.25], "yRange": [1.5, 4.75], "padding": 0}
    ]
    assert fake.levels == [(1, 2)]


def test_apply_saxs_2d_result_uses_set_image(recorder: None, calls: list[Any]) -> None:
    stub = SimpleNamespace(pg_saxs=FakeView(), _sync_saxs2d_selection=lambda: None)
    result = {
        "frame": saxs2d.render_frame(_xfile((6, 10), (3.0, 4.0))),
        "display": {"vmin": 0.0, "vmax": 1.0},
    }
    XpcsViewer.apply_saxs_2d_result(stub, result)
    assert len(calls) == 1
    view, img, kwargs = calls[0]
    assert view is stub.pg_saxs
    assert img.shape == (6, 10)
    assert kwargs == {"autoLevels": False, "autoRange": True, "bounded_pan": True}
    assert stub.pg_saxs.levels == [(0.0, 1.0)]
    assert stub.pg_saxs.direct_set_image == []


def test_apply_qmap_result_uses_set_image(recorder: None, calls: list[Any]) -> None:
    stub = SimpleNamespace(pg_qmap=FakeView())
    result = {"image_data": np.zeros((6, 10)), "levels": (0.0, 1.0)}
    XpcsViewer.apply_qmap_result(stub, result)
    assert len(calls) == 1
    view, img, kwargs = calls[0]
    assert view is stub.pg_qmap
    assert img.shape == (6, 10)
    assert kwargs == {"levels": (0.0, 1.0)}
    assert stub.pg_qmap.direct_set_image == []


@pytest.mark.usefixtures("recorder")
@pytest.mark.parametrize(
    ("target", "has_levels"),
    [("scattering", True), ("dynamic_roi_map", False), ("static_roi_map", False)],
)
def test_plot_qmap_uses_set_image(
    calls: list[Any], target: str, has_levels: bool
) -> None:
    fake = FakeView()
    xf = SimpleNamespace(
        saxs_2d=np.random.default_rng(0).random((6, 10)) * 100,
        dqmap=np.ones((6, 10), dtype=int),
        sqmap=np.ones((6, 10), dtype=int),
    )
    kernel = SimpleNamespace(get_xf_list=lambda rows=None: [xf])
    ViewerKernel.plot_qmap(kernel, fake, rows=[0], target=target)
    assert len(calls) == 1
    view, img, kwargs = calls[0]
    assert view is fake
    assert img.shape == (6, 10)
    assert ("levels" in kwargs) == has_levels
    assert set(kwargs) <= {"levels"}
    assert fake.direct_set_image == []
    assert len(fake.colormaps) == 1


def _real_view() -> Any:
    from xpcsviewer.plothandler.pyqtgraph_handler import ImageViewDev

    view = ImageViewDev()
    view.resize(400, 400)
    view.show()
    pe()
    return view


def _xfile(shape: tuple[int, int], bc: tuple[float, float]) -> SimpleNamespace:
    img = np.random.default_rng(1).random(shape) + 1.0
    return SimpleNamespace(
        bcx=bc[0], bcy=bc[1], saxs_2d=img, saxs_2d_log=np.log10(img), label="f"
    )


def test_saxs2d_same_shape_redisplay_keeps_view_range(qtbot: Any) -> None:
    view = _real_view()
    qtbot.addWidget(view)
    xf = _xfile((100, 100), (50, 50))
    saxs2d.plot(xf, pg_hdl=view, cmap="viridis", autorange=True)
    pe()
    view.view.setRange(xRange=(20, 40), yRange=(30, 50), padding=0)
    pe()
    saved = view.view.viewRange()
    saxs2d.plot(xf, pg_hdl=view, cmap="viridis", autorange=False)
    pe()
    assert np.allclose(view.view.viewRange(), saved)


def test_saxs2d_real_view_covers_with_off_image_beam_centre(qtbot: Any) -> None:
    view = _real_view()
    qtbot.addWidget(view)
    saxs2d.plot(_xfile((100, 100), (550, 50)), pg_hdl=view, cmap="viridis")
    pe()
    view.view.autoRange()
    pe()
    (x0, x1), _ = view.view.viewRange()
    assert x1 - x0 >= 550
    assert x0 <= 1e-6
    assert x1 >= 550


# --- two-time C2 map and G2 map ------------------------------------------------


class _Plain:
    """Plain ``setImage`` recorder (bare ImageItem stand-in)."""

    def __init__(self) -> None:
        self.images: list[np.ndarray] = []

    def setImage(self, img: np.ndarray, *args: Any, **kwargs: Any) -> None:
        self.images.append(img)


def _twotime_xfile(c2: np.ndarray, delta_t: float) -> SimpleNamespace:
    saxs = np.ones((8, 8))
    return SimpleNamespace(
        atype=("Twotime",),
        label="tt",
        get_twotime_maps=lambda **kw: (np.ones((8, 8)), saxs, None),
        get_twotime_c2=lambda **kw: {
            "c2_mat": c2,
            "delta_t": delta_t,
            "g2_full": np.ones(5),
            "g2_partial": np.ones((2, 5)),
            "acquire_period": 0.1,
        },
    )


def test_twotime_c2_sets_scale_then_calls_set_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xpcsviewer.module import twotime

    events: list[tuple[Any, ...]] = []

    def fake_set_image(view: Any, img: Any, **kwargs: Any) -> None:
        events.append(("set_image", view, img, kwargs))

    _patch_set_image(monkeypatch, fake_set_image)
    monkeypatch.setattr(
        twotime, "plot_twotime_g2", lambda hdl, res, g2_style="semilogx": None
    )

    tt = SimpleNamespace(
        imageItem=SimpleNamespace(setScale=lambda s: events.append(("setScale", s))),
        ui=SimpleNamespace(
            histogram=SimpleNamespace(setHistogramRange=lambda **kw: None)
        ),
        setColorMap=lambda cm: None,
        setLevels=lambda **kw: None,
        setImage=lambda *a, **k: events.append(("direct",)),
    )
    saxs, dqmap = _Plain(), _Plain()
    hdl = {"saxs": saxs, "dqmap": dqmap, "tt": tt, "c2g2": object()}
    c2 = np.random.default_rng(0).random((40, 40))
    twotime.plot_twotime(_twotime_xfile(c2, 0.5), hdl)

    assert [e[0] for e in events] == ["setScale", "set_image"]
    assert events[0] == ("setScale", 0.5)
    _, view, img, kwargs = events[1]
    assert view is tt
    assert img.shape == (40, 40)
    assert kwargs == {"autoRange": True}
    assert len(saxs.images) == 1
    assert len(dqmap.images) == 1


def test_twotime_real_handler_fits_after_scale_change(
    qtbot: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xpcsviewer.module import twotime
    from xpcsviewer.plothandler.pyqtgraph_handler import ImageViewPlotItem

    monkeypatch.setattr(
        twotime, "plot_twotime_g2", lambda hdl, res, g2_style="semilogx": None
    )
    tt = ImageViewPlotItem()
    qtbot.addWidget(tt)
    tt.resize(400, 400)
    tt.show()
    pe()
    hdl = {"saxs": _Plain(), "dqmap": _Plain(), "tt": tt, "c2g2": object()}
    rng = np.random.default_rng(2)
    for n, dt in ((100, 0.1), (500, 1.0)):
        c2 = rng.random((n, n)) + 1.0
        twotime.plot_twotime(_twotime_xfile(c2, dt), hdl)
        pe()
        # no autoRange() here: the automatic fit from setImage must cover the item
        (x0, x1), (y0, y1) = tt.view.viewRange()
        span = n * dt
        assert x0 <= 1e-6
        assert y0 <= 1e-6
        assert x1 >= span - 1e-6
        assert y1 >= span - 1e-6


def test_plot_g2map_uses_set_image_on_both_views(
    recorder: None, calls: list[Any]
) -> None:
    g2 = np.random.default_rng(3).random((7, 4))
    qmap = np.arange(12).reshape(3, 4)
    xf = SimpleNamespace(
        get_offseted_g2=lambda norm: g2,
        get_cropped_qmap=lambda name: qmap,
        t_el=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        g2=g2,
        g2_err=g2 * 0.1,
    )
    kernel = SimpleNamespace(get_xf_list=lambda rows=None, filter_atype=None: [xf])
    fake_a, fake_b = FakeView(), FakeView()
    ViewerKernel.plot_g2map(
        kernel,
        g2map_hdl=fake_a,
        qmap_hdl=fake_b,
        g2_hdl=MagicMock(),
        rows=[0],
        qbin=0,
        normalization=None,
        g2map_cmap="viridis",
        g2map_scale="linear",
        qmap_cmap="tab20b",
    )
    assert [c[0] for c in calls] == [fake_a, fake_b]
    assert np.array_equal(calls[0][1], g2.T)
    assert np.array_equal(calls[1][1], qmap)
    assert fake_a.direct_set_image == []
    assert fake_b.direct_set_image == []


def test_tall_g2map_view_all_without_gesture(qtbot: Any) -> None:
    from xpcsviewer.plothandler.view_utils import set_image

    plot = pg.PlotItem(labels={"bottom": "Q-bin index", "left": "Delay index"})
    view = pg.ImageView(view=plot)
    view.ui.histogram.hide()
    view.ui.roiBtn.hide()
    view.ui.menuBtn.hide()
    qtbot.addWidget(view)
    view.resize(465, 600)
    view.show()
    pe()
    set_image(view, np.random.default_rng(4).random((600, 30)))
    pe()
    (x0, x1), (y0, y1) = view.getView().viewRange()
    assert x0 <= 1e-6
    assert x1 >= 30 - 1e-6
    assert y0 <= 1e-6
    assert y1 >= 600 - 1e-6
