"""Wiring tests: SAXS 2D and q-map displays go through ``set_image``."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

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

    def __init__(self, image: np.ndarray | None = None) -> None:
        self.image = image
        self.direct_set_image: list[Any] = []
        self.range_calls: list[Any] = []
        self.levels: list[Any] = []
        self.rois: list[Any] = []
        self.colormaps: list[Any] = []
        self.view = SimpleNamespace(
            viewRange=lambda: [[0, 1], [0, 1]],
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


@pytest.fixture
def recorder(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple[Any, Any, dict[str, Any]]]
) -> None:
    def fake(view: Any, img: Any, **kwargs: Any) -> None:
        calls.append((view, img, kwargs))

    for mod in ("xpcsviewer.module.saxs2d", "xpcsviewer.xpcs_viewer"):
        monkeypatch.setattr(f"{mod}.set_image", fake)
    monkeypatch.setattr("xpcsviewer.viewer_kernel.set_image", fake)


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
    assert kwargs == {"autoLevels": autolevel, "autoRange": True}
    assert fake.direct_set_image == []
    assert fake.range_calls == []  # autoRange covers it; nothing to restore
    assert fake.levels == []
    assert [r["sl_type"] for r in fake.rois] == ["Center"]


@pytest.mark.usefixtures("recorder")
def test_saxs2d_same_shape_passes_autorange_false_and_restores_range(
    calls: list[Any],
) -> None:
    fake = FakeView(image=np.zeros((6, 10)))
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
    assert kwargs["autoLevels"] is False
    assert fake.range_calls == [{"xRange": [0, 1], "yRange": [0, 1], "padding": 0}]
    assert fake.levels == [(1, 2)]


def test_apply_saxs_2d_result_uses_set_image(recorder: None, calls: list[Any]) -> None:
    stub = SimpleNamespace(pg_saxs=FakeView())
    result = {"image_data": np.zeros((6, 10)), "levels": (0.0, 1.0)}
    XpcsViewer.apply_saxs_2d_result(stub, result)
    assert len(calls) == 1
    view, img, kwargs = calls[0]
    assert view is stub.pg_saxs
    assert img.shape == (6, 10)
    assert kwargs == {"levels": (0.0, 1.0)}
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
