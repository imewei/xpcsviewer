"""Tests for the two-time g2 style (semilogx/linear) toggle."""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtWidgets

from xpcsviewer.gui.state.session_manager import (
    AnalysisParameters,
    SessionManager,
    SessionState,
)
from xpcsviewer.module import twotime
from xpcsviewer.xpcs_viewer import XpcsViewer


def _c2_result() -> dict[str, Any]:
    return {
        "g2_full": np.linspace(1, 1.5, 10),
        "g2_partial": np.ones((3, 10)),
        "acquire_period": 0.001,
    }


class _FakePlot:
    def __init__(self) -> None:
        self.log_mode: tuple[bool, bool] | None = None
        self.calls: list[str] = []

    def setLogMode(self, x: bool = False, y: bool = False) -> None:
        self.log_mode = (x, y)

    def clear(self) -> None:
        self.calls.append("clear")

    def setLabel(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append("setLabel")

    def plot(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append("plot")

    def autoRange(self) -> None:
        self.calls.append("autoRange")


def test_default_is_semilogx() -> None:
    plot = _FakePlot()
    twotime.plot_twotime_g2({"c2g2": plot}, _c2_result())
    assert plot.log_mode == (True, False)


@pytest.mark.parametrize(
    ("style", "expected"), [("semilogx", (True, False)), ("linear", (False, False))]
)
def test_style_sets_log_mode(style: str, expected: tuple[bool, bool]) -> None:
    plot = _FakePlot()
    twotime.plot_twotime_g2({"c2g2": plot}, _c2_result(), g2_style=style)
    assert plot.log_mode == expected


@pytest.mark.parametrize("style", ["loglog", ""])
def test_invalid_style_raises(style: str) -> None:
    plot = _FakePlot()
    with pytest.raises(ValueError, match="g2_style"):
        twotime.plot_twotime_g2({"c2g2": plot}, _c2_result(), g2_style=style)
    assert plot.calls == []


def test_invalid_style_message_lists_the_styles() -> None:
    with pytest.raises(
        ValueError, match=r"g2_style must be 'semilogx' or 'linear', got 'loglog'"
    ):
        twotime.plot_twotime_g2({"c2g2": _FakePlot()}, _c2_result(), g2_style="loglog")


def test_session_default_matches_module_default() -> None:
    # session_manager keeps the literal to avoid a gui.state -> module import.
    default = AnalysisParameters().twotime_g2_style
    assert default == twotime.DEFAULT_G2_STYLE
    assert default in twotime.G2_STYLES


def _first_x(plot: pg.PlotItem) -> float:
    return float(plot.listDataItems()[0].getData()[0][0])


@pytest.mark.parametrize(("style", "x0"), [("semilogx", -3.0), ("linear", 0.001)])
def test_g2_style_changes_the_real_trace(qtbot: Any, style: str, x0: float) -> None:
    plot = pg.PlotItem()
    twotime.plot_twotime_g2({"c2g2": plot}, _c2_result(), g2_style=style)
    assert _first_x(plot) == pytest.approx(x0)


class _Plain:
    def setImage(self, *args: Any, **kwargs: Any) -> None:
        pass


def _twotime_hdl(plot: pg.PlotItem) -> dict[str, Any]:
    tt = SimpleNamespace(
        imageItem=SimpleNamespace(setScale=lambda s: None),
        ui=SimpleNamespace(
            histogram=SimpleNamespace(setHistogramRange=lambda **kw: None)
        ),
        setColorMap=lambda cm: None,
        setLevels=lambda **kw: None,
    )
    return {"saxs": _Plain(), "dqmap": _Plain(), "tt": tt, "c2g2": plot}


def _twotime_xfile() -> SimpleNamespace:
    c2 = np.random.default_rng(0).random((20, 20)) + 1.0
    return SimpleNamespace(
        atype=("Twotime",),
        label="tt",
        get_twotime_maps=lambda **kw: (np.ones((8, 8)), np.ones((8, 8)), None),
        get_twotime_c2=lambda **kw: {"c2_mat": c2, "delta_t": 0.5, **_c2_result()},
    )


@pytest.mark.parametrize(
    ("kwargs", "x0"),
    [({}, -3.0), ({"g2_style": "semilogx"}, -3.0), ({"g2_style": "linear"}, 0.001)],
)
def test_plot_twotime_forwards_g2_style(
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, str],
    x0: float,
) -> None:
    monkeypatch.setattr(twotime, "set_image", lambda *a, **k: None)
    plot = pg.PlotItem()
    twotime.plot_twotime(_twotime_xfile(), _twotime_hdl(plot), **kwargs)
    assert _first_x(plot) == pytest.approx(x0)


@pytest.mark.parametrize("saxs_size", [8, 0], ids=["full_data", "empty_saxs"])
def test_plot_twotime_rejects_style_before_any_drawing(
    monkeypatch: pytest.MonkeyPatch, saxs_size: int
) -> None:
    events: list[str] = []
    monkeypatch.setattr(twotime, "set_image", lambda *a, **k: events.append("tt"))

    class _Rec:
        def __init__(self, name: str) -> None:
            self.name = name

        def setImage(self, *args: Any, **kwargs: Any) -> None:
            events.append(self.name)

    def maps(**kw: Any) -> tuple[np.ndarray, np.ndarray, None]:
        events.append("maps")
        return np.ones((8, 8)), np.ones((saxs_size, saxs_size)), None

    xfile = SimpleNamespace(atype=("Twotime",), label="tt", get_twotime_maps=maps)
    hdl = {"saxs": _Rec("saxs"), "dqmap": _Rec("dqmap"), "tt": None, "c2g2": None}
    with pytest.raises(ValueError, match="g2_style"):
        twotime.plot_twotime(xfile, hdl, g2_style="loglog")
    assert events == []


def _host(qtbot: Any) -> tuple[SimpleNamespace, list[tuple[Any, ...]]]:
    """Minimal ``self`` for ``_init_g2_style_control``; deliberately has no
    ``vk`` attribute, as during ``XpcsViewer.__init__``."""
    container = QtWidgets.QWidget()
    qtbot.addWidget(container)
    calls: list[tuple[Any, ...]] = []

    def plot_twotime(*args: Any, **kwargs: Any) -> None:
        calls.append((args, kwargs))

    host = SimpleNamespace(
        gridLayout_2=QtWidgets.QGridLayout(container),
        plot_twotime=plot_twotime,
        _container=container,
    )
    return host, calls


def test_control_layout(qtbot: Any) -> None:
    host, _ = _host(qtbot)
    XpcsViewer._init_g2_style_control(host)
    combo = host.comboBox_g2_style
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "semilogx",
        "linear",
    ]
    assert [combo.itemText(i) for i in range(combo.count())] == list(twotime.G2_STYLES)
    assert combo.objectName() == "comboBox_twotime_g2_style"
    assert combo.currentText() == "semilogx"
    grid = host.gridLayout_2
    assert grid.itemAtPosition(2, 1).widget() is combo
    assert grid.itemAtPosition(2, 0).widget() is host.label_g2_style


def test_init_does_not_replot_while_populating(qtbot: Any) -> None:
    host, calls = _host(qtbot)
    XpcsViewer._init_g2_style_control(host)
    assert calls == []


def test_style_change_replots_without_dryrun_misfire(qtbot: Any) -> None:
    host, calls = _host(qtbot)
    XpcsViewer._init_g2_style_control(host)
    host.comboBox_g2_style.setCurrentIndex(1)
    assert calls == [((), {})]


def _viewer_stub(style: str) -> SimpleNamespace:
    def widget(**methods: Any) -> SimpleNamespace:
        return SimpleNamespace(**methods)

    return SimpleNamespace(
        comboBox_twotime_selection=widget(currentIndex=lambda: 0, count=lambda: 0),
        _current_twotime_fname=lambda: None,
        _twotime_last_fname=None,
        _twotime_qbin_memory=OrderedDict(),
        get_selected_rows=lambda: [0],
        twotime_autocrop=widget(isChecked=lambda: True),
        cb_twotime_cmap=widget(currentText=lambda: "jet"),
        c2_min=widget(value=lambda: 0.0),
        c2_max=widget(value=lambda: 1.0),
        twotime_correct_diag=widget(isChecked=lambda: False),
        checkBox_twotime_autolevel=widget(isChecked=lambda: True),
        comboBox_g2_style=widget(currentText=lambda: style),
    )


def test_plot_twotime_kwargs_include_g2_style() -> None:
    kwargs = XpcsViewer.plot_twotime(_viewer_stub("linear"), dryrun=True)
    assert kwargs["g2_style"] == "linear"


def test_apply_twotime_result_passes_style() -> None:
    received: list[str] = []

    def fake_g2(hdls: Any, c2_result: Any, g2_style: str) -> None:
        received.append(g2_style)

    stub = _viewer_stub("linear")
    stub.vk = SimpleNamespace(
        get_module=lambda name: SimpleNamespace(plot_twotime_g2=fake_g2)
    )
    stub.mp_2t_hdls = None
    XpcsViewer.apply_twotime_result(
        stub, {"c2_result": {}, "new_qbin_labels": [], "xfile": None}
    )
    assert received == ["linear"]


def test_g2_style_survives_session_save_and_load(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_file = tmp_path / "session.json"
    monkeypatch.setattr(
        "xpcsviewer.gui.state.session_manager.get_session_path", lambda: session_file
    )
    manager = SessionManager()
    state = SessionState(analysis_params=AnalysisParameters(twotime_g2_style="linear"))
    assert manager.save_session(state)
    loaded = manager.load_session()
    assert loaded is not None
    assert loaded.analysis_params.twotime_g2_style == "linear"
    # A session written before this field existed falls back to the default.
    session_file.write_text('{"version": "1.0", "analysis_params": {}}')
    legacy = manager.load_session()
    assert legacy is not None
    assert legacy.analysis_params.twotime_g2_style == "semilogx"


@pytest.mark.parametrize(("saved", "expected"), [("linear", 1), ("loglog", 0), ("", 0)])
def test_restore_session_sets_g2_style_without_replot(
    qtbot: Any, saved: str, expected: int
) -> None:
    host, plots = _host(qtbot)
    XpcsViewer._init_g2_style_control(host)
    session = SessionState(analysis_params=AnalysisParameters(twotime_g2_style=saved))
    host.session_manager = SimpleNamespace(
        load_session=lambda: session, get_warnings=lambda: []
    )
    host.setGeometry = lambda *a: None
    host.vk = None
    host.tabWidget = SimpleNamespace(count=lambda: 0)
    XpcsViewer._restore_session(host)
    assert host.comboBox_g2_style.currentIndex() == expected  # unknown: unchanged
    assert plots == []
