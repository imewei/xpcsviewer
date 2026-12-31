"""The g2 tab's plot request holds only what the plot uses."""

import types

import numpy as np
import pytest

from tests.unit.gui.helpers import _tab_index
from tests.unit.test_review_r3_average import _write_nexus
from xpcsviewer.module import g2mod
from xpcsviewer.plothandler.pyqtgraph_handler import PlotWidgetDev
from xpcsviewer.threading.async_kernel import AsyncViewerKernel
from xpcsviewer.threading.plot_workers import G2PlotWorker


@pytest.fixture
def viewer_one_file(open_folder, tmp_path):
    """The real viewer with one loadable multi-tau target, a.hdf."""
    _write_nexus(tmp_path / "a.hdf")
    viewer = open_folder(tmp_path, ["a.hdf"])
    # the viewer is shared by the module: put back the .ui defaults that a drawn plot or init_g2 overwrites
    viewer.g2_tmin.setText("1e-06")
    viewer.g2_tmax.setText("100")
    viewer.g2_bmin.setValue(1e-5)
    viewer.g2_bmax.setValue(100.0)
    return viewer


@pytest.fixture
def plot_widget_dev(qtbot):
    widget = PlotWidgetDev()  # not a stock GraphicsLayoutWidget: pg_plot and pg_plot_from_data call adjust_canvas_size
    qtbot.addWidget(widget)
    widget.resize(800, 600)
    return widget


@pytest.fixture
def g2_result(viewer_one_file):
    """``(qd_per_file, tel)`` as ``vk.plot_g2`` returns it (``viewer_kernel.py:760``)."""
    q, tel, *_ = g2mod.get_data(viewer_one_file.vk.get_xf_list(filter_atype="Multitau"))
    return q, tel


@pytest.fixture
def async_calls(viewer_one_file, monkeypatch):
    """The viewer plots through a real ``AsyncViewerKernel`` whose ``plot_g2_async`` only records ``(operation_id, request)``."""
    calls = types.SimpleNamespace(requests=[])
    kernel = AsyncViewerKernel(viewer_one_file.vk, viewer_one_file.thread_pool)
    monkeypatch.setattr(
        kernel,
        "plot_g2_async",
        lambda handler, operation_id, **request: calls.requests.append(
            (operation_id, request)
        ),
    )
    monkeypatch.setattr(viewer_one_file, "async_vk", kernel)
    return calls


def _finish_async(viewer, calls):
    """Deliver the last recorded request as the worker would: its own ``do_work``, then ``on_async_plot_ready``."""
    operation_id, request = calls.requests[-1]
    result = G2PlotWorker(viewer.vk, viewer.mp_g2, request).do_work()
    viewer.on_async_plot_ready(operation_id, result)


def test_t_range_absent_under_t_auto(shared_viewer):
    shared_viewer.g2_tauto.setChecked(True)
    assert shared_viewer.plot_g2(dryrun=True)["t_range"] is None
    shared_viewer.g2_tauto.setChecked(False)
    assert shared_viewer.plot_g2(dryrun=True)["t_range"] is not None


def test_q_range_absent_under_q_auto(shared_viewer):
    shared_viewer.g2_qauto.setChecked(True)
    assert shared_viewer.plot_g2(dryrun=True)["q_range"] is None


def test_fit_keys_absent_on_g2_tab(shared_viewer):
    kw = shared_viewer.plot_g2(dryrun=True)
    assert not {"bounds", "fit_flag", "fit_func", "curves"} & kw.keys()


def test_fit_tab_keeps_its_keys(shared_viewer):
    kw = shared_viewer.plot_g2_fitting(dryrun=True)  # default fit flags are set
    assert {"bounds", "fit_flag", "fit_func"} <= kw.keys()


def test_init_g2_does_not_change_the_request(viewer_one_file, g2_result):
    viewer_one_file.g2_qauto.setChecked(True)
    viewer_one_file.g2_tauto.setChecked(True)
    before = viewer_one_file.plot_g2(dryrun=True)
    viewer_one_file.init_g2(*g2_result)  # writes the t and q boxes
    assert viewer_one_file.plot_g2(dryrun=True) == before


def test_second_update_after_a_draw_is_skipped(viewer_one_file, async_calls):
    v = viewer_one_file
    v.g2_qauto.setChecked(True)
    v.g2_tauto.setChecked(True)
    v.tabWidget.setCurrentIndex(_tab_index("g2"))  # the tab switch plots once
    assert len(async_calls.requests) == 1
    _finish_async(v, async_calls)  # apply_g2_result initialises the fit bounds
    v.update_plot()
    assert len(async_calls.requests) == 1


def test_sync_plot_g2_passes_the_trimmed_request(viewer_one_file, monkeypatch):
    seen = {}

    def fake(handler, **kw):
        seen.update(kw)
        return [[0.1]], [np.array([1.0])]

    monkeypatch.setattr(viewer_one_file.vk, "plot_g2", fake)
    viewer_one_file.plot_g2()  # dryrun=False, the synchronous path
    assert seen and not {"bounds", "fit_flag", "fit_func"} & seen.keys()


def test_kernel_renders_the_trimmed_request(viewer_one_file, plot_widget_dev):
    q, tel = viewer_one_file.vk.plot_g2(
        plot_widget_dev, None, None, (0.9, 1.5), rows=[0], num_col=1, show_fit=False
    )  # no bounds / fit_flag / fit_func
    assert q is not None and len(plot_widget_dev.ci.items) >= 1


def test_worker_and_apply_accept_the_trimmed_request(
    viewer_one_file, plot_widget_dev, monkeypatch
):
    request = {
        "rows": [0],
        "q_range": None,
        "t_range": None,
        "q_auto": True,
        "t_auto": True,
        "y_range": (0.9, 1.5),
        "y_auto": True,
        "plot_type": "multiple",
        "num_col": 1,
    }
    result = G2PlotWorker(viewer_one_file.vk, plot_widget_dev, request).do_work()
    assert result["g2"] and result["plot_params"]["rows"] == [0]
    monkeypatch.setattr(viewer_one_file, "mp_g2", plot_widget_dev)
    viewer_one_file.apply_g2_result(result)
    assert len(plot_widget_dev.ci.items) >= 1
