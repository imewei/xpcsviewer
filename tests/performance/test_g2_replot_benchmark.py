"""How long a g2 replot takes: 28 files x 27 Q bins x 60 delays, offscreen."""

import statistics
import time

import numpy as np
import pytest
from pyqtgraph.Qt import QtWidgets

from xpcsviewer.module import g2mod
from xpcsviewer.plothandler.pyqtgraph_handler import PlotWidgetDev


def _inputs():
    rng = np.random.default_rng(20261208)
    tel = np.logspace(-3, 2, 60)
    tau = np.logspace(-2, 1, 27)
    g2 = [
        1
        + 0.3 * np.exp(-2 * tel[:, None] / tau[None, :])
        + rng.normal(0, 0.005, (60, 27))
        for _ in range(28)
    ]
    q = [np.linspace(0.005, 0.05, 27) for _ in range(28)]
    return dict(
        q=q,
        tel=[tel] * 28,
        g2=g2,
        g2_err=[np.full((60, 27), 0.005)] * 28,
        labels=[[f"q={v:.4f}" for v in qi] for qi in q],
        num_figs=g2mod.compute_geometry(g2, "multiple")[0],
        plot_type="multiple",
        num_col=4,
        rows=list(range(28)),
        y_auto=True,
        t_auto=True,
    )


@pytest.mark.performance
def test_g2_replot_benchmark(qtbot, record_property):
    w = PlotWidgetDev()
    qtbot.addWidget(w)
    w.resize(1200, 900)
    w.show()
    kw = _inputs()
    g2mod.pg_plot_from_data(w, **kw)  # untimed smoke render
    assert (
        len(w.ci.items) == 27
    )  # one panel per Q bin, so the timing measures a real plot
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        g2mod.pg_plot_from_data(w, **kw)
        QtWidgets.QApplication.processEvents()  # layout is part of what the user waits for
        times.append(time.perf_counter() - t0)
    record_property("median_s", statistics.median(times))
