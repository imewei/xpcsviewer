"""G2 plot legends: every layout labels its curves; ``single`` uses the q label."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
import pytest

from xpcsviewer.module import g2mod

N_FILES = 2
N_Q = 3
FILE_LABELS = ["fileA", "fileB"]
# per-file, per-q labels; all distinct so a mix-up between axes cannot pass
Q_LABELS = [[f"q{n}@{m}" for n in range(N_Q)] for m in range(N_FILES)]
QBIN_LABELS = [f"qbin{n}" for n in range(N_Q)]
FRAME_LABELS = [10, 20]


class _Hdl(pg.GraphicsLayoutWidget):
    """Real layout widget plus the one handler method the plot functions call."""

    def adjust_canvas_size(self, num_col, num_row):
        pass


def _arrays():
    tel = np.logspace(-3, 1, 12)
    g2 = np.full((12, N_Q), 1.2)
    return tel, g2, np.full((12, N_Q), 0.01)


def _xf_list():
    tel, g2, err = _arrays()
    return [
        SimpleNamespace(
            atype=["Multitau"],
            label=FILE_LABELS[m],
            get_g2_data=lambda qrange=None, trange=None, m=m: (
                np.arange(N_Q),
                tel,
                g2,
                err,
                Q_LABELS[m],
            ),
        )
        for m in range(N_FILES)
    ]


def _xf_stability(labels=FRAME_LABELS):
    tel, g2, err = _arrays()
    return SimpleNamespace(
        atype=["Multitau"],
        g2_partial=[g2] * N_FILES,
        get_g2_stability_data=lambda qrange=None, trange=None: (
            np.arange(N_Q),
            tel,
            [g2] * N_FILES,
            [err] * N_FILES,
            QBIN_LABELS,
            labels,
        ),
    )


def _draw_pg_plot(hdl, plot_type):
    g2mod.pg_plot(
        hdl,
        _xf_list(),
        None,
        None,
        None,
        y_auto=True,
        q_auto=True,
        t_auto=True,
        show_label=True,
        plot_type=plot_type,
    )


def _draw_stability(hdl, plot_type):
    g2mod.pg_plot_stability(
        hdl,
        _xf_stability(),
        None,
        None,
        None,
        y_auto=True,
        q_auto=True,
        t_auto=True,
        show_label=True,
        plot_type=plot_type,
    )


def _draw_from_data(hdl, plot_type, labels=Q_LABELS):
    """The GUI's actual render path (pre-fetched data from the async worker)."""
    tel, g2, err = _arrays()
    g2mod.pg_plot_from_data(
        hdl,
        q=[np.arange(N_Q)] * N_FILES,
        tel=[tel] * N_FILES,
        g2=[g2] * N_FILES,
        g2_err=[err] * N_FILES,
        labels=labels,
        num_figs=N_FILES if plot_type == "single" else 1,
        y_auto=True,
        t_auto=True,
        show_label=True,
        plot_type=plot_type,
    )


def _legends(hdl):
    """Legend texts of each panel, in layout order."""
    plots = [i for i in hdl.ci.items if isinstance(i, pg.PlotItem)]
    plots.sort(key=lambda p: hdl.ci.items[p][0])
    return [[label.text for _, label in p.legend.items] for p in plots]


# (draw function, plot type, expected legend of each panel)
CASES = {
    "pg_plot-single": (_draw_pg_plot, "single", Q_LABELS),
    "pg_plot-multiple": (
        _draw_pg_plot,
        "multiple",
        [FILE_LABELS] * N_Q,
    ),
    "pg_plot-single-combined": (
        _draw_pg_plot,
        "single-combined",
        [[FILE_LABELS[m] + Q_LABELS[m][n] for m in range(N_FILES) for n in range(N_Q)]],
    ),
    "from_data-single": (_draw_from_data, "single", Q_LABELS),
    "from_data-single-combined": (
        _draw_from_data,
        "single-combined",
        [[Q_LABELS[m][n] for m in range(N_FILES) for n in range(N_Q)]],
    ),
    "stability-single": (_draw_stability, "single", [QBIN_LABELS] * N_FILES),
    "stability-multiple": (
        _draw_stability,
        "multiple",
        [[f"segment {f}" for f in FRAME_LABELS]] * N_Q,
    ),
    "stability-single-combined": (
        _draw_stability,
        "single-combined",
        [[f"segment {f}, {q}" for f in FRAME_LABELS for q in QBIN_LABELS]],
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_single_layout_curves_are_labelled_with_their_q_value(case):
    draw, plot_type, expected = CASES[case]
    hdl = _Hdl()

    draw(hdl, plot_type)

    legends = _legends(hdl)
    assert len(legends) == len(expected)
    assert all(legends), "every panel's legend must be non-empty"
    assert legends == expected


@pytest.mark.parametrize(
    ("labels", "expected"),
    [(None, [[], []]), (Q_LABELS[:1], [Q_LABELS[0], []])],
    ids=["none", "too-short"],
)
def test_from_data_single_without_labels(labels, expected):
    hdl = _Hdl()

    _draw_from_data(hdl, "single", labels=labels)

    assert _legends(hdl) == expected


@pytest.mark.parametrize(
    "draw", [_draw_pg_plot, _draw_from_data, _draw_stability], ids=lambda f: f.__name__
)
def test_error_bars_sit_on_their_points_on_the_log_axis(draw):
    hdl = _Hdl()

    draw(hdl, "single")

    plots = [i for i in hdl.ci.items if isinstance(i, pg.PlotItem)]
    assert plots
    for plot in plots:
        curves = [i for i in plot.items if isinstance(i, g2mod.G2CurveItem)]
        bars = [i for i in plot.items if isinstance(i, pg.ErrorBarItem)]
        assert len(curves) == len(bars) == N_Q
        for curve, bar in zip(curves, bars, strict=True):
            np.testing.assert_allclose(bar.opts["x"], curve.getData()[0])


# stored labels that pyqtgraph would read as HTML
MARKUP_LABELS = np.array([b"<b>sample</b>", b"a &amp; b"])
MARKUP_SEGMENTS = ["segment <b>sample</b>", "segment a &amp; b"]


@pytest.mark.parametrize("plot_type", ["multiple", "single", "single-combined"])
def test_stability_labels_with_markup_are_shown_as_stored(plot_type):
    hdl = _Hdl()

    g2mod.pg_plot_stability(
        hdl,
        _xf_stability(MARKUP_LABELS),
        None,
        None,
        None,
        y_auto=True,
        t_auto=True,
        show_label=True,
        plot_type=plot_type,
    )

    plots = [i for i in hdl.ci.items if isinstance(i, pg.PlotItem)]
    plots.sort(key=lambda p: hdl.ci.items[p][0])
    titles = [p.titleLabel.item.toPlainText() for p in plots]
    legends = [[label.item.toPlainText() for _, label in p.legend.items] for p in plots]
    if plot_type == "multiple":
        assert legends == [MARKUP_SEGMENTS] * N_Q
    elif plot_type == "single":
        assert titles == MARKUP_SEGMENTS
    else:
        assert legends == [[f"{v}, {q}" for v in MARKUP_SEGMENTS for q in QBIN_LABELS]]
