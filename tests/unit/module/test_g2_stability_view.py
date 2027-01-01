"""g2 stability: data, renderer and kernel report missing data as missing."""

from types import SimpleNamespace

import h5py
import numpy as np
import pyqtgraph as pg
import pytest

from xpcsviewer.module import g2mod
from xpcsviewer.plothandler import PlotWidgetDev
from xpcsviewer.viewer_kernel import ViewerKernel
from xpcsviewer.xpcs_file import XpcsFile

T = np.logspace(-3, 0, 4)
PARTIAL = "/xpcs/multitau/normalized_g2_partial"


def _layout(qtbot):
    hdl = PlotWidgetDev()  # the real class: pg_plot_stability calls adjust_canvas_size
    qtbot.addWidget(hdl)
    return hdl


def _items(hdl):
    plots = [i for i in hdl.ci.items if isinstance(i, pg.PlotItem)]
    return [item for p in plots for item in p.items]


def _fake_xf(err, labels, t=T, n_q=1):
    g2 = np.full((2, t.size, n_q), 1.2)
    return SimpleNamespace(
        atype=["Multitau"],
        fname="fake.hdf",
        g2_partial=g2,
        get_g2_stability_data=lambda qrange=None, trange=None: (
            np.arange(n_q),
            t,
            g2,
            err,
            [f"qbin={n + 1}" for n in range(n_q)],
            labels,
        ),
    )


def _xf_with_partial_only(tmp_path, **loaded):
    """Real XpcsFile over a file with partial curves, no _err, no _labels.

    ``loaded`` entries (g2_partial, g2_partial_err, t_el, ...) are put straight into
    the instance, as if the lazy loader had returned them.
    """
    path = tmp_path / "a.hdf"
    with h5py.File(path, "w") as f:
        f[PARTIAL] = np.full((2, T.size, 1), 1.2)
    xf = XpcsFile.__new__(XpcsFile)
    xf.__dict__.update(
        fname=str(path),
        atype=["Multitau"],
        t_el=T,
        g2=np.ones((T.size, 1)),
        qmap=SimpleNamespace(
            get_qbin_in_qrange=lambda qrange, zero_based=True: ([0], np.array([0.01])),
            get_qbin_label=lambda qbin: "q=0.01",
        ),
    )
    xf.__dict__.update(loaded)
    return xf


def test_missing_errors_draw_curves_but_no_bars(qtbot):
    hdl = _layout(qtbot)
    info = g2mod.pg_plot_stability(
        hdl,
        _fake_xf(err=None, labels=np.array([0, 100])),
        None,
        None,
        None,
        y_auto=True,
        t_auto=True,
    )
    assert info["status"] == "plotted" and info["missing_errors"] is True
    items = _items(hdl)
    assert (
        len([i for i in items if isinstance(i, g2mod.G2CurveItem)]) == 2
    )  # curves drawn
    assert not [i for i in items if isinstance(i, pg.ErrorBarItem)]
    (panel,) = hdl.ci.items
    assert panel.ctrl.fftCheck.isHidden()  # the curves have no FFT


def test_unlabeled_segments_are_named_by_position():
    assert g2mod.segment_label(None, 2) == "segment 2 (unlabeled)"


def test_non_numeric_labels_are_shown_as_stored():
    assert g2mod.segment_label(np.array([b"t0-10s"]), 0) == "segment t0-10s"
    compound = np.array([(5,)], dtype=[("frame", "i4")])
    assert g2mod.segment_label(compound, 0) == f"segment {compound[0]!s}"


def test_empty_time_window_clears_and_says_so(qtbot):
    hdl = _layout(qtbot)
    # seed: valid errors and labels, so setup does not depend on this task
    g2mod.pg_plot_stability(
        hdl,
        _fake_xf(np.full((2, T.size, 1), 0.1), np.array([1, 2])),
        None,
        None,
        None,
        t_auto=True,
    )
    info = g2mod.pg_plot_stability(
        hdl, _fake_xf(None, None, t=np.array([])), None, None, None, t_auto=True
    )
    assert info["status"] == "empty_selection"
    assert _items(hdl) == []


@pytest.mark.parametrize(
    "t",
    [np.array([0.0]), np.array([0.0, np.nan, -1.0]), np.array([np.nan])],
    ids=["zero_only", "no_positive_finite", "nan_only"],
)
def test_window_without_a_positive_finite_delay_is_empty_selection(qtbot, t):
    hdl = _layout(qtbot)
    # seed: valid errors and labels, so setup does not depend on this task
    g2mod.pg_plot_stability(
        hdl,
        _fake_xf(np.full((2, T.size, 1), 0.1), np.array([1, 2])),
        None,
        None,
        None,
        t_auto=True,
    )
    assert _items(hdl)  # a previous plot is on screen
    for err in (None, np.full((2, t.size, 1), 0.1)):
        info = g2mod.pg_plot_stability(
            hdl, _fake_xf(err, None, t=t), None, None, None, t_auto=True
        )
        assert info["status"] == "empty_selection" and info["reason"] is None
        assert _items(hdl) == []  # cleared, no empty panels left behind


def test_curves_with_no_finite_value_are_empty_selection(qtbot):
    hdl = _layout(qtbot)
    xf = _fake_xf(None, None)
    xf.get_g2_stability_data = lambda qrange=None, trange=None: (
        np.arange(1),
        T,
        np.full((2, T.size, 1), np.nan),
        None,
        ["qbin=1"],
        None,
    )
    info = g2mod.pg_plot_stability(hdl, xf, None, None, None, t_auto=True)
    assert info["status"] == "empty_selection" and _items(hdl) == []


def test_curves_with_only_nan_errors_are_empty_selection(qtbot):
    hdl = _layout(qtbot)
    g2mod.pg_plot_stability(
        hdl,
        _fake_xf(np.full((2, T.size, 1), 0.1), np.array([1, 2])),
        None,
        None,
        None,
        t_auto=True,
    )
    assert _items(hdl)  # a previous plot is on screen
    xf = _fake_xf(np.full((2, T.size, 1), np.nan), None)  # finite g2, T > 0
    info = g2mod.pg_plot_stability(hdl, xf, None, None, None, t_auto=True)
    assert info["status"] == "empty_selection"
    assert _items(hdl) == []


def test_zero_delay_row_next_to_a_positive_one_is_still_plotted(qtbot):
    hdl = _layout(qtbot)
    info = g2mod.pg_plot_stability(
        hdl,
        _fake_xf(None, None, t=np.array([0.0, 0.1])),
        None,
        None,
        None,
        t_auto=True,
    )
    assert info["status"] == "plotted"
    curves = [i for i in _items(hdl) if isinstance(i, g2mod.G2CurveItem)]
    assert len(curves) == 2  # one per segment; the zero-delay point is dropped
    assert all(len(c.getData()[0]) == 1 for c in curves)


def test_real_window_holding_only_the_zero_delay_row(qtbot, tmp_path):
    xf = _xf_with_partial_only(tmp_path, t_el=np.concatenate(([0.0], T[:-1])))
    hdl = _layout(qtbot)
    g2mod.pg_plot_stability(hdl, xf, None, None, None, t_auto=True)
    assert _items(hdl)
    info = g2mod.pg_plot_stability(hdl, xf, None, (0.0, 0.0), None)
    assert info["status"] == "empty_selection" and _items(hdl) == []


@pytest.mark.parametrize("num_col", [0, -3])
def test_a_column_count_below_one_is_one_column(qtbot, num_col):
    hdl = _layout(qtbot)
    info = g2mod.pg_plot_stability(
        hdl,
        _fake_xf(None, None, n_q=2),
        None,
        None,
        None,
        t_auto=True,
        num_col=num_col,
    )
    plots = [i for i in hdl.ci.items if isinstance(i, pg.PlotItem)]
    assert info["status"] == "plotted" and len(plots) == 2
    assert {hdl.ci.items[p][0] for p in plots} == {(0, 0), (1, 0)}  # one column


def test_invalid_partials_clear_and_give_the_reason(qtbot):
    hdl = _layout(qtbot)

    def bad(qrange=None, trange=None):
        raise ValueError("3 labels for 2 segments")

    xf = SimpleNamespace(
        atype=["Multitau"],
        g2_partial=np.ones((2, T.size, 1)),
        get_g2_stability_data=bad,
    )
    # seed: valid errors and labels, so setup does not depend on this task
    g2mod.pg_plot_stability(
        hdl,
        _fake_xf(np.full((2, T.size, 1), 0.1), np.array([1, 2])),
        None,
        None,
        None,
        t_auto=True,
    )
    assert _items(hdl)  # a previous plot is on screen
    info = g2mod.pg_plot_stability(hdl, xf, None, None, None)
    assert info == {
        "status": "invalid_partials",
        "reason": "3 labels for 2 segments",
        "missing_errors": False,
        "unlabeled": False,
    }
    assert _items(hdl) == []


def test_missing_errors_with_an_active_time_window(tmp_path):
    xf = _xf_with_partial_only(tmp_path)
    _q, t_el, g2, g2_err, *_ = xf.get_g2_stability_data(trange=(1e-2, 1e-1))
    assert g2_err is None and g2.shape[1] == t_el.size < xf.t_el.size


def test_xpcs_file_reports_absent_err_and_labels_as_none(tmp_path):
    *_, g2_err, _ql, labels = _xf_with_partial_only(tmp_path).get_g2_stability_data()
    assert g2_err is None and labels is None


def test_xpcs_file_rejects_partials_that_do_not_match_g2(tmp_path):
    xf = _xf_with_partial_only(tmp_path)
    xf.__dict__["g2"] = np.ones((T.size + 1, 1))  # lag axis differs
    with pytest.raises(ValueError, match="does not match g2 shape"):
        xf.get_g2_stability_data()


NON_NUMERIC = {
    "text_values": {"g2_partial": np.full((2, T.size, 1), b"1.2")},
    "compound_values": {"g2_partial": np.zeros((2, T.size, 1), dtype=[("v", "f8")])},
    "complex_values": {"g2_partial": np.full((2, T.size, 1), 1.2 + 1j)},
    "text_errors": {"g2_partial_err": np.full((2, T.size, 1), b"0.1")},
    "compound_errors": {
        "g2_partial_err": np.zeros((2, T.size, 1), dtype=[("v", "f8")])
    },
}


@pytest.mark.parametrize("case", sorted(NON_NUMERIC))
@pytest.mark.parametrize("trange", [None, (1e-2, 1e-1)], ids=["all_lags", "window"])
def test_xpcs_file_rejects_right_shaped_non_numeric_partials(tmp_path, case, trange):
    xf = _xf_with_partial_only(tmp_path, **NON_NUMERIC[case])
    with pytest.raises(ValueError, match="not numeric"):  # before any slicing
        xf.get_g2_stability_data(trange=trange)


@pytest.mark.parametrize("case", sorted(NON_NUMERIC))
def test_non_numeric_partials_end_as_invalid_partials_and_clear(qtbot, tmp_path, case):
    hdl = _layout(qtbot)
    # seed: valid errors and labels, so setup does not depend on this task
    g2mod.pg_plot_stability(
        hdl,
        _fake_xf(np.full((2, T.size, 1), 0.1), np.array([1, 2])),
        None,
        None,
        None,
        t_auto=True,
    )
    xf = _xf_with_partial_only(tmp_path, **NON_NUMERIC[case])
    info = g2mod.pg_plot_stability(hdl, xf, None, None, None, t_auto=True)
    assert info["status"] == "invalid_partials" and "not numeric" in info["reason"]
    assert _items(hdl) == []


def test_numeric_partials_reach_the_renderer_as_float64(tmp_path):
    xf = _xf_with_partial_only(
        tmp_path, g2_partial=np.full((2, T.size, 1), 3, dtype=np.int32)
    )
    _q, _t, g2, _err, *_ = xf.get_g2_stability_data()
    assert g2.dtype == np.float64 and (g2 == 3).all()


class _Kernel:
    """Only what ViewerKernel.plot_g2_stability touches."""

    def __init__(self, xf_list):
        self._xf_list = xf_list
        self.statusbar = None

    def get_xf_list(self, rows=None, filter_atype=None):
        return self._xf_list

    def get_module(self, name):
        return g2mod


def test_kernel_passes_only_display_kwargs(monkeypatch, qtbot):
    seen = {}

    def record(hdl, xf, q, t, y, **kw):
        seen.update(kw)
        return {
            "status": "plotted",
            "reason": None,
            "missing_errors": False,
            "unlabeled": False,
        }

    monkeypatch.setattr(g2mod, "pg_plot_stability", record)
    kernel = _Kernel([_fake_xf(None, None)])
    out = ViewerKernel.plot_g2_stability(
        kernel,
        _layout(qtbot),
        None,
        None,
        None,
        num_col=2,
        bounds=[[0]],
        fit_flag=[1],
        show_fit=True,
        robust_fitting=True,
    )
    assert seen == {"num_col": 2}
    assert out["fname"] == "fake.hdf" and out["status"] == "plotted"


@pytest.mark.parametrize(
    ("xf_list", "status"),
    [
        ([], "no_multitau"),
        (
            [SimpleNamespace(atype=["Multitau"], fname="b.hdf", g2_partial=None)],
            "no_partials",
        ),
    ],
)
def test_kernel_empty_outcomes_clear_the_previous_plot(qtbot, xf_list, status):
    hdl = _layout(qtbot)
    # seed: valid errors and labels, so setup does not depend on this task
    g2mod.pg_plot_stability(
        hdl,
        _fake_xf(np.full((2, T.size, 1), 0.1), np.array([1, 2])),
        None,
        None,
        None,
        t_auto=True,
    )
    assert _items(hdl)
    out = ViewerKernel.plot_g2_stability(_Kernel(xf_list), hdl, None, None, None)
    assert out["status"] == status
    assert out["fname"] == (None if status == "no_multitau" else "b.hdf")
    assert _items(hdl) == []


def test_unreadable_labels_end_as_invalid_partials_and_clear(qtbot, tmp_path):
    xf = _xf_with_partial_only(tmp_path)
    with h5py.File(xf.fname, "a") as f:
        f.create_group(f"{PARTIAL}_labels")
    with pytest.raises(ValueError, match="Cannot load g2_partial_labels"):
        xf.get_g2_stability_data()
    hdl = _layout(qtbot)
    # seed: valid errors and labels, so setup does not depend on this task
    seed = _fake_xf(np.full((2, T.size, 1), 0.1), np.array([1, 2]))
    g2mod.pg_plot_stability(hdl, seed, None, None, None, t_auto=True)
    assert _items(hdl)  # a previous plot is on screen
    info = g2mod.pg_plot_stability(hdl, xf, None, None, None, t_auto=True)
    assert info["status"] == "invalid_partials"
    assert "Cannot load g2_partial_labels" in info["reason"]
    assert _items(hdl) == []


def test_single_combined_curves_all_look_different(qtbot):
    xf = _fake_xf(None, np.array([1, 2]), n_q=3)  # 2 segments, 3 Q bins
    hdl = _layout(qtbot)
    g2mod.pg_plot_stability(
        hdl, xf, None, None, None, t_auto=True, plot_type="single-combined"
    )
    curves = [i for i in _items(hdl) if isinstance(i, g2mod.G2CurveItem)]
    styles = [
        (pg.mkPen(c.opts["pen"]).color().name(), c.opts["symbol"]) for c in curves
    ]
    assert len(styles) == 6 and len(set(styles)) == 6
    assert len({color for color, _ in styles}) == 3  # one per Q bin, as "single"


def test_unreadable_curves_are_not_reported_as_absent(qtbot, tmp_path):
    xf = _xf_with_partial_only(tmp_path)
    with h5py.File(xf.fname, "a") as f:
        del f[PARTIAL]
        f.create_group(PARTIAL)  # present, but not a dataset
    kernel = SimpleNamespace(
        get_xf_list=lambda rows=None, filter_atype=None: [xf],
        get_module=lambda _name: g2mod,
    )
    hdl = _layout(qtbot)
    info = ViewerKernel.plot_g2_stability(kernel, hdl, None, None, None, t_auto=True)
    assert info["status"] == "invalid_partials"
    assert "Cannot load g2_partial" in info["reason"]


@pytest.mark.parametrize("trange", [None, (1e-2, 1e-1)], ids=["all_lags", "window"])
@pytest.mark.parametrize(
    ("t_el", "count"), [(T[:-1], "3"), (T[:, None], "2-D")], ids=["short", "not_1d"]
)
def test_delays_that_do_not_match_the_lag_axis_are_invalid_partials(
    qtbot, tmp_path, t_el, count, trange
):
    hdl = _layout(qtbot)
    # seed: valid errors and labels, so setup does not depend on this task
    seed = _fake_xf(np.full((2, T.size, 1), 0.1), np.array([1, 2]))
    g2mod.pg_plot_stability(hdl, seed, None, None, None, t_auto=True)
    assert _items(hdl)  # a previous plot is on screen
    xf = _xf_with_partial_only(tmp_path, t_el=t_el)
    info = g2mod.pg_plot_stability(hdl, xf, None, trange, None, t_auto=trange is None)
    assert info["status"] == "invalid_partials"
    assert info["reason"] == f"{count} delays for {T.size} lags"
    assert _items(hdl) == []


@pytest.mark.parametrize(
    ("selected", "status", "reason"),
    [
        ([0, 1], "invalid_partials", "Q bin 2 selected, g2 has 1 Q bins"),
        ([], "empty_selection", None),
    ],
    ids=["more_bins_than_g2", "no_bins"],
)
def test_q_selection_is_checked_against_the_columns_of_g2(
    qtbot, tmp_path, selected, status, reason
):
    hdl = _layout(qtbot)
    # seed: valid errors and labels, so setup does not depend on this task
    seed = _fake_xf(np.full((2, T.size, 1), 0.1), np.array([1, 2]))
    g2mod.pg_plot_stability(hdl, seed, None, None, None, t_auto=True)
    assert _items(hdl)  # a previous plot is on screen
    qmap = SimpleNamespace(
        get_qbin_in_qrange=lambda qrange, zero_based=True: (
            np.array(selected, dtype=int),
            np.full(len(selected), 0.01),
        ),
        get_qbin_label=lambda qbin: "q=0.01",
    )
    xf = _xf_with_partial_only(tmp_path, qmap=qmap)
    info = g2mod.pg_plot_stability(hdl, xf, None, None, None, t_auto=True)
    assert info["status"] == status and info["reason"] == reason
    assert _items(hdl) == []


def test_real_file_without_partial_curves_is_no_partials_and_clears(qtbot, tmp_path):
    xf = _xf_with_partial_only(tmp_path)
    with h5py.File(xf.fname, "a") as f:
        del f[PARTIAL]  # nothing is read until it is asked for
    hdl = _layout(qtbot)
    # seed: valid errors and labels, so setup does not depend on this task
    seed = _fake_xf(np.full((2, T.size, 1), 0.1), np.array([1, 2]))
    g2mod.pg_plot_stability(hdl, seed, None, None, None, t_auto=True)
    assert _items(hdl)  # a previous plot is on screen
    info = g2mod.pg_plot_stability(hdl, xf, None, None, None, t_auto=True)
    assert info["status"] == "no_partials" and info["reason"] is None
    assert _items(hdl) == []
