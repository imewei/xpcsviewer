"""SAXS-1D plots and exports the selected target files."""

import os
import types

import pyqtgraph as pg
import pytest

from tests.unit.test_review_r6_kernel_units import _kernel, _saxs_file
from xpcsviewer import viewer_kernel
from xpcsviewer.fileIO.hdf_reader import clear_connection_pool
from xpcsviewer.gui.qt_compat import QtWidgets
from xpcsviewer.module import saxs1d
from xpcsviewer.plothandler.pyqtgraph_handler import ImageViewDev

Q = [0.01, 0.02, 0.03]
VALUES = (
    1.0,
    2.0,
    3.0,
)  # file a, b, c has the constant intensity VALUES[row]: that names its curve


@pytest.fixture
def kernel3(tmp_path, qapp):
    names = [
        _saxs_file(tmp_path / f"{c}.h5", Q, b"1/A", value=v).name
        for c, v in zip("abc", VALUES, strict=True)
    ]
    return _kernel(tmp_path, names)


@pytest.fixture
def hdl(qapp):
    # the two handles the kernel takes: pg for the ROI list, mp for the 1-D plot
    return types.SimpleNamespace(pg=ImageViewDev(), mp=pg.PlotWidget())


def break_file(kernel, row):
    """Make the target's file unreadable (same name, same row): get_xf_list drops it."""
    clear_connection_pool()
    with open(os.path.join(kernel.path, kernel.target[row]), "wb") as f:
        f.write(b"not an hdf5 file")


def _plot(kernel, hdl, rows=None):
    kernel.plot_saxs_1d(
        hdl.pg, hdl.mp, plot_type=0, rows=rows
    )  # plot_type 0: linear, data unchanged


def _curve_values(widget):
    """Sorted distinct intensities drawn (a line and a marker item per curve share one value)."""
    items = widget.getPlotItem().listDataItems()
    return sorted({round(float(d.getData()[1][0]), 9) for d in items})


def _values(rows):
    return sorted(VALUES[r] for r in rows)


def _stems(kernel, rows):
    return sorted(os.path.splitext(kernel.target[r])[0] for r in rows)


def _exported_stems(folder):
    return sorted(
        p.name.removesuffix("_saxs1d.txt") for p in folder.glob("*_saxs1d.txt")
    )


def _target_paths(k):
    return {os.path.normpath(os.path.join(k.path, t)) for t in k.target}


@pytest.fixture
def guard_inputs(monkeypatch):
    seen = []
    real = viewer_kernel.ExportGuard

    def spy(names):
        names = list(names)
        seen.append({os.path.normpath(n) for n in names})
        return real(names)

    monkeypatch.setattr(viewer_kernel, "ExportGuard", spy)
    return seen


@pytest.fixture
def kernel_mixed_axis(tmp_path, qapp, monkeypatch):
    """Row 0 on 1/A, row 1 on pixels: the renderer leaves row 1 out (the r6 px.h5 case)."""
    names = [
        _saxs_file(tmp_path / "a.h5", Q, b"1/A").name,
        _saxs_file(tmp_path / "px.h5", [1.0, 2.0, 3.0], b"px").name,
    ]
    k = _kernel(tmp_path, names)
    k.left_out_reports = []  # the label sets given to report_left_out
    real = k.report_left_out

    def spy(what, left_out):
        if left_out:
            k.left_out_reports.append(set(left_out))
        return real(what, left_out)

    monkeypatch.setattr(k, "report_left_out", spy)
    return k


def test_only_selected_files_are_drawn(kernel3, hdl):
    _plot(kernel3, hdl, rows=[1])
    assert _curve_values(hdl.mp) == _values([1])


def test_rows_none_draws_every_target(kernel3, hdl):
    _plot(kernel3, hdl)
    assert _curve_values(hdl.mp) == _values([0, 1, 2])


def test_export_writes_the_plotted_files(kernel3, tmp_path, hdl):
    out = tmp_path / "out"
    out.mkdir()
    kernel3.export_saxs_1d(hdl.pg, str(out), rows=[0, 2])
    assert _exported_stems(out) == _stems(kernel3, [0, 2])


def test_unreadable_selection_clears_the_old_curves(kernel3, hdl):
    _plot(kernel3, hdl, rows=[0, 1])
    assert _curve_values(hdl.mp) == _values([0, 1])
    break_file(kernel3, 1)  # row 1 can no longer be opened
    _plot(kernel3, hdl, rows=[1])
    assert _curve_values(hdl.mp) == []


def test_export_guard_covers_unselected_readable_targets(
    kernel3, tmp_path, hdl, guard_inputs
):
    out = tmp_path / "out"
    out.mkdir()
    kernel3.export_saxs_1d(hdl.pg, str(out), rows=[0])
    assert guard_inputs == [_target_paths(kernel3)]  # rows 1 and 2 are protected too


def test_export_guard_covers_unreadable_targets(kernel3, tmp_path, hdl, guard_inputs):
    out = tmp_path / "out"
    out.mkdir()
    break_file(kernel3, 2)  # get_xf_list drops row 2
    kernel3.export_saxs_1d(hdl.pg, str(out), rows=[0])
    assert guard_inputs == [_target_paths(kernel3)]  # but its path is still an input


def test_export_guard_uses_cached_paths_without_targets(
    kernel3, tmp_path, hdl, guard_inputs
):
    out = tmp_path / "out"
    out.mkdir()
    kernel3.get_xf_list()  # loads the three files into the cache
    cached = {os.path.normpath(p) for p in kernel3.cache}
    assert len(cached) == 3
    kernel3.target.clear()
    kernel3.export_saxs_1d(hdl.pg, str(out))
    assert guard_inputs == [cached]


def test_left_out_file_is_reported_and_still_exported(kernel_mixed_axis, hdl, tmp_path):
    # decided by the user: a file the plot cannot draw is still exported
    k = kernel_mixed_axis
    out = tmp_path / "out"
    out.mkdir()
    _plot(k, hdl, rows=[0, 1])
    assert _curve_values(hdl.mp) == [1.0]  # only row 0 is drawn
    assert k.left_out_reports == [{k.get_xf_rows(rows=[1])[0][1].label}]
    k.export_saxs_1d(hdl.pg, str(out), rows=[0, 1])
    assert _exported_stems(out) == _stems(k, [0, 1])


def test_file_without_a_drawable_point_is_reported(tmp_path, qapp, hdl):
    names = [
        _saxs_file(tmp_path / "a.h5", Q, b"1/A", value=1.0).name,
        _saxs_file(tmp_path / "neg.h5", Q, b"1/A", value=-1.0).name,
    ]
    kernel = _kernel(tmp_path, names)
    files = kernel.get_xf_list()
    linear = saxs1d.pg_plot(files, hdl.mp, plot_type=0)
    assert linear == {} and _curve_values(hdl.mp) == [-1.0, 1.0]
    log_y = saxs1d.pg_plot(files, hdl.mp, plot_type=2)
    assert list(log_y) == [files[1].label] and "log" in log_y[files[1].label]


def test_file_whose_data_cannot_be_read_is_reported(kernel3, hdl, monkeypatch):
    files = kernel3.get_xf_list()

    def fail(*args, **kwargs):
        raise OSError("truncated file")

    monkeypatch.setattr(files[1], "get_saxs1d_data", fail)
    left_out = saxs1d.pg_plot(files, hdl.mp, plot_type=0)
    assert list(left_out) == [files[1].label]
    assert "truncated file" in left_out[files[1].label]


def test_one_failed_file_does_not_stop_the_export(kernel3, hdl, tmp_path):
    out = tmp_path / "out"
    (out / "a_saxs1d.txt").mkdir(parents=True)  # a directory: writing a fails
    kernel3.statusbar = QtWidgets.QStatusBar()
    kernel3.export_saxs_1d(hdl.pg, str(out), rows=[0, 1])
    assert (out / "b_saxs1d.txt").is_file()
    message = kernel3.statusbar.currentMessage()
    assert "a.h5" in message and "b.h5" not in message


def test_selected_file_that_does_not_load_is_named(kernel3, hdl, tmp_path):
    break_file(kernel3, 1)
    kernel3.statusbar = QtWidgets.QStatusBar()
    kernel3.plot_saxs_1d(hdl.pg, hdl.mp, plot_type=0, rows=[0, 1])
    assert "b.h5" in kernel3.statusbar.currentMessage()
    kernel3.statusbar.clearMessage()
    out = tmp_path / "out"
    out.mkdir()
    kernel3.export_saxs_1d(hdl.pg, str(out), rows=[0, 1])
    assert "b.h5" in kernel3.statusbar.currentMessage()


def test_background_refusal_of_an_earlier_plot_is_not_repeated(tmp_path, qapp, hdl):
    names = [
        _saxs_file(tmp_path / "a.h5", Q, b"1/A").name,
        _saxs_file(tmp_path / "p.h5", Q, b"pixel").name,
    ]
    kernel = _kernel(tmp_path, names)
    kernel.statusbar = QtWidgets.QStatusBar()
    kernel.get_xf_list()[1].background_refusal = "axes differ"  # an earlier request
    kernel.plot_saxs_1d(hdl.pg, hdl.mp, plot_type=0)
    message = kernel.statusbar.currentMessage()
    assert "p.h5" in message and "Background" not in message


def test_export_with_nothing_loadable_fails(kernel3, hdl, tmp_path):
    break_file(kernel3, 1)
    with pytest.raises(ValueError, match="0/1"):
        kernel3.export_saxs_1d(hdl.pg, str(tmp_path), rows=[1])


@pytest.mark.parametrize("rows", [1, iter([0, 1])])
def test_rows_may_be_one_row_or_an_iterator(kernel3, rows):
    break_file(kernel3, 1)
    assert list(kernel3._saxs1d_eligible(rows)[1]) == ["b.h5"]
