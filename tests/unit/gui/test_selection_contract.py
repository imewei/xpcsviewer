"""The rows every multi-file tab plots and exports."""

from tests.unit.gui.helpers import _select, _tab_index
from xpcsviewer.gui.qt_compat import QtWidgets


def test_explicit_selection_wins(viewer3):
    _select(viewer3, [2, 0])
    assert viewer3.get_selected_rows() == [0, 2]


def test_no_selection_means_all(viewer3):
    assert viewer3.get_selected_rows() == [0, 1, 2]


def test_lone_target_is_used(viewer1):
    assert viewer1.get_selected_rows() == [0]


def test_empty_list(viewer0):
    assert viewer0.get_selected_rows() == []


def test_saxs1d_export_writes_the_selection(viewer3, tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getExistingDirectory", lambda *args: str(out)
    )
    _select(viewer3, [0, 2])
    viewer3.saxs1d_export()
    assert sorted(p.name for p in out.glob("*_saxs1d.txt")) == [
        "a_saxs1d.txt",
        "c_saxs1d.txt",
    ]


def test_invalid_q_range_does_not_keep_the_old_selection(viewer3, qtbot):
    viewer3.tabWidget.setCurrentIndex(_tab_index("saxs_1d"))
    _select(viewer3, [0])
    qtbot.wait(20)
    curves = viewer3.mp_saxs.getPlotItem().listDataItems
    assert curves()
    qmin = viewer3.saxs1d_qmin.value()
    try:
        viewer3.saxs1d_qmin.setValue(viewer3.saxs1d_qmax.value())
        _select(viewer3, [1])
        qtbot.wait(20)
        assert curves() == []
        assert viewer3.statusbar.currentMessage() == "check qmin and qmax"
    finally:
        viewer3.saxs1d_qmin.setValue(qmin)
    _select(viewer3, [0])  # the request drawn before the bad range
    qtbot.wait(20)
    assert curves()


def test_failed_saxs1d_export_is_reported_not_raised(viewer3, tmp_path, monkeypatch):
    (tmp_path / "a_saxs1d.txt").mkdir()  # a directory: writing a fails
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path)
    )
    _select(viewer3, [0])
    viewer3.saxs1d_export()
    assert "left out a.hdf" in viewer3.statusbar.currentMessage()
