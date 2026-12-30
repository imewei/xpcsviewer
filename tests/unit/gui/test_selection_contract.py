"""The rows every multi-file tab plots and exports."""

from tests.unit.gui.helpers import _select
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
