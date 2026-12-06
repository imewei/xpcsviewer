"""File dialogs open in the folder being browsed."""

import os
from unittest.mock import Mock

import pytest

from xpcsviewer.gui.qt_compat import QtWidgets


@pytest.fixture
def viewer(shared_viewer, tmp_path):
    """The shared viewer (see conftest.py), browsing tmp_path."""
    shared_viewer.work_dir.setText(str(tmp_path))
    return shared_viewer


@pytest.fixture
def dialogs(monkeypatch):
    """Replace the static QFileDialog getters with cancelling recorders."""
    calls = []

    def recorder(result):
        def getter(parent=None, caption="", dir="", *args, **kwargs):  # noqa: A002
            calls.append({"dir": dir, "args": args, "kwargs": kwargs})
            return result

        return staticmethod(getter)

    cls = QtWidgets.QFileDialog
    monkeypatch.setattr(cls, "getExistingDirectory", recorder(""))
    monkeypatch.setattr(cls, "getOpenFileName", recorder(("", "")))
    monkeypatch.setattr(cls, "getSaveFileName", recorder(("", "")))
    return calls


def test_current_dir_prefers_work_dir(viewer, tmp_path):
    assert viewer._current_dir() == str(tmp_path)


def test_current_dir_falls_back_to_start_wd_then_home(viewer, tmp_path):
    start = tmp_path / "start"
    start.mkdir()
    viewer.start_wd = str(start)

    viewer.work_dir.setText("")
    assert viewer._current_dir() == str(start)
    viewer.work_dir.setText(str(tmp_path / "missing"))
    assert viewer._current_dir() == str(start)

    viewer.start_wd = str(tmp_path / "also-missing")
    assert viewer._current_dir() == os.path.expanduser("~")


@pytest.mark.parametrize(
    "call",
    [
        "saxs1d_export",
        "select_bkgfile",
        "set_average_save_path",
        "set_average_save_name",
        "export_g2",
        "export_diffusion",
        "load_path",
        "_export_bayesian",
    ],
)
def test_each_dialog_starts_in_the_work_dir(viewer, dialogs, tmp_path, call):
    viewer.vk = Mock()
    if call == "load_path":
        viewer.load_path(None)
    elif call == "_export_bayesian":
        viewer._export_bayesian(None, None)
    else:
        getattr(viewer, call)()

    assert [c["dir"] for c in dialogs] == [str(tmp_path)]
    if call == "load_path":
        assert dialogs[0]["args"] == (QtWidgets.QFileDialog.DontUseNativeDialog,)


def test_background_dialog_falls_back_when_work_dir_is_invalid(
    viewer, dialogs, tmp_path
):
    start = tmp_path / "start"
    start.mkdir()
    viewer.start_wd = str(start)
    viewer.vk = Mock()

    for text in ("", str(tmp_path / "missing")):
        dialogs.clear()
        viewer.work_dir.setText(text)
        viewer.select_bkgfile()
        assert [c["dir"] for c in dialogs] == [str(start)]


def test_cancelled_save_path_dialog_keeps_the_field(viewer, dialogs):
    viewer.avg_save_path.setText("/previous/path")
    viewer.set_average_save_path()
    assert viewer.avg_save_path.text() == "/previous/path"


def test_cancelled_save_name_dialog_keeps_the_field(viewer, dialogs):
    viewer.avg_save_name.setText("previous_name")
    viewer.set_average_save_name()
    assert viewer.avg_save_name.text() == "previous_name"


def test_set_average_save_name_stores_basename(viewer, monkeypatch, tmp_path):
    picked = str(tmp_path / "sub" / "x.h5")
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *a, **k: (picked, "")),
    )
    viewer.avg_save_name.setText("previous_name")

    viewer.set_average_save_name()

    assert viewer.avg_save_name.text() == "x.h5"


def test_set_average_save_path_sets_field(viewer, monkeypatch, tmp_path):
    picked = tmp_path / "averages"
    picked.mkdir()
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *a, **k: str(picked)),
    )
    viewer.avg_save_path.setText("/previous/path")

    viewer.set_average_save_path()

    assert viewer.avg_save_path.text() == str(picked)


def test_cancelled_load_dialog_keeps_the_loaded_folder(viewer, dialogs, tmp_path):
    vk = Mock()
    viewer.vk = vk
    viewer.load_path(None)
    assert viewer.work_dir.text() == str(tmp_path)
    assert viewer.vk is vk


def test_average_dialogs_start_from_the_chosen_save_path(viewer, dialogs, tmp_path):
    save_dir = tmp_path / "averages"
    save_dir.mkdir()
    viewer.avg_save_path.setText(str(save_dir))

    viewer.set_average_save_path()
    viewer.set_average_save_name()

    assert [c["dir"] for c in dialogs] == [str(save_dir), str(save_dir)]
