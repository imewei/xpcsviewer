"""``xpcsviewer mask-editor``: arguments, dispatch and the standalone window."""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication, QFileDialog

from xpcsviewer import cli_main
from xpcsviewer.simplemask import SimpleMaskWindow

GEOM = {"bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0, "pix_dim": 0.075, "energy": 10.0}


def _argv(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["xpcsviewer", *args])


def _quiet_main(monkeypatch):
    for name in ("initialize_logging", "setup_exception_logging", "safe_shutdown"):
        monkeypatch.setattr(cli_main, name, lambda *a, **k: None, raising=False)
    monkeypatch.setattr(cli_main.signal, "signal", lambda *a, **k: None)
    monkeypatch.setattr(cli_main.atexit, "register", lambda *a, **k: None)


def test_existing_path_accepts_a_path_and_names_a_missing_one(tmp_path):
    assert cli_main._existing_path(str(tmp_path)) == str(tmp_path)
    with pytest.raises(
        argparse.ArgumentTypeError, match=re.escape("path does not exist: /nope/x.h5")
    ):
        cli_main._existing_path("/nope/x.h5")


def test_missing_path_exits_2_before_dispatch(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(
        cli_main, "_run_mask_editor", lambda a: called.append(a) or 0, raising=False
    )
    monkeypatch.setattr(
        cli_main, "initialize_logging", lambda *a, **k: called.append("logging")
    )
    _argv(monkeypatch, "mask-editor", "--path", "/nope/x.h5")
    with pytest.raises(SystemExit) as e:
        cli_main.main()
    assert e.value.code == 2 and called == []  # no logging, no editor
    # argparse also exits 2 for an invalid choice; this message tells the two apart.
    assert "path does not exist: /nope/x.h5" in capsys.readouterr().err


@pytest.mark.parametrize("given", [None, "tmp"])
def test_main_dispatches_with_validated_path(monkeypatch, tmp_path, given):
    seen = []
    _quiet_main(monkeypatch)
    monkeypatch.setattr(
        cli_main, "_run_mask_editor", lambda a: seen.append(a.path) or 0, raising=False
    )
    _argv(monkeypatch, "mask-editor", *(["--path", str(tmp_path)] if given else []))
    with pytest.raises(SystemExit) as e:
        cli_main.main()
    assert e.value.code == 0 and seen == [str(tmp_path) if given else None]


def test_main_exit_code_is_the_editors(monkeypatch):
    _quiet_main(monkeypatch)
    monkeypatch.setattr(cli_main, "_run_mask_editor", lambda a: 7, raising=False)
    _argv(monkeypatch, "mask-editor")
    with pytest.raises(SystemExit) as e:
        cli_main.main()
    assert e.value.code == 7


def test_help_and_usage_rst_list_every_subcommand(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "80")
    _argv(monkeypatch, "--help")
    with pytest.raises(SystemExit) as e:
        cli_main.main()
    assert e.value.code == 0
    # the usage line also holds the --log-level choices; pick the subcommand group
    choices = re.search(r"\{([\w,-]*twotime[\w,-]*)\}", capsys.readouterr().out).group(
        1
    )
    assert {"twotime", "build-qmap", "mask-editor"} <= set(
        choices.split(",")
    )  # build-qmap
    docs = (Path(__file__).resolve().parents[2] / "docs" / "usage.rst").read_text()
    assert "{" + choices + "}" in docs
    assert all(name in docs for name in choices.split(","))


class FakeWindow:
    instances = []

    def __init__(self, parent_viewer=None, *, standalone=False):
        self.standalone, self.calls = standalone, []
        FakeWindow.instances.append(self)

    def show(self):
        self.calls.append("show")

    def set_start_directory(self, p):
        self.calls.append(("dir", p))

    def load_from_raw_file(self, p, beamline):
        self.calls.append(
            ("load", p, beamline)
        )  # two arguments only: a frame argument would raise TypeError


@pytest.fixture
def fake_editor(monkeypatch, qapp):
    FakeWindow.instances.clear()
    monkeypatch.setattr(
        "xpcsviewer.simplemask.simplemask_window.SimpleMaskWindow", FakeWindow
    )
    # exec() would block: pump the queued singleShot instead
    monkeypatch.setattr(
        QApplication,
        "exec",
        staticmethod(lambda: (QCoreApplication.processEvents(), 0)[1]),
    )
    return FakeWindow


@pytest.mark.parametrize(
    "name,beamline",
    [
        ("a.imm", "APS_8IDI"),
        ("a.bin.003", "APS_8IDI"),
        ("a.tif", "NativeFiles"),
        ("A.TIFF", "NativeFiles"),
        ("a.dat", "APS_8IDI"),  # refused later, by the window
    ],
)
def test_file_path_opens_with_the_reader_of_its_type(
    fake_editor, tmp_path, name, beamline
):
    f = tmp_path / name
    f.write_bytes(b"")
    assert cli_main._run_mask_editor(argparse.Namespace(path=str(f))) == 0
    assert fake_editor.instances[0].calls[-1] == ("load", str(f), beamline)


def test_file_path_is_loaded_after_show(fake_editor, tmp_path):
    f = tmp_path / "scan.h5"
    f.write_bytes(b"")
    assert cli_main._run_mask_editor(argparse.Namespace(path=str(f))) == 0
    win = fake_editor.instances[0]
    assert win.standalone and win.calls == ["show", ("load", str(f), "APS_8IDI")]


def test_directory_path_sets_start_directory(fake_editor, tmp_path):
    cli_main._run_mask_editor(argparse.Namespace(path=str(tmp_path)))
    assert fake_editor.instances[0].calls == [("dir", str(tmp_path)), "show"]


def test_no_path_starts_empty(fake_editor):
    cli_main._run_mask_editor(argparse.Namespace(path=None))
    assert fake_editor.instances[0].calls == ["show"]


def _compute_partition(w):
    # 2 q bins / 4 static: nests on the 8x8 image centred at (4, 4)
    for spin, value in (
        (w.spin_dq_num, 2),
        (w.spin_sq_num, 4),
        (w.spin_dp_num, 1),
        (w.spin_sp_num, 1),
    ):
        spin.setValue(value)
    w.btn_compute_partition.click()
    assert w.kernel.new_partition is not None


def test_standalone_disables_viewer_actions_for_good(qtbot):
    w = SimpleMaskWindow(standalone=True)
    qtbot.addWidget(w)
    assert (
        not w.action_apply_viewer.isEnabled()
        and not w.action_apply_to_viewer.isEnabled()
    )
    w.load_from_viewer(np.ones((8, 8)), GEOM)
    _compute_partition(w)
    assert not w.btn_export_partition.isEnabled()  # not re-enabled by the refresh


def test_parentless_non_standalone_still_exports(qtbot):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    w.load_from_viewer(np.ones((8, 8)), GEOM)
    _compute_partition(w)
    assert w.btn_export_partition.isEnabled() and w.action_apply_viewer.isEnabled()


def test_start_directory_is_the_open_dialog_start(qtbot, monkeypatch, tmp_path):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    w.set_start_directory(str(tmp_path))
    seen = []
    monkeypatch.setattr(
        QFileDialog,
        "exec",
        lambda self: seen.append(self.directory().absolutePath()) or 0,
    )
    w._on_open_raw_file()
    # Qt spells Windows paths with "/", so compare the folders, not the strings.
    assert len(seen) == 1 and os.path.samefile(seen[0], tmp_path)


def test_open_raw_without_start_directory_falls_back_to_home(qtbot, monkeypatch):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    seen = []
    monkeypatch.setattr(
        QFileDialog,
        "exec",
        lambda self: seen.append(self.directory().absolutePath()) or 0,
    )
    w._on_open_raw_file()  # no set_start_directory call: must not raise AttributeError
    assert len(seen) == 1 and os.path.samefile(seen[0], Path.home())
