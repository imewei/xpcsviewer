"""Bugs found by the 2026-12-08 upstream parity check."""

import os
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from xpcsviewer.fileIO.hdf_reader import clear_connection_pool
from xpcsviewer.gui.state.session_manager import FileEntry, SessionState
from xpcsviewer.module import average_toolbox as at
from xpcsviewer.viewer_kernel import ViewerKernel
from xpcsviewer.xpcs_file import XpcsFile

TARGET = "xpcsviewer.module.average_toolbox"
PARTIAL = "/xpcs/multitau/normalized_g2_partial"
OLD_PARTIAL = "/xpcs/multitau/normalized_g2_segments"


@pytest.fixture(autouse=True)
def _fresh_pool():
    clear_connection_pool()
    yield
    clear_connection_pool()


# ---------------------------------------------------------------- label style
def test_label_style_reaches_the_loaded_files(tmp_path, monkeypatch):
    seen = []

    def _fake_xf(fname, **kwargs):
        seen.append(kwargs.get("label_style"))
        return SimpleNamespace(fname=fname, fit_summary=None)

    monkeypatch.setattr("xpcsviewer.file_locator.XF", _fake_xf)
    (tmp_path / "a.hdf").touch()
    kernel = ViewerKernel(str(tmp_path), label_style="0,2")
    kernel.add_target(["a.hdf"])
    kernel.get_xf_list()

    assert seen
    assert set(seen) == {"0,2"}


def test_window_hands_its_label_style_to_the_kernel(qtbot, tmp_path):
    from xpcsviewer.xpcs_viewer import XpcsViewer

    window = XpcsViewer(path=str(tmp_path), label_style="0,2")
    qtbot.addWidget(window)

    assert window.vk.label_style == "0,2"


def test_fit_report_keeps_files_that_share_a_label(tmp_path, monkeypatch, qapp):
    files = [
        SimpleNamespace(
            fname=f"{tmp_path}/{name}",
            label="same",
            get_fitting_info=lambda mode, name=name: name,
        )
        for name in ("x/a.hdf", "y/a.hdf", "z/a.hdf")
    ]
    kernel = ViewerKernel(str(tmp_path))
    monkeypatch.setattr(kernel, "get_xf_list", lambda *a, **k: files)
    shown = {}
    monkeypatch.setattr(
        "xpcsviewer.viewer_kernel.pg.DataTreeWidget",
        lambda data: (
            shown.update(data)
            or SimpleNamespace(setWindowTitle=lambda _: None, resize=lambda *_: None)
        ),
    )
    kernel.get_fitting_tree([])

    assert sorted(shown.values()) == ["x/a.hdf", "y/a.hdf", "z/a.hdf"]


# ------------------------------------------------------------- partial g2 name
@pytest.mark.parametrize("name", [PARTIAL, OLD_PARTIAL])
def test_partial_g2_is_read_under_either_dataset_name(tmp_path, name):
    path = tmp_path / "a.hdf"
    with h5py.File(path, "w") as f:
        f[name] = np.full((2, 3, 1), 1.5)
    xf = XpcsFile.__new__(XpcsFile)  # only the lazy loader is under test
    xf.__dict__["fname"] = str(path)

    np.testing.assert_array_equal(xf.g2_partial, np.full((2, 3, 1), 1.5))
    assert xf.g2_partial_err is None


# ---------------------------------------------------------- averaged partials
def _average(
    kind, tmp_path, monkeypatch, partials, fields=("g2", "g2_err"), labels=None
):
    """Average one fake-read file per entry of ``partials``; return the output.

    ``partials[i]`` is the (value, error) file *i* holds, or None. Each input is
    a real HDF5 file holding the same numbers, so the output starts as a copy.
    """
    names = [f"f{i}_0001.h5" for i in range(len(partials))]
    labels = [None] * len(partials) if labels is None else labels
    for name, pair, label in zip(names, partials, labels, strict=True):
        with h5py.File(tmp_path / name, "w") as f:
            if pair is not None:
                f[PARTIAL] = np.full((2, 3, 1), pair[0])
                f[f"{PARTIAL}_err"] = np.full(
                    (2, 3, 1), 0.0 if isinstance(pair[1], str) else pair[1]
                )
            if label is not None:
                f[f"{PARTIAL}_labels"] = label

    def _fake_xf(path, fields=None):
        i = int(os.path.basename(path)[1])
        pair = partials[i]
        value, err = (None, None) if pair is None else pair
        return SimpleNamespace(
            g2=np.ones((3, 1)),
            g2_err=np.full((3, 1), 0.01),
            saxs_1d={"data_raw": np.ones(2)},
            abs_cross_section_scale=1.0,
            g2_partial=None if value is None else np.full((2, 3, 1), value),
            g2_partial_err=None if err is None else np.full((2, 3, 1), err),
            g2_partial_labels=None if labels[i] is None else np.array(labels[i]),
            t_el=np.array([0.01, 0.1]),
            dqlist=np.array([0.1, 0.2]),
            clear_cache=lambda: None,
        )

    monkeypatch.setattr(f"{TARGET}.XF", _fake_xf)
    out = tmp_path / "out.h5"
    if kind == "class":
        job = at.AverageToolbox(work_dir=str(tmp_path), flist=names, jid=1)
        job.do_average(save_path=str(out), fields=list(fields))
        assert job.n_accepted == len(names)
    else:
        at.do_average(
            names,
            work_dir=str(tmp_path),
            save_path=str(out),
            fields=list(fields),
            n_jobs=1,
        )
    return h5py.File(out, "r")


@pytest.mark.parametrize("kind", ["class", "standalone"])
def test_partial_g2_is_averaged(tmp_path, monkeypatch, kind):
    with _average(kind, tmp_path, monkeypatch, [(1.0, 0.03), (2.0, 0.04)]) as out:
        np.testing.assert_allclose(out[PARTIAL][()], 1.5)
        np.testing.assert_allclose(out[f"{PARTIAL}_err"][()], 0.025)  # quadrature


@pytest.mark.parametrize("kind", ["class", "standalone"])
@pytest.mark.parametrize("partials", [[(1.0, 0.03), None], [None, (2.0, 0.04)]])
def test_partial_g2_is_dropped_when_an_input_lacks_it(
    tmp_path, monkeypatch, kind, partials
):
    # never one input's curves presented as the average
    with _average(kind, tmp_path, monkeypatch, partials) as out:
        assert PARTIAL not in out
        assert f"{PARTIAL}_err" not in out


def test_partial_g2_is_left_alone_when_g2_is_not_averaged(tmp_path, monkeypatch):
    pairs = [(1.0, 0.03), (2.0, 0.04)]
    with _average("standalone", tmp_path, monkeypatch, pairs, ["saxs_1d"]) as out:
        np.testing.assert_allclose(out[PARTIAL][()], 1.0)


# ------------------------------------------------- a file that does not load
def _regroup_export(path):
    with h5py.File(path, "w") as f:
        f.attrs["xpcsviewer_artifact"] = "g2_regroup"
        f["/xpcs/multitau/normalized_g2"] = np.ones((3, 1))
        f["/qmap/static_roi_map"] = np.ones((4, 4), dtype=np.int32)
        f["/qmap/dynamic_roi_map"] = np.ones((4, 4), dtype=np.int32)


def test_add_target_says_why_a_regroup_export_is_left_out(qtbot, tmp_path):
    from xpcsviewer.xpcs_viewer import XpcsViewer

    _regroup_export(tmp_path / "derived.hdf")
    window = XpcsViewer(path=str(tmp_path))
    qtbot.addWidget(window)
    view = window.list_view_source
    view.selectionModel().select(
        view.model().index(0, 0), view.selectionModel().SelectionFlag.Select
    )

    window.add_target()

    assert len(window.vk.target) == 0
    message = window.statusbar.currentMessage()
    assert message.startswith("Not loaded: derived.hdf")
    assert "derived G2 export" in message


# ------------------------------------------------------------ review findings
def test_unreadable_old_name_does_not_hide_the_current_one(tmp_path):
    path = tmp_path / "a.hdf"
    with h5py.File(path, "w") as f:
        f[PARTIAL] = np.full((2, 3, 1), 1.5)
        f.create_group(OLD_PARTIAL)  # present but not a dataset
    xf = XpcsFile.__new__(XpcsFile)
    xf.__dict__["fname"] = str(path)

    np.testing.assert_array_equal(xf.g2_partial, np.full((2, 3, 1), 1.5))


def test_label_positions_out_of_range_are_skipped():
    # the one XpcsFile labels with; the package re-exports another create_id
    from xpcsviewer._xpcs_file_module import create_id

    with pytest.warns(UserWarning, match="out of range"):
        assert create_id("sample_long_scan.hdf", label_style="0,-99") == "sample"
    assert create_id("sample_long_scan.hdf", label_style="-1") == "scan"


@pytest.mark.parametrize("kind", ["class", "standalone"])
def test_bad_partial_data_keeps_the_file_in_the_average(tmp_path, monkeypatch, kind):
    with _average(kind, tmp_path, monkeypatch, [(1.0, 0.03), (2.0, "bad")]) as out:
        assert PARTIAL not in out


@pytest.mark.parametrize(
    ("labels", "kept"),
    [([[1, 2], [1, 2]], True), ([[1, 2], [3, 4]], False), ([[1, 2], None], False)],
)
def test_partial_labels_survive_only_if_every_input_agrees(
    tmp_path, monkeypatch, labels, kept
):
    pairs = [(1.0, 0.03), (2.0, 0.04)]
    with _average("standalone", tmp_path, monkeypatch, pairs, labels=labels) as out:
        assert (f"{PARTIAL}_labels" in out) is kept


def test_session_restore_warns_about_a_file_it_cannot_load(qtbot, tmp_path):
    from xpcsviewer.xpcs_viewer import XpcsViewer

    _regroup_export(tmp_path / "derived.hdf")
    window = XpcsViewer(path=str(tmp_path))
    qtbot.addWidget(window)
    session = SessionState(
        data_path=str(tmp_path),
        target_files=[FileEntry(path=str(tmp_path / "derived.hdf"), order=0)],
    )
    shown = []
    window.session_manager = SimpleNamespace(
        load_session=lambda: session, get_warnings=list
    )
    window.toast_manager = SimpleNamespace(show_warning=shown.append)

    window._restore_session()

    assert any("derived G2 export" in message for message in shown)


def test_labels_that_cannot_be_compared_do_not_stop_the_average(tmp_path, monkeypatch):
    compound = np.array([(1,), (2,)], dtype=[("frame", "i4")])
    pairs = [(1.0, 0.03), (2.0, 0.04)]
    labels = [[1, 2], compound]
    with _average("standalone", tmp_path, monkeypatch, pairs, labels=labels) as out:
        np.testing.assert_allclose(out[PARTIAL][()], 1.5)
        assert f"{PARTIAL}_labels" not in out


def test_report_key_never_reuses_an_entry():
    from xpcsviewer.viewer_kernel import _report_key

    xf = SimpleNamespace(label="a", fname="a.hdf")
    report = {"a": 1, "a (a.hdf)": 2}

    assert _report_key(report, xf) not in report
