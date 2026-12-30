"""Bugs found by the 2026-12-08 upstream parity check."""

import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from tests.unit.test_review_r3_average import _write_nexus
from xpcsviewer.fileIO.hdf_reader import clear_connection_pool, put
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
    kind,
    tmp_path,
    monkeypatch,
    partials,
    fields=("g2", "g2_err"),
    labels=None,
    name_on_disk=PARTIAL,
    shapes=None,
    err_shapes=None,
    arrays=None,
    n_jobs=1,
    step=1 / 64,
):
    """Average one fake-read file per entry of ``partials``; return the output.

    ``partials[i]`` is the (value, error) file *i* holds, None, or "unreadable"
    for a file the job must reject. Each input is a real HDF5 file holding the
    same numbers, so the output starts as a copy. File *i* has its own main g2,
    ``1 + i*step``, so the averaged g2 shows which files went into it.
    """
    names = [f"f{i}_0001.h5" for i in range(len(partials))]
    labels = [None] * len(partials) if labels is None else labels
    shapes = [(2, 3, 1)] * len(partials) if shapes is None else shapes
    err_shapes = shapes if err_shapes is None else err_shapes
    accepted = sum(p != "unreadable" for p in partials)
    for name, pair, label, shape, err_shape in zip(
        names, partials, labels, shapes, err_shapes, strict=True
    ):
        with h5py.File(tmp_path / name, "w") as f:
            if pair is not None and pair != "unreadable":
                f[name_on_disk] = np.full(shape, pair[0])
                if pair[1] is not None:
                    f[f"{name_on_disk}_err"] = np.full(
                        err_shape, 0.0 if isinstance(pair[1], str) else pair[1]
                    )
            if label is not None:
                f[f"{name_on_disk}_labels"] = label

    def _fake_xf(path, fields=None):
        i = int(os.path.basename(path)[1])
        pair = partials[i]
        if pair == "unreadable":
            raise OSError("cannot read this one")
        value, err = (None, None) if pair is None else pair
        curves = None if value is None else np.full(shapes[i], value)
        errors = None if err is None else np.full(err_shapes[i], err)
        if arrays is not None:
            curves, errors = arrays[i]
        return SimpleNamespace(
            g2=np.full((3, 1), 1 + i * step),
            g2_err=np.full((3, 1), 0.01),
            saxs_1d={"data_raw": np.ones(2)},
            abs_cross_section_scale=1.0,
            G2=np.ones((3, 3, 2, 2)),  # delays, channels, y, x
            g2_partial=curves,
            g2_partial_err=errors,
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
        assert job.n_accepted == accepted
    else:
        at.do_average(
            names,
            work_dir=str(tmp_path),
            save_path=str(out),
            fields=list(fields),
            n_jobs=n_jobs,
        )
    return h5py.File(out, "r")


BOTH_G2 = 1 + 1 / 128  # main g2 of _average's files 0 and 1, averaged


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
    window.tabWidget.setCurrentIndex(0)  # a tab that loads on add
    view = window.list_view_source
    view.selectionModel().select(
        view.model().index(0, 0), view.selectionModel().SelectionFlag.Select
    )
    warned = []
    window.toast_manager = SimpleNamespace(show_warning=warned.append)

    window.add_target()

    assert len(window.vk.target) == 0
    message = window.statusbar.currentMessage()
    assert message.startswith("Not loaded: derived.hdf")
    assert "derived G2 export" in message
    assert warned == [message]  # outlives a background plot's own status


# ------------------------------------------------------------ review findings
def test_unreadable_old_name_does_not_hide_the_current_one(tmp_path):
    path = tmp_path / "a.hdf"
    with h5py.File(path, "w") as f:
        f[PARTIAL] = np.full((2, 3, 1), 1.5)
        f.create_group(OLD_PARTIAL)  # present but not a dataset
    xf = XpcsFile.__new__(XpcsFile)
    xf.__dict__["fname"] = str(path)

    np.testing.assert_array_equal(xf.g2_partial, np.full((2, 3, 1), 1.5))


def _loader(path):
    xf = XpcsFile.__new__(XpcsFile)  # only the lazy loader is under test
    xf.__dict__.update(fname=str(path), g2=np.ones((3, 1)))
    return xf


def test_requested_partial_fields_follow_the_family(tmp_path):
    path = tmp_path / "a.hdf"
    _write_nexus(path)
    with h5py.File(path, "a") as f:
        _write_mixed_family(f)
    requested = ["g2_partial_labels", "g2_partial_err", "G2"]

    xf = XpcsFile(str(path), fields=requested)

    np.testing.assert_array_equal(xf.g2_partial_labels, [10, 20])
    np.testing.assert_allclose(xf.g2_partial_err, 0.1)
    np.testing.assert_allclose(xf.g2_partial, 1.5)
    assert "G2" in xf.__dict__  # other extra fields are still read up front
    assert requested == ["g2_partial_labels", "g2_partial_err", "G2"]


def _count_reads(monkeypatch):
    """Every dataset name the lazy loader asks ``get`` for, in order."""
    module = sys.modules[XpcsFile.__module__]
    real_get, reads = module.get, []

    def counting_get(fname, fields, *args, **kwargs):
        reads.extend(fields)
        return real_get(fname, fields, *args, **kwargs)

    monkeypatch.setattr(module, "get", counting_get)
    return reads


_FAMILY = {"": np.ones((2, 3, 1)), "_err": np.ones((2, 3, 1)), "_labels": [1, 2]}


@pytest.mark.parametrize("broken", ["_err", "_labels"])
def test_unreadable_partial_dataset_is_not_taken_for_absent(tmp_path, caplog, broken):
    from xpcsviewer.module.average_toolbox import _read_partials

    caplog.set_level(logging.WARNING)
    path = tmp_path / "a.hdf"
    with h5py.File(path, "w") as f:
        for suffix, value in _FAMILY.items():
            if suffix == broken:
                f.create_group(f"{PARTIAL}{suffix}")  # present but not a dataset
            else:
                f[f"{PARTIAL}{suffix}"] = value

    assert _read_partials(_loader(path), "a.hdf") == ()  # unusable, not absent
    assert "partial g2 of a.hdf left out" in caplog.text


def test_unreadable_curves_are_unusable_and_name_the_file(
    tmp_path, monkeypatch, caplog
):
    from xpcsviewer.module.average_toolbox import _read_partials

    caplog.set_level(logging.WARNING)
    path = tmp_path / "curves.hdf"
    with h5py.File(path, "w") as f:
        f.create_group(PARTIAL)

    reads = _count_reads(monkeypatch)

    assert _read_partials(_loader(path), "curves.hdf") == ()  # not absent

    # the reader's own pool message aside, one warning, and it blames the curves
    ours = [
        r.getMessage()
        for r in caplog.records
        if r.name != "xpcsviewer.fileIO.hdf_reader"
    ]
    assert len(ours) == 1, ours
    assert ours[0].startswith("partial g2 of curves.hdf left out: ")
    assert "Cannot load g2_partial:" in ours[0]
    assert "g2_partial_err" not in caplog.text
    assert reads == ["g2_partial"]


@pytest.mark.parametrize("key", ["g2_partial_err", "g2_partial_labels"])
def test_failed_partial_read_is_raised_and_not_cached(tmp_path, key):
    path = tmp_path / "a.hdf"
    name = f"{PARTIAL}{key.removeprefix('g2_partial')}"
    with h5py.File(path, "w") as f:
        f[PARTIAL] = _FAMILY[""]
        f.create_group(name)
    xf = _loader(path)

    for _ in range(2):
        with pytest.raises(ValueError, match=f"Cannot load {key}") as error:
            getattr(xf, key)
        assert error.value.__cause__ is not None


def test_absent_partial_labels_stay_quiet(tmp_path, caplog):
    from xpcsviewer.module.average_toolbox import _read_partials

    caplog.set_level(logging.WARNING)
    path = tmp_path / "a.hdf"
    with h5py.File(path, "w") as f:
        f[PARTIAL] = _FAMILY[""]
        f[f"{PARTIAL}_err"] = _FAMILY["_err"]

    values, errors, labels = _read_partials(_loader(path), "a.hdf")
    assert labels is None
    assert not caplog.records


@pytest.mark.parametrize("first", ["g2_partial", "g2_partial_labels"])
@pytest.mark.parametrize("name", [PARTIAL, OLD_PARTIAL])
def test_partial_curves_are_read_once(tmp_path, monkeypatch, name, first):
    path = tmp_path / "a.hdf"
    with h5py.File(path, "w") as f:
        for suffix, value in _FAMILY.items():
            f[f"{name}{suffix}"] = value
    reads = _count_reads(monkeypatch)
    xf = _loader(path)
    getattr(xf, first)
    np.testing.assert_array_equal(xf.g2_partial, _FAMILY[""])
    np.testing.assert_array_equal(xf.g2_partial_labels, [1, 2])

    assert reads.count("g2_partial" if name == PARTIAL else "g2_partial_segments") == 1


def test_other_family_never_supplies_errors_or_labels(tmp_path):
    path = tmp_path / "a.hdf"
    with h5py.File(path, "w") as f:
        f[PARTIAL] = _FAMILY[""]
        f[f"{OLD_PARTIAL}_err"] = _FAMILY["_err"]
        f[f"{OLD_PARTIAL}_labels"] = _FAMILY["_labels"]
    xf = _loader(path)

    assert xf.g2_partial_err is None
    assert xf.g2_partial_labels is None
    np.testing.assert_array_equal(xf.g2_partial, _FAMILY[""])


_VLEN = h5py.vlen_dtype(np.int32)


@pytest.mark.parametrize(
    ("dtype", "rows"),
    [
        (np.int32, [1, 2]),
        ("S2", [b"a", b"bb"]),
        (_VLEN, [[1], [2, 3]]),
        (_VLEN, [[1], [2]]),
        (_VLEN, [[1, 2], [3, 4]]),
    ],
    ids=["int", "bytes", "vlen_ragged", "vlen_one", "vlen_two"],
)
def test_partial_labels_are_written_as_stored(tmp_path, dtype, rows):
    with h5py.File(tmp_path / "in.h5", "w") as f:
        stored = f.create_dataset("labels", (2,), dtype=dtype)
        for i, row in enumerate(rows):
            stored[i] = row
        labels = stored[()]
    curves = np.ones((2, 3, 1))
    result = {}

    at._finish_partials(result, {"partials": [curves, curves, labels]}, 1)
    put(tmp_path / "out.h5", result, mode="alias")

    with h5py.File(tmp_path / "out.h5") as f:
        out = f[f"{PARTIAL}_labels"]
        assert out.shape == (2,)
        assert out.dtype == labels.dtype
        assert h5py.check_vlen_dtype(out.dtype) == h5py.check_vlen_dtype(labels.dtype)
        for got, row in zip(out[()], rows, strict=True):
            np.testing.assert_array_equal(got, row)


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
        np.testing.assert_allclose(out["/xpcs/multitau/normalized_g2"][()], BOTH_G2)


@pytest.mark.parametrize("kind", ["class", "standalone"])
@pytest.mark.parametrize(
    ("labels", "kept"),
    [
        ([[1, 2], [1, 2]], True),
        ([None, None], True),
        ([[1, 2], [3, 4]], False),
        ([[1, 2], None], False),
    ],
)
def test_partial_g2_needs_matching_segment_labels(
    tmp_path, monkeypatch, caplog, kind, labels, kept
):
    caplog.set_level(logging.WARNING, logger=TARGET)
    pairs = [(1.0, 0.03), (2.0, 0.04)]
    with _average(kind, tmp_path, monkeypatch, pairs, labels=labels) as out:
        assert (PARTIAL in out) is kept
        assert (f"{PARTIAL}_err" in out) is kept
        assert (f"{PARTIAL}_labels" in out) is (kept and labels[0] is not None)
        if kept:
            np.testing.assert_allclose(out[PARTIAL][()], 1.5)
    warning = "segment labels differ between f0_0001.h5 and f1_0001.h5"
    assert (warning in caplog.text) is not kept


@pytest.mark.parametrize("kind", ["class", "standalone"])
def test_incomparable_labels_drop_partials_not_the_file(tmp_path, monkeypatch, kind):
    compound = np.array([(1,), (2,)], dtype=[("frame", "i4")])
    pairs = [(1.0, 0.03), (2.0, 0.04)]
    labels = [[1, 2], compound]
    with _average(kind, tmp_path, monkeypatch, pairs, labels=labels) as out:
        assert PARTIAL not in out
        np.testing.assert_allclose(out["/xpcs/multitau/normalized_g2"][()], BOTH_G2)


@pytest.mark.parametrize("kind", ["class", "standalone"])
@pytest.mark.parametrize(
    ("shape", "err_shape", "label"),
    [
        ((2, 4, 1), None, None),  # lag axis does not match g2 (3, 1)
        ((3, 1), None, None),  # not 3-D
        ((2, 3, 1), (2, 3, 2), None),  # errors shaped differently
        ((2, 3, 1), None, [1, 2, 3]),
    ],  # 3 labels for 2 segments
    ids=["lag_axis", "rank", "err_shape", "label_length"],
)
def test_partials_inconsistent_with_their_own_file_are_left_out(
    tmp_path, monkeypatch, caplog, kind, shape, err_shape, label
):
    # every input carries the same defect, so only the per-file check catches it
    caplog.set_level(logging.WARNING, logger=TARGET)
    pairs = [(1.0, 0.03), (2.0, 0.04)]
    with _average(
        kind,
        tmp_path,
        monkeypatch,
        pairs,
        labels=[label, label],
        shapes=[shape, shape],
        err_shapes=[err_shape or shape] * 2,
    ) as out:
        assert PARTIAL not in out and f"{PARTIAL}_err" not in out
        np.testing.assert_allclose(out["/xpcs/multitau/normalized_g2"][()], BOTH_G2)
    assert "f0_0001.h5" in caplog.text  # the first input is checked too


_OK = np.ones((2, 3, 1))
_TEXT = np.full((2, 3, 1), b"1.5")  # right shape; converts to 1.5 under float64
_COMPOUND = np.zeros((2, 3, 1), dtype=[("v", "f8")])
BAD_PARTIALS = {
    "text_values": (_TEXT, _OK),
    "compound_values": (_COMPOUND, _OK),
    "complex_values": (_OK.astype(complex), _OK),
    "text_errors": (_OK, _TEXT),
    "compound_errors": (_OK, _COMPOUND),
}


@pytest.mark.parametrize(
    ("values", "errors", "labels", "reason"),
    [
        (np.ones((3, 1)), None, None, "2-D"),
        (np.ones((2, 4, 1)), None, None, "does not match g2 shape"),
        (_TEXT, None, None, "values are not numeric"),
        (_COMPOUND, _OK, None, "values are not numeric"),
        (_OK.astype(complex), None, None, "values are not numeric"),
        (_OK, np.ones((2, 3, 2)), None, "errors shape"),
        (_OK, _TEXT, None, "errors are not numeric"),
        (_OK, _COMPOUND, None, "errors are not numeric"),
        (_OK, None, np.zeros((2, 2)), "labels are not 1-D"),
        (_OK, None, [1, 2, 3], "3 labels for 2 segments"),
        (_OK.astype(np.int32), _OK, None, None),
        (np.full((2, 3, 1), np.nan), _OK, np.array([b"a", b"b"]), None),
    ],
)
def test_partial_problem_names_the_first_defect(values, errors, labels, reason):
    from xpcsviewer.module.average_checks import g2_partial_problem

    got = g2_partial_problem(values, errors, labels, (3, 1))
    assert got is None if reason is None else reason in got


@pytest.mark.parametrize(
    ("curves", "errors"),
    [(None, _OK), (None, None)],
    ids=["no_curves", "neither"],
)
def test_absent_partials_are_quiet(caplog, curves, errors):
    # a file without partials is normal: None, and no warning (master returns None here)
    from types import SimpleNamespace

    from xpcsviewer.module.average_toolbox import _read_partials

    caplog.set_level(logging.WARNING, logger=TARGET)
    xf = SimpleNamespace(
        g2=np.ones((3, 1)),
        g2_partial=curves,
        g2_partial_err=errors,
        g2_partial_labels=None,
        fname="f0_0001.h5",
    )
    assert _read_partials(xf, "f0_0001.h5") is None
    assert not caplog.records


@pytest.mark.parametrize("kind", ["class", "standalone"])
@pytest.mark.parametrize("case", sorted(BAD_PARTIALS))
@pytest.mark.parametrize("bad", [(0, 1), (1,)], ids=["every_input", "second_only"])
def test_right_shaped_non_numeric_partials_are_left_out(
    tmp_path, monkeypatch, caplog, kind, case, bad
):
    # the main average must survive: only the optional partials are refused
    caplog.set_level(logging.WARNING, logger=TARGET)
    good = (np.full((2, 3, 1), 1.0), np.full((2, 3, 1), 0.03))
    arrays = [BAD_PARTIALS[case] if i in bad else good for i in (0, 1)]
    pairs = [(1.0, 0.03), (2.0, 0.04)]
    with _average(kind, tmp_path, monkeypatch, pairs, arrays=arrays) as out:
        assert PARTIAL not in out and f"{PARTIAL}_err" not in out
        np.testing.assert_allclose(out["/xpcs/multitau/normalized_g2"][()], BOTH_G2)
    assert f"partial g2 of f{bad[0]}_0001.h5 left out" in caplog.text
    assert "not numeric" in caplog.text


@pytest.mark.parametrize("kind", ["class", "standalone"])
@pytest.mark.parametrize("fields", [("g2", "g2_err"), ("G2",)])
def test_unlabelled_inputs_average_by_position_and_say_so(
    tmp_path, monkeypatch, caplog, kind, fields
):
    caplog.set_level(logging.WARNING, logger=TARGET)
    pairs = [(1.0, 0.03), (2.0, 0.04)]
    with _average(kind, tmp_path, monkeypatch, pairs, fields=fields) as out:
        np.testing.assert_allclose(out[PARTIAL][()], 1.5)
        assert f"{PARTIAL}_labels" not in out
    assert caplog.text.count("by segment position") == 1


@pytest.mark.parametrize("kind", ["class", "standalone"])
def test_average_of_legacy_inputs_writes_one_canonical_family(
    tmp_path, monkeypatch, kind
):
    pairs = [(1.0, 0.03), (2.0, 0.04)]
    with _average(
        kind,
        tmp_path,
        monkeypatch,
        pairs,
        labels=[[1, 2], [1, 2]],
        name_on_disk=OLD_PARTIAL,
    ) as out:
        np.testing.assert_allclose(out[PARTIAL][()], 1.5)
        np.testing.assert_array_equal(out[f"{PARTIAL}_labels"][()], [1, 2])
        legacy = (OLD_PARTIAL, f"{OLD_PARTIAL}_err", f"{OLD_PARTIAL}_labels")
        assert not [name for name in legacy if name in out]


def _write_mixed_family(f):
    f[OLD_PARTIAL] = np.full((2, 3, 1), 1.5)
    f[f"{OLD_PARTIAL}_err"] = np.full((2, 3, 1), 0.1)
    f[f"{OLD_PARTIAL}_labels"] = [10, 20]
    # same shapes, other family, no canonical curves
    f[f"{PARTIAL}_err"] = np.full((2, 3, 1), 9.0)
    f[f"{PARTIAL}_labels"] = [7, 8]


def test_partial_family_is_read_as_one(tmp_path):
    path = tmp_path / "a.hdf"
    with h5py.File(path, "w") as f:
        _write_mixed_family(f)
    xf = XpcsFile.__new__(XpcsFile)  # only the lazy loader is under test
    xf.__dict__["fname"] = str(path)

    # labels first: the family must not depend on which key is read first
    np.testing.assert_array_equal(xf.g2_partial_labels, [10, 20])
    np.testing.assert_allclose(xf.g2_partial_err, 0.1)
    np.testing.assert_allclose(xf.g2_partial, 1.5)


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


def test_report_key_never_reuses_an_entry():
    from xpcsviewer.helper.utils import report_key

    xf = SimpleNamespace(label="a", fname="a.hdf")
    report = {"a": 1, "a (a.hdf)": 2}

    assert report_key(report, xf) not in report


# --------------------------------------------------- review of the pull request
@pytest.mark.parametrize("kind", ["class", "standalone"])
@pytest.mark.parametrize("second", [(2.0, 0.04), None])
def test_old_name_partials_do_not_survive_in_the_average(
    tmp_path, monkeypatch, kind, second
):
    pairs = [(1.0, 0.03), second]
    labels = [[1, 2], [1, 2]]
    with _average(
        kind, tmp_path, monkeypatch, pairs, labels=labels, name_on_disk=OLD_PARTIAL
    ) as out:
        assert OLD_PARTIAL not in out
        assert f"{OLD_PARTIAL}_err" not in out
        assert (PARTIAL in out) is (second is not None)


@pytest.mark.parametrize("kind", ["class", "standalone"])
def test_partial_g2_is_dropped_when_shapes_differ(tmp_path, monkeypatch, kind):
    pairs = [(1.0, 0.03), (2.0, 0.04)]
    shapes = [(2, 3, 1), (1, 3, 1)]  # would broadcast into the first
    with _average(kind, tmp_path, monkeypatch, pairs, shapes=shapes) as out:
        assert PARTIAL not in out


@pytest.mark.parametrize("kind", ["class", "standalone"])
def test_partial_g2_mean_counts_only_accepted_files(tmp_path, monkeypatch, kind):
    pairs = [(1.0, 0.03), "unreadable", (2.0, 0.04)]
    with _average(kind, tmp_path, monkeypatch, pairs) as out:
        np.testing.assert_allclose(out[PARTIAL][()], 1.5)
        np.testing.assert_allclose(out[f"{PARTIAL}_err"][()], 0.025)


_PAIR, _NO_ERRORS = (1.0, 0.03), (1.0, None)
NOT_IN_EVERY = "partial g2 is not in every input; leaving it out"


def _average_log(route, kind, tmp_path, monkeypatch, caplog, partials, **kwargs):
    """``_average`` over the in-process or pooled route: its output's partial
    names and the warnings logged."""
    pooled = route == "pooled"
    # the class picks its route from the machine; the standalone pool forks
    monkeypatch.setattr(
        f"{TARGET}.MemoryMonitor.is_memory_pressure_high", lambda *a: not pooled
    )
    monkeypatch.setattr(f"{TARGET}.multiprocessing.cpu_count", lambda: 4)
    monkeypatch.setattr(f"{TARGET}.create_pool", ThreadPoolExecutor)
    caplog.set_level(logging.INFO, logger=TARGET)
    n_jobs = 2 if pooled else 1
    step = 1 / 256  # eight files stay inside the baseline window
    with _average(
        kind, tmp_path, monkeypatch, partials, n_jobs=n_jobs, step=step, **kwargs
    ) as out:
        written = [name for name in (PARTIAL, f"{PARTIAL}_err") if name in out]
        # every file is in the average: only the partials are left out
        every = 1 + step * (len(partials) - 1) / 2
        np.testing.assert_allclose(out["/xpcs/multitau/normalized_g2"][()], every)
    assert ("Using parallel processing" in caplog.text) is pooled
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    return written, [w for w in warnings if "partial g2" in w]


def _no_errors(i):
    return f"partial g2 of f{i}_0001.h5 left out: no partial errors"


@pytest.mark.parametrize("route", ["in_process", "pooled"])
@pytest.mark.parametrize("kind", ["class", "standalone"])
@pytest.mark.parametrize(
    ("partials", "expected"),
    [
        ([None] + [_PAIR] * 7, [NOT_IN_EVERY]),
        ([None, None, _PAIR, None] + [_PAIR] * 4, [NOT_IN_EVERY]),
        ([_PAIR] * 7 + [None], [NOT_IN_EVERY]),
        ([_PAIR] * 7 + [_NO_ERRORS], [_no_errors(7), NOT_IN_EVERY]),
        ([_NO_ERRORS] + [_PAIR] * 7, [_no_errors(0)]),
        ([None, _NO_ERRORS] + [None] * 6, [_no_errors(1), NOT_IN_EVERY]),
    ],
    ids=[
        "none_first",
        "none_first_mixed",
        "none_last",
        "errors_last",
        "errors_first",
        "none_first_then_no_errors",
    ],
)
def test_average_says_why_it_has_no_partial_g2(
    tmp_path, monkeypatch, caplog, route, kind, partials, expected
):
    written, warnings = _average_log(
        route, kind, tmp_path, monkeypatch, caplog, partials
    )
    assert written == []
    # a pool reads files out of order, so per-file lines may come in any order
    assert sorted(warnings) == sorted(expected)


@pytest.mark.parametrize("route", ["in_process", "pooled"])
@pytest.mark.parametrize("kind", ["class", "standalone"])
def test_average_of_files_without_partial_g2_is_quiet(
    tmp_path, monkeypatch, caplog, route, kind
):
    written, warnings = _average_log(
        route, kind, tmp_path, monkeypatch, caplog, [None] * 8
    )
    assert written == [] and warnings == []


@pytest.mark.parametrize("route", ["in_process", "pooled"])
@pytest.mark.parametrize("kind", ["class", "standalone"])
def test_average_warns_once_after_a_label_mismatch(
    tmp_path, monkeypatch, caplog, route, kind
):
    partials = [_PAIR] * 3 + [None, _NO_ERRORS] + [_PAIR] * 3
    labels = [[1, 2], [3, 4], [5, 6], None, None, [1, 2], [1, 2], [1, 2]]
    written, warnings = _average_log(
        route, kind, tmp_path, monkeypatch, caplog, partials, labels=labels
    )
    assert written == []
    mismatch = (
        "partial g2 left out: segment labels differ between f0_0001.h5 and f1_0001.h5"
    )
    assert sorted(warnings) == sorted([mismatch, _no_errors(4)])


def test_old_names_are_read_for_values_errors_and_labels(tmp_path):
    path = tmp_path / "a.hdf"
    with h5py.File(path, "w") as f:
        f[OLD_PARTIAL] = np.full((2, 3, 1), 1.5)
        f[f"{OLD_PARTIAL}_err"] = np.full((2, 3, 1), 0.5)
        f[f"{OLD_PARTIAL}_labels"] = np.array([1, 2])
    xf = XpcsFile.__new__(XpcsFile)
    xf.__dict__["fname"] = str(path)

    np.testing.assert_array_equal(xf.g2_partial_err, np.full((2, 3, 1), 0.5))
    np.testing.assert_array_equal(xf.g2_partial_labels, [1, 2])


def _same_label_files(*names):
    return [
        SimpleNamespace(
            fname=name,
            label="same",
            fit_summary={"tauq_success": name == "a"},
            fit_tauq=lambda *a, **k: None,
            get_fitting_info=lambda mode, name=name: name,
        )
        for name in names
    ]


def test_tauq_summary_keeps_files_that_share_a_label(tmp_path, monkeypatch, qapp):
    from contextlib import nullcontext

    files = _same_label_files("a", "b", "refused-1", "refused-2")
    kernel = ViewerKernel(str(tmp_path))
    monkeypatch.setattr(kernel, "get_xf_list", lambda *a, **k: files)
    vk = "xpcsviewer.viewer_kernel"
    monkeypatch.setattr(f"{vk}._diffusion_fit", lambda xf: ({}, None))
    monkeypatch.setattr(
        f"{vk}._diffusion_axis_problem",
        lambda xf: xf.fname if xf.fname.startswith("refused") else None,
    )
    monkeypatch.setattr(f"{vk}._diffusion_fits_shown", lambda _: nullcontext())
    monkeypatch.setattr(
        f"{vk}._get_module", lambda _: SimpleNamespace(plot=lambda *a, **k: None)
    )

    assert len(kernel.plot_tauq()) == 4


def test_a_deferred_load_keeps_its_reason(tmp_path):
    _regroup_export(tmp_path / "derived.hdf")
    kernel = ViewerKernel(str(tmp_path))
    assert kernel.add_target(["derived.hdf"], preload=False) == {}

    assert kernel.get_xf_list() == []
    assert "derived G2 export" in kernel.load_failures(["derived.hdf"])["derived.hdf"]

    kernel.remove_target(["derived.hdf"])
    assert kernel.load_failures(["derived.hdf"]) == {}


def test_average_tab_add_says_why_a_file_cannot_be_read(qtbot, tmp_path):
    from xpcsviewer.xpcs_viewer import XpcsViewer, tab_mapping

    _regroup_export(tmp_path / "derived.hdf")
    window = XpcsViewer(path=str(tmp_path))
    qtbot.addWidget(window)
    window.tabWidget.setCurrentIndex(
        next(i for i, name in tab_mapping.items() if name == "average")
    )
    view = window.list_view_source
    view.selectionModel().select(
        view.model().index(0, 0), view.selectionModel().SelectionFlag.Select
    )
    warned = []
    window.toast_manager = SimpleNamespace(show_warning=warned.append)

    window.add_target()

    assert list(window.vk.target) == ["derived.hdf"]  # deferred: it stays listed
    assert len(warned) == 1
    assert "derived G2 export" in warned[0]
