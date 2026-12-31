"""The Average tab: output name, G2 availability, reader threads."""

import os

import h5py
import pytest

from tests.unit.gui.helpers import GOOD_G2, _file_with_g2, _select_rows, _tab_index
from tests.unit.test_review_r3_average import K
from xpcsviewer import xpcs_viewer as xv
from xpcsviewer.fileIO.hdf_reader import clear_connection_pool
from xpcsviewer.viewer_kernel import ViewerKernel


@pytest.fixture
def viewer_all_good(open_folder, tmp_path):
    for name in ("a.hdf", "b.hdf"):
        _file_with_g2(tmp_path, GOOD_G2, name)
    return open_folder(
        tmp_path, ["a.hdf", "b.hdf"]
    )  # two valid targets: submit_job needs at least two


@pytest.fixture
def viewer_with_files(open_folder, tmp_path):  # b.hdf has no usable G2
    _file_with_g2(tmp_path, GOOD_G2, "a.hdf")
    _file_with_g2(tmp_path, None, "b.hdf")
    return open_folder(tmp_path, ["a.hdf", "b.hdf"])


@pytest.fixture
def viewer_with_broken_file(open_folder, tmp_path):  # b.hdf is not an HDF5 file at all
    _file_with_g2(tmp_path, GOOD_G2, "a.hdf")
    (tmp_path / "b.hdf").write_bytes(b"not an hdf5 file")
    return open_folder(tmp_path, ["a.hdf", "b.hdf"])


def _select_in(view, name):
    model = view.model()
    _select_rows(
        view, [[model.index(r, 0).data() for r in range(model.rowCount())].index(name)]
    )


def _add_target(viewer, name):  # the Add button path
    _select_in(viewer.list_view_source, name)
    viewer.add_target()


def _remove_target_named(viewer, name):
    _select_in(viewer.list_view_target, name)
    viewer.remove_target()


def _break_g2_in_file(viewer, name):  # same names, after the last refresh
    clear_connection_pool()  # h5py cannot reopen a file the pool holds read-only
    with h5py.File(os.path.join(viewer.vk.path, name), "r+") as f:
        del f[K["G2"]]


@pytest.mark.parametrize(
    ("name", "out"),
    [
        ("run", "run.hdf"),
        ("run.h5", "run.h5"),
        ("run.HDF", "run.HDF"),
        ("run.H5", "run.H5"),
        ("run.v2", "run.v2.hdf"),
        ("run.hdf5", "run.hdf5.hdf"),
        ("run.nxs", "run.nxs.hdf"),
    ],
)
def test_suffix_kept_case_insensitive(name, out):
    assert xv._average_output_name(name) == out


@pytest.mark.parametrize(
    "name", ["run", "run.h5", "run.HDF", "run.v2", "run.hdf5", "run.nxs"]
)
def test_every_output_name_is_rediscovered(tmp_path, name):
    out = xv._average_output_name(name)
    (tmp_path / out).write_bytes(b"")
    (tmp_path / "other.txt").write_bytes(b"")  # not a source file
    vk = ViewerKernel(str(tmp_path))
    assert vk.build(path=str(tmp_path))  # the call Reload makes: no filter
    assert list(vk.source) == [out]


def test_nxs_average_survives_reload(viewer_all_good, monkeypatch):
    v = viewer_all_good  # work_dir == vk.path, two valid targets
    v.tabWidget.setCurrentIndex(_tab_index("average"))
    v.avg_save_path.setText(v.vk.path)
    v.avg_save_name.setText("run.nxs")
    v.bx_avg_g2g2err.setChecked(True)
    written = []

    def fake_job(**kw):  # stands in for the worker's output
        open(kw["save_path"], "wb").close()
        written.append(os.path.basename(kw["save_path"]))

    monkeypatch.setattr(v.vk, "submit_job", fake_job)
    v.submit_job()
    assert written == ["run.nxs.hdf"]
    v.reload_source()  # build() with no filter
    assert "run.nxs.hdf" in list(v.vk.source)


def test_g2_box_disabled_when_a_target_lacks_G2(viewer_with_files):
    viewer_with_files.init_average()
    box = viewer_with_files.bx_avg_G2IPIF
    assert not box.isEnabled() and not box.isChecked() and "b.hdf" in box.toolTip()


@pytest.mark.parametrize("shape", [(5, 2, 4, 4), (5, 3, 16)])
def test_wrong_g2_shape_counts_as_lacking(tmp_path, shape):
    assert xv._targets_lacking_g2([_file_with_g2(tmp_path, shape)]) != []


def test_unreadable_target_disables_g2_box(viewer_with_broken_file):
    viewer_with_broken_file.init_average()
    assert not viewer_with_broken_file.bx_avg_G2IPIF.isEnabled()


def test_entering_average_after_loading_elsewhere_refreshes(viewer_with_files, qtbot):
    # files were added on another tab; init_average never ran
    viewer_with_files.tabWidget.setCurrentIndex(_tab_index("average"))
    qtbot.wait(20)
    assert not viewer_with_files.bx_avg_G2IPIF.isEnabled()


def test_removing_the_bad_input_while_on_average_reenables(viewer_with_files, qtbot):
    viewer_with_files.tabWidget.setCurrentIndex(_tab_index("average"))
    qtbot.wait(20)
    _remove_target_named(viewer_with_files, "b.hdf")
    qtbot.wait(20)
    box = viewer_with_files.bx_avg_G2IPIF
    assert box.isEnabled() and not box.isChecked() and box.toolTip() == ""


def test_adding_a_bad_input_while_on_average_disables_and_unchecks(
    viewer_all_good, tmp_path, qtbot
):
    _file_with_g2(
        tmp_path, None, "c.hdf"
    )  # a third file without G2, listed after Reload
    viewer_all_good.reload_source()
    viewer_all_good.tabWidget.setCurrentIndex(_tab_index("average"))
    qtbot.wait(20)
    viewer_all_good.bx_avg_G2IPIF.setChecked(True)
    _add_target(viewer_all_good, "c.hdf")
    qtbot.wait(20)
    assert (
        not viewer_all_good.bx_avg_G2IPIF.isEnabled()
        and not viewer_all_good.bx_avg_G2IPIF.isChecked()
    )


def test_submit_revalidates(viewer_all_good, monkeypatch):
    viewer_all_good.tabWidget.setCurrentIndex(_tab_index("average"))
    viewer_all_good.bx_avg_G2IPIF.setChecked(True)
    _break_g2_in_file(viewer_all_good, "a.hdf")  # after the last refresh, same names
    sent = []
    monkeypatch.setattr(
        viewer_all_good.vk, "submit_job", lambda **kw: sent.append(kw["fields"])
    )
    viewer_all_good.avg_save_path.setText(viewer_all_good.vk.path)
    viewer_all_good.avg_save_name.setText("o.hdf")
    viewer_all_good.bx_avg_g2g2err.setChecked(True)
    viewer_all_good.submit_job()
    assert sent and "G2" not in sent[0]


def test_empty_target_list_enables_the_box(viewer0):
    viewer0.init_average()
    box = viewer0.bx_avg_G2IPIF
    assert box.isEnabled() and box.toolTip() == ""


@pytest.mark.parametrize(("value", "expected"), [(0, None), (2, 2)])
def test_zero_means_automatic(viewer_all_good, monkeypatch, value, expected):
    v = viewer_all_good
    v.avg_save_path.setText(v.vk.path)
    v.avg_save_name.setText("o.hdf")
    v.bx_avg_g2g2err.setChecked(True)
    v.sb_avg_workers.setMaximum(4)  # the real maximum is the machine's core count
    v.sb_avg_workers.setValue(value)
    sent = []
    monkeypatch.setattr(v.vk, "submit_job", lambda **kw: sent.append(kw))
    v.submit_job()
    assert sent[0]["num_workers"] == expected  # 0 ("auto") is passed as None


def test_same_names_in_another_folder_are_checked_again(
    viewer_all_good, open_folder, tmp_path
):
    viewer_all_good.init_average()
    assert viewer_all_good.bx_avg_G2IPIF.isEnabled()
    other = tmp_path / "other"
    other.mkdir()
    for name in ("a.hdf", "b.hdf"):
        _file_with_g2(other, None, name)
    viewer = open_folder(other, ["a.hdf", "b.hdf"])
    viewer.init_average()
    assert not viewer.bx_avg_G2IPIF.isEnabled()


def test_submit_says_that_g2_was_dropped(viewer_all_good, monkeypatch):
    v = viewer_all_good
    v.tabWidget.setCurrentIndex(_tab_index("average"))
    v.bx_avg_G2IPIF.setChecked(True)
    v.bx_avg_g2g2err.setChecked(True)
    _break_g2_in_file(v, "a.hdf")
    monkeypatch.setattr(v.vk, "submit_job", lambda **kw: None)
    v.avg_save_path.setText(v.vk.path)
    v.avg_save_name.setText("o")
    v.submit_job()
    assert v.avg_save_name.text() == "o.hdf"
    message = v.statusbar.currentMessage()
    assert "G2" in message and "a.hdf" in message


@pytest.mark.parametrize("name", ["", ".run", ".hdf"])
def test_name_the_source_list_would_hide_is_refused(viewer_all_good, monkeypatch, name):
    v = viewer_all_good
    v.avg_save_path.setText(v.vk.path)
    v.avg_save_name.setText(name)
    v.bx_avg_g2g2err.setChecked(True)
    sent = []
    monkeypatch.setattr(v.vk, "submit_job", lambda **kw: sent.append(kw))
    v.submit_job()
    assert sent == [] and len(v.vk.target) == 2
    assert "save name" in v.statusbar.currentMessage()


def test_g2_of_a_type_h5py_cannot_read_counts_as_lacking(tmp_path):
    path = _file_with_g2(tmp_path, None)
    with h5py.File(path, "r+") as f:
        space = h5py.h5s.create_simple((5, 3, 4, 4))
        f.pop(K["G2"], None)
        group = f.require_group(os.path.dirname(K["G2"]))
        h5py.h5d.create(
            group.id, os.path.basename(K["G2"]).encode(), h5py.h5t.UNIX_D32LE, space
        )
    assert xv._targets_lacking_g2([path]) == [path]


def test_an_unchanged_list_reports_the_same_files(viewer_with_files):
    first = viewer_with_files._refresh_average_options(force=True)
    assert [os.path.basename(path) for path in first] == ["b.hdf"]
    assert viewer_with_files._refresh_average_options() == first


@pytest.mark.parametrize("on_average", [False, True])
def test_reload_checks_a_replaced_file_again(viewer_with_files, tmp_path, on_average):
    v = viewer_with_files
    v.init_average()
    assert not v.bx_avg_G2IPIF.isEnabled()
    v.tabWidget.setCurrentIndex(_tab_index("average" if on_average else "g2"))
    clear_connection_pool()
    (tmp_path / "b.hdf").unlink()
    _file_with_g2(tmp_path, GOOD_G2, "b.hdf")
    v.reload_source()
    v.tabWidget.setCurrentIndex(_tab_index("average"))
    assert v.bx_avg_G2IPIF.isEnabled()
