import os

import numpy as np
import pytest
import tifffile
from PySide6.QtWidgets import QFileDialog, QMessageBox

from xpcsviewer.simplemask import SimpleMaskWindow
from xpcsviewer.simplemask.area_mask import EmptyMaskError
from xpcsviewer.utils.atomic_publish import file_identity

GEOMETRY = {
    "bcx": 1.501,
    "bcy": 1.5,
    "det_dist": 5000.0,
    "pix_dim": 0.075,
    "energy": 10.0,
}


@pytest.fixture
def mask_window(qtbot):  # 4x4 image 1..16 with a computed partition
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    window.load_from_viewer(np.arange(1.0, 17.0).reshape(4, 4), dict(GEOMETRY))
    for spin, value in (
        (window.spin_dq_num, 2),
        (window.spin_sq_num, 2),
        (window.spin_dp_num, 1),
        (window.spin_sp_num, 1),
    ):
        spin.setValue(value)
    window.btn_compute_partition.click()
    assert window.kernel.new_partition is not None
    return window


def _choose(monkeypatch, path, seen=None):
    def pick(*a, **k):
        if seen is not None:
            seen.append(k)
        return (str(path), "")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", pick)


def _answer(monkeypatch, button):
    asked = []
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or button
    )
    return asked


def _no_question(monkeypatch):
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: pytest.fail("unexpected question")
    )


def _stub_save(monkeypatch, window):  # records the call and writes nothing
    calls = []
    monkeypatch.setattr(
        window.kernel, "save_mask", lambda *a, **k: calls.append((a, k))
    )
    return calls


def _bump_mtime(path):
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))


def test_native_overwrite_question_is_suppressed(mask_window, tmp_path, monkeypatch):
    seen = []
    _choose(monkeypatch, tmp_path / "m.h5", seen)
    _no_question(monkeypatch)
    _stub_save(monkeypatch, mask_window)
    mask_window.action_save_mask.trigger()
    assert seen[0]["options"] & QFileDialog.Option.DontConfirmOverwrite


def test_new_name_is_published_without_replace(mask_window, tmp_path, monkeypatch):
    _choose(monkeypatch, tmp_path / "m")  # no suffix: .h5 is added
    _no_question(monkeypatch)
    calls = _stub_save(monkeypatch, mask_window)
    mask_window.action_save_mask.trigger()
    ((args, kw),) = calls
    assert args[0] == str(tmp_path / "m.h5")
    assert (
        kw["replace"] is False
        and kw["confirmed_identity"] is None
        and kw["fmt"] == "hdf5"
    )


def test_existing_file_asks_once_on_the_final_name(
    mask_window, tmp_path, monkeypatch
):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")
    _choose(monkeypatch, tmp_path / "m")  # the question names m.h5, not m
    asked = _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    calls = _stub_save(monkeypatch, mask_window)
    mask_window.action_save_mask.trigger()
    assert len(asked) == 1 and "m.h5" in asked[0]
    ((args, kw),) = calls
    assert (
        args[0] == str(dst)
        and kw["replace"] is True
        and kw["confirmed_identity"] == file_identity(dst)
    )


def test_confirmed_overwrite_writes_the_mask(mask_window, tmp_path, monkeypatch):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")
    _choose(monkeypatch, dst)
    _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    mask_window.mark_unsaved()
    mask_window.action_save_mask.trigger()
    assert dst.read_bytes()[:4] == b"\x89HDF" and not mask_window.has_unsaved_changes()


def test_declined_overwrite_saves_nothing(mask_window, tmp_path, monkeypatch):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")
    _choose(monkeypatch, dst)
    _answer(monkeypatch, QMessageBox.StandardButton.No)
    calls = _stub_save(monkeypatch, mask_window)
    mask_window.mark_unsaved()
    mask_window.action_save_mask.trigger()
    assert (
        calls == [] and dst.read_bytes() == b"old" and mask_window.has_unsaved_changes()
    )


def test_cancel_writes_nothing(mask_window, tmp_path, monkeypatch):
    _choose(monkeypatch, "")
    calls = _stub_save(monkeypatch, mask_window)
    mask_window.action_save_mask.trigger()
    assert calls == [] and list(tmp_path.iterdir()) == []


def test_file_appearing_after_the_chooser_is_not_clobbered(
    mask_window, tmp_path, monkeypatch
):
    dst = tmp_path / "m.h5"
    _choose(monkeypatch, dst)
    _no_question(monkeypatch)
    real = mask_window.kernel.save_mask
    monkeypatch.setattr(
        mask_window.kernel,
        "save_mask",
        lambda *a, **k: (dst.write_bytes(b"theirs"), real(*a, **k))[1],
    )
    mask_window.mark_unsaved()
    mask_window.action_save_mask.trigger()
    assert dst.read_bytes() == b"theirs" and mask_window.has_unsaved_changes()
    assert str(dst) in mask_window.status_bar.currentMessage()


def test_file_changed_during_the_question_is_not_overwritten(
    mask_window, tmp_path, monkeypatch
):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")
    _choose(monkeypatch, dst)

    def yes_after_a_change(*a, **k):
        _bump_mtime(dst)  # someone else touched the file after its identity was taken
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", yes_after_a_change)
    mask_window.mark_unsaved()
    mask_window.action_save_mask.trigger()
    assert dst.read_bytes() == b"old" and mask_window.has_unsaved_changes()
    assert "changed after you confirmed" in mask_window.status_bar.currentMessage()


def test_file_deleted_during_the_question_is_not_recreated(
    mask_window, tmp_path, monkeypatch
):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")
    _choose(monkeypatch, dst)

    def yes_after_a_delete(*a, **k):
        dst.unlink()  # the user confirmed this file; it is gone before the save
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", yes_after_a_delete)
    mask_window.mark_unsaved()
    mask_window.action_save_mask.trigger()
    assert not dst.exists() and mask_window.has_unsaved_changes()
    assert "changed after you confirmed" in mask_window.status_bar.currentMessage()


@pytest.mark.parametrize("name", ["m.tif", "m.tiff"])
def test_tiff_suffix_writes_lzw_tiff(mask_window, monkeypatch, tmp_path, name):
    _choose(monkeypatch, tmp_path / name)
    _no_question(monkeypatch)
    mask_window.action_save_mask.trigger()
    with tifffile.TiffFile(tmp_path / name) as t:
        assert t.pages[0].compression == tifffile.COMPRESSION.LZW
        assert t.asarray().dtype == np.uint8 and t.asarray().all()


def test_draw_covering_everything_keeps_rois(mask_window, monkeypatch):
    w = mask_window
    w.kernel.add_drawing("Rectangle", "exclusive")
    monkeypatch.setattr(
        w.kernel, "drawable_masks", lambda: [("exclusive", np.ones((4, 4), bool))]
    )
    ptr, rev = w.kernel.mask_kernel.mask_ptr, w.kernel.mask_kernel.revision
    w.action_apply.trigger()
    assert any(key.startswith("roi_") for key in w.kernel.hdl.roi_items)
    assert "every pixel" in w.status_bar.currentMessage()
    assert w.kernel.mask.all()
    assert (w.kernel.mask_kernel.mask_ptr, w.kernel.mask_kernel.revision) == (ptr, rev)
    assert w.kernel.new_partition is not None and not w.has_unsaved_changes()


def test_successful_draw_apply_clears_rois_after_commit(mask_window):
    w = mask_window
    w.kernel.add_drawing("Rectangle", "exclusive")
    w.action_apply.trigger()
    assert not any(key.startswith("roi_") for key in w.kernel.hdl.roi_items)
    assert w.has_unsaved_changes()


def test_apply_guarded_treats_only_false_as_failure(mask_window):
    w = mask_window
    w.status_bar.clearMessage()
    assert w._apply_guarded("x", lambda: None) is True
    assert w._apply_guarded("x", lambda: 0) is True
    assert w._apply_guarded("x", lambda: False) is False
    assert w.status_bar.currentMessage() == ""


def test_apply_guarded_reports_an_empty_mask(mask_window):
    def refuse():
        raise EmptyMaskError("nothing left")

    assert mask_window._apply_guarded("Threshold", refuse) is False
    assert mask_window.status_bar.currentMessage() == (
        "Threshold: this edit would exclude every pixel; nothing applied"
    )
