import os

import h5py
import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from xpcsviewer.simplemask import SimpleMaskWindow
from xpcsviewer.simplemask.area_mask import EmptyMaskError
from xpcsviewer.simplemask.ui.simplemask_ui import MASK_TABS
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


def test_existing_file_asks_once_on_the_final_name(mask_window, tmp_path, monkeypatch):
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


TAB_FILES, TAB_THRESHOLD, TAB_PIXELS, TAB_PARAMETER, TAB_OUTLIERS = range(5)


def _preview_threshold(w, low=4.0):
    w.mask_tabs.setCurrentIndex(TAB_THRESHOLD)
    w.chk_threshold_low.setChecked(True)
    w.spin_threshold_low.setValue(low)
    w.btn_preview_threshold.click()


def _write_mask_file(path, zeros, dataset="qmap/mask"):
    keep = np.ones((4, 4), np.uint8)
    for r, c in zeros:
        keep[r, c] = 0
    with h5py.File(path, "w") as f:
        f[dataset] = keep
    return str(path)


def _open_file(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))


def test_apply_disabled_until_preview(mask_window):
    w = mask_window
    assert not w.btn_apply_threshold.isEnabled()
    _preview_threshold(w)
    assert w.btn_apply_threshold.isEnabled() and w.has_pending_edits()


def test_tab_switch_drops_preview(mask_window):
    w = mask_window
    _preview_threshold(w)
    w.mask_tabs.setCurrentIndex(TAB_PIXELS)
    assert not w.has_pending_edits()
    w.mask_tabs.setCurrentIndex(TAB_THRESHOLD)
    assert not w.btn_apply_threshold.isEnabled()


def test_threshold_apply_updates_mask_marks_unsaved_and_clears_partition(mask_window):
    w = mask_window
    _preview_threshold(w)
    w.btn_apply_threshold.click()
    assert w.kernel.mask.sum() == 13 and not w.kernel.mask[0, :3].any()
    assert w.has_unsaved_changes() and w.kernel.new_partition is None
    assert not w.btn_apply_threshold.isEnabled() and not w.has_pending_edits()


def test_apply_buttons_follow_the_preview_state(mask_window):
    w = mask_window

    def enabled():
        return [
            t
            for t in ("threshold", "pixels", "parameter", "outliers")
            if getattr(w, f"btn_apply_{t}").isEnabled()
        ]

    assert enabled() == [] and not w.has_pending_edits()
    _preview_threshold(w)
    assert enabled() == ["threshold"] and w._preview[0] == "threshold"
    w.btn_discard_threshold.click()
    assert enabled() == [] and not w.has_pending_edits() and w._preview is None


def test_pixel_list_bad_text_reports_and_changes_nothing(mask_window):
    w = mask_window
    w.mask_tabs.setCurrentIndex(TAB_PIXELS)
    w.text_pixels.setPlainText("1 2 3")
    w.btn_preview_pixels.click()
    assert "odd" in w.status_bar.currentMessage()
    assert not w.btn_apply_pixels.isEnabled() and w.kernel.mask.all()


def test_pixel_list_apply_masks_the_pixel_and_clears_the_text(mask_window):
    w = mask_window
    w.mask_tabs.setCurrentIndex(TAB_PIXELS)
    w.text_pixels.setPlainText("(3, 1)")  # x=3, y=1
    w.btn_preview_pixels.click()
    w.btn_apply_pixels.click()
    assert not w.kernel.mask[1, 3] and w.kernel.mask.sum() == 15
    assert w.text_pixels.toPlainText() == ""


def test_blemish_import_records_source_and_clears_partition(
    mask_window, tmp_path, monkeypatch
):
    w = mask_window
    _open_file(monkeypatch, _write_mask_file(tmp_path / "b.h5", [(0, 1)]))
    w.mask_tabs.setCurrentIndex(TAB_FILES)
    w.btn_load_blemish.click()
    assert w.kernel.blemish_sources() == ("b.h5:/qmap/mask",)
    assert not w.kernel.mask[0, 1] and w.kernel.new_partition is None


def test_bad_blemish_import_changes_nothing(mask_window, tmp_path, monkeypatch):
    w = mask_window
    (tmp_path / "bad.h5").write_bytes(b"not an hdf5 file")
    _open_file(monkeypatch, tmp_path / "bad.h5")
    w.mask_tabs.setCurrentIndex(TAB_FILES)
    w.btn_load_blemish.click()
    assert "bad.h5" in w.status_bar.currentMessage()
    assert w.kernel.blemish_sources() == ()
    assert w.kernel.new_partition is not None and not w.has_unsaved_changes()


def test_parameter_preview_refused_while_geometry_pending(mask_window):
    w = mask_window
    w.mask_tabs.setCurrentIndex(TAB_PARAMETER)
    w.btn_add_parameter_row.click()
    w.kernel.set_geometry_pending(True)
    w.btn_preview_parameter.click()
    assert "geometry" in w.status_bar.currentMessage()
    assert not w.btn_apply_parameter.isEnabled()


@pytest.mark.parametrize("tab", ["threshold", "pixels"])
def test_preview_that_excludes_every_pixel_cannot_be_applied(mask_window, tab):
    w = mask_window
    if tab == "threshold":
        _preview_threshold(w, low=100.0)
    else:
        w.mask_tabs.setCurrentIndex(TAB_PIXELS)
        w.text_pixels.setPlainText(
            " ".join(f"{x} {y}" for y in range(4) for x in range(4))
        )
        w.btn_preview_pixels.click()
    assert "every pixel" in w.status_bar.currentMessage()
    assert not getattr(w, f"btn_apply_{tab}").isEnabled() and w.kernel.mask.all()


def test_all_zero_mask_import_changes_nothing(mask_window, tmp_path, monkeypatch):
    w = mask_window
    ptr, rev = w.kernel.mask_kernel.mask_ptr, w.kernel.mask_kernel.revision
    _open_file(
        monkeypatch,
        _write_mask_file(
            tmp_path / "z.h5", [(r, c) for r in range(4) for c in range(4)]
        ),
    )
    w.mask_tabs.setCurrentIndex(TAB_FILES)
    w.btn_import_mask.click()
    assert "z.h5" in w.status_bar.currentMessage() and w.kernel.mask.all()
    assert (w.kernel.mask_kernel.mask_ptr, w.kernel.mask_kernel.revision) == (ptr, rev)
    assert w.kernel.new_partition is not None and not w.has_unsaved_changes()


def test_apply_refused_by_the_kernel_rolls_back(mask_window, monkeypatch):
    w = mask_window
    _preview_threshold(w)
    ptr, rev = w.kernel.mask_kernel.mask_ptr, w.kernel.mask_kernel.revision

    def refuse(*args, **kwargs):
        raise EmptyMaskError("no valid pixel")

    monkeypatch.setattr(w.kernel, "apply_layer", refuse)
    w.btn_apply_threshold.click()
    assert "every pixel" in w.status_bar.currentMessage() and w.kernel.mask.all()
    assert (w.kernel.mask_kernel.mask_ptr, w.kernel.mask_kernel.revision) == (ptr, rev)
    assert w.kernel.new_partition is not None and not w.has_unsaved_changes()
    # the preview stays so the user can adjust it
    assert w.btn_apply_threshold.isEnabled()


def test_apply_guarded_fails_on_false_and_succeeds_on_none(mask_window):
    w = mask_window
    assert w._apply_guarded("Import", lambda: False) is False
    assert w._apply_guarded("Import", lambda: None) is True
    assert w._apply_guarded("Import", lambda: np.ones(1)) is True


def test_empty_window_has_no_pending_edits(qtbot):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    assert w.kernel is None and w._preview is None and not w.has_pending_edits()
    assert not any(
        getattr(w, f"btn_apply_{t}").isEnabled()
        for t in ("threshold", "pixels", "parameter", "outliers")
    )


def test_pixel_text_survives_a_refused_apply(mask_window, monkeypatch):
    w = mask_window
    w.mask_tabs.setCurrentIndex(TAB_PIXELS)
    w.text_pixels.setPlainText("3 1")
    w.btn_preview_pixels.click()
    monkeypatch.setattr(
        w.kernel,
        "apply_layer",
        lambda *a, **k: (_ for _ in ()).throw(EmptyMaskError("x")),
    )
    w.btn_apply_pixels.click()
    assert w.text_pixels.toPlainText() == "3 1" and w.kernel.mask.all()


def _revision(w):
    return w.kernel.mask_kernel.mask_ptr, w.kernel.mask_kernel.revision


def _preview_pixels(w, text):
    w.mask_tabs.setCurrentIndex(TAB_PIXELS)
    w.text_pixels.setPlainText(text)
    w.btn_preview_pixels.click()


@pytest.mark.parametrize("text", ["", "  \n "])
def test_empty_pixel_text_is_refused_not_applied(mask_window, text):
    w = mask_window
    before = _revision(w)
    _preview_pixels(w, text)
    assert "no pixels" in w.status_bar.currentMessage()
    assert not w.btn_apply_pixels.isEnabled() and _revision(w) == before


def test_empty_pixel_file_is_refused(mask_window, tmp_path, monkeypatch):
    w = mask_window
    (tmp_path / "p.txt").write_text("\n")
    _open_file(monkeypatch, tmp_path / "p.txt")
    w.mask_tabs.setCurrentIndex(TAB_PIXELS)
    w.btn_pixels_load.click()
    assert "no pixels" in w.status_bar.currentMessage()
    assert w.text_pixels.toPlainText() == ""


def test_bad_pixel_file_names_the_file_and_changes_nothing(
    mask_window, tmp_path, monkeypatch
):
    w = mask_window
    (tmp_path / "p.txt").write_text("1 99\n")
    _open_file(monkeypatch, tmp_path / "p.txt")
    w.mask_tabs.setCurrentIndex(TAB_PIXELS)
    w.btn_pixels_load.click()
    assert "p.txt" in w.status_bar.currentMessage()
    assert "outside" in w.status_bar.currentMessage()
    assert w.text_pixels.toPlainText() == ""


def test_pixel_file_reads_back_in_the_chosen_convention(
    mask_window, tmp_path, monkeypatch
):
    w = mask_window
    (tmp_path / "p.txt").write_text("2 4\n")  # row 2, col 4, 1-based
    _open_file(monkeypatch, tmp_path / "p.txt")
    w.mask_tabs.setCurrentIndex(TAB_PIXELS)
    w.chk_pixels_row_col.setChecked(True)
    w.chk_pixels_one_based.setChecked(True)
    w.btn_pixels_load.click()
    w.btn_preview_pixels.click()
    assert w.label_pixels_count.text() == "1 pixel(s)"
    w.btn_apply_pixels.click()
    assert not w.kernel.mask[1, 3] and w.kernel.mask.sum() == 15


def test_add_pixels_follows_the_checkboxes(mask_window):
    w = mask_window
    w.mask_tabs.setCurrentIndex(TAB_PIXELS)
    assert w.mask_tabs.currentIndex() == TAB_PIXELS
    w.chk_pixels_row_col.setChecked(True)
    w.chk_pixels_one_based.setChecked(True)
    w.add_pixels(np.array([[3, 1]]))  # col 3, row 1
    assert w.text_pixels.toPlainText() == "2 4"
    w.btn_preview_pixels.click()
    w.btn_apply_pixels.click()
    assert not w.kernel.mask[1, 3] and w.kernel.mask.sum() == 15
    w.mask_tabs.setCurrentIndex(TAB_FILES)
    assert w.mask_tabs.currentIndex() != TAB_PIXELS


def test_edit_after_preview_drops_it(mask_window):
    w = mask_window
    _preview_pixels(w, "3 1")
    assert w.btn_apply_pixels.isEnabled()
    w.add_pixels(np.array([[0, 0]]))
    assert not w.btn_apply_pixels.isEnabled() and not w.has_pending_edits()
    _preview_threshold(w)
    w.spin_threshold_low.setValue(5.0)
    assert not w.btn_apply_threshold.isEnabled()


def _two_datasets(path):
    keep = np.ones((4, 4), np.uint8)
    other = keep.copy()
    other[2, 2] = 0
    with h5py.File(path, "w") as f:
        f["a"] = keep
        f["b"] = other
    return str(path)


def test_several_datasets_ask_and_cancel_changes_nothing(
    mask_window, tmp_path, monkeypatch
):
    w = mask_window
    _open_file(monkeypatch, _two_datasets(tmp_path / "two.h5"))
    asked = []
    monkeypatch.setattr(w, "_choose_dataset", lambda paths: asked.append(paths))
    before = _revision(w)
    w.mask_tabs.setCurrentIndex(TAB_FILES)
    w.btn_import_mask.click()
    assert asked == [["/a", "/b"]] and _revision(w) == before
    assert "cancelled" in w.status_bar.currentMessage()
    assert w.kernel.mask.all() and not w.has_unsaved_changes()
    monkeypatch.setattr(w, "_choose_dataset", lambda paths: "/b")
    w.btn_import_mask.click()
    assert not w.kernel.mask[2, 2] and w.has_unsaved_changes()


def test_blemish_source_names_the_chosen_dataset(mask_window, tmp_path, monkeypatch):
    w = mask_window
    _open_file(monkeypatch, _two_datasets(tmp_path / "two.h5"))
    monkeypatch.setattr(w, "_choose_dataset", lambda paths: "/b")
    w.btn_load_blemish.click()
    assert w.kernel.blemish_sources() == ("two.h5:/b",)


def test_tiff_import_needs_no_dataset(mask_window, tmp_path, monkeypatch):
    w = mask_window
    keep = np.ones((4, 4), np.uint8)
    keep[3, 0] = 0
    tifffile.imwrite(tmp_path / "m.tif", keep)
    _open_file(monkeypatch, tmp_path / "m.tif")
    monkeypatch.setattr(w, "_choose_dataset", lambda paths: pytest.fail("asked"))
    w.btn_load_blemish.click()
    assert not w.kernel.mask[3, 0]
    assert w.kernel.blemish_sources() == ("m.tif",)


def test_dataset_that_cannot_be_a_mask_is_not_offered(
    mask_window, tmp_path, monkeypatch
):
    w = mask_window
    keep = np.ones((4, 4), np.uint8)
    keep[0, 3] = 0
    with h5py.File(tmp_path / "s.h5", "w") as f:
        f["a"] = np.full((4, 4), b"x", dtype="S1")
        f["b"] = keep
    _open_file(monkeypatch, tmp_path / "s.h5")
    monkeypatch.setattr(w, "_choose_dataset", lambda paths: pytest.fail("asked"))
    w.btn_import_mask.click()
    assert not w.kernel.mask[0, 3]


def test_only_unusable_dataset_is_reported_with_its_reason(
    mask_window, tmp_path, monkeypatch
):
    w = mask_window
    with h5py.File(tmp_path / "s.h5", "w") as f:
        f["a"] = np.full((4, 4), b"x", dtype="S1")
    _open_file(monkeypatch, tmp_path / "s.h5")
    w.btn_import_mask.click()
    assert "Failed to load mask from s.h5" in w.status_bar.currentMessage()
    assert "dtype" in w.status_bar.currentMessage() and w.kernel.mask.all()


def test_all_zero_import_says_it_would_exclude_every_pixel(
    mask_window, tmp_path, monkeypatch
):
    w = mask_window
    _open_file(
        monkeypatch,
        _write_mask_file(
            tmp_path / "z.h5", [(r, c) for r in range(4) for c in range(4)]
        ),
    )
    w.btn_import_mask.click()
    assert "every pixel" in w.status_bar.currentMessage()


def test_threshold_controls_start_at_the_image_range_and_presets_fit(mask_window):
    w = mask_window
    assert not w.chk_threshold_low.isChecked() and not w.chk_threshold_high.isChecked()
    # high is one spinbox step above the maximum, so I < high keeps it
    assert (w.spin_threshold_low.value(), w.spin_threshold_high.value()) == (
        1.0,
        16.000001,
    )
    index = w.combo_threshold_preset.findText("uint32 (4294967295)")
    w.combo_threshold_preset.setCurrentIndex(index)
    assert w.spin_threshold_high.value() == 4294967295.0
    assert w.chk_threshold_high.isChecked() and w.spin_threshold_high.isEnabled()


def test_preview_overlay_separates_new_from_existing_exclusions(mask_window):
    w = mask_window
    w.mask_tabs.setCurrentIndex(TAB_PIXELS)
    w.text_pixels.setPlainText("3 3")
    w.btn_preview_pixels.click()
    w.btn_apply_pixels.click()  # pixel (row 3, col 3) is now excluded
    _preview_threshold(w)  # row 0, cols 0-2 would be added
    shown = np.asarray(w.image_view.getImageItem().image)
    assert shown.shape == (4, 4, 3)
    assert tuple(shown[0, 0]) == (1.0, 0.0, 0.0)
    assert tuple(shown[3, 3]) != (1.0, 0.0, 0.0) and shown[3, 3].max() < 0.5
    w.btn_discard_threshold.click()
    assert np.asarray(w.image_view.getImageItem().image).ndim == 2


def test_undo_and_image_load_drop_the_preview(mask_window):
    w = mask_window
    _preview_threshold(w)
    w.action_undo.trigger()
    assert w._preview is None and not w.btn_apply_threshold.isEnabled()
    _preview_threshold(w)
    w.load_from_viewer(np.arange(1.0, 17.0).reshape(4, 4), dict(GEOMETRY))
    assert w._preview is None and not w.has_pending_edits()
    assert not w.btn_apply_threshold.isEnabled()


def test_geometry_commit_drops_the_preview(mask_window):
    w = mask_window
    _preview_threshold(w)
    w.spin_det_dist.setValue(w.spin_det_dist.value() + 10.0)
    w.action_generate_qmap.trigger()
    assert w._preview is None


def test_apply_of_another_target_drops_the_preview(mask_window):
    w = mask_window
    _preview_threshold(w)
    w.kernel.add_drawing("Rectangle", "exclusive")
    w.action_apply.trigger()
    assert w._preview is None


def test_nonfinite_pixels_are_reported_on_threshold_apply(qtbot):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    image = np.arange(1.0, 17.0).reshape(4, 4)
    image[3, 3] = np.nan
    w.load_from_viewer(image, dict(GEOMETRY))
    assert w.spin_threshold_low.value() == 1.0
    assert 15.0 < w.spin_threshold_high.value() <= 15.00001  # one step above the max
    _preview_threshold(w, low=2.0)
    w.btn_apply_threshold.click()
    assert "1 non-finite" in w.status_bar.currentMessage()
    assert not w.kernel.mask[3, 3]


def _add_parameter_row(w, name, begin, end):
    w.mask_tabs.setCurrentIndex(TAB_PARAMETER)
    w.btn_add_parameter_row.click()
    row = w.table_parameter.rowCount() - 1
    w.table_parameter.cellWidget(row, 0).setCurrentText(name)
    w.table_parameter.cellWidget(row, 2).setValue(begin)
    w.table_parameter.cellWidget(row, 3).setValue(end)
    return row


def test_new_parameter_row_needs_begin_below_end(mask_window):
    w = mask_window
    w.mask_tabs.setCurrentIndex(TAB_PARAMETER)
    w.btn_add_parameter_row.click()
    w.btn_preview_parameter.click()
    assert "begin must be less than end" in w.status_bar.currentMessage()
    assert not w.btn_apply_parameter.isEnabled()


def test_parameter_unit_comes_from_the_qmap_and_is_read_only(mask_window):
    w = mask_window
    row = _add_parameter_row(w, "x", 0.0, 1.0)
    item = w.table_parameter.item(row, 4)
    assert item.text() == w.kernel.qmap_unit["x"]
    assert not item.flags() & Qt.ItemFlag.ItemIsEditable


def test_parameter_preview_apply_keeps_the_range(mask_window):
    w = mask_window
    _add_parameter_row(w, "x", 0.0, 1.0)  # keep columns 0 and 1
    w.btn_preview_parameter.click()
    assert w.btn_apply_parameter.isEnabled() and w.kernel.mask.all()
    w.btn_apply_parameter.click()
    assert w.kernel.mask[:, :2].all() and not w.kernel.mask[:, 2:].any()
    assert w.has_unsaved_changes() and w.kernel.new_partition is None


def test_parameter_row_that_matches_no_pixel_is_reported(mask_window):
    w = mask_window
    _add_parameter_row(w, "x", 10.0, 20.0)
    w.btn_preview_parameter.click()
    assert "row 1" in w.status_bar.currentMessage()
    assert "no pixel" in w.status_bar.currentMessage()
    assert not w.btn_apply_parameter.isEnabled()


# --- pending-edit prompt: apply, continue or cancel before an action ---

PENDING = "_ask_pending_choice"


def _pending(w):
    _preview_threshold(w)
    assert w.has_pending_edits()
    return w


@pytest.mark.parametrize(
    "trigger",
    [
        "btn_compute_partition",
        "action_apply_viewer",
        "btn_export_partition",
        "btn_save_partition",
        "action_save_mask",
    ],
)
def test_cancel_leaves_state(mask_window, monkeypatch, trigger, qtbot):
    w = _pending(mask_window)
    monkeypatch.setattr(w, PENDING, lambda action: "cancel")
    dialogs = []
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *a, **k: (dialogs.append(a), ("", ""))[1],
    )
    partition, mask = w.kernel.new_partition, w.kernel.mask.copy()
    exported = []
    w.qmap_exported.connect(exported.append)
    w.mask_exported.connect(exported.append)
    if trigger.startswith("action"):
        getattr(w, trigger).trigger()
    else:
        getattr(w, trigger).click()
    assert w.kernel.new_partition is partition and np.array_equal(w.kernel.mask, mask)
    assert exported == [] and dialogs == []
    assert w.has_pending_edits() and w.btn_apply_threshold.isEnabled()


def test_apply_and_continue_applies_then_computes(mask_window, monkeypatch):
    w = _pending(mask_window)
    monkeypatch.setattr(w, PENDING, lambda action: "apply")
    w.btn_compute_partition.click()
    assert w.kernel.mask.sum() == 13 and w.kernel.new_partition is not None


def test_continue_without_applying_proceeds_and_keeps_the_preview(
    mask_window, monkeypatch
):
    w = _pending(mask_window)
    monkeypatch.setattr(w, PENDING, lambda action: "continue")
    w.btn_compute_partition.click()
    assert w.kernel.mask.all() and w.has_pending_edits()


def test_apply_before_export_aborts_with_recompute_message(
    mask_window, monkeypatch, qtbot
):
    w = _pending(mask_window)
    monkeypatch.setattr(w, PENDING, lambda action: "apply")
    with qtbot.assertNotEmitted(w.qmap_exported):
        w.btn_export_partition.click()
    assert (
        w.kernel.new_partition is None
        and "compute the partition again" in w.status_bar.currentMessage()
    )


def test_refused_apply_cancels_the_action_and_keeps_the_partition(
    mask_window, monkeypatch
):
    w = _pending(mask_window)
    partition = w.kernel.new_partition
    monkeypatch.setattr(w, PENDING, lambda action: "apply")
    monkeypatch.setattr(w, "_on_apply_threshold", lambda: False)  # a refused Apply
    assert w.resolve_pending_edits("compute the partition") is False
    w.btn_compute_partition.click()
    assert (
        w.kernel.new_partition is partition
        and w.kernel.mask.all()
        and w.has_pending_edits()
    )


def test_stale_enabled_button_does_not_stop_a_pending_drawing(mask_window, monkeypatch):
    w = mask_window
    w.kernel.add_drawing("Rectangle", "exclusive")
    w.btn_apply_threshold.setEnabled(True)  # stale: no threshold preview is current
    ran = []
    monkeypatch.setattr(
        w, "_on_apply_threshold", lambda: ran.append("threshold") or False
    )
    monkeypatch.setattr(w, "_on_apply_drawing", lambda: ran.append("drawing") or True)
    assert w._apply_pending_edits() is True
    assert ran == ["drawing"]  # the dispatch reads the preview state, not the button


def test_stale_disabled_button_does_not_hide_a_current_preview(mask_window):
    w = _pending(mask_window)
    w.btn_apply_threshold.setEnabled(False)  # stale the other way
    assert w._apply_pending_edits() is True and w.kernel.mask.sum() == 13


def test_offscreen_default_is_continue_without_dialog(mask_window):
    w = _pending(mask_window)  # nothing patched: the short-circuit answers
    assert w._ask_pending_choice("compute the partition") == "continue"
    w.btn_compute_partition.click()
    assert w.has_pending_edits() and w.kernel.new_partition is not None


def test_drawn_roi_counts_as_pending(mask_window):
    assert not mask_window.has_pending_edits()
    mask_window.kernel.add_drawing("Rectangle", "exclusive")
    assert mask_window.has_pending_edits()


def test_save_mask_with_a_pending_preview_prompts_before_the_dialog(
    mask_window, monkeypatch, tmp_path
):
    w = _pending(mask_window)
    asked = []
    monkeypatch.setattr(w, PENDING, lambda action: asked.append(action) or "cancel")
    dialogs = []
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *a, **k: (dialogs.append(a), (str(tmp_path / "m.h5"), ""))[1],
    )
    w.action_save_mask.trigger()
    assert len(asked) == 1 and dialogs == [] and not (tmp_path / "m.h5").exists()


def test_save_partition_apply_choice_aborts_with_recompute_message(
    mask_window, monkeypatch, tmp_path
):
    w = _pending(mask_window)
    monkeypatch.setattr(w, PENDING, lambda action: "apply")
    dialogs = []
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *a, **k: (dialogs.append(a), (str(tmp_path / "p.h5"), ""))[1],
    )
    w.btn_save_partition.click()
    assert dialogs == [] and not (tmp_path / "p.h5").exists()
    assert "compute the partition again" in w.status_bar.currentMessage()


def test_draw_mode_combo_sets_shape_mode_and_eraser_stays_erase(mask_window):
    w = mask_window
    assert [w.combo_draw_mode.itemData(i) for i in range(2)] == [
        "exclusive",
        "inclusive",
    ]
    w._on_tool_selected("rectangle")
    w.combo_draw_mode.setCurrentIndex(1)
    w._on_tool_selected("circle")
    w._on_eraser_selected()
    modes = [
        r.sl_mode for k, r in w.kernel.hdl.roi_items.items() if k.startswith("roi_")
    ]
    assert modes == ["exclusive", "inclusive", "erase"]


def _hot_image(w):
    img = np.full((8, 8), 11.0) + (np.arange(64) % 3 - 1).reshape(8, 8)
    img[3, 3] = 1000.0
    w.load_from_viewer(img, {**GEOMETRY, "bcx": 3.5, "bcy": 3.5})
    w.mask_tabs.setCurrentIndex(TAB_OUTLIERS)
    w.combo_outlier_target.setCurrentText("Rings")
    w.combo_outlier_method.setCurrentText("MAD")
    w.spin_outlier_num.setValue(1)
    w.spin_outlier_cutoff.setValue(3.0)


def test_outliers_tab_reports_counts_and_apply_masks(mask_window):
    w = mask_window
    _hot_image(w)
    w.btn_preview_outliers.click()
    message = w.status_bar.currentMessage()
    assert "examined 1" in message
    assert "degenerate 0" in message
    assert "flagged 1" in message
    w.btn_apply_outliers.click()
    assert not w.kernel.mask[3, 3]
    assert w.kernel.mask.sum() == 63


def test_outliers_apply_handler_returns_a_bool(mask_window):
    w = mask_window
    assert w._on_apply_outliers() is False  # no preview yet
    _hot_image(w)
    w.btn_preview_outliers.click()
    assert w._on_apply_outliers() is True
    assert not w.kernel.mask[3, 3]


def test_pending_outlier_preview_is_applied_by_the_prompt(mask_window, monkeypatch):
    w = mask_window
    _hot_image(w)
    w.btn_preview_outliers.click()
    monkeypatch.setattr(w, "_ask_pending_choice", lambda action: "apply")
    assert w.resolve_pending_edits("save the mask") is True
    assert not w.kernel.mask[3, 3]
    assert not w.has_pending_edits()


def test_outliers_buttons_follow_the_preview(mask_window):
    w = mask_window
    _hot_image(w)
    assert not w.btn_apply_outliers.isEnabled()
    w.btn_preview_outliers.click()
    assert w.btn_apply_outliers.isEnabled()
    w.btn_discard_outliers.click()
    assert not w.btn_apply_outliers.isEnabled()
    assert w.kernel.mask.all()


def test_outliers_changing_an_input_drops_the_preview(mask_window):
    w = mask_window
    _hot_image(w)
    w.btn_preview_outliers.click()
    assert w._preview is not None
    w.spin_outlier_cutoff.setValue(4.0)
    assert w._preview is None


def test_outliers_nothing_flagged_is_reported_and_not_previewed(mask_window):
    w = mask_window
    w.load_from_viewer(np.full((8, 8), 5.0), {**GEOMETRY, "bcx": 3.5, "bcy": 3.5})
    w.mask_tabs.setCurrentIndex(TAB_OUTLIERS)
    w.combo_outlier_method.setCurrentText("MAD")
    w.spin_outlier_num.setValue(1)
    w.btn_preview_outliers.click()
    message = w.status_bar.currentMessage()
    assert "degenerate 1" in message
    assert "flagged 0" in message
    assert w._preview is None
    assert w._on_apply_outliers() is False


def test_outliers_refused_without_a_qmap_geometry(mask_window):
    w = mask_window
    _hot_image(w)
    w.kernel.set_geometry_pending(True)
    w.btn_preview_outliers.click()
    assert "geometry" in w.status_bar.currentMessage()
    assert w._preview is None


def test_outliers_boxes_use_a_region_and_apply_removes_it(mask_window):
    w = mask_window
    _hot_image(w)
    w.combo_outlier_target.setCurrentText("Boxes")
    assert w.spin_outlier_num.value() == 32
    assert w.btn_outlier_region.isEnabled()
    w.combo_outlier_target.setCurrentText("Rings")
    assert not w.btn_outlier_region.isEnabled()
    assert w.spin_outlier_num.value() == 180
    w.combo_outlier_target.setCurrentText("Boxes")
    w.spin_outlier_num.setValue(8)
    w.btn_outlier_region.setChecked(True)
    assert "outlier_region" in w.image_view.roi_items
    # no drawing is pending because of the region rectangle
    assert not w.kernel.drawable_masks()
    roi = w.image_view.roi_items["outlier_region"]
    roi.setPos((0.0, 0.0))
    roi.setSize((8.0, 8.0))
    w.btn_preview_outliers.click()
    assert "flagged 1" in w.status_bar.currentMessage()
    w.btn_apply_outliers.click()
    assert not w.kernel.mask[3, 3]
    assert "outlier_region" not in w.image_view.roi_items
    assert not w.btn_outlier_region.isChecked()


def test_outliers_too_many_boxes_are_refused_in_the_status_bar(mask_window):
    w = mask_window
    w.load_from_viewer(
        np.full((600, 600), 5.0), {**GEOMETRY, "bcx": 299.5, "bcy": 299.5}
    )
    w.mask_tabs.setCurrentIndex(TAB_OUTLIERS)
    w.combo_outlier_target.setCurrentText("Boxes")
    w.spin_outlier_num.setValue(1)  # 360 000 boxes
    w.btn_preview_outliers.click()
    message = w.status_bar.currentMessage()
    assert "360000 boxes" in message and "at most 250000" in message
    assert w._preview is None and w.kernel.mask.all()


def test_outlier_count_spin_is_capped_at_the_ring_limit(mask_window):
    w = mask_window
    assert w.spin_outlier_num.maximum() == 10_000


def test_outlier_region_button_is_unchecked_when_the_viewer_clears_the_image(
    mask_window,
):
    w = mask_window
    _hot_image(w)
    w.combo_outlier_target.setCurrentText("Boxes")
    w.btn_outlier_region.setChecked(True)
    assert "outlier_region" in w.image_view.roi_items
    w.load_from_viewer(None, {})
    assert not w.btn_outlier_region.isChecked()
    assert "outlier_region" not in w.image_view.roi_items


def test_outliers_region_outside_the_image_is_refused(mask_window):
    w = mask_window
    _hot_image(w)
    w.combo_outlier_target.setCurrentText("Boxes")
    w.btn_outlier_region.setChecked(True)
    roi = w.image_view.roi_items["outlier_region"]
    roi.setPos((100.0, 100.0))
    roi.setSize((5.0, 5.0))
    w.btn_preview_outliers.click()
    assert "region" in w.status_bar.currentMessage()
    assert w._preview is None


def test_outliers_apply_that_would_leave_no_valid_pixel_is_refused(
    mask_window, monkeypatch
):
    w = mask_window
    _hot_image(w)
    w.btn_preview_outliers.click()

    def refuse(*args, **kwargs):
        raise EmptyMaskError("would exclude every pixel")

    monkeypatch.setattr(w.kernel, "apply_layer", refuse)
    assert w._on_apply_outliers() is False
    assert "every pixel" in w.status_bar.currentMessage()
    assert w._preview is not None  # still previewed, nothing applied
    assert w.kernel.mask.all()


def test_outliers_moving_the_region_drops_the_preview(mask_window):
    w = mask_window
    img = np.full((16, 16), 11.0) + (np.arange(256) % 3 - 1).reshape(16, 16)
    img[1, 13] = 1000.0  # inside the first region
    img[8, 2] = 1000.0  # inside the region it is moved to
    w.load_from_viewer(img, {**GEOMETRY, "bcx": 7.5, "bcy": 7.5})
    w.mask_tabs.setCurrentIndex(TAB_OUTLIERS)
    w.combo_outlier_target.setCurrentText("Boxes")
    w.combo_outlier_method.setCurrentText("MAD")
    w.spin_outlier_num.setValue(8)
    w.btn_outlier_region.setChecked(True)
    roi = w.image_view.roi_items["outlier_region"]
    roi.setPos((8.0, 0.0))
    roi.setSize((8.0, 8.0))
    w.btn_preview_outliers.click()
    assert w._preview is not None
    assert "flagged 1" in w.status_bar.currentMessage()

    roi.setPos((0.0, 8.0))  # the region now covers (8, 2) instead of (1, 13)
    assert w._preview is None
    assert not w.btn_apply_outliers.isEnabled()
    assert w._on_apply_outliers() is False
    assert w.kernel.mask.all()

    w.btn_preview_outliers.click()
    w.btn_apply_outliers.click()
    assert not w.kernel.mask[8, 2]
    assert w.kernel.mask[1, 13]


def test_threshold_bounds_enabled_at_their_start_values_exclude_nothing(qtbot):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    image = np.linspace(0.1234567, 0.9876543, 16).reshape(4, 4)
    w.load_from_viewer(image, dict(GEOMETRY))
    assert w.spin_threshold_low.value() <= image.min()  # floored, not rounded up
    assert w.spin_threshold_high.value() > image.max()  # I < high keeps the maximum
    w.mask_tabs.setCurrentIndex(TAB_THRESHOLD)
    w.chk_threshold_low.setChecked(True)
    w.chk_threshold_high.setChecked(True)
    w.btn_preview_threshold.click()
    assert "0 more pixel(s) excluded" in w.status_bar.currentMessage()


def test_nonfinite_count_ignores_pixels_that_were_already_excluded(qtbot):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    image = np.arange(1.0, 17.0).reshape(4, 4)
    image[3, 3] = np.nan
    image[0, 0] = np.inf
    w.load_from_viewer(image, dict(GEOMETRY))
    _preview_pixels(w, "0 0")  # x=0, y=0: the inf pixel
    w.btn_apply_pixels.click()
    _preview_threshold(w, low=2.0)
    w.btn_apply_threshold.click()
    assert "1 non-finite" in w.status_bar.currentMessage()


def test_chooser_recheck_abort_says_so(mask_window, tmp_path, monkeypatch):
    w = mask_window
    _open_file(monkeypatch, _two_datasets(tmp_path / "two.h5"))

    def choose_while_loading(paths):
        w._raw_file_worker = object()  # a raw load started behind the modal
        return "/b"

    monkeypatch.setattr(w, "_choose_dataset", choose_while_loading)
    before = _revision(w)
    w.mask_tabs.setCurrentIndex(TAB_FILES)
    w.btn_import_mask.click()
    w._raw_file_worker = None
    assert _revision(w) == before
    assert "two.h5" in w.status_bar.currentMessage()
    assert "changed" in w.status_bar.currentMessage()


def test_refused_pending_drawing_says_what_was_applied_and_cancelled(
    mask_window, monkeypatch
):
    w = mask_window
    _preview_threshold(w, low=4.0)  # excludes the three pixels below 4
    roi = w.kernel.add_drawing("Rectangle", "exclusive")
    roi.setPos((0.0, 0.0))
    roi.setSize((4.0, 4.0))  # covers every remaining pixel
    monkeypatch.setattr(w, "_ask_pending_choice", lambda action: "apply")
    assert w.resolve_pending_edits("save the mask") is False
    message = w.status_bar.currentMessage()
    assert "threshold" in message and "already applied" in message
    assert "cancelled" in message
    assert int(w.kernel.mask.sum()) == 13  # the threshold state is in the history


def test_chooser_does_not_apply_a_mask_to_replacement_data_of_the_same_shape(
    mask_window, tmp_path, monkeypatch
):
    from xpcsviewer.simplemask.area_mask import MaskAssemble

    w = mask_window
    _open_file(monkeypatch, _two_datasets(tmp_path / "two.h5"))
    replacement = {}

    def choose_after_new_data(paths):
        # the editor keeps the outer kernel and installs a new mask_kernel
        kernel = w.kernel
        kernel.mask_kernel = replacement["mk"] = MaskAssemble(
            kernel.shape, kernel.detector_image
        )
        return "/b"

    monkeypatch.setattr(w, "_choose_dataset", choose_after_new_data)
    w.mask_tabs.setCurrentIndex(TAB_FILES)
    w.btn_import_mask.click()
    assert w.kernel.mask_kernel is replacement["mk"]
    assert replacement["mk"].revision == 0 and w.kernel.mask.all()
    assert "abandoned" in w.status_bar.currentMessage()
    assert "two.h5" in w.status_bar.currentMessage()


def _float32_pair():
    image = np.full((4, 4), 99.0, np.float32)
    image[0, 0] = 100.0
    return image


@pytest.mark.parametrize(
    "image",
    [
        _float32_pair(),
        np.linspace(1.0, 16777216.0, 16, dtype=np.float32).reshape(4, 4),
        np.arange(1, 17, dtype=np.int32).reshape(4, 4),
        (np.arange(1, 17) * 2.0**56).reshape(4, 4),  # beyond 2**53
        np.full((4, 4), 1.7e308),
        np.full((4, 4), 5.0, np.float32),
    ],
    ids=["f32-100", "f32-2**24", "int32", "f64-2**56", "f64-1.7e308", "f32-constant"],
)
def test_bounds_enabled_at_their_start_values_exclude_nothing_for_any_dtype(
    qtbot, image
):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    w.load_from_viewer(image, dict(GEOMETRY))
    w.mask_tabs.setCurrentIndex(TAB_THRESHOLD)
    w.chk_threshold_low.setChecked(True)
    w.chk_threshold_high.setChecked(True)
    w.btn_preview_threshold.click()
    assert "0 more pixel(s) excluded" in w.status_bar.currentMessage()


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Apply and continue", "apply"),
        ("Continue without applying", "continue"),
        ("Cancel", "cancel"),
    ],
)
def test_pending_edit_prompt_maps_each_button(
    mask_window, monkeypatch, label, expected
):
    # The real dialog is built; only the modal loop is replaced by a click. The
    # headless short-circuit reads the environment at call time, so defeating it
    # does not change the platform plugin that is already running.
    monkeypatch.delenv("XPCSVIEWER_TEST_MODE", raising=False)
    monkeypatch.setenv("QT_QPA_PLATFORM", "xcb")
    clicked = []

    def click(box):
        wanted = [b for b in box.buttons() if b.text().replace("&", "") == label]
        assert len(wanted) == 1
        clicked.append(wanted[0])
        return 0

    monkeypatch.setattr(QMessageBox, "exec", click)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: clicked[0])
    assert mask_window._ask_pending_choice("save") == expected


def test_pending_edit_prompt_is_skipped_headless(mask_window, monkeypatch):
    monkeypatch.setattr(
        QMessageBox, "exec", lambda box: pytest.fail("the modal must not open")
    )
    assert mask_window._ask_pending_choice("save") == "continue"


@pytest.mark.parametrize(("accepted", "expected"), [(False, None), (True, "/b")])
def test_dataset_chooser_returns_the_item_only_when_accepted(
    mask_window, monkeypatch, accepted, expected
):
    shown = []

    def get_item(parent, title, label, items, current, editable):
        shown.append((items, editable))
        return "/b", accepted

    monkeypatch.setattr(QInputDialog, "getItem", get_item)
    assert mask_window._choose_dataset(["/a", "/b"]) == expected
    assert shown == [(["/a", "/b"], False)]  # a dataset must be one of the list


def test_pixel_list_tab_can_be_queried(mask_window):
    mask_window.mask_tabs.setCurrentIndex(MASK_TABS.index("Pixel list"))
    assert mask_window.pixel_list_active()
    mask_window.mask_tabs.setCurrentIndex(MASK_TABS.index("Files"))
    assert not mask_window.pixel_list_active()


def test_raw_masked_channel_shows_the_preview(mask_window):
    combo = mask_window.raw_frame_display
    with QSignalBlocker(combo):
        combo.setCurrentIndex(combo.findData("masked"))
    mask_window._raw_preview_image = np.full((4, 4), 5.0)
    mask_window.spin_threshold_low.setValue(2.0)
    mask_window.chk_threshold_low.setChecked(True)
    mask_window.btn_preview_threshold.click()  # excludes pixel (0, 0), value 1
    assert mask_window.has_pending_edits()
    assert mask_window.image_view.image[0, 0].tolist() == [1.0, 0.0, 0.0]


def test_side_only_history_steps_are_unsaved_changes(
    mask_window, tmp_path, monkeypatch
):
    path = tmp_path / "blemish.h5"  # excludes nothing: only the provenance changes
    with h5py.File(path, "w") as f:
        f["mask"] = np.ones((4, 4), np.uint8)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    mask_window.btn_load_blemish.click()
    for action in ("undo", "redo", "reset"):
        mask_window.mark_saved()
        mask_window._on_mask_action(action)
        assert mask_window.has_unsaved_changes(), action


def test_threshold_apply_reports_zero_nonfinite_pixels(mask_window):
    mask_window.spin_threshold_low.setValue(2.0)
    mask_window.chk_threshold_low.setChecked(True)
    mask_window.btn_preview_threshold.click()
    mask_window.btn_apply_threshold.click()
    assert "0 non-finite" in mask_window.status_bar.currentMessage()


def test_outlier_search_that_flags_everything_still_reports_its_counts(mask_window):
    w = mask_window
    w.combo_outlier_target.setCurrentText("Rings")
    w.combo_outlier_method.setCurrentText("MAD")
    w.spin_outlier_num.setValue(1)
    w.spin_outlier_cutoff.setValue(0.1)  # no value of 1..16 equals the median
    w.btn_preview_outliers.click()
    message = w.status_bar.currentMessage()
    assert "exclude every pixel" in message and "16" in message
    assert not w.btn_apply_outliers.isEnabled()
