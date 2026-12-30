"""GUI tests for SimpleMask window integration.

Tests the SimpleMask window launch, data loading, and basic interactions
from the XPCS Viewer.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtWidgets import QFileDialog, QMessageBox

import xpcsviewer.simplemask.reader as reader_pkg
import xpcsviewer.simplemask.simplemask_window as window_module
from tests.unit.simplemask._result_files import make_result_h5
from tests.unit.simplemask.conftest import (
    _image_file,
    _vds_scan,
    _write_raw_scan,
    symlink_or_skip,
)
from tests.unit.simplemask.reader.conftest import (  # noqa: F401 (a fixture)
    fake_timepix,
    raw_frame,
    rigaku_words,
)
from xpcsviewer.simplemask import SimpleMaskWindow, simplemask_kernel
from xpcsviewer.simplemask.partition_file import (
    PartitionUnavailableError,
    read_partition_file,
)
from xpcsviewer.simplemask.qmap import compute_qmap, compute_reflection_qmap
from xpcsviewer.simplemask.raw_file_worker import load_raw_average
from xpcsviewer.simplemask.reader.beamlines.xpcs_result import UNKNOWN_FRAMES_NOTE
from xpcsviewer.simplemask.reader.formats.rigaku import LAYOUT_BIX
from xpcsviewer.simplemask.utils import PartitionValidationError
from xpcsviewer.utils.atomic_publish import file_identity

# The last bit of log10 differs between CPUs.
DISPLAY_RTOL = 1e-12


@pytest.fixture
def partition_window(qtbot):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    window.load_from_viewer(
        np.full((4, 4), 10.0),
        {
            "bcx": 1.501,
            "bcy": 1.5,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        },
    )
    window.spin_dq_num.setValue(2)
    window.spin_sq_num.setValue(2)
    window.spin_dp_num.setValue(1)
    window.spin_sp_num.setValue(1)
    assert window.kernel is not None
    window.btn_compute_partition.click()
    assert window.kernel.new_partition is not None
    return window


@pytest.fixture
def grid_window(qtbot):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    window.load_from_viewer(
        np.full((8, 8), 10.0),
        {
            "bcx": 4.0,
            "bcy": 4.0,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        },
    )
    for spin, n in (
        (window.spin_dq_num, 2),
        (window.spin_sq_num, 4),
        (window.spin_dp_num, 1),
        (window.spin_sp_num, 1),
    ):
        spin.setValue(n)
    window.btn_compute_partition.click()
    assert window.kernel.new_partition is not None
    return window


def test_window_reports_validation_failure(grid_window, monkeypatch):
    shown = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *a, **k: shown.append(a[2])
    )

    def refuse(*a, **k):
        grid_window.kernel.invalidate_partition()
        raise PartitionValidationError("static bin 2 spans dynamic bins 1 and 2")

    monkeypatch.setattr(grid_window.kernel, "compute_partition", refuse)
    grid_window.btn_compute_partition.click()
    assert len(shown) == 1 and "static bin 2 spans dynamic bins 1 and 2" in shown[0]
    assert grid_window.kernel.new_partition is None
    assert not grid_window.btn_export_partition.isEnabled()


@pytest.fixture
def raw_editor(qtbot, tmp_path):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    workers = []
    window.thread_pool = SimpleNamespace(start=workers.append)
    source = _write_raw_scan(tmp_path / "first.h5", np.full((2, 4, 4), 11))
    window.load_from_raw_file(source, "APS_8IDI")
    workers.pop().run()
    return window, workers, source


def _mask_one_pixel(window):
    invalid = np.zeros((4, 4), dtype=bool)
    invalid[0, 1] = True
    window.kernel.mask_kernel.evaluate("mask_draw", arr=invalid)
    window.kernel.mask_apply("mask_draw")
    assert not window.kernel.mask[0, 1]
    window.mark_unsaved()


def test_raw_browse_uses_full_stack_and_preserves_calibration_input(qtbot, tmp_path):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    path = _write_raw_scan(
        tmp_path / "scan.h5", np.array([[[10, 10]], [[20, 20]], [[25, 25]], [[30, 40]]])
    )
    window.load_from_raw_file(path, "APS_8IDI", begin_idx=0, num_frames=2)
    qtbot.waitUntil(lambda: window._raw_source_path == path)
    np.testing.assert_array_equal(window.kernel.detector_image, [[15, 15]])

    display = window.raw_frame_display
    assert display.isEnabled()
    assert window.raw_frame_start.maximum() == 3
    assert (window.raw_frame_start.value(), window.raw_frame_count.value()) == (0, 1)
    display.setCurrentIndex(1)
    window.raw_frame_start.setValue(3)
    window.raw_frame_count.setValue(4)
    zoom = window.image_view.getView().viewRange()
    qtbot.waitUntil(lambda: window.raw_frame_range_label.text() == "Frame 3")
    log_frame = np.log10(np.array([[31, 41]]))
    np.testing.assert_allclose(window.image_view.image, log_frame, rtol=DISPLAY_RTOL)
    np.testing.assert_array_equal(window.kernel.detector_image, [[15, 15]])

    masked = np.array([[True, False]])
    window.kernel.mask_kernel.evaluate("mask_draw", arr=~masked)
    window.kernel.mask_apply("mask_draw")
    display.setCurrentIndex(2)
    np.testing.assert_allclose(window.image_view.image, [[0, 0.3]], rtol=DISPLAY_RTOL)
    display.setCurrentIndex(1)
    np.testing.assert_allclose(window.image_view.image, log_frame, rtol=DISPLAY_RTOL)
    display.setCurrentIndex(2)
    window.action_undo.trigger()
    np.testing.assert_allclose(window.image_view.image, [[0, 1]], rtol=DISPLAY_RTOL)
    assert (window.raw_frame_start.value(), window.raw_frame_count.value()) == (3, 4)
    assert window.raw_frame_range_label.text() == "Frame 3"
    assert window.image_view.getView().viewRange() == zoom
    np.testing.assert_array_equal(window.kernel.detector_image, [[15, 15]])

    window.load_from_viewer(np.full((1, 2), 50.0), window.kernel.metadata.copy())
    assert window._raw_source_path is None
    assert not display.isEnabled()
    assert not window.raw_frame_start.isEnabled()
    assert not window.raw_frame_count.isEnabled()
    np.testing.assert_allclose(
        window.image_view.image, np.log10([[51, 51]]), rtol=DISPLAY_RTOL
    )


@pytest.mark.parametrize(
    ("dtype", "invalid_count", "decoded_count"),
    [
        (np.uint16, 65535, -1),
        (np.float32, np.nan, np.nan),
        (np.float32, np.inf, np.inf),
        (np.float32, -np.inf, -np.inf),
    ],
    ids=["overflow", "nan", "positive-infinity", "negative-infinity"],
)
def test_raw_browse_displays_invalid_detector_counts_without_hiding_valid_pixels(
    qtbot, tmp_path, dtype, invalid_count, decoded_count
):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    path = _write_raw_scan(
        tmp_path / "scan.h5",
        np.array(
            [[[1, invalid_count, 2, 3, 4]], [[0, invalid_count, 10, 100, 1000]]],
            dtype=dtype,
        ),
    )
    window.load_from_raw_file(path, "APS_8IDI", num_frames=1)
    qtbot.waitUntil(lambda: window._raw_source_path == path)
    opening_image = [[1, decoded_count, 2, 3, 4]]
    opening_display = np.log10([[2, 1, 3, 4, 5]])
    np.testing.assert_array_equal(window.kernel.detector_image, opening_image)
    np.testing.assert_allclose(
        window.image_view.image, opening_display, rtol=DISPLAY_RTOL
    )

    zoom = window.image_view.getView().viewRange()
    display = window.raw_frame_display
    display.setCurrentIndex(1)
    window.raw_frame_start.setValue(1)
    qtbot.waitUntil(lambda: window.raw_frame_range_label.text() == "Frame 1")
    log_frame = np.log10([[1, 1, 11, 101, 1001]])
    np.testing.assert_allclose(window.image_view.image, log_frame, rtol=DISPLAY_RTOL)

    invalid = np.array([[False, False, False, True, False]])
    window.kernel.mask_kernel.evaluate("mask_draw", arr=invalid)
    window.kernel.mask_apply("mask_draw")
    display.setCurrentIndex(2)
    np.testing.assert_allclose(
        window.image_view.image,
        (log_frame / log_frame.max()) * [[1, 1, 1, 0.3, 1]],
        rtol=DISPLAY_RTOL,
    )
    display.setCurrentIndex(0)
    np.testing.assert_allclose(
        window.image_view.image, opening_display, rtol=DISPLAY_RTOL
    )
    np.testing.assert_array_equal(window.kernel.detector_image, opening_image)
    assert window.image_view.getView().viewRange() == zoom


def test_raw_browse_preserves_fractional_negative_detector_counts(qtbot, tmp_path):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    path = _write_raw_scan(
        tmp_path / "scan.h5",
        np.array([[[-0.5, -2, 1]], [[-0.75, -1, 2]]], dtype=np.float32),
    )
    window.load_from_raw_file(path, "APS_8IDI", num_frames=1)
    qtbot.waitUntil(lambda: window._raw_source_path == path)
    np.testing.assert_allclose(
        window.image_view.image, np.log10([[0.5, 1, 2]]), rtol=DISPLAY_RTOL
    )

    window.raw_frame_display.setCurrentIndex(1)
    window.raw_frame_start.setValue(1)
    qtbot.waitUntil(lambda: window.raw_frame_range_label.text() == "Frame 1")
    np.testing.assert_allclose(
        window.image_view.image, np.log10([[0.25, 1, 3]]), rtol=DISPLAY_RTOL
    )


@pytest.mark.parametrize("old_terminal", ["success", "error"])
def test_raw_browse_discards_stale_work_across_navigation_and_new_load(
    qtbot, tmp_path, old_terminal
):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    workers = []
    window.thread_pool = SimpleNamespace(start=workers.append)
    path = _write_raw_scan(tmp_path / "old.h5", np.full((3, 4, 4), 11))
    window.load_from_raw_file(path, "APS_8IDI")
    workers.pop().run()
    original = window.image_view.image.copy()

    window.raw_frame_display.setCurrentIndex(1)
    qtbot.waitUntil(lambda: len(workers) == 1)
    first = workers.pop()
    first_result = first.do_work()
    first_result["image"] = np.full((4, 4), 15)
    window.raw_frame_start.setValue(1)
    qtbot.waitUntil(lambda: not window._raw_preview_timer.isActive())
    assert not workers
    window.raw_frame_start.setValue(2)
    first.signals.finished.emit(first_result)
    np.testing.assert_array_equal(window.image_view.image, original)

    qtbot.waitUntil(lambda: len(workers) == 1)
    last = workers.pop()
    assert last.begin_idx == 2
    last_result = last.do_work() if old_terminal == "success" else None

    new_path = _write_raw_scan(tmp_path / "new.h5", np.full((1, 4, 4), 22))
    window.load_from_raw_file(new_path, "APS_8IDI")
    workers.pop().run()
    assert window._raw_source_path == new_path
    assert window.raw_frame_display.isEnabled()
    assert window.raw_frame_start.maximum() == 0
    window.raw_frame_display.setCurrentIndex(1)
    qtbot.waitUntil(lambda: not window._raw_preview_timer.isActive())
    assert not workers
    new_image = window.image_view.image.copy()
    new_status = window.status_bar.currentMessage()
    if old_terminal == "success":
        last.signals.finished.emit(last_result)
    else:
        last.signals.error.emit(last.worker_id, "stale error", "", 0)
    np.testing.assert_array_equal(window.image_view.image, new_image)
    assert window.status_bar.currentMessage() == new_status

    qtbot.waitUntil(lambda: len(workers) == 1)
    workers.pop().run()
    assert window.raw_frame_range_label.text() == "Frame 0"
    np.testing.assert_allclose(window.image_view.image, np.log10(23), rtol=DISPLAY_RTOL)


@pytest.mark.parametrize("leave_raw_view", ["channel", "close"])
def test_raw_browse_ignores_pending_results_after_leaving_view(
    raw_editor, qtbot, leave_raw_view
):
    window, workers, _ = raw_editor
    window.raw_frame_display.setCurrentIndex(1)
    qtbot.waitUntil(lambda: len(workers) == 1)
    worker = workers.pop()
    result = worker.do_work()
    result["image"] = np.full((4, 4), 15)
    if leave_raw_view == "close":
        window.close()
    else:
        window.raw_frame_display.setCurrentIndex(0)
    worker.signals.finished.emit(result)
    assert window.raw_frame_range_label.text() != "Frame 0"
    np.testing.assert_allclose(window.image_view.image, np.log10(12), rtol=DISPLAY_RTOL)


def test_raw_browse_rejects_a_frame_with_changed_detector_dimensions(raw_editor, qtbot):
    window, workers, source = raw_editor
    _write_raw_scan(source, np.full((2, 2, 2), 33))
    window.raw_frame_display.setCurrentIndex(1)
    qtbot.waitUntil(lambda: len(workers) == 1)
    workers.pop().run()

    assert "detector dimensions changed" in window.status_bar.currentMessage()
    assert not window.raw_frame_range_label.text()
    np.testing.assert_allclose(
        window.image_view.image, np.full((4, 4), np.log10(12)), rtol=DISPLAY_RTOL
    )


@pytest.mark.parametrize(("mode", "expected"), [(0, (0, -1)), (1, (0, 0)), (2, (2, 0))])
def test_open_raw_range_picker_and_sidecar_filter(
    qtbot, monkeypatch, tmp_path, mode, expected
):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    sidecar = str(tmp_path / "scan_metadata.hdf")
    unsupported = str(tmp_path / "scan.raw")
    supported = str(tmp_path / "scan.H5")
    for filename in (sidecar, unsupported, supported):
        with open(filename, "wb"):
            pass
    subdirectory = tmp_path / "subdirectory"
    subdirectory.mkdir()

    def choose_file(dialog):
        assert dialog.testOption(QtWidgets.QFileDialog.Option.DontUseNativeDialog)
        proxy = dialog.proxyModel()
        model = proxy.sourceModel()
        dialog.setDirectory(str(tmp_path))
        qtbot.waitUntil(lambda: model.index(supported).isValid())
        assert proxy.mapFromSource(model.index(supported)).isValid()
        assert proxy.mapFromSource(model.index(str(subdirectory))).isValid()
        assert not proxy.mapFromSource(model.index(sidecar)).isValid()
        assert not proxy.mapFromSource(model.index(unsupported)).isValid()
        dialog.selectFile(supported)
        return QtWidgets.QDialog.DialogCode.Accepted

    def choose_range(dialog):
        choices = dialog.findChild(QtWidgets.QComboBox)
        assert [choices.itemText(i) for i in range(choices.count())] == [
            "Representative sample",
            "All frames",
            "Custom",
        ]
        assert choices.currentIndex() == 0
        choices.setCurrentIndex(mode)
        start, count = dialog.findChildren(QtWidgets.QSpinBox)
        assert start.isEnabled() == count.isEnabled() == (mode == 2)
        assert start.minimum() == count.minimum() == 0
        if mode == 2:
            start.setValue(2)
            count.setValue(0)
        return QtWidgets.QDialog.DialogCode.Accepted

    workers = []
    window.thread_pool = SimpleNamespace(start=workers.append)
    for invalid in (sidecar, unsupported):
        window.load_from_raw_file(invalid, "APS_8IDI")
        assert not workers
        assert "Failed to load raw file:" in window.status_bar.currentMessage()

    monkeypatch.setattr(QtWidgets.QFileDialog, "exec", choose_file)
    monkeypatch.setattr(QtWidgets.QDialog, "exec", choose_range)
    with patch.object(window, "load_from_raw_file") as submit:
        window._on_open_raw_file()
    submit.assert_called_once_with(
        supported, "APS_8IDI", begin_idx=expected[0], num_frames=expected[1]
    )


def _source(label, beamline, *suffixes):
    return SimpleNamespace(label=label, beamline=beamline, suffixes=suffixes)


def _inject_sources(monkeypatch, *sources):
    for module in (reader_pkg, window_module):
        monkeypatch.setattr(module, "RAW_SOURCES", sources, raising=False)


def _stub_picker(monkeypatch, window, path, selected_filter):
    """Accept ``path`` under ``selected_filter``; return the load requests."""
    monkeypatch.setattr(
        QFileDialog, "exec", lambda self: QtWidgets.QDialog.DialogCode.Accepted
    )
    monkeypatch.setattr(QFileDialog, "selectedFiles", lambda self: [str(path)])
    monkeypatch.setattr(QFileDialog, "selectedNameFilter", lambda self: selected_filter)
    monkeypatch.setattr(window, "_choose_raw_frame_range", lambda: (0, 1))
    loads = []
    monkeypatch.setattr(
        window, "load_from_raw_file", lambda *args, **kwargs: loads.append(args)
    )
    return loads


def test_picker_passes_selected_source_beamline(qtbot, monkeypatch, tmp_path):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    path = tmp_path / "scan.h5"
    path.touch()
    _inject_sources(
        monkeypatch,
        _source("First", "FIRST_BL", ".h5"),
        _source("Second", "SECOND_BL", ".h5"),
    )
    loads = _stub_picker(monkeypatch, window, path, "Second (*.h5)")

    window._on_open_raw_file()
    assert loads == [(str(path), "SECOND_BL")]

    restored = []
    monkeypatch.setattr(
        QFileDialog, "selectNameFilter", lambda self, text: restored.append(text)
    )
    window._on_open_raw_file()
    assert restored == ["Second (*.h5)"]

    restored.clear()
    window._raw_source_filter = "Gone (*.h5)"
    window._on_open_raw_file()
    assert not restored


def test_picker_passes_first_table_source_beamline(qtbot, monkeypatch, tmp_path):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    path = tmp_path / "scan.h5"
    path.touch()
    first = reader_pkg.name_filter(reader_pkg.RAW_SOURCES[0])
    loads = _stub_picker(monkeypatch, window, path, first)

    window._on_open_raw_file()
    assert loads == [(str(path), "APS_8IDI")]


def test_picker_accepts_non_hdf_source_suffix(qtbot, monkeypatch, tmp_path):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    path = tmp_path / "scan.synth"
    path.touch()
    _inject_sources(monkeypatch, _source("Synthetic", "SYNTHETIC_BL", ".synth"))
    loads = _stub_picker(monkeypatch, window, path, "Synthetic (*.synth)")

    window._on_open_raw_file()
    assert loads == [(str(path), "SYNTHETIC_BL")]


def test_picker_refilters_when_the_source_changes(qtbot, monkeypatch, tmp_path):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    h5 = str(tmp_path / "scan.h5")
    synth = str(tmp_path / "scan.synth")
    Path(h5).touch()
    Path(synth).touch()
    _inject_sources(
        monkeypatch,
        _source("First", "FIRST_BL", ".h5"),
        _source("Second", "SECOND_BL", ".synth"),
    )
    opened = []

    def browse(dialog):
        proxy = dialog.proxyModel()
        model = proxy.sourceModel()
        dialog.setDirectory(str(tmp_path))

        def shown(path):
            return proxy.mapFromSource(model.index(path)).isValid()

        if not opened:
            qtbot.waitUntil(lambda: shown(h5))
            assert not shown(synth)
            combo = dialog.findChild(QtWidgets.QComboBox, "fileTypeCombo")
            combo.setCurrentIndex(1)  # the two signals a user's choice emits,
            combo.activated.emit(1)  # without platform-specific key handling
            combo.textActivated.emit(combo.itemText(1))
        qtbot.waitUntil(lambda: shown(synth) and not shown(h5))
        opened.append(dialog.selectedNameFilter())
        return QtWidgets.QDialog.DialogCode.Rejected

    monkeypatch.setattr(QFileDialog, "exec", browse)
    window._on_open_raw_file()
    window._raw_source_filter = "Second (*.synth)"
    window._on_open_raw_file()
    assert opened == ["Second (*.synth)"] * 2


def test_unknown_beamline_shows_message_and_starts_no_worker(qtbot, tmp_path):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    workers = []
    window.thread_pool = SimpleNamespace(start=workers.append)
    path = tmp_path / "scan.h5"
    path.touch()

    window.load_from_raw_file(str(path), "NOT_A_BEAMLINE")

    assert not workers
    message = window.status_bar.currentMessage()
    assert "Failed to load raw file:" in message and "NOT_A_BEAMLINE" in message


def test_sidecar_is_rejected_for_every_source(qtbot, tmp_path):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    workers = []
    window.thread_pool = SimpleNamespace(start=workers.append)
    sidecar = tmp_path / "scan_metadata.hdf"
    sidecar.touch()

    window.load_from_raw_file(str(sidecar), "APS_8IDI")

    assert not workers
    assert "Failed to load raw file:" in window.status_bar.currentMessage()


def test_load_accepts_any_source_suffix_of_the_beamline(qtbot, monkeypatch, tmp_path):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    workers = []
    window.thread_pool = SimpleNamespace(start=workers.append)
    path = tmp_path / "scan.synth"
    path.touch()
    _inject_sources(
        monkeypatch,
        _source("First", "APS_8IDI", ".h5"),
        _source("Second", "APS_8IDI", ".synth"),
    )

    window.load_from_raw_file(str(path), "APS_8IDI")

    assert len(workers) == 1


def test_open_failure_or_decline_preserves_unsaved_mask(
    raw_editor, monkeypatch, tmp_path
):
    window, workers, source = raw_editor
    _mask_one_pixel(window)
    old_mask = window.kernel.mask.copy()
    candidate = _write_raw_scan(tmp_path / "second.h5", np.full((4, 4), 22))
    no = QtWidgets.QMessageBox.StandardButton.No
    yes = QtWidgets.QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *args: no)
    window.load_from_raw_file(candidate, "APS_8IDI")
    assert not workers

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *args: yes)
    window.load_from_raw_file(candidate, "APS_8IDI")
    worker = workers.pop()
    assert not window.action_load_mask.isEnabled()
    window._on_mask_action("reset")
    np.testing.assert_array_equal(window.kernel.mask, old_mask)
    worker.signals.error.emit(worker.worker_id, "simulated read error", "", 0)
    assert window.has_unsaved_changes()
    assert window._raw_source_path == source
    assert window._raw_source_frame_count == 2
    np.testing.assert_array_equal(window.kernel.detector_image, np.full((4, 4), 11))
    np.testing.assert_array_equal(window.kernel.mask, old_mask)
    assert window.action_load_mask.isEnabled()

    window.load_from_raw_file(candidate, "APS_8IDI")

    def unexpected_qmap(*args):
        pytest.fail("the window must install the worker's Q-map")

    monkeypatch.setattr(simplemask_kernel, "compute_qmap", unexpected_qmap)
    workers.pop().run()
    assert not window.has_unsaved_changes()
    assert not window.windowTitle().endswith("*")
    assert window._raw_source_path == candidate
    assert window._raw_source_frame_count is None
    np.testing.assert_array_equal(window.kernel.detector_image, np.full((4, 4), 22))
    assert np.all(window.kernel.mask)


def test_raw_open_invalid_geometry_leaves_previous_editor_state(
    raw_editor, monkeypatch, tmp_path
):
    window, workers, source = raw_editor
    _mask_one_pixel(window)
    window.btn_compute_partition.click()
    kernel = window.kernel
    image, mask, metadata, partition = (
        kernel.detector_image,
        kernel.mask,
        kernel.metadata,
        kernel.new_partition,
    )
    assert partition is not None
    candidate = _write_raw_scan(tmp_path / "bad.h5", np.full((4, 4), 22), distance=0.0)
    yes = QtWidgets.QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *args: yes)

    window.load_from_raw_file(candidate, "APS_8IDI")
    workers.pop().run()

    assert kernel.detector_image is image
    assert kernel.mask is mask
    assert kernel.metadata is metadata
    assert kernel.new_partition is partition
    assert window._raw_source_path == source
    assert window.has_unsaved_changes()
    assert window.action_open_raw_file.isEnabled()
    assert window.action_load_mask.isEnabled()
    assert window.btn_export_partition.isEnabled()
    assert "Failed to load raw file:" in window.status_bar.currentMessage()
    assert "detector_distance" in window.status_bar.currentMessage()


@pytest.mark.parametrize("terminal", ["finished", "error", "cancelled"])
def test_raw_open_ignores_superseded_terminal_signals(raw_editor, tmp_path, terminal):
    window, workers, source = raw_editor
    candidate = _write_raw_scan(tmp_path / "second.h5", np.full((4, 4), 22))
    viewer_metadata = window.kernel.metadata.copy()
    viewer_image = np.full((4, 4), 33)
    window.load_from_raw_file(candidate, "APS_8IDI")
    stale = workers.pop()
    result = stale.do_work()
    window.load_from_viewer(viewer_image, viewer_metadata)
    assert stale.is_cancelled
    assert window._raw_source_path is None
    assert window.action_open_raw_file.isEnabled()
    window.load_from_raw_file(source, "APS_8IDI")
    current = workers.pop()
    status = window.status_bar.currentMessage()

    if terminal == "finished":
        stale.signals.finished.emit(result)
    elif terminal == "error":
        stale.signals.error.emit(stale.worker_id, "stale error", "", 0)
    else:
        stale.signals.cancelled.emit(stale.worker_id, "stale cancellation")

    np.testing.assert_array_equal(window.kernel.detector_image, viewer_image)
    assert window._raw_file_worker is current
    assert not window.action_open_raw_file.isEnabled()
    assert window.status_bar.currentMessage() == status
    current.signals.cancelled.emit(current.worker_id, "cancelled")
    assert window.action_open_raw_file.isEnabled()


def test_raw_open_close_retires_request(raw_editor, tmp_path):
    window, workers, source = raw_editor
    candidate = _write_raw_scan(tmp_path / "second.h5", np.full((4, 4), 22))
    window.load_from_raw_file(candidate, "APS_8IDI")
    pending = workers.pop()
    result = pending.do_work()

    window.close()
    pending.signals.finished.emit(result)

    assert pending.is_cancelled
    assert window._raw_file_worker is None
    assert window._raw_source_path == source
    np.testing.assert_array_equal(window.kernel.detector_image, np.full((4, 4), 11))


@pytest.mark.parametrize("replace_with_viewer", [False, True], ids=["raw", "viewer"])
def test_raw_open_overlay_close_leaves_coherent_editor_on_reshow(
    raw_editor, tmp_path, replace_with_viewer
):
    window, workers, _ = raw_editor
    window.show()
    window._ensure_mask_overlay_visible()
    image = np.full((3, 5), 22, dtype=np.float32)
    candidate = _write_raw_scan(tmp_path / "second.h5", image)
    viewer_image = np.full((2, 6), 33.0)
    metadata = window.kernel.metadata.copy()
    visible_during_install = []
    visible_on_viewer_status = []

    def record_viewer_status(message):
        if message == "Loaded 6x2 detector image":
            visible_on_viewer_status.append(window.isVisible())

    def close_on_overlay_change(checked):
        window.action_toggle_mask.toggled.disconnect(close_on_overlay_change)
        window.close()
        visible_during_install.append(window.isVisible())
        if replace_with_viewer:
            window.load_from_viewer(viewer_image, metadata)

    window.status_bar.messageChanged.connect(record_viewer_status)
    window.action_toggle_mask.toggled.connect(close_on_overlay_change)
    window.load_from_raw_file(candidate, "APS_8IDI")
    workers.pop().run()

    assert not window.isVisible()
    window.show()
    assert window._raw_source_path == (None if replace_with_viewer else candidate)
    assert window._raw_source_frame_count is None
    installed_image = viewer_image if replace_with_viewer else image
    np.testing.assert_array_equal(window.kernel.detector_image, installed_image)
    np.testing.assert_array_equal(
        window.image_view.image, np.log10(installed_image.astype(np.float64) + 1)
    )
    expected_status = (
        "Loaded 6x2 detector image" if replace_with_viewer else "Raw file loaded"
    )
    assert window.status_bar.currentMessage() == expected_status
    assert window.action_open_raw_file.isEnabled()
    assert visible_during_install == [True]
    assert visible_on_viewer_status == ([True] if replace_with_viewer else [])


@pytest.mark.parametrize("notification", ["title", "overlay", "enabled"])
def test_raw_open_notifications_can_install_viewer_image(
    raw_editor, monkeypatch, tmp_path, notification
):
    window, workers, _ = raw_editor
    _mask_one_pixel(window)
    candidate = _write_raw_scan(tmp_path / "second.h5", np.full((4, 4), 22))
    viewer_image = np.full((3, 5), 33.0)
    viewer_metadata = window.kernel.metadata.copy()
    yes = QtWidgets.QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *args: yes)
    window._ensure_mask_overlay_visible()
    window.load_from_raw_file(candidate, "APS_8IDI")
    signal = {
        "title": window.windowTitleChanged,
        "overlay": window.action_toggle_mask.toggled,
        "enabled": window.action_open_raw_file.changed,
    }[notification]
    messages = []
    window.status_bar.messageChanged.connect(messages.append)

    def load_viewer_image(*args):
        signal.disconnect(load_viewer_image)
        window.load_from_viewer(np.full((2, 2), 7.0), viewer_metadata)
        window.load_from_viewer(viewer_image, viewer_metadata)

    signal.connect(load_viewer_image)
    workers.pop().run()

    np.testing.assert_array_equal(window.kernel.detector_image, viewer_image)
    np.testing.assert_array_equal(window.image_view.image, np.log10(viewer_image + 1))
    assert window._raw_source_path is None
    assert window._raw_source_frame_count is None
    assert "Raw file loaded" not in messages
    assert "Loaded 2x2 detector image" not in messages
    assert window.status_bar.currentMessage() == "Loaded 5x3 detector image"
    assert window.info_label.text().startswith("Image: 5 x 3 pixels")
    assert window.action_open_raw_file.isEnabled()
    assert window.action_load_mask.isEnabled()


def test_raw_open_timepix_without_the_package(raw_editor, monkeypatch, tmp_path):
    window, workers, _ = raw_editor
    monkeypatch.setitem(sys.modules, "timepix_dataset", None)
    path = tmp_path / "a.tpx"
    path.write_bytes(b"x")
    window.load_from_raw_file(str(path), "APS_8IDI")
    workers.pop().run()

    message = window.status_bar.currentMessage()
    assert message.startswith("Failed to load raw file")
    assert "'timepix_dataset' package to be installed" in message
    assert window.action_open_raw_file.isEnabled()


def test_raw_open_error_release_can_start_new_request(raw_editor, tmp_path):
    window, workers, source = raw_editor
    failed = str(tmp_path / "failed.h5")
    window.load_from_raw_file(failed, "APS_8IDI")
    stale = workers.pop()

    def open_new_raw_file():
        if window.action_open_raw_file.isEnabled():
            window.action_open_raw_file.changed.disconnect(open_new_raw_file)
            window.load_from_raw_file(source, "APS_8IDI")

    window.action_open_raw_file.changed.connect(open_new_raw_file)
    stale.signals.error.emit(stale.worker_id, "read error", "", 0)

    assert window._raw_file_worker is workers.pop()
    assert not window.action_open_raw_file.isEnabled()
    assert not window.action_load_mask.isEnabled()
    assert not window.action_apply.isEnabled()
    assert window.status_bar.currentMessage() == "Loading first.h5..."


def test_raw_open_recognizes_real_unsaved_mask_edits(raw_editor, monkeypatch, tmp_path):
    window, workers, source = raw_editor
    mask_path = str(tmp_path / "mask.h5")
    mask = np.ones((4, 4), dtype=np.uint8)
    mask[0, 1] = 0
    with h5py.File(mask_path, "w") as file:
        file["mask"] = mask
    questions = []
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getOpenFileName", lambda *args: (mask_path, "")
    )

    def decline(*args):
        questions.append(args)
        return QtWidgets.QMessageBox.StandardButton.No

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", decline)
    for edit in (
        window._on_load_mask,
        lambda: window._on_mask_action("undo"),
        lambda: window._on_mask_action("redo"),
        lambda: window._on_mask_action("reset"),
    ):
        window.mark_saved()
        edit()
        assert window.has_unsaved_changes()
        window.load_from_raw_file(source, "APS_8IDI")
        assert not workers
    assert len(questions) == 4
    window.mark_saved()
    window._on_mask_action("undo")
    assert not window.has_unsaved_changes()
    window.load_from_raw_file(source, "APS_8IDI")
    assert len(questions) == 4
    assert len(workers) == 1


def test_partition_controls_follow_freshness(partition_window):
    window = partition_window
    kernel = window.kernel
    received = []
    window.qmap_exported.connect(received.append)
    window.btn_toggle_partition.click()
    assert window.btn_toggle_partition.isChecked()

    window.spin_dq_num.setValue(3)
    assert kernel.new_partition is None
    window.spin_sq_num.setValue(3)  # static bins must nest inside dynamic bins
    assert not window.btn_toggle_partition.isChecked()
    assert not window.btn_export_partition.isEnabled()
    window.export_partition_to_viewer()
    assert received == []

    window.btn_compute_partition.click()
    assert window.btn_export_partition.isEnabled()
    window.export_partition_to_viewer()
    assert len(received) == 1
    assert list(received[0]["dynamic_num_pts"]) == [3, 1]


def test_partition_unavailable_after_viewer_clears_image(partition_window, tmp_path):
    window = partition_window
    kernel = window.kernel
    metadata = kernel.metadata.copy()
    received = []
    window.qmap_exported.connect(received.append)
    window.btn_toggle_partition.click()
    window.export_partition_to_viewer()
    assert window.btn_toggle_partition.isChecked()
    assert len(received) == 1
    destination = tmp_path / "partition.h5"
    destination.write_bytes(b"original")

    window.load_from_viewer(None, None)

    assert not kernel.is_ready()
    assert kernel.new_partition is None
    assert kernel.compute_partition() is None
    with pytest.raises(PartitionUnavailableError):
        kernel.save_partition(str(destination))
    assert destination.read_bytes() == b"original"
    assert window.image_view.image is None
    assert not window.btn_toggle_partition.isChecked()
    assert not window.btn_toggle_partition.isEnabled()
    assert not window.btn_export_partition.isEnabled()
    window.export_partition_to_viewer()
    assert len(received) == 1

    window.load_from_viewer(np.full((4, 4), 20.0), metadata)
    assert window.kernel is kernel
    window.btn_compute_partition.click()
    window.export_partition_to_viewer()
    assert len(received) == 2


def test_pending_invalid_geometry_blocks_partition_export(
    partition_window, monkeypatch, tmp_path
):
    window = partition_window
    kernel = window.kernel
    original_image, original_qmap = kernel.detector_image, kernel.qmap
    received = []
    window.qmap_exported.connect(received.append)
    destination = tmp_path / "partition.h5"
    destination.write_bytes(b"original")

    def invalid_geometry(*args, **kwargs):
        raise ValueError("invalid detector distance")

    window.spin_det_dist.setValue(6000.0)
    with monkeypatch.context() as patch_geometry:
        patch_geometry.setattr(simplemask_kernel, "compute_qmap", invalid_geometry)
        patch_geometry.setattr(QtWidgets.QMessageBox, "warning", lambda *a: None)
        window.action_generate_qmap.trigger()

    assert kernel.detector_image is original_image
    assert kernel.qmap is original_qmap
    assert kernel.metadata["det_dist"] == 5000.0
    assert kernel.new_partition is None
    window.export_partition_to_viewer()
    assert received == []
    assert not window.btn_find_beam_center.isEnabled()
    window.btn_compute_partition.click()
    assert kernel.new_partition is None
    assert kernel.compute_partition() is None
    with pytest.raises(PartitionUnavailableError):
        kernel.save_partition(str(destination))
    assert destination.read_bytes() == b"original"

    window.spin_det_dist.setValue(5000.0)
    assert window.btn_find_beam_center.isEnabled()
    window.btn_compute_partition.click()
    assert kernel.new_partition is not None
    assert kernel.metadata["bcx"] == 1.501

    window.spin_det_dist.setValue(5500.0)
    compute_qmap = simplemask_kernel.compute_qmap
    proposed_distances = []

    def record_geometry(scattering_type, metadata):
        proposed_distances.append(metadata["det_dist"])
        return compute_qmap(scattering_type, metadata)

    monkeypatch.setattr(simplemask_kernel, "compute_qmap", record_geometry)
    window.action_generate_qmap.trigger()
    assert proposed_distances == [5500.0]
    window.btn_compute_partition.click()
    assert kernel.new_partition["detector_distance"] == 5500.0
    assert kernel.new_partition["beam_center_x"] == 1.501


@pytest.mark.parametrize("edit_bins", [True, False], ids=["edited-bins", "same-bins"])
def test_failed_partition_compute_cannot_export_previous_result(
    partition_window, monkeypatch, edit_bins
):
    window = partition_window
    kernel = window.kernel
    partition = kernel.new_partition
    received = []
    window.qmap_exported.connect(received.append)

    kernel.mask_kernel.evaluate("mask_draw", arr=np.zeros((4, 4), dtype=bool))
    kernel.mask_apply("mask_draw")
    assert kernel.new_partition is partition

    def invalid_partition(*args, **kwargs):
        raise ValueError("invalid partition")

    if edit_bins:
        window.spin_dq_num.setValue(3)
    shown = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *a, **k: shown.append(a[2])
    )
    monkeypatch.setattr(simplemask_kernel, "generate_partition", invalid_partition)
    window._on_compute_partition()
    assert shown == ["invalid partition"]
    assert kernel.new_partition is None
    assert not window.btn_export_partition.isEnabled()
    window.export_partition_to_viewer()
    assert received == []


class TestSimpleMaskWindowCreation:
    """Tests for SimpleMask window creation and initialization."""

    def test_window_creation(self, qapp, qtbot):
        """SimpleMask window should be created successfully."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)

        assert window is not None
        assert window.windowTitle() == "Mask Editor"

    def test_window_minimum_size(self, qapp, qtbot):
        """SimpleMask window should have minimum size set."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)
        window.show()
        qtbot.wait(50)

        assert window.minimumWidth() >= 800
        assert window.minimumHeight() >= 600

    def test_window_has_image_view(self, qapp, qtbot):
        """SimpleMask window should have ImageView widget."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)

        assert hasattr(window, "image_view")
        assert window.image_view is not None

    def test_window_has_status_bar(self, qapp, qtbot):
        """SimpleMask window should have status bar."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)

        assert hasattr(window, "status_bar")
        assert window.status_bar is not None


class TestSimpleMaskDataLoading:
    """Tests for loading detector data into SimpleMask."""

    def test_load_none_data(self, qapp, qtbot):
        """Loading None should show empty canvas message."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)
        window.show()
        qtbot.wait(50)

        window.load_from_viewer(None, None)

        # Check info label contains message about no data
        assert (
            "No data" in window.info_label.text()
            or "no" in window.info_label.text().lower()
        )

    def test_load_valid_detector_image(self, qapp, qtbot):
        """Loading valid detector image should display it."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)
        window.show()
        qtbot.wait(50)

        # Create synthetic detector image
        detector_image = np.random.poisson(100, (512, 1024)).astype(np.float64)
        metadata = {
            "bcx": 512,
            "bcy": 256,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
            "shape": (512, 1024),
        }

        window.load_from_viewer(detector_image, metadata)

        # Check that kernel was initialized
        assert window.kernel is not None
        # Check that image was loaded
        assert window._detector_image is not None
        assert window._detector_image.shape == (512, 1024)

    def test_load_updates_info_label(self, qapp, qtbot):
        """Loading data should update info label with image info."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)
        window.show()
        qtbot.wait(50)

        detector_image = np.ones((256, 512), dtype=np.float64) * 100
        metadata = {
            "bcx": 256,
            "bcy": 128,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
            "shape": (256, 512),
        }

        window.load_from_viewer(detector_image, metadata)

        # Info label should contain dimensions
        info_text = window.info_label.text()
        assert "512" in info_text  # width
        assert "256" in info_text  # height


class TestSimpleMaskUnsavedChanges:
    """Tests for unsaved changes tracking."""

    def test_initial_no_unsaved_changes(self, qapp, qtbot):
        """New window should have no unsaved changes."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)

        assert not window.has_unsaved_changes()

    def test_mark_unsaved_changes(self, qapp, qtbot):
        """Marking unsaved should update state and title."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)

        window.mark_unsaved()

        assert window.has_unsaved_changes()
        assert window.windowTitle().endswith("*")

    def test_mark_saved_clears_flag(self, qapp, qtbot):
        """Marking saved should clear unsaved state."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)

        window.mark_unsaved()
        window.mark_saved()

        assert not window.has_unsaved_changes()
        assert not window.windowTitle().endswith("*")


class TestSimpleMaskSignals:
    """Tests for SimpleMask signal emission."""

    def test_mask_exported_signal_exists(self, qapp, qtbot):
        """mask_exported signal should exist."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)

        assert hasattr(window, "mask_exported")

    def test_qmap_exported_signal_exists(self, qapp, qtbot):
        """qmap_exported signal should exist."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)

        assert hasattr(window, "qmap_exported")


class TestSimpleMaskFromViewer:
    """Tests for launching SimpleMask from XPCS Viewer."""

    def test_mask_editor_action_exists(self, gui_main_window, qtbot):
        """Mask Editor should be accessible from XPCS Viewer toolbar."""
        # Mask Editor is a toolbar action, not a tab — verify the method exists
        assert hasattr(gui_main_window, "open_simplemask"), (
            "open_simplemask method not found on XpcsViewer"
        )
        assert callable(gui_main_window.open_simplemask)

    def test_open_simplemask_creates_window(self, gui_main_window, qtbot):
        """open_simplemask should create SimpleMask window."""
        # Ensure no window exists
        gui_main_window._simplemask_window = None

        # Patch _get_simplemask_data to avoid Mock geometry values hitting qmap
        with patch.object(
            gui_main_window, "_get_simplemask_data", return_value=(None, None)
        ):
            gui_main_window.open_simplemask()
            qtbot.wait(100)

        # Check window was created
        assert gui_main_window._simplemask_window is not None
        assert isinstance(gui_main_window._simplemask_window, SimpleMaskWindow)

    def test_open_simplemask_shows_window(self, gui_main_window, qtbot):
        """open_simplemask should show the window."""
        gui_main_window._simplemask_window = None

        with patch.object(
            gui_main_window, "_get_simplemask_data", return_value=(None, None)
        ):
            gui_main_window.open_simplemask()
            qtbot.wait(100)

        assert gui_main_window._simplemask_window.isVisible()

    def test_open_simplemask_reuses_window(self, gui_main_window, qtbot):
        """Calling open_simplemask twice should reuse the window."""
        gui_main_window._simplemask_window = None

        with patch.object(
            gui_main_window, "_get_simplemask_data", return_value=(None, None)
        ):
            gui_main_window.open_simplemask()
            qtbot.wait(50)
            first_window = gui_main_window._simplemask_window

            gui_main_window.open_simplemask()
            qtbot.wait(50)
            second_window = gui_main_window._simplemask_window

        assert first_window is second_window

    def test_simplemask_window_parent_reference(self, gui_main_window, qtbot):
        """SimpleMask window should have reference to parent viewer."""
        gui_main_window._simplemask_window = None

        with patch.object(
            gui_main_window, "_get_simplemask_data", return_value=(None, None)
        ):
            gui_main_window.open_simplemask()
            qtbot.wait(100)

        assert gui_main_window._simplemask_window.parent_viewer is gui_main_window


class TestSimpleMaskCloseEvent:
    """Tests for SimpleMask window close behavior."""

    def test_close_without_unsaved_changes(self, qapp, qtbot):
        """Window should close without prompt when no unsaved changes."""
        window = SimpleMaskWindow()
        qtbot.addWidget(window)
        window.show()
        qtbot.wait(50)

        # Close should succeed without prompt
        window.close()
        qtbot.wait(50)

        assert not window.isVisible()


class TestSimpleMaskOpenRawFile:
    """Tests for the standalone raw-file open flow (Open Raw File action)."""

    def test_action_open_raw_file_exists(self, qapp, qtbot):
        window = SimpleMaskWindow()
        qtbot.addWidget(window)
        assert hasattr(window, "action_open_raw_file")
        assert window.action_open_raw_file.isEnabled()

    def test_successful_load_populates_kernel_and_reenables_action(
        self, qapp, qtbot, tmp_path
    ):
        fname = _write_raw_scan(
            tmp_path / "scan.h5", np.full((2, 3, 3), 5, dtype=np.uint16)
        )

        window = SimpleMaskWindow()
        qtbot.addWidget(window)
        window.show()

        window.load_from_raw_file(fname, "APS_8IDI")

        # Poll until the worker finishes (real QThreadPool background thread).
        for _ in range(200):
            if window.kernel is not None and window.kernel.is_ready():
                break
            qtbot.wait(25)

        assert window.kernel is not None
        assert window.kernel.is_ready()
        assert window.action_open_raw_file.isEnabled()

    def test_failed_load_shows_error_and_reenables_action(self, qapp, qtbot, tmp_path):
        fname = str(tmp_path / "not_hdf5.txt")
        with open(fname, "w") as f:
            f.write("not an hdf5 file")

        window = SimpleMaskWindow()
        qtbot.addWidget(window)
        window.show()

        window.load_from_raw_file(fname, "APS_8IDI")

        for _ in range(200):
            if window.action_open_raw_file.isEnabled():
                break
            qtbot.wait(25)

        assert window.action_open_raw_file.isEnabled()
        assert window.kernel is None
        assert "Failed to load raw file:" in window.status_bar.currentMessage()

    def test_placeholder_metadata_shows_warning_status_message(
        self, qapp, qtbot, tmp_path
    ):
        # No NeXus metadata fields present -- FileReader falls back to
        # placeholder geometry, and _on_raw_file_loaded must surface that
        # via a distinct status-bar warning rather than the plain
        # "Raw file loaded" message.
        fname = str(tmp_path / "no_metadata.h5")
        with h5py.File(fname, "w") as f:
            f.create_dataset(
                "/entry/data/data", data=np.full((2, 3, 3), 5, dtype=np.uint16)
            )

        window = SimpleMaskWindow()
        qtbot.addWidget(window)
        window.show()

        window.load_from_raw_file(fname, "APS_8IDI")

        for _ in range(200):
            if window.kernel is not None and window.kernel.is_ready():
                break
            qtbot.wait(25)

        assert window.kernel is not None
        assert "placeholder geometry" in window.status_bar.currentMessage()

    def test_repeated_click_ignores_stale_completion(self, qapp, qtbot, tmp_path):
        # Two rapid loads: the second call must be a no-op while the first
        # is still in flight -- not queue a second worker whose completion
        # could race the first and silently win regardless of click order.
        fname = str(tmp_path / "scan.h5")
        with h5py.File(fname, "w") as f:
            f.create_dataset(
                "/entry/data/data", data=np.full((3, 3), 4, dtype=np.uint16)
            )

        window = SimpleMaskWindow()
        qtbot.addWidget(window)
        window.show()

        window.load_from_raw_file(fname, "APS_8IDI")
        assert window.action_open_raw_file.isEnabled() is False
        first_worker = window._raw_file_worker

        # Second call while the first is still in flight must be a no-op:
        # no new worker created, no crash, no double-connected signals.
        window.load_from_raw_file(fname, "APS_8IDI")
        assert window._raw_file_worker is first_worker

        for _ in range(200):
            if window.action_open_raw_file.isEnabled():
                break
            qtbot.wait(25)

        assert window.action_open_raw_file.isEnabled()


def test_generate_qmap_confirms_unchanged_assumed_fields(qtbot):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    w.load_from_viewer(np.full((8, 8), 10.0), {"bcx": 4.0, "bcy": 4.0})
    assert w.kernel.assumed_geometry() == {"det_dist", "pix_dim", "energy"}
    w.action_generate_qmap.trigger()
    assert w.kernel.assumed_geometry() == frozenset()


def chooser(monkeypatch, path, seen=None):
    def pick(*a, **k):
        if seen is not None:
            seen.append(k)
        return (str(path), "")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", pick)


def spy_save(monkeypatch, window):
    calls = []
    monkeypatch.setattr(
        window.kernel, "save_partition", lambda *a, **k: calls.append((a, k))
    )
    return calls


def no_question(monkeypatch):
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: pytest.fail("unexpected question")
    )


def test_save_partition_button_tracks_freshness(partition_window):
    assert (
        partition_window.btn_save_partition.isEnabled()
        and partition_window.btn_export_partition.isEnabled()
    )
    partition_window.spin_dq_num.setValue(3)
    assert not partition_window.btn_save_partition.isEnabled()
    assert (
        partition_window.btn_save_partition.isEnabled()
        == partition_window.btn_export_partition.isEnabled()
    )


def test_native_overwrite_question_is_suppressed(
    partition_window, tmp_path, monkeypatch
):
    seen = []
    chooser(monkeypatch, tmp_path / "q.h5", seen)
    spy_save(monkeypatch, partition_window)
    partition_window.btn_save_partition.click()
    assert seen[0]["options"] & QFileDialog.Option.DontConfirmOverwrite


def test_new_name_is_published_without_replace(partition_window, tmp_path, monkeypatch):
    chooser(monkeypatch, tmp_path / "q.h5")
    no_question(monkeypatch)
    calls = spy_save(monkeypatch, partition_window)
    partition_window.btn_save_partition.click()
    ((args, kw),) = calls
    assert (
        args[0] == str(tmp_path / "q.h5")
        and kw["replace"] is False
        and kw["confirmed_identity"] is None
    )


def test_new_file_is_written_and_readable(partition_window, tmp_path, monkeypatch):
    chooser(monkeypatch, tmp_path / "q.h5")
    no_question(monkeypatch)
    partition_window.btn_save_partition.click()
    assert read_partition_file(tmp_path / "q.h5").static_num_pts == (2, 1)


def test_file_appearing_after_the_chooser_is_not_clobbered(
    partition_window, tmp_path, monkeypatch
):
    dst = tmp_path / "q.h5"
    chooser(monkeypatch, dst)
    no_question(monkeypatch)
    build = partition_window.kernel.build_partition_record

    def late():
        dst.write_bytes(b"theirs")
        return build()

    monkeypatch.setattr(partition_window.kernel, "build_partition_record", late)
    partition_window.btn_save_partition.click()
    assert (
        dst.read_bytes() == b"theirs"
        and str(dst) in partition_window.status_bar.currentMessage()
    )


def test_existing_file_asks_once_on_the_final_path(
    partition_window, tmp_path, monkeypatch
):
    dst = tmp_path / "q.h5"
    dst.write_bytes(b"old")
    chooser(monkeypatch, tmp_path / "q")  # suffix added: the question names q.h5
    asked = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.Yes,
    )
    calls = spy_save(monkeypatch, partition_window)
    partition_window.btn_save_partition.click()
    assert len(asked) == 1 and "q.h5" in asked[0]
    ((args, kw),) = calls
    assert (
        args[0] == str(dst)
        and kw["replace"] is True
        and kw["confirmed_identity"] == file_identity(dst)
    )


def test_confirmed_file_deleted_after_the_question_is_not_recreated(
    partition_window, tmp_path, monkeypatch
):
    dst = tmp_path / "q.h5"
    dst.write_bytes(b"old")
    chooser(monkeypatch, dst)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
    )
    build = partition_window.kernel.build_partition_record

    def late():
        dst.unlink()
        return build()

    monkeypatch.setattr(partition_window.kernel, "build_partition_record", late)
    partition_window.btn_save_partition.click()
    assert (
        not dst.exists()
        and "changed after you confirmed"
        in partition_window.status_bar.currentMessage()
    )


def test_declined_replacement_saves_nothing(partition_window, tmp_path, monkeypatch):
    dst = tmp_path / "q.h5"
    dst.write_bytes(b"old")
    chooser(monkeypatch, dst)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No
    )
    calls = spy_save(monkeypatch, partition_window)
    partition_window.btn_save_partition.click()
    assert calls == [] and dst.read_bytes() == b"old"


def test_partition_cleared_during_the_dialogs_is_reported(
    partition_window, tmp_path, monkeypatch
):
    chooser(monkeypatch, tmp_path / "q.h5")
    shown = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *a, **k: shown.append((a[1], a[2]))
    )

    def gone(*a, **k):
        raise PartitionUnavailableError("no partition to save")

    monkeypatch.setattr(partition_window.kernel, "save_partition", gone)
    partition_window.btn_save_partition.click()
    assert shown == [("Partition Not Saved", "no partition to save")]
    assert not (tmp_path / "q.h5").exists()


def test_save_partition_cancel_writes_nothing(partition_window, tmp_path, monkeypatch):
    chooser(monkeypatch, "")
    calls = spy_save(monkeypatch, partition_window)
    partition_window.btn_save_partition.click()
    assert calls == [] and list(tmp_path.iterdir()) == []


def test_save_partition_refuses_source_file(partition_window, tmp_path, monkeypatch):
    src = tmp_path / "result.h5"
    src.write_bytes(b"source")
    # as load_from_viewer stores it
    partition_window.kernel.metadata["source_file"] = str(src)
    chooser(monkeypatch, src)
    no_question(monkeypatch)
    partition_window.btn_save_partition.click()
    assert (
        src.read_bytes() == b"source"
        and str(src) in partition_window.status_bar.currentMessage()
    )


def test_assumed_geometry_shows_warning(qtbot, tmp_path, monkeypatch):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    w.load_from_viewer(
        np.full((8, 8), 10.0),
        {"bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0, "pix_dim": 0.075},
    )
    for spin, n in (
        (w.spin_dq_num, 2),
        (w.spin_sq_num, 4),
        (w.spin_dp_num, 1),
        (w.spin_sp_num, 1),
    ):
        spin.setValue(n)
    w.btn_compute_partition.click()
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    chooser(monkeypatch, tmp_path / "q.h5")
    no_question(monkeypatch)
    w.btn_save_partition.click()
    assert len(shown) == 1 and "energy" in shown[0]
    assert str(tmp_path / "q.h5") in shown[0]  # names the file that was not saved
    assert not (tmp_path / "q.h5").exists()


def test_save_partition_does_not_move_the_save_mask_default(
    partition_window, tmp_path, monkeypatch
):
    chooser(monkeypatch, tmp_path / "q.h5")
    no_question(monkeypatch)
    partition_window.btn_save_partition.click()
    assert (tmp_path / "q.h5").exists()
    starts = []

    def cancel(*a, **k):
        starts.append(a[2])
        return ("", "")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", cancel)
    partition_window._on_save_mask()
    assert starts == [str(Path.home() / "mask.h5")]


def test_unreadable_destination_is_reported_not_raised(
    partition_window, tmp_path, monkeypatch
):
    loop = tmp_path / "loop.h5"
    symlink_or_skip(loop, loop)
    chooser(monkeypatch, loop)
    no_question(monkeypatch)
    calls = spy_save(monkeypatch, partition_window)
    partition_window.btn_save_partition.click()
    assert calls == [] and str(loop) in partition_window.status_bar.currentMessage()
    assert [p.name for p in tmp_path.iterdir()] == ["loop.h5"]


def _load_mask_file(window, monkeypatch, path):
    """Run Load Mask on ``path`` (a 4x4 all-valid mask) and recompute the partition."""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    window._on_load_mask()
    window.btn_compute_partition.click()
    assert window.kernel.new_partition is not None


def test_loaded_mask_file_is_protected_by_save_partition(
    partition_window, tmp_path, monkeypatch
):
    mask = tmp_path / "mask.h5"
    with h5py.File(mask, "w") as f:
        f["mask"] = np.ones((4, 4), np.uint8)
    _load_mask_file(partition_window, monkeypatch, mask)
    before = mask.read_bytes()
    starts = []

    def pick(*a, **k):
        starts.append(a[2])
        return (str(mask), "")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", pick)
    no_question(monkeypatch)
    partition_window.btn_save_partition.click()
    assert mask.read_bytes() == before
    assert str(mask) in partition_window.status_bar.currentMessage()
    # the dialog does not start on the file it would refuse
    assert starts == [str(Path.home() / "qmap.h5")]


def test_the_dialog_does_not_start_on_a_loaded_mask_even_by_default_name(
    partition_window, tmp_path, monkeypatch
):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    mask = home / "qmap.h5"  # the default save name is also a loaded mask
    with h5py.File(mask, "w") as f:
        f["mask"] = np.ones((4, 4), np.uint8)
    _load_mask_file(partition_window, monkeypatch, mask)
    starts = []

    def cancel(*a, **k):
        starts.append(a[2])
        return ("", "")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", cancel)
    partition_window.btn_save_partition.click()
    assert starts == [str(home)]


def test_a_linked_mask_target_is_protected_by_save_partition(
    partition_window, tmp_path, monkeypatch
):
    with h5py.File(tmp_path / "data.h5", "w") as f:
        f["mask"] = np.ones((4, 4), np.uint8)
    with h5py.File(tmp_path / "mask.h5", "w") as f:
        f["mask"] = h5py.ExternalLink("data.h5", "/mask")
    _load_mask_file(partition_window, monkeypatch, tmp_path / "mask.h5")
    before = (tmp_path / "data.h5").read_bytes()
    chooser(monkeypatch, tmp_path / "data.h5")
    no_question(monkeypatch)
    partition_window.btn_save_partition.click()
    assert (tmp_path / "data.h5").read_bytes() == before


def test_save_mask_may_still_replace_the_mask_it_loaded(
    partition_window, tmp_path, monkeypatch
):
    mask = tmp_path / "mask.h5"
    with h5py.File(mask, "w") as f:
        f["mask"] = np.ones((4, 4), np.uint8)
    _load_mask_file(partition_window, monkeypatch, mask)
    chooser(monkeypatch, mask)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
    )
    partition_window._on_save_mask()
    assert "Mask saved" in partition_window.status_bar.currentMessage()


def test_virtual_mask_never_has_an_existing_partition_file_replaced(
    partition_window, tmp_path, monkeypatch
):
    with h5py.File(tmp_path / "pieces.h5", "w") as f:
        f["image"] = np.ones((4, 4), np.uint8)
    with h5py.File(tmp_path / "mask.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(4, 4), dtype="u1")
        layout[...] = h5py.VirtualSource("pieces.h5", "/image", shape=(4, 4))
        f.create_virtual_dataset("/mask", layout)
    _load_mask_file(partition_window, monkeypatch, tmp_path / "mask.h5")
    existing = tmp_path / "existing.h5"
    existing.write_bytes(b"original")
    chooser(monkeypatch, existing)
    no_question(monkeypatch)
    partition_window.btn_save_partition.click()
    assert existing.read_bytes() == b"original"
    assert "cannot all be determined" in partition_window.status_bar.currentMessage()
    chooser(monkeypatch, tmp_path / "new.h5")
    partition_window.btn_save_partition.click()
    assert (tmp_path / "new.h5").exists()


def test_raw_sidecar_is_protected(qtbot, tmp_path):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    w._set_raw_source(
        str(tmp_path / "s.h5"),
        None,
        input_paths=(str(tmp_path / "s.h5"), str(tmp_path / "s_metadata.hdf")),
    )
    assert str(tmp_path / "s_metadata.hdf") in w._protected_paths()
    w._set_raw_source(None, None)
    assert w._protected_paths() == []


def test_raw_open_records_the_averaged_range_and_inputs(raw_editor):
    window, _, source = raw_editor
    assert window.kernel.metadata["source_frames"] == {
        "begin": 0,
        "end": 2,
        "total": 2,
    }
    assert "source_frame_note" not in window.kernel.metadata
    assert window._raw_input_paths == (source,)


def test_raw_open_records_the_source_file_but_not_for_the_viewer(raw_editor):
    window, _, source = raw_editor
    assert window.kernel.metadata["source_file"] == source
    sent = []
    window.mask_applied.connect(lambda mask, seed, src: sent.append(src))
    window.export_mask_to_viewer()
    assert sent == [None]  # a raw file is not a viewer target


def test_raw_open_with_detector_gaps_exports_them_to_every_target(window, tmp_path):
    for n in range(6):  # a Rigaku 3M set, one event in each module
        words = rigaku_words([(0, 0, n + 1)])
        (tmp_path / f"scan.bin.00{n}").write_bytes(words.tobytes())
    workers = []
    window.thread_pool = SimpleNamespace(start=workers.append)
    window.load_from_raw_file(str(tmp_path / "scan.bin.000"), "APS_8IDI")
    workers.pop().run()
    assert window.kernel.seed_mask is not None  # seeded with the gaps
    sent = []
    window.mask_applied.connect(lambda *values: sent.append(values))
    window.export_mask_to_viewer()
    ((mask, seed, source),) = sent
    assert seed is None and source is None
    np.testing.assert_array_equal(mask, window.kernel.mask)
    assert mask.shape == (1676, 2100) and mask[0, 0]
    assert not mask[512:582].any() and not mask[:, 1024:1076].any()


def test_result_file_with_its_own_mask_is_named_as_the_mask_source(window, tmp_path):
    # None would give every loaded file this result's own exclusions
    result = make_result_h5(tmp_path)
    workers = []
    window.thread_pool = SimpleNamespace(start=workers.append)
    window.load_from_raw_file(result, "APS_8IDI")
    workers.pop().run()
    assert window.kernel.seed_mask is not None
    sent = []
    window.mask_applied.connect(lambda mask, seed, src: sent.append((seed, src)))
    window.export_mask_to_viewer()
    [(seed, source)] = sent
    np.testing.assert_array_equal(seed, window.kernel.seed_mask)
    assert source == result


def test_result_file_without_a_mask_names_no_source(window, tmp_path):
    result = make_result_h5(tmp_path, drop="mask")
    workers = []
    window.thread_pool = SimpleNamespace(start=workers.append)
    window.load_from_raw_file(result, "APS_8IDI")
    workers.pop().run()
    assert window.kernel.seed_mask is None
    sent = []
    window.mask_applied.connect(lambda mask, seed, src: sent.append((seed, src)))
    window.export_mask_to_viewer()
    assert sent == [(None, None)]


def _open_raw_with_partition(qtbot, path):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    workers = []
    window.thread_pool = SimpleNamespace(start=workers.append)
    window.load_from_raw_file(str(path), "APS_8IDI")
    workers.pop().run()
    window.kernel.confirm_geometry({"bcx": 4.0, "bcy": 4.0})
    window.kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    assert window.kernel.new_partition is not None
    window._refresh_partition_controls()
    return window


def test_unknown_range_note_goes_through_the_window_into_the_saved_file(
    qtbot, tmp_path, monkeypatch
):
    from xpcsviewer.simplemask.reader.beamlines.aps_8idi import APS8IDIReader

    note = "averaged frame range unknown"
    monkeypatch.setattr(APS8IDIReader, "frame_note", property(lambda self: note))
    raw = _write_raw_scan(tmp_path / "stack.h5", np.full((2, 8, 8), 10.0))
    window = _open_raw_with_partition(qtbot, raw)
    metadata = window.kernel.metadata
    assert metadata["source_frame_note"] == note and "source_frames" not in metadata
    chooser(monkeypatch, tmp_path / "q.h5")
    window.btn_save_partition.click()
    saved = read_partition_file(tmp_path / "q.h5")
    assert saved.frame_note == note and "source_frames" not in saved.attrs
    with h5py.File(tmp_path / "q.h5", "r") as f:
        assert f["/qmap"].attrs["source_frame_note"] == note
        assert "source_frames" not in f["/qmap"].attrs


def _save_both(window, monkeypatch, destination, answer):
    """Click Save Partition and run Save Mask against ``destination``."""
    chooser(monkeypatch, destination)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: answer)
    window.btn_save_partition.click()
    partition_status = window.status_bar.currentMessage()
    window._on_save_mask()
    return partition_status, window.status_bar.currentMessage()


def test_virtual_raw_open_never_replaces_an_existing_file(qtbot, tmp_path, monkeypatch):
    _image_file(tmp_path / "pieces.h5")
    scan = _vds_scan(tmp_path / "vds.h5", "pieces.h5")
    window = _open_raw_with_partition(qtbot, scan)
    assert window._raw_inputs_complete is False
    existing = tmp_path / "existing.h5"
    existing.write_bytes(b"original")
    no_question(monkeypatch)
    statuses = _save_both(window, monkeypatch, existing, QMessageBox.StandardButton.Yes)
    assert existing.read_bytes() == b"original"
    assert all("cannot all be determined" in text for text in statuses)


def test_virtual_raw_open_still_saves_to_a_new_name(qtbot, tmp_path, monkeypatch):
    _image_file(tmp_path / "pieces.h5")
    window = _open_raw_with_partition(
        qtbot, _vds_scan(tmp_path / "vds.h5", "pieces.h5")
    )
    chooser(monkeypatch, tmp_path / "new_qmap.h5")
    window.btn_save_partition.click()
    assert read_partition_file(tmp_path / "new_qmap.h5").static_num_pts == (4, 1)
    chooser(monkeypatch, tmp_path / "new_mask.h5")
    window._on_save_mask()
    assert (tmp_path / "new_mask.h5").exists()


def test_plain_raw_open_still_confirms_a_replacement(qtbot, tmp_path, monkeypatch):
    raw = _write_raw_scan(tmp_path / "raw.h5", np.full((8, 8), 10.0))
    window = _open_raw_with_partition(qtbot, raw)
    assert window._raw_inputs_complete is True
    existing = tmp_path / "existing.h5"
    existing.write_bytes(b"original")
    chooser(monkeypatch, existing)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
    )
    window.btn_save_partition.click()
    assert read_partition_file(existing).static_num_pts == (4, 1)


def test_symlink_retargeted_after_a_raw_open_still_protects_the_original(
    qtbot, tmp_path, monkeypatch
):
    first = tmp_path / "A.h5"
    _write_raw_scan(first, np.full((8, 8), 10.0))
    second = tmp_path / "B.h5"
    _write_raw_scan(second, np.full((8, 8), 20.0))
    link = tmp_path / "link.h5"
    symlink_or_skip(link, first)
    window = _open_raw_with_partition(qtbot, link)
    link.unlink()
    symlink_or_skip(link, second)
    before = first.read_bytes()
    _save_both(window, monkeypatch, first, QMessageBox.StandardButton.Yes)
    assert first.read_bytes() == before


@pytest.mark.parametrize("error", [TypeError("bad dtype"), RuntimeError("h5 failure")])
def test_unexpected_write_error_is_reported_not_raised(
    partition_window, tmp_path, monkeypatch, error
):
    destination = tmp_path / "out.h5"
    chooser(monkeypatch, destination)
    no_question(monkeypatch)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(partition_window.kernel, "save_partition", fail)
    partition_window.btn_save_partition.click()
    message = partition_window.status_bar.currentMessage()
    assert str(destination) in message and str(error) in message


def test_a_retargeted_viewer_source_still_protects_the_original(
    qtbot, tmp_path, monkeypatch
):
    real, other, alias = (
        tmp_path / "real.h5",
        tmp_path / "other.h5",
        tmp_path / "alias.h5",
    )
    real.write_bytes(b"original")
    other.write_bytes(b"other")
    symlink_or_skip(alias, real)
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    window.load_from_viewer(
        np.full((4, 4), 10.0),
        {
            "bcx": 1.501,
            "bcy": 1.5,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
            "source_file": str(alias),
        },
    )
    window.btn_compute_partition.click()
    alias.unlink()
    alias.symlink_to(other)
    no_question(monkeypatch)
    statuses = _save_both(window, monkeypatch, real, QMessageBox.StandardButton.Yes)
    assert real.read_bytes() == b"original"
    assert all("refusing to write" in text for text in statuses), statuses


def test_a_renamed_viewer_source_still_protects_the_file(qtbot, tmp_path, monkeypatch):
    original, renamed = tmp_path / "original.h5", tmp_path / "renamed.h5"
    original.write_bytes(b"original")
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    window.load_from_viewer(
        np.full((4, 4), 10.0),
        {
            "bcx": 1.501,
            "bcy": 1.5,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
            "source_file": str(original),
        },
    )
    window.btn_compute_partition.click()
    original.rename(renamed)
    no_question(monkeypatch)
    statuses = _save_both(window, monkeypatch, renamed, QMessageBox.StandardButton.Yes)
    assert renamed.read_bytes() == b"original"
    assert all("refusing to write" in text for text in statuses), statuses


def test_a_renamed_loaded_mask_is_still_protected_by_save_partition(
    partition_window, tmp_path, monkeypatch
):
    mask = tmp_path / "loaded-mask.h5"
    with h5py.File(mask, "w") as f:
        f["mask"] = np.ones((4, 4), np.uint8)
    _load_mask_file(partition_window, monkeypatch, mask)
    renamed = tmp_path / "renamed-mask.h5"
    mask.rename(renamed)
    before = renamed.read_bytes()
    chooser(monkeypatch, renamed)
    no_question(monkeypatch)  # refused by the dialog's own check, before asking
    partition_window.btn_save_partition.click()
    assert renamed.read_bytes() == before
    assert "refusing to write" in partition_window.status_bar.currentMessage()


def test_a_renamed_raw_sidecar_is_still_protected_by_save_partition(
    qtbot, tmp_path, monkeypatch
):
    raw = tmp_path / "scan.h5"
    with h5py.File(raw, "w") as f:
        f["/entry/data/data"] = np.full((8, 8), 10.0)
    sidecar = Path(
        _write_raw_scan(
            tmp_path / "scan_metadata.hdf", np.full((8, 8), 10.0), distance=4.0
        )
    )
    window = _open_raw_with_partition(qtbot, raw)
    assert str(sidecar) in window._raw_input_paths
    renamed = tmp_path / "renamed-calibration.h5"
    sidecar.rename(renamed)
    before = renamed.read_bytes()
    chooser(monkeypatch, renamed)
    no_question(monkeypatch)  # refused by the dialog's own check, before asking
    window.btn_save_partition.click()
    assert renamed.read_bytes() == before
    assert "refusing to write" in window.status_bar.currentMessage()


def test_a_renamed_raw_sidecar_is_still_protected_by_save_mask(
    qtbot, tmp_path, monkeypatch
):
    raw = tmp_path / "scan.h5"
    with h5py.File(raw, "w") as f:
        f["/entry/data/data"] = np.full((8, 8), 10.0)
    sidecar = Path(
        _write_raw_scan(
            tmp_path / "scan_metadata.hdf", np.full((8, 8), 10.0), distance=4.0
        )
    )
    window = _open_raw_with_partition(qtbot, raw)
    renamed = tmp_path / "renamed-calibration.h5"
    sidecar.rename(renamed)
    before = renamed.read_bytes()
    chooser(monkeypatch, renamed)
    no_question(monkeypatch)  # refused by the dialog's own check, before asking
    window._on_save_mask()
    message = window.status_bar.currentMessage()
    assert renamed.read_bytes() == before
    assert "refusing to write" in message and str(renamed) in message
    assert sorted(p.name for p in tmp_path.iterdir() if p.suffix != ".tmp") == sorted(
        ["scan.h5", "renamed-calibration.h5"]
    )


def test_save_mask_refuses_a_loaded_blemish_file_but_not_the_loaded_mask(
    partition_window, tmp_path, monkeypatch
):
    mask, blemish = tmp_path / "loaded-mask.h5", tmp_path / "blemish.h5"
    with h5py.File(mask, "w") as f:
        f["mask"] = np.ones((4, 4), np.uint8)
    values = np.ones((4, 4), np.uint8)
    values[0, 1] = 0
    with h5py.File(blemish, "w") as f:
        f["mask"] = values
    _load_mask_file(partition_window, monkeypatch, mask)
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *a, **k: (str(blemish), "")
    )
    partition_window._on_load_blemish()
    assert partition_window.kernel.blemish_sources() == ("blemish.h5:/mask",)

    before = blemish.read_bytes()
    chooser(monkeypatch, blemish)
    no_question(monkeypatch)  # refused by the dialog's own check, before asking
    partition_window._on_save_mask()
    assert blemish.read_bytes() == before
    assert "refusing to write" in partition_window.status_bar.currentMessage()

    chooser(monkeypatch, mask)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
    )
    partition_window._on_save_mask()
    with h5py.File(mask) as f:
        assert "version" in f.attrs  # replaced: the loaded mask file stays allowed


def test_save_mask_may_replace_the_mask_file_it_was_loaded_from(
    partition_window, tmp_path, monkeypatch
):
    mask = tmp_path / "loaded-mask.h5"
    with h5py.File(mask, "w") as f:
        f["mask"] = np.ones((4, 4), np.uint8)
    _load_mask_file(partition_window, monkeypatch, mask)
    before = mask.read_bytes()
    chooser(monkeypatch, mask)
    asked = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.Yes,
    )
    partition_window._on_save_mask()
    assert len(asked) == 1 and "loaded-mask.h5" in asked[0]
    assert mask.read_bytes() != before
    with h5py.File(mask) as f:
        assert f["mask"].shape == (4, 4) and "version" in f.attrs


# --------------------------------------------------------------- result files


@pytest.fixture
def window(qtbot):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    return w


def deliver(window, result):
    window._raw_file_worker = SimpleNamespace(worker_id="stub")
    window._on_raw_file_loaded({**result, "request_id": "stub"})


def test_result_file_skips_frame_dialog(window, monkeypatch, tmp_path):
    result_h5 = make_result_h5(tmp_path)
    calls = []
    monkeypatch.setattr(
        QFileDialog, "exec", lambda self: QtWidgets.QDialog.DialogCode.Accepted
    )
    monkeypatch.setattr(QFileDialog, "selectedFiles", lambda self: [result_h5])
    monkeypatch.setattr(
        window,
        "_choose_raw_frame_range",
        lambda: pytest.fail("no frame dialog for a result file"),
    )
    monkeypatch.setattr(
        window,
        "load_from_raw_file",
        lambda path, beamline, **kw: calls.append((path, beamline, kw)),
    )
    window._on_open_raw_file()
    assert calls == [(result_h5, "APS_8IDI", {})]


def test_complete_partition_is_restored(window, tmp_path):
    deliver(window, load_raw_average(make_result_h5(tmp_path), "APS_8IDI"))
    assert window.kernel.new_partition is not None
    assert "/xpcs/qmap" in window.status_bar.currentMessage()
    # the restored partition survives the controls' refresh and can be saved
    assert window.kernel.restored_attrs is not None
    assert window.btn_save_partition.isEnabled()
    assert window.btn_toggle_partition.isChecked()


def test_result_image_carries_its_frame_note_into_the_kernel_metadata(window, tmp_path):
    deliver(window, load_raw_average(make_result_h5(tmp_path), "APS_8IDI"))
    # a re-save records it
    assert window.kernel.metadata["source_frame_note"] == UNKNOWN_FRAMES_NOTE
    assert "source_frames" not in window.kernel.metadata


def test_partition_absent_message(window, tmp_path):
    deliver(window, load_raw_average(make_result_h5(tmp_path, maps=False), "APS_8IDI"))
    msg = window.status_bar.currentMessage()
    assert "no saved partition" in msg and "/xpcs/qmap" in msg
    assert "swing 0/0 deg" in msg
    assert window.kernel.new_partition is None


def test_status_names_a_nonzero_swing(window, tmp_path):
    path = make_result_h5(tmp_path, maps=False, swing=(0.5, -1.25))
    deliver(window, load_raw_average(path, "APS_8IDI"))
    assert "swing 0.5/-1.25 deg" in window.status_bar.currentMessage()


def test_non_result_load_keeps_the_raw_message(window, tmp_path):
    res = load_raw_average(make_result_h5(tmp_path, maps=False), "APS_8IDI")
    deliver(window, {**res, "geometry_group": None})  # what every other reader delivers
    msg = window.status_bar.currentMessage()
    assert msg == "Raw file loaded" and "no saved partition" not in msg


def test_partition_invalid_message(window, tmp_path):
    deliver(
        window,
        load_raw_average(
            make_result_h5(tmp_path, drop="static_index_mapping"), "APS_8IDI"
        ),
    )
    msg = window.status_bar.currentMessage()
    assert "partition not restored: " in msg and "static_index_mapping" in msg
    assert "no file mask applied" not in msg  # this file's mask was applied
    # image and geometry installed
    assert window.kernel.new_partition is None
    assert window.kernel.detector_image.shape == (6, 7)


def test_rejected_result_mask_reaches_the_status_message(window, tmp_path):
    path = make_result_h5(tmp_path, mask=np.full((6, 7), 2))
    deliver(window, load_raw_average(path, "APS_8IDI"))
    msg = window.status_bar.currentMessage()
    assert "partition not restored: mask" in msg and "0 and 1" in msg
    assert "no file mask applied" in msg


def test_refused_restore_names_the_difference(window, tmp_path):
    path = make_result_h5(tmp_path)
    with h5py.File(path, "r+") as f:
        f["/xpcs/qmap/blemish"][0, 0] = 0  # a result file's blemish is not loaded
    deliver(window, load_raw_average(path, "APS_8IDI"))
    msg = window.status_bar.currentMessage()
    assert "partition not restored: blemish" in msg and "/xpcs/qmap" in msg
    assert window.kernel.new_partition is None
    assert not window.btn_save_partition.isEnabled()


def test_geometry_warning_does_not_replace_the_result_message(
    window, monkeypatch, tmp_path
):
    monkeypatch.setattr(window, "_unshowable_geometry", lambda: ["energy"])
    deliver(window, load_raw_average(make_result_h5(tmp_path), "APS_8IDI"))
    msg = window.status_bar.currentMessage()
    assert "saved partition restored" in msg
    assert "outside the field range, not shown: energy" in msg


# -------------------------------------------------------------- reflection fields


def _stub(metadata):
    return {
        "scattering": np.full(metadata["shape"], 10.0, np.float64),
        "metadata": metadata,
        "qmap_result": compute_qmap(metadata["stype"], metadata),
        "metadata_is_placeholder": False,
        "source_path": "/data/stub.h5",
        "frame_count": None,
        "frame_range": None,
        "input_paths": ("/data/stub.h5",),
        "inputs_complete": True,
        "input_ids": (),
        "frame_note": "",
        "saved_partition": None,
        "partition_status": "absent",
        "partition_problem": None,
        "geometry_group": None,
    }


def reflection_stub_result():
    # alpha_i 0.2 deg, specular (105.0, 50.0), centre (100.0, 100.0)
    return _stub(
        {
            "stype": "Reflection",
            "bcx": 100.0,
            "bcy": 100.0,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
            "shape": (100, 120),
            "alpha_i_deg": 0.2,
            "specular_x": 105.0,
            "specular_y": 50.0,
        }
    )


def transmission_stub_result():
    return _stub(
        {
            "stype": "Transmission",
            "bcx": 60.0,
            "bcy": 50.0,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
            "shape": (100, 120),
            "swing_angle_horizontal": 0.0,
            "swing_angle_vertical": 0.0,
        }
    )


@pytest.fixture
def reflection_window(window):
    deliver(window, reflection_stub_result())
    return window


@pytest.fixture
def transmission_window(window):
    deliver(window, transmission_stub_result())
    return window


def test_reflection_fields_visible_and_filled(reflection_window):
    w = reflection_window
    assert set(w._active_geometry_fields()) == {
        "bcx",
        "bcy",
        "det_dist",
        "pix_dim",
        "energy",
        "alpha_i_deg",
        "specular_x",
        "specular_y",
    }
    assert w.spin_alpha_i.value() == pytest.approx(0.2)
    assert w.spin_spec_x.value() == pytest.approx(105.0)
    assert not w.spin_alpha_i.isHidden() and w.spin_alpha_i.parentWidget() is not None


def test_editing_alpha_i_recomputes_and_clears_partition(reflection_window):
    w = reflection_window
    # 2/4 nests on this image
    w.kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    before = w.kernel.qmap["alpha_f"].copy()
    w.spin_alpha_i.setValue(0.3)
    w._on_generate_qmap()
    assert not np.allclose(w.kernel.qmap["alpha_f"], before)
    assert w.kernel.new_partition is None


def test_generate_applies_a_specular_edit_to_the_qmap(reflection_window):
    w = reflection_window
    w.spin_spec_x.setValue(107.5)
    w.spin_spec_y.setValue(48.25)
    w._on_generate_qmap()
    assert w.kernel.metadata["specular_x"] == 107.5
    assert w.kernel.metadata["specular_y"] == 48.25
    # the stub's geometry by hand, points as (row, column)
    expected, _ = compute_reflection_qmap(
        10.0, (100.0, 100.0), (48.25, 107.5), (100, 120), 0.075, 5000.0, 0.2
    )
    assert set(w.kernel.qmap) == set(expected)
    for key, values in expected.items():
        np.testing.assert_array_equal(w.kernel.qmap[key], values, err_msg=key)


def test_rejected_specular_edit_keeps_the_committed_geometry(
    reflection_window, monkeypatch
):
    w = reflection_window
    shown = []
    monkeypatch.setattr(
        window_module.QMessageBox, "warning", lambda *args: shown.append(args[2])
    )
    before = {key: values.copy() for key, values in w.kernel.qmap.items()}
    w.spin_spec_x.setValue(100.0)  # the direct beam
    w.spin_spec_y.setValue(100.0)
    w._on_generate_qmap()
    assert len(shown) == 1 and "coincides with the beam center" in shown[0]
    assert "Q-map failed" in w.status_bar.currentMessage()
    assert w.kernel.metadata["specular_x"] == 105.0
    assert w.kernel.metadata["specular_y"] == 50.0
    for key, values in before.items():
        np.testing.assert_array_equal(w.kernel.qmap[key], values, err_msg=key)
    # still pending, with the typed values in the fields
    assert (w.spin_spec_x.value(), w.spin_spec_y.value()) == (100.0, 100.0)
    assert not w.btn_compute_partition.isEnabled()
    with pytest.raises(ValueError, match="Generate Q-map"):
        w.kernel.set_display_center(100.0, 100.0, source="user")


def test_transmission_hides_reflection_fields_and_omits_keys(transmission_window):
    w = transmission_window
    assert w.spin_alpha_i.isHidden() and w.spin_spec_x.isHidden()
    assert "alpha_i_deg" not in w._active_geometry_fields()
    # transmission set untouched, swing fields included
    assert w._active_geometry_fields() == w._geometry_fields
    w._on_generate_qmap()
    assert "alpha_i_deg" not in w.kernel.metadata
    assert "specular_x" not in w.kernel.metadata


def test_reflection_load_is_all_file_and_edits_are_user(reflection_window):
    w = reflection_window
    assert w.kernel.assumed_geometry() == frozenset()
    assert set(w.kernel.geometry_source().values()) == {"file"}
    w.spin_det_dist.setValue(w.spin_det_dist.value() + 1.0)
    w._on_generate_qmap()  # commits through update_parameters(..., source="user")
    assert w.kernel.geometry_source()["det_dist"] == "user"
    assert w.kernel.geometry_source()["energy"] == "file"
    # partition-save's protected inputs came with the load
    assert tuple(w._raw_input_paths) == reflection_stub_result()["input_paths"]


def test_reflection_has_no_swing_fields(reflection_window):
    assert not any(
        k.startswith("swing_angle") for k in reflection_window._active_geometry_fields()
    )


def test_ring_tools_disabled_in_reflection_and_stay_disabled_after_edits(
    reflection_window,
):
    w = reflection_window
    assert not w.btn_find_beam_center.isEnabled()
    assert not w.btn_goto_max.isEnabled()
    w.spin_det_dist.setValue(w.spin_det_dist.value() + 1.0)  # pending edit
    assert not w.btn_find_beam_center.isEnabled()
    assert not w.btn_goto_max.isEnabled()
    w._on_generate_qmap()  # commit: not pending, qmap present
    # the old handler re-enabled it here
    assert not w.btn_find_beam_center.isEnabled()
    assert not w.btn_goto_max.isEnabled()
    assert "transmission" in w.btn_find_beam_center.toolTip().lower()
    assert w.btn_swap_xy.isEnabled()  # an explicit user choice stays available


@pytest.mark.parametrize("fixture", ["reflection_window", "transmission_window"])
def test_generate_redraws_the_shown_qmap(request, fixture):
    w = request.getfixturevalue(fixture)
    w.action_toggle_qmap.trigger()
    w.spin_energy.setValue(w.spin_energy.value() + 1.0)
    w._on_generate_qmap()
    expected = np.where(w.kernel.mask, w.kernel.qmap["q"], np.nan)
    np.testing.assert_array_equal(w.image_view.imageItem.image, expected)


def test_generate_moves_the_centre_marker(transmission_window):
    w = transmission_window
    w.action_show_center.setChecked(True)
    before = w.image_view.roi_items["center"].getData()[0][0]
    w.spin_bcx.setValue(w.spin_bcx.value() + 5.0)
    w._on_generate_qmap()
    assert w.image_view.roi_items["center"].getData()[0][0] == before + 5.0


def test_empty_window_ring_tools_are_safe(window):
    w = window  # kernel is None: nothing loaded
    assert w._ring_tools_allowed() is True
    assert not w.btn_find_beam_center.isEnabled()  # as after a failed open
    assert not w.btn_goto_max.isEnabled()
    w._refresh_ring_tool_buttons()  # must not dereference kernel.qmap
    assert not w.btn_find_beam_center.isEnabled()
    assert not w.btn_goto_max.isEnabled()


def test_source_change_switches_field_set_and_button(reflection_window):
    w = reflection_window
    deliver(w, transmission_stub_result())  # reflection -> transmission
    assert "alpha_i_deg" not in w._active_geometry_fields()
    assert w.btn_find_beam_center.isEnabled() and w.btn_goto_max.isEnabled()
    assert set(w._committed_geometry) == set(w._active_geometry_fields())
    deliver(w, reflection_stub_result())  # transmission -> reflection
    assert "alpha_i_deg" in w._active_geometry_fields()
    assert not w.btn_find_beam_center.isEnabled()
    assert not w.btn_goto_max.isEnabled()


def _forbid_ring_tools(w, monkeypatch):
    def refuse(*a, **k):
        pytest.fail("a ring tool ran for a reflection image")

    for name in ("find_beam_center", "ring_fit_center", "set_display_center"):
        monkeypatch.setattr(w.kernel, name, refuse)
    monkeypatch.setattr(window_module, "find_center_symmetric", refuse)
    monkeypatch.setattr(w, "_choose_refined_center", refuse)


def test_find_center_handler_refused_without_button(reflection_window, monkeypatch):
    w = reflection_window
    before = w.kernel.display_center()
    _forbid_ring_tools(w, monkeypatch)
    w._on_find_beam_center()  # a shortcut or direct call
    # an emitted signal ignores the disabled state
    w.btn_find_beam_center.clicked.emit()
    assert "reflection" in w.status_bar.currentMessage().lower()
    assert w.kernel.display_center() == before


def test_goto_max_refused_in_reflection(reflection_window, monkeypatch):
    w = reflection_window
    before = w.kernel.display_center()
    _forbid_ring_tools(w, monkeypatch)
    w.btn_goto_max.clicked.emit()
    assert "reflection" in w.status_bar.currentMessage().lower()
    assert w.kernel.display_center() == before


@pytest.mark.parametrize("name", ["spin_alpha_i", "spin_spec_x", "spin_spec_y"])
def test_editing_a_reflection_field_is_pending_until_generated(reflection_window, name):
    w = reflection_window
    field = getattr(w, name)
    assert w.spin_swing_h.isHidden() and w.spin_swing_v.isHidden()
    assert w.btn_compute_partition.isEnabled()
    field.setValue(field.value() + 0.1)
    assert not w.btn_compute_partition.isEnabled()
    with pytest.raises(ValueError, match="Generate Q-map"):  # the kernel knows
        w.kernel.set_display_center(100.0, 100.0, source="user")
    w._on_generate_qmap()
    assert w.btn_compute_partition.isEnabled()


def test_edit_during_a_load_leaves_ring_tools_disabled(
    transmission_window, monkeypatch
):
    w = transmission_window
    with monkeypatch.context() as running:  # undone before the window closes
        running.setattr(w, "_raw_file_worker", object())
        w._set_raw_open_busy(True)
        w.spin_det_dist.setValue(w.spin_det_dist.value() + 1.0)
        w.spin_det_dist.setValue(w.spin_det_dist.value() - 1.0)  # not pending
        assert not w.btn_find_beam_center.isEnabled()
        assert not w.btn_goto_max.isEnabled()
    w._set_raw_open_busy(False)
    assert w.btn_find_beam_center.isEnabled() and w.btn_goto_max.isEnabled()


def test_emptying_the_canvas_restores_the_transmission_panel(reflection_window):
    w = reflection_window
    tip = w.btn_goto_max.toolTip()
    w.load_from_viewer(None, None)
    assert w.spin_alpha_i.isHidden() and w.spin_spec_y.isHidden()
    assert not w.spin_swing_h.isHidden()
    assert not w.btn_find_beam_center.isEnabled()
    assert not w.btn_goto_max.isEnabled()
    assert w.btn_goto_max.toolTip() != tip  # the transmission tooltip is back


def test_unshowable_specular_spot_is_marked_and_kept(window):
    metadata = {**reflection_stub_result()["metadata"], "specular_x": 2e6}
    deliver(window, _stub(metadata))
    assert window.label_for("specular_x").text().endswith("(not shown)")
    window.spin_alpha_i.setValue(0.3)
    window._on_generate_qmap()
    assert window.kernel.metadata["specular_x"] == 2e6


@pytest.mark.parametrize("name", ["a.tpx", "a.tpx.000"])
def test_timepix_load_shows_the_note_and_no_preview(
    window, tmp_path, fake_timepix, name
):
    image = np.arange(15.0).reshape(5, 3)
    fake_timepix(det_size=(5, 3), get_scattering=lambda self, **k: image)
    path = tmp_path / name
    path.write_bytes(b"data")
    deliver(window, load_raw_average(str(path), "APS_8IDI"))
    np.testing.assert_array_equal(window._detector_image, image)
    message = window.status_bar.currentMessage()
    assert message.endswith("; averaged frame range unknown")
    assert not window.raw_frame_display.isEnabled()


def _rigaku_load(tmp_path, n):
    path = tmp_path / "a.bin"
    path.write_bytes(rigaku_words([(f, 0, 1) for f in range(n)]).tobytes())
    return load_raw_average(str(path), "APS_8IDI")


@pytest.mark.parametrize("frames,expected", [(150, 100), (30, 30)])
def test_rigaku_load_sets_preview_count(window, tmp_path, frames, expected):
    changes = []
    window.raw_frame_count.valueChanged.connect(changes.append)
    deliver(window, _rigaku_load(tmp_path, frames))
    assert window.raw_frame_count.value() == expected
    assert changes == []  # so the default queues no preview


def test_bix_load_reaches_the_window(window, tmp_path):
    path = tmp_path / "a.bix"
    events = [(0, 449, 2), (1, 449, 4)]
    path.write_bytes(rigaku_words(events, LAYOUT_BIX).tobytes())
    deliver(window, load_raw_average(str(path), "APS_8IDI"))
    assert window._detector_image.shape == (512, 448)
    assert window._detector_image[1, 1] == 3
    assert window.raw_frame_display.isEnabled()


def test_imm_load_keeps_preview_count_one(window, tmp_path):
    path = tmp_path / "a.imm"
    path.write_bytes(raw_frame(4, 4, 0, 16, np.ones(16, "<u2").tobytes()) * 3)
    deliver(window, load_raw_average(str(path), "APS_8IDI"))
    assert window.raw_frame_count.value() == 1


def test_payload_without_notes_or_default_loads(window, tmp_path):
    result = _rigaku_load(tmp_path, 3)
    del result["notes"], result["default_frame_average"]
    deliver(window, result)
    assert window.raw_frame_count.value() == 1


def test_notes_follow_the_result_file_text(window, tmp_path):
    result = load_raw_average(make_result_h5(tmp_path, maps=False), "APS_8IDI")
    deliver(window, {**result, "notes": ["n1", "n2"]})
    msg = window.status_bar.currentMessage()
    assert "no saved partition" in msg and msg.endswith("; n1; n2")
    # the bar cuts a long line off, so the whole text is in its tooltip
    assert window.status_bar.toolTip() == msg


def test_notes_outlive_the_status_message(window, tmp_path):
    result = _rigaku_load(tmp_path, 3)
    deliver(window, {**result, "notes": ["n1", "n2"]})
    label = window.raw_notes_label
    window.show()
    window.status_bar.showMessage("x=1")  # a mouse move over the image
    assert label.isVisible()
    window.status_bar.clearMessage()  # an opened menu
    assert label.isVisible()
    assert label.text() == "Reader notes: 2" and label.toolTip() == "n1; n2"

    window._set_raw_source(None, None)  # as a viewer load does
    assert label.isHidden() and label.toolTip() == ""


def test_load_without_notes_shows_no_label(window, tmp_path):
    result = _rigaku_load(tmp_path, 3)
    deliver(window, {**result, "notes": ["n1"]})
    deliver(window, {**result, "notes": []})
    assert window.raw_notes_label.isHidden()


@pytest.mark.parametrize(
    "placeholder,notes,warning,expected,timeout",
    [
        (False, [], "", "Raw file loaded", 3000),
        (False, ["n1"], "", "Raw file loaded; n1", 0),
        (False, [], "Geometry assumed: energy", None, 0),
        (False, ["n1"], "Geometry assumed: energy", None, 0),
        (True, [], "Geometry assumed: energy", "placeholder", 8000),
        (True, ["n1"], "Geometry assumed: energy", "placeholder", 0),
    ],
)
def test_plain_load_says_notes_and_warning_at_once(
    window, tmp_path, monkeypatch, placeholder, notes, warning, expected, timeout
):
    result = load_raw_average(make_result_h5(tmp_path, maps=False), "APS_8IDI")
    monkeypatch.setattr(window, "_geometry_warning", lambda: warning)
    shown = []
    monkeypatch.setattr(
        window.status_bar, "showMessage", lambda text, ms=0: shown.append((text, ms))
    )
    deliver(
        window,
        {
            **result,
            "geometry_group": None,
            "metadata_is_placeholder": placeholder,
            "notes": notes,
        },
    )
    text, ms = shown[-1]
    assert ms == timeout
    if expected == "placeholder":
        assert text.startswith("Loaded with placeholder geometry")
        assert text.endswith("; ".join(["", *notes]))
    else:
        assert text == (expected or "; ".join(["Raw file loaded", *notes, warning]))


def test_tiff_source_passes_nativefiles(window, monkeypatch, tmp_path):
    path = tmp_path / "scan.tif"
    path.touch()
    tiff = next(s for s in reader_pkg.RAW_SOURCES if s.beamline == "NativeFiles")
    loads = _stub_picker(monkeypatch, window, path, reader_pkg.name_filter(tiff))
    window._on_open_raw_file()
    assert loads == [(str(path), "NativeFiles")]
