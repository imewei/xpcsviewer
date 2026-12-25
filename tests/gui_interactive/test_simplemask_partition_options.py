# tests/gui_interactive/test_simplemask_partition_options.py
import re

import numpy as np
import pyqtgraph as pg
import pytest

from xpcsviewer.simplemask import SimpleMaskWindow, simplemask_kernel


@pytest.fixture
def partition_window(qtbot):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    w.load_from_viewer(
        np.full((9, 9), 10.0),
        {"bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0, "pix_dim": 0.075, "energy": 10.0},
    )
    for spin, n in (
        (w.spin_dq_num, 2),
        (w.spin_sq_num, 4),
        (w.spin_dp_num, 1),
        (w.spin_sp_num, 1),
    ):
        spin.setValue(n)
    w.btn_compute_partition.click()
    assert w.kernel.new_partition is not None
    return w


def test_rounding_is_visible(partition_window):
    w = partition_window
    w.spin_dq_num.setValue(10)
    w.spin_sq_num.setValue(15)
    w.btn_compute_partition.click()
    assert w.spin_sq_num.value() == 20
    assert w.status_bar.currentMessage().startswith(
        "Partition computed:"
    )  # one message carries every note
    assert "raised from 15 to 20" in w.status_bar.currentMessage()


@pytest.mark.parametrize(
    "dynamic,static,shown",
    [
        ("spin_dq_num", "spin_sq_num", (600, 1000, 1200)),
        ("spin_dp_num", "spin_sp_num", (240, 360, 480)),
    ],
)
def test_rounding_past_the_spin_maximum(partition_window, dynamic, static, shown):
    w = partition_window
    d, s, rounded = shown
    getattr(w, dynamic).setValue(d)
    getattr(w, static).setValue(s)
    w.btn_compute_partition.click()
    assert getattr(w, static).value() == rounded and w.kernel.new_partition is not None


def test_rounding_is_reported_when_the_compute_fails(partition_window, monkeypatch):
    monkeypatch.setattr(
        "xpcsviewer.simplemask.simplemask_window.QMessageBox.warning",
        lambda *a, **k: None,
    )
    w = partition_window
    w.combo_partition_mode.setCurrentText("general")
    w.combo_axis1.setCurrentText("q")  # q twice: the compute is refused
    w.spin_dq_num.setValue(10)
    w.spin_sq_num.setValue(15)
    w.btn_compute_partition.click()
    message = w.status_bar.currentMessage()
    assert (
        message.startswith("Partition computation failed")
        and "raised from 15 to 20" in message
    )


def test_compute_with_per_group_bins_each_group(partition_window, monkeypatch):
    w = partition_window
    labels = np.zeros((9, 9), np.int32)
    labels[:, :4] = 1
    labels[:, 5:] = 2
    monkeypatch.setattr(w.kernel, "group_labels", lambda: labels)
    monkeypatch.setattr(w.kernel, "has_group_labels", lambda: True)
    w._refresh_mask_display()
    w.check_per_group.setChecked(True)
    w.btn_compute_partition.click()
    roi = w.kernel.new_partition["dynamic_roi_map"]
    assert w.kernel.new_partition["dynamic_num_pts"] == [
        4,
        2,
    ]  # two groups of 2 q x 1 phi bins
    first, second = set(roi[labels == 1].tolist()), set(roi[labels == 2].tolist())
    assert first and second and not (first & second) and not roi[:, 4].any()


def test_bin_rows_and_notice_name_the_selected_axes(partition_window):
    w = partition_window
    layout = w.spin_dq_num.parentWidget().layout()
    w.combo_partition_mode.setCurrentText("x-y")
    assert layout.labelForField(w.spin_dq_num).text() == "Dynamic x:"
    assert layout.labelForField(w.spin_sp_num).text() == "Static y:"
    w.spin_dq_num.setValue(10)
    w.spin_sq_num.setValue(15)
    w.btn_compute_partition.click()
    assert "Static x bins raised from 15 to 20" in w.status_bar.currentMessage()
    assert re.match(
        r"Partition computed: \d+ dynamic bins\. ", w.status_bar.currentMessage()
    )


def test_bin_rows_without_a_qmap_are_numbered(qtbot):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    w.combo_partition_mode.setCurrentText("general")
    layout = w.spin_dq_num.parentWidget().layout()
    assert layout.labelForField(w.spin_dq_num).text() == "Dynamic axis 0:"
    assert layout.labelForField(w.spin_sp_num).text() == "Static axis 1:"


def test_overlay_blanks_pixels_the_partition_excluded(partition_window):
    w = partition_window
    w.combo_partition_style.setCurrentText(
        "logarithmic"
    )  # q = 0 at the beam centre (4, 4)
    w.btn_compute_partition.click()
    shown = w._create_partition_display(w.kernel.new_partition)
    assert np.isnan(shown[4, 4]) and np.isfinite(shown[0, 0])


def test_offset_and_fold_disabled_without_angular_axis(partition_window):
    w = partition_window
    w.combo_partition_mode.setCurrentText("x-y")
    assert not w.spin_phi_offset.isEnabled() and not w.spin_symmetry_fold.isEnabled()


def test_axis_combos_only_for_general(partition_window):
    w = partition_window
    assert not w.combo_axis0.isEnabled() and not w.combo_axis1.isEnabled()
    w.combo_partition_mode.setCurrentText("general")
    assert w.combo_axis0.isEnabled() and w.combo_axis1.isEnabled()
    assert {"q", "phi", "x", "y", "TTH"} <= {
        w.combo_axis0.itemText(i) for i in range(w.combo_axis0.count())
    }


def _axis_items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


def test_axis_combos_are_filled_by_the_load_itself(partition_window):
    w = partition_window  # no Generate Q-Map click: load_from_viewer built the map through read_data
    assert (
        _axis_items(w.combo_axis0)
        == _axis_items(w.combo_axis1)
        == sorted(w.kernel.qmap)
    )


def test_axis_combos_follow_a_precomputed_map(partition_window):
    w = partition_window  # a raw load installs its own map directly (simplemask_kernel.py:363-366)
    qmap = {**w.kernel.qmap, "zeta": w.kernel.qmap["q"]}
    w._install_detector_image(
        np.full((9, 9), 10.0),
        dict(w.kernel.metadata),
        qmap_result=(qmap, {**w.kernel.qmap_unit, "zeta": "1/A"}),
    )
    assert "zeta" in _axis_items(w.combo_axis0) and "zeta" in _axis_items(w.combo_axis1)


@pytest.mark.parametrize("selected", [("qr", "qz"), ("phi", "qz"), ("qr", "q")])
def test_vanished_axes_fall_back_to_distinct_keys(partition_window, selected):
    w = partition_window
    qmap, units = dict(w.kernel.qmap), dict(w.kernel.qmap_unit)

    def install(qmap, units):
        w._install_detector_image(
            np.full((9, 9), 10.0), dict(w.kernel.metadata), qmap_result=(qmap, units)
        )

    install(
        {**qmap, "qr": qmap["q"], "qz": qmap["q"]},
        {**units, "qr": "1/A", "qz": "1/A"},
    )
    w.combo_axis0.setCurrentText(selected[0])
    w.combo_axis1.setCurrentText(selected[1])
    install(qmap, units)
    after = (w.combo_axis0.currentText(), w.combo_axis1.currentText())
    assert after[0] != after[1]
    for old, new, default in zip(selected, after, ("q", "phi")):
        if old in qmap:
            assert new == old
        elif default not in selected:
            assert new == default


def test_axis_combos_are_refilled_after_regeneration(partition_window):
    w = partition_window
    w.combo_axis0.clear()
    w.combo_axis1.clear()
    w.action_generate_qmap.trigger()
    assert _axis_items(w.combo_axis0) == sorted(w.kernel.qmap)


def test_axis_combos_are_empty_and_disabled_without_a_map(qtbot, monkeypatch):
    # load_from_viewer fills missing geometry with defaults and builds a map (SimpleMaskKernel.read_data),
    # so a missing map needs a genuine geometry failure, as test_pending_invalid_geometry_blocks_partition_export does.
    def invalid_geometry(*args, **kwargs):
        raise ValueError("invalid detector distance")

    monkeypatch.setattr(simplemask_kernel, "compute_qmap", invalid_geometry)
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    w.load_from_viewer(
        np.full((9, 9), 10.0),
        {"bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0, "pix_dim": 0.075, "energy": 10.0},
    )
    w.combo_partition_mode.setCurrentText("general")
    assert w.kernel.qmap is None
    assert w.combo_axis0.count() == w.combo_axis1.count() == 0
    assert not w.combo_axis0.isEnabled() and not w.combo_axis1.isEnabled()


def test_a_failed_reload_empties_the_axis_combos(partition_window, monkeypatch):
    w = partition_window
    w.combo_partition_mode.setCurrentText("general")
    assert w.combo_axis0.count() > 0

    def invalid_geometry(*args, **kwargs):
        raise ValueError("invalid detector distance")

    monkeypatch.setattr(simplemask_kernel, "compute_qmap", invalid_geometry)
    w.load_from_viewer(
        np.full((9, 9), 10.0),
        {"bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0, "pix_dim": 0.075, "energy": 10.0},
    )
    assert w.kernel.qmap is None
    assert w.combo_axis0.count() == w.combo_axis1.count() == 0
    assert not w.combo_axis0.isEnabled() and not w.combo_axis1.isEnabled()


def test_a_refused_reflection_load_leaves_no_old_dataset(partition_window):
    w = partition_window
    w.image_view.add_item(pg.CircleROI((1, 1), (2, 2)), label="roi_old")
    w.mark_unsaved()
    w.load_from_viewer(
        np.full((9, 9), 10.0),
        {"stype": "Reflection", "bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0},
    )
    assert w.kernel.qmap is None and w.kernel.new_partition is None
    assert not w.btn_compute_partition.isEnabled()
    assert w.combo_axis0.count() == w.combo_axis1.count() == 0
    assert "alpha_i_deg" in w.status_bar.currentMessage()
    # neither image is left: no pixels, ROIs, dirty flag or generate advice
    assert w.kernel.detector_image is None and w._detector_image is None
    assert "No data loaded" in w.info_label.text()
    assert not w.image_view.roi_items
    assert not w.has_unsaved_changes()


def test_clearing_the_viewer_image_empties_and_disables_axis_combos(partition_window):
    w = partition_window
    w.combo_partition_mode.setCurrentText("general")
    assert w.combo_axis0.count() > 0 and w.combo_axis0.isEnabled()
    w.load_from_viewer(
        None, None
    )  # the clear branch returns before _install_detector_image
    assert w.combo_axis0.count() == w.combo_axis1.count() == 0
    assert not w.combo_axis0.isEnabled() and not w.combo_axis1.isEnabled()


def test_per_group_disabled_without_groups(partition_window):
    assert (
        partition_window.kernel.group_labels() is None
        and not partition_window.check_per_group.isEnabled()
    )


def test_per_group_follows_group_labels_on_refresh(partition_window, monkeypatch):
    w = partition_window
    labels = np.zeros((9, 9), np.int32)
    labels[:, :4] = 1
    state = {"labels": labels}
    monkeypatch.setattr(w.kernel, "group_labels", lambda: state["labels"])
    monkeypatch.setattr(
        w.kernel, "has_group_labels", lambda: state["labels"] is not None
    )
    w._refresh_mask_display()  # what Apply, Undo, Redo and Reset call
    assert w.check_per_group.isEnabled()
    w.check_per_group.setChecked(True)
    state["labels"] = None
    w._refresh_mask_display()
    assert not w.check_per_group.isEnabled()
    w.btn_compute_partition.click()  # a disabled box counts as unchecked
    assert w.kernel.new_partition is not None


def test_disabled_controls_contribute_their_defaults(partition_window):
    w = partition_window
    w.spin_phi_offset.setValue(30.0)
    w.spin_symmetry_fold.setValue(2)
    w.combo_partition_mode.setCurrentText("x-y")
    w.btn_compute_partition.click()
    assert w.kernel.new_partition["map_names"] == ["x", "y"]


def test_general_mode_starts_on_two_different_axes(partition_window):
    w = partition_window
    w.combo_partition_mode.setCurrentText("general")
    assert (w.combo_axis0.currentText(), w.combo_axis1.currentText()) == ("q", "phi")
    w.btn_compute_partition.click()
    assert w.kernel.new_partition["map_names"] == ["q", "phi"]


def _ready(w, monkeypatch):
    pass


def _general(w, monkeypatch):
    w.combo_partition_mode.setCurrentText("general")


def _grouped(w, monkeypatch):
    labels = np.zeros((9, 9), np.int32)
    labels[:, :4] = 1
    labels[:, 4:] = 2
    monkeypatch.setattr(w.kernel, "group_labels", lambda: labels)
    monkeypatch.setattr(w.kernel, "has_group_labels", lambda: True)
    w._refresh_mask_display()


_CHANGE = {
    "combo_partition_mode": (
        _ready,
        lambda w: w.combo_partition_mode.setCurrentText("x-y"),
    ),
    "combo_partition_style": (
        _ready,
        lambda w: w.combo_partition_style.setCurrentText("logarithmic"),
    ),
    "spin_phi_offset": (_ready, lambda w: w.spin_phi_offset.setValue(30.0)),
    "spin_symmetry_fold": (_ready, lambda w: w.spin_symmetry_fold.setValue(2)),
    "combo_axis0": (_general, lambda w: w.combo_axis0.setCurrentText("x")),
    "combo_axis1": (_general, lambda w: w.combo_axis1.setCurrentText("y")),
    "check_per_group": (_grouped, lambda w: w.check_per_group.setChecked(True)),
}


@pytest.mark.parametrize("control", list(_CHANGE))
def test_every_control_invalidates(partition_window, monkeypatch, control):
    w = partition_window
    prepare, change = _CHANGE[control]
    prepare(w, monkeypatch)
    w.btn_compute_partition.click()
    w.btn_toggle_partition.click()  # overlay on
    assert w._show_partition_overlay and w.btn_save_partition.isEnabled()
    change(w)
    assert w.kernel.new_partition is None
    assert (
        not w.btn_export_partition.isEnabled()
        and not w.btn_toggle_partition.isEnabled()
    )
    assert not w.btn_save_partition.isEnabled() and not w._show_partition_overlay


def test_excluded_pixels_in_status(partition_window):
    w = partition_window
    w.combo_partition_style.setCurrentText("logarithmic")
    w.btn_compute_partition.click()
    assert "1 pixel with q <= 0 excluded" in w.status_bar.currentMessage()


def test_viewer_export_carries_effective_mask(partition_window, qtbot):
    w = partition_window
    w.combo_partition_style.setCurrentText("logarithmic")
    w.btn_compute_partition.click()
    with qtbot.waitSignal(w.qmap_exported) as blocker:
        w.btn_export_partition.click()
    assert not blocker.args[0]["mask"][
        4, 4
    ]  # the q == 0 pixel is not exported as valid


def test_general_axes_offset_and_fold_reach_the_computation(partition_window):
    w = partition_window
    w.combo_partition_mode.setCurrentText("general")
    w.combo_axis0.setCurrentText("x")
    w.combo_axis1.setCurrentText("phi")
    w.spin_phi_offset.setValue(30.0)
    w.spin_symmetry_fold.setValue(2)
    w.btn_compute_partition.click()
    record = w.kernel.partition_options
    used = (record["axes"], record["phi_offset"], record["symmetry_fold"])
    assert used == (["x", "phi"], 30.0, 2)


def test_a_kernel_refusal_is_shown_in_the_dialog(partition_window, monkeypatch):
    shown = []
    monkeypatch.setattr(
        "xpcsviewer.simplemask.simplemask_window.QMessageBox.warning",
        lambda parent, title, text: shown.append((title, text)),
    )
    w = partition_window
    w.combo_partition_mode.setCurrentText("general")
    w.combo_axis1.setCurrentText("q")  # q twice: the kernel refuses
    w.btn_compute_partition.click()
    assert shown == [("Partition Not Valid", "axes must differ, got ('q', 'q')")]


def test_an_unexpected_value_error_is_shown_and_logged(
    partition_window, monkeypatch, caplog
):
    shown = []
    monkeypatch.setattr(
        "xpcsviewer.simplemask.simplemask_window.QMessageBox.warning",
        lambda parent, title, text: shown.append((title, text)),
    )

    def boom(*args, **kwargs):
        raise ValueError("boom")

    w = partition_window
    monkeypatch.setattr(w.kernel, "compute_partition", boom)
    with caplog.at_level("ERROR"):
        w.btn_compute_partition.click()
    assert shown == [("Partition Failed", "boom")]
    assert [type(r.exc_info[1]) for r in caplog.records if r.exc_info] == [ValueError]
