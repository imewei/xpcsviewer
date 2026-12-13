"""Mask editor interactions: centre actions, geometry and display controls."""

# tests/gui_interactive/test_simplemask_interactions.py (new file; Tasks 3, 4, 6 and 7 add to it)
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QMessageBox

from xpcsviewer.simplemask import SimpleMaskWindow, simplemask_kernel
from xpcsviewer.simplemask.roi_geometry import pixel_centre

GEOM = {"bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0, "pix_dim": 0.075, "energy": 10.0}
SWUNG_GEOM = {
    **GEOM,
    "bcx": 5.0,
    "bcy": 5.0,
    "swing_angle_horizontal": 0.01,
}  # ~11.6 px shift


def _peak_image():
    # the smoothed maximum is at (col 13, row 6); (0, 0) is an isolated hot pixel
    img = np.ones((21, 21))
    img[5:8, 12:15] = 50
    img[0, 0] = 1e6
    return img


@pytest.fixture
def window(qtbot):  # no data loaded; tests call load_from_viewer
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    return w


@pytest.fixture
def window_swung(window):  # 21x21 image, swung detector, display centre ~(16.6, 5)
    window.load_from_viewer(_peak_image(), dict(SWUNG_GEOM))
    return window


def test_negative_centre_is_shown_not_clamped(
    window,
):  # baseline, green before the task
    window.load_from_viewer(np.ones((8, 8)), {**GEOM, "bcx": -40.0})
    assert window.spin_bcx.value() == -40.0


def test_missing_energy_marked_assumed(window):
    window.load_from_viewer(
        np.ones((8, 8)), {k: v for k, v in GEOM.items() if k != "energy"}
    )
    assert "energy" in window.kernel.assumed_geometry()
    assert "(assumed)" in window.label_for("energy").text()
    assert "energy" in window.status_bar.currentMessage()


def test_placeholder_viewer_load_marks_all_five(window):
    window.load_from_viewer(np.ones((8, 8)), {**GEOM, "geometry_is_placeholder": True})
    assert all(
        "(assumed)" in window.label_for(k).text()
        for k in ("bcx", "bcy", "det_dist", "pix_dim", "energy")
    )


def test_swing_edit_is_pending_until_generate(window):
    window.load_from_viewer(np.ones((8, 8)), GEOM)
    window.spin_swing_h.setValue(0.5)
    assert not window.btn_compute_partition.isEnabled()
    assert window.kernel.metadata.get("swing_angle_horizontal", 0.0) != 0.5
    window.action_generate_qmap.trigger()
    assert window.kernel.metadata["swing_angle_horizontal"] == 0.5
    assert window.btn_compute_partition.isEnabled()


def test_generate_with_unchanged_default_clears_marker(window):
    window.load_from_viewer(
        np.ones((8, 8)), {k: v for k, v in GEOM.items() if k != "energy"}
    )
    assert window.spin_energy.value() == 10.0  # the default
    window.action_generate_qmap.trigger()
    assert "energy" not in window.kernel.assumed_geometry()
    assert "(assumed)" not in window.label_for("energy").text()


def test_failed_generate_keeps_marker(window, monkeypatch):
    window.load_from_viewer(
        np.ones((8, 8)), {k: v for k, v in GEOM.items() if k != "energy"}
    )
    window.spin_det_dist.setValue(
        4000.0
    )  # the spinbox minimum is 1 mm (ui/simplemask_ui.py:140), so 0 cannot be entered

    def fail(*args, **kwargs):
        raise ValueError("synthetic Q-map failure")

    monkeypatch.setattr(
        simplemask_kernel, "compute_qmap", fail
    )  # after the initial load, before Generate
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *args, **kwargs: QMessageBox.StandardButton.Ok
    )
    window.action_generate_qmap.trigger()
    assert "energy" in window.kernel.assumed_geometry()
    assert "(assumed)" in window.label_for("energy").text()


def test_out_of_range_value_refused_not_clamped(window):
    window.load_from_viewer(np.ones((8, 8)), GEOM)
    window.kernel.metadata["bcx"] = 2e6  # beyond the +-1e6 range
    window._update_geometry_spinboxes()
    assert window.spin_bcx.value() == 4.0  # unchanged, not clamped to 1e6
    assert "bcx" in window.status_bar.currentMessage()


def test_swing_field_does_not_carry_over_to_the_next_file(window):
    window.load_from_viewer(np.ones((8, 8)), dict(SWUNG_GEOM))
    assert window.spin_swing_h.value() == 0.01
    window.load_from_viewer(np.ones((8, 8)), GEOM)  # no swing keys
    assert window.spin_swing_h.value() == 0.0


def test_goto_max_commits_display_centre_with_swing(window_swung):
    window_swung.btn_goto_max.click()
    assert window_swung.kernel._display_center() == pytest.approx((13, 6))
    assert window_swung.kernel.geometry_source()["bcx"] == "user"
    assert (
        window_swung.kernel.qmap is not None
        and window_swung.kernel.new_partition is None
    )


def test_swap_updates_spinboxes(window):
    window.load_from_viewer(np.ones((8, 8)), {**GEOM, "bcx": 2.0, "bcy": 5.0})
    window.btn_swap_xy.click()
    assert (window.spin_bcx.value(), window.spin_bcy.value()) == (5.0, 2.0)


def test_swap_on_assumed_centre_is_reported_not_applied(window):
    window.load_from_viewer(
        np.ones((8, 8)), {k: v for k, v in GEOM.items() if k not in ("bcx", "bcy")}
    )
    before = dict(window.kernel.metadata)
    window.btn_swap_xy.click()
    assert (
        window.kernel.metadata == before and "bcx" in window.status_bar.currentMessage()
    )
    assert {"bcx", "bcy"} <= window.kernel.assumed_geometry()


def test_goto_max_refused_when_ring_tools_are_not_allowed(window_swung, monkeypatch):
    # The reflection reader does not exist yet; 06 Task 7 makes this guard false for stype "Reflection".
    # The guard is faked here, and the handler is called directly because a click on a disabled button is a no-op.
    from xpcsviewer.simplemask import simplemask_window as window_module

    w = window_swung
    monkeypatch.setattr(w, "_ring_tools_allowed", lambda: False, raising=False)
    for name in ("set_display_center", "swap_center"):
        monkeypatch.setattr(
            w.kernel, name, lambda *a, **k: pytest.fail("the centre must not change")
        )
    monkeypatch.setattr(
        window_module,
        "max_intensity_pixel",
        lambda *a, **k: pytest.fail("no maximum may be computed"),
        raising=False,
    )
    before = (dict(w.kernel.metadata), w.kernel.geometry_source())
    w._on_goto_max()
    assert w.status_bar.currentMessage() == "Not available for reflection geometry"
    assert (dict(w.kernel.metadata), w.kernel.geometry_source()) == before


def test_swap_stays_available_when_ring_tools_are_not_allowed(window, monkeypatch):
    window.load_from_viewer(np.ones((8, 8)), {**GEOM, "bcx": 2.0, "bcy": 5.0})
    monkeypatch.setattr(window, "_ring_tools_allowed", lambda: False, raising=False)
    window._on_swap_xy()
    assert (window.spin_bcx.value(), window.spin_bcy.value()) == (5.0, 2.0)


def test_goto_max_without_an_image_reports_and_does_not_raise(window):
    assert window.kernel is None
    window._on_goto_max()
    assert window.status_bar.currentMessage() == "No image loaded"


def test_goto_max_refused_while_pending(window_swung):
    w = window_swung
    w.spin_det_dist.setValue(w.spin_det_dist.value() + 1.0)  # pending edit
    before = dict(w.kernel.metadata)
    w._on_goto_max()
    assert w.kernel.metadata == before and "Q-map" in w.status_bar.currentMessage()
