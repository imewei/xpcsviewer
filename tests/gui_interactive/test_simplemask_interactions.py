"""Mask editor interactions: centre actions, geometry and display controls."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QMessageBox

import xpcsviewer.simplemask.simplemask_window as sm_window
from xpcsviewer.simplemask import SimpleMaskWindow, simplemask_kernel
from xpcsviewer.simplemask.area_mask import beamstop_disc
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
):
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
    assert window_swung.kernel.display_center() == pytest.approx((13, 6))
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
    # No reflection reader yet, so the guard is always true for loaded data.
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


TAB_THRESHOLD, TAB_PIXELS = 1, 2  # mask panel tab indices


def _show(w, qtbot):
    w.resize(900, 700)
    w.show()
    qtbot.waitExposed(w)
    return w


def _click(w, col, row, *, double=True, shift=False):
    item = w.image_view.imageItem
    pos = w.image_view.getView().mapViewToScene(QPointF(*pixel_centre(item, col, row)))
    mods = Qt.ShiftModifier if shift else Qt.NoModifier
    w.image_view.scene.sigMouseClicked.emit(
        SimpleNamespace(
            double=lambda: double, modifiers=lambda: mods, scenePos=lambda: pos
        )
    )


@pytest.fixture
def clicks(window, qtbot, monkeypatch):
    _show(window, qtbot)
    window.load_from_viewer(np.ones((8, 8)), dict(GEOM))
    seen = SimpleNamespace(centre=[], pixels=[])
    real = window.kernel.set_display_center

    def centre(x, y, **kw):
        seen.centre.append((x, y, kw))
        return real(x, y, **kw)

    monkeypatch.setattr(window.kernel, "set_display_center", centre)
    monkeypatch.setattr(
        window, "add_pixels", lambda cr: seen.pixels.append(np.asarray(cr).tolist())
    )
    return seen


def test_shift_double_click_sets_display_centre(window, clicks):
    _click(window, 3, 2, shift=True)
    assert clicks.centre == [(3, 2, {"source": "user"})] and clicks.pixels == []
    assert window.kernel.display_center() == pytest.approx((3.0, 2.0))
    assert window.kernel.geometry_source()["bcx"] == "user"
    assert (window.spin_bcx.value(), window.spin_bcy.value()) == pytest.approx(
        (3.0, 2.0)
    )


def test_shift_double_click_on_swung_detector_stores_the_unswung_centre(
    window_swung, qtbot
):
    w = _show(window_swung, qtbot)
    _click(w, 13, 6, shift=True)
    assert w.kernel.display_center() == pytest.approx((13.0, 6.0))
    assert w.kernel.metadata["bcx"] == pytest.approx(
        13.0 - 11.64, abs=0.05
    )  # swing subtracted
    assert w.spin_bcx.value() == pytest.approx(w.kernel.metadata["bcx"], abs=0.005)


def test_plain_double_click_adds_pixel_on_pixel_list_tab(window, clicks):
    window.mask_tabs.setCurrentIndex(TAB_PIXELS)
    assert window.pixel_list_active()
    _click(window, 3, 2)
    assert clicks.pixels == [[[3, 2]]] and clicks.centre == []


def test_plain_double_click_elsewhere_does_nothing(window, clicks):
    window.mask_tabs.setCurrentIndex(TAB_THRESHOLD)
    before = dict(window.kernel.metadata)
    _click(window, 3, 2)
    assert (
        clicks.pixels == [] and clicks.centre == [] and window.kernel.metadata == before
    )


def test_shift_double_click_does_not_add_a_pixel_on_pixel_list_tab(window, clicks):
    window.mask_tabs.setCurrentIndex(TAB_PIXELS)
    _click(window, 3, 2, shift=True)
    assert clicks.pixels == [] and len(clicks.centre) == 1


@pytest.mark.parametrize("shift", [True, False])
def test_single_click_ignored(window, clicks, shift):
    window.mask_tabs.setCurrentIndex(TAB_PIXELS)
    before = dict(window.kernel.metadata)
    _click(window, 3, 2, double=False, shift=shift)
    assert (
        clicks.pixels == [] and clicks.centre == [] and window.kernel.metadata == before
    )


@pytest.mark.parametrize("shift", [True, False])
@pytest.mark.parametrize(
    "col, row", [(-1, 0), (0, -1), (8, 0), (0, 8)]
)  # the image is 8x8
def test_click_outside_image_ignored(window, clicks, col, row, shift):
    window.mask_tabs.setCurrentIndex(TAB_PIXELS)
    before = dict(window.kernel.metadata)
    _click(window, col, row, shift=shift)
    assert (
        clicks.pixels == [] and clicks.centre == [] and window.kernel.metadata == before
    )


def test_shift_double_click_refused_while_pending(window, clicks):
    window.spin_det_dist.setValue(window.spin_det_dist.value() + 1.0)  # pending edit
    before = dict(window.kernel.metadata)
    _click(window, 3, 2, shift=True)
    assert window.kernel.metadata == before
    assert "Q-map" in window.status_bar.currentMessage()


def test_double_click_on_an_unloaded_window_is_ignored(window):
    assert window.kernel is None
    for mods in (Qt.ShiftModifier, Qt.NoModifier):
        window.image_view.scene.sigMouseClicked.emit(
            SimpleNamespace(
                double=lambda: True,
                modifiers=lambda m=mods: m,
                scenePos=lambda: QPointF(5.0, 5.0),
            )
        )
    assert window.kernel is None


def test_clicks_ignored_while_a_raw_open_is_running(window, clicks, monkeypatch):
    window.mask_tabs.setCurrentIndex(TAB_PIXELS)
    with monkeypatch.context() as running:  # undone before the window closes
        running.setattr(window, "_raw_file_worker", object())
        _click(window, 3, 2, shift=True)
        _click(window, 3, 2)
    assert clicks.centre == [] and clicks.pixels == []


def test_status_says_the_beamstop_was_not_moved(window):
    window.load_from_viewer(np.ones((8, 8)), {**GEOM, "bcx": 2.0, "bcy": 5.0})
    window.spin_beamstop_diameter.setValue(3)
    window.btn_apply_beamstop.click()
    assert window.kernel.mask_kernel.current_layer("mask_beamstop") is not None
    window.btn_swap_xy.click()
    assert "Beamstop not moved" in window.status_bar.currentMessage()


def test_no_beamstop_message_without_a_beamstop_layer(window):
    window.load_from_viewer(np.ones((8, 8)), {**GEOM, "bcx": 2.0, "bcy": 5.0})
    window.btn_swap_xy.click()
    assert "Beamstop" not in window.status_bar.currentMessage()


def test_generate_that_moves_the_centre_says_the_beamstop_stayed(window):
    window.load_from_viewer(np.ones((8, 8)), {**GEOM, "bcx": 2.0, "bcy": 5.0})
    window.spin_beamstop_diameter.setValue(3)
    window.btn_apply_beamstop.click()
    window.action_generate_qmap.trigger()  # nothing moved
    assert "Beamstop" not in window.status_bar.currentMessage()
    window.spin_bcx.setValue(6.0)
    window.action_generate_qmap.trigger()
    assert "Beamstop not moved" in window.status_bar.currentMessage()


def _ring_image(cx, cy):
    yy, xx = np.indices((200, 240))
    return 1000.0 * np.exp(-((np.hypot(xx - cx, yy - cy) - 60) ** 2) / (2 * 1.5**2))


@pytest.fixture
def window_ring(
    qtbot,
):  # `_ring_image` and the geometry dict are copied locally in the GUI test file
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    w.load_from_viewer(
        _ring_image(126.0, 94.0),
        {
            "bcx": 100.0,
            "bcy": 80.0,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
            "swing_angle_horizontal": 0.01,
        },
    )
    return w


def test_dialog_failure_of_one_method_still_offers_other(window_ring, monkeypatch):
    seen = []
    monkeypatch.setattr(
        sm_window,
        "find_center_symmetric",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("flat")),
        raising=False,
    )
    monkeypatch.setattr(
        window_ring,
        "_choose_refined_center",
        lambda current, ring, symmetric: seen.append((ring, symmetric)),
        raising=False,
    )
    window_ring.btn_find_beam_center.click()
    ring, symmetric = seen[0]
    assert (
        isinstance(ring, tuple) and isinstance(symmetric, str) and "flat" in symmetric
    )


def test_cancel_changes_nothing(window_ring, monkeypatch):
    monkeypatch.setattr(
        window_ring, "_choose_refined_center", lambda *a: None, raising=False
    )
    before = dict(window_ring.kernel.metadata)
    window_ring.btn_find_beam_center.click()
    assert window_ring.kernel.metadata == before


def test_apply_symmetric_commits_display_centre(window_ring, monkeypatch):
    # distinct from the ring fit's (126, 94), so the applied result is identifiable
    monkeypatch.setattr(
        sm_window, "find_center_symmetric", lambda *a, **k: (130.0, 90.0)
    )
    monkeypatch.setattr(
        window_ring,
        "_choose_refined_center",
        lambda current, ring, symmetric: symmetric,
    )
    window_ring.btn_find_beam_center.click()
    assert window_ring.kernel.display_center() == pytest.approx((130.0, 90.0))
    source = window_ring.kernel.geometry_source()
    assert source["bcx"] == source["bcy"] == "fit"


def test_comparison_refused_when_ring_tools_are_not_allowed(window_ring, monkeypatch):
    # Faked guard: reflection geometry is not supported yet. The handler is called directly,
    # because a click on a disabled button is a no-op and would pass without testing the handler.
    w = window_ring
    monkeypatch.setattr(w, "_ring_tools_allowed", lambda: False)
    fail = lambda *a, **k: pytest.fail(
        "no ring fit, symmetry search, dialog or commit may run"
    )
    monkeypatch.setattr(w.kernel, "ring_fit_center", fail)
    monkeypatch.setattr(w.kernel, "set_display_center", fail)
    monkeypatch.setattr(w.kernel, "find_beam_center", fail)
    monkeypatch.setattr(sm_window, "find_center_symmetric", fail, raising=False)
    monkeypatch.setattr(w, "_choose_refined_center", fail, raising=False)
    before = (dict(w.kernel.metadata), w.kernel.geometry_source())
    w._on_find_beam_center()
    assert w.status_bar.currentMessage() == "Not available for reflection geometry"
    assert (dict(w.kernel.metadata), w.kernel.geometry_source()) == before


def test_comparison_runs_when_ring_tools_are_allowed(window_ring, monkeypatch):
    seen = []
    monkeypatch.setattr(
        window_ring,
        "_choose_refined_center",
        lambda current, ring, symmetric: seen.append(ring) or None,
        raising=False,
    )
    window_ring._on_find_beam_center()
    assert len(seen) == 1 and isinstance(
        seen[0], tuple
    )  # the allowed path still reaches the dialog


def test_find_beam_center_without_kernel_says_load_data_first(window, monkeypatch):
    monkeypatch.setattr(
        window,
        "_choose_refined_center",
        lambda *a: pytest.fail("no dialog"),
        raising=False,
    )
    window.kernel = None
    window._on_find_beam_center()
    assert window.status_bar.currentMessage() == "Load data first"


def test_marker_at_display_centre_survives_redraw(window_swung):
    window_swung._refresh_display()
    xs, ys = window_swung.image_view.roi_items["center"].getData()
    expected = pixel_centre(
        window_swung.image_view.imageItem, *window_swung.kernel.display_center()
    )
    assert (xs[0], ys[0]) == pytest.approx(expected)


def test_marker_hidden_when_far_outside(window):
    window.load_from_viewer(
        np.ones((8, 8)), {**GEOM, "bcx": -40.0}
    )  # centre beyond one image size
    window._refresh_display()
    assert "center" not in window.image_view.roi_items


def test_marker_toggle(window):
    window.load_from_viewer(np.ones((8, 8)), GEOM)
    window.action_show_center.setChecked(False)
    assert "center" not in window.image_view.roi_items
    window.action_show_center.setChecked(True)
    assert "center" in window.image_view.roi_items


def test_marker_removed_when_centre_moves_out_of_bounds(window, monkeypatch):
    window.load_from_viewer(np.ones((8, 8)), GEOM)
    assert "center" in window.image_view.roi_items
    monkeypatch.setattr(window.kernel, "display_center", lambda: (-40.0, 4.0))
    window._refresh_display()
    assert (
        "center" not in window.image_view.roi_items
    )  # the drawn marker does not linger


def test_marker_toggle_without_data_is_a_noop(window):
    window.action_show_center.setChecked(False)  # master starts with kernel None
    window.action_show_center.setChecked(True)  # must not raise or draw
    assert "center" not in window.image_view.roi_items


def test_marker_toggle_after_clear_is_a_noop(window):
    window.load_from_viewer(np.ones((8, 8)), GEOM)
    window.kernel.clear_data()  # kernel stays, shape, centre and image are gone
    window._detector_image = None
    window.action_show_center.setChecked(False)
    window.action_show_center.setChecked(True)
    assert "center" not in window.image_view.roi_items


def test_linear_mode_shows_counts(window):
    img = np.arange(64, dtype=float).reshape(8, 8)
    img[0, 0] = np.nan
    window.load_from_viewer(img, GEOM)
    window.action_log_scale.setChecked(False)
    shown = window.image_view.imageItem.image
    assert shown[3, 4] == img[3, 4] and shown[0, 0] == 0.0  # counts, nonfinite -> 0


def test_colormap_change_applied(window, monkeypatch):
    calls = []
    window.load_from_viewer(np.ones((8, 8)), GEOM)
    monkeypatch.setattr(window.image_view, "set_colormap", calls.append)
    window.combo_colormap.setCurrentText("viridis")
    assert calls == ["viridis"]
    window.combo_colormap.setCurrentText("Default")
    assert calls == ["viridis"]  # Default calls nothing


def test_default_colormap_restores_the_original_look(window):
    window.load_from_viewer(np.ones((8, 8)), GEOM)
    gradient = window.image_view.ui.histogram.gradient
    original = gradient.saveState()["ticks"]
    window.combo_colormap.setCurrentText("viridis")
    assert gradient.saveState()["ticks"] != original
    window.combo_colormap.setCurrentText("Default")
    assert gradient.saveState()["ticks"] == original


def test_readout_shows_the_displayed_value(window, qtbot):
    _show(window, qtbot)
    window.load_from_viewer(np.full((8, 8), 99.0), GEOM)
    view = window.image_view
    pos = view.getView().mapViewToScene(QPointF(*pixel_centre(view.imageItem, 3, 2)))
    window.kernel.show_location(pos)
    message = window.status_bar.currentMessage()
    assert "I=99.0" in message and "shown=2.000" in message  # log10(99 + 1)


def test_geometry_fields_are_not_squeezed_at_the_default_size(window, qtbot):
    window.show()
    qtbot.waitExposed(window)
    qtbot.wait(50)
    for key, field in window._geometry_fields.items():
        assert field.height() >= field.sizeHint().height(), key


@pytest.mark.parametrize("change", ["image", "mask"])
def test_refinement_result_is_refused_if_the_data_changed_meanwhile(
    window_ring, monkeypatch, change
):
    # The dialog runs a nested event loop, so a load can finish while it is open.
    w = window_ring

    def change_then_apply(current, ring, symmetric):
        if change == "image":
            w.load_from_viewer(_ring_image(90.0, 60.0), dict(GEOM))
        else:
            w.kernel.apply_beamstop(10.0)
        return ring

    monkeypatch.setattr(w, "_choose_refined_center", change_then_apply)
    monkeypatch.setattr(
        w.kernel, "set_display_center", lambda *a, **k: pytest.fail("stale")
    )
    w.btn_find_beam_center.click()
    assert "changed" in w.status_bar.currentMessage()


def test_centre_and_beamstop_actions_are_inert_while_a_raw_file_opens(
    window, monkeypatch
):
    window.load_from_viewer(_peak_image(), dict(GEOM))
    buttons = (
        window.btn_find_beam_center,
        window.btn_goto_max,
        window.btn_swap_xy,
        window.btn_apply_beamstop,
    )
    before = dict(window.kernel.metadata), window.kernel.mask.copy()
    with monkeypatch.context() as running:  # undone before the window closes
        running.setattr(window, "_raw_file_worker", object())
        running.setattr(
            window, "_choose_refined_center", lambda *a: pytest.fail("no dialog")
        )
        window._set_raw_open_busy(True)
        assert not any(button.isEnabled() for button in buttons)
        window.spin_beamstop_diameter.setValue(3)
        window._on_find_beam_center()
        window._on_goto_max()
        window._on_swap_xy()
        window._on_apply_beamstop()
        assert window.kernel.metadata == before[0]
        assert np.array_equal(window.kernel.mask, before[1])
    window._set_raw_open_busy(False)
    assert all(button.isEnabled() for button in buttons)


def test_find_beam_center_stays_disabled_after_an_open_if_geometry_is_pending(window):
    window.load_from_viewer(np.ones((8, 8)), GEOM)
    window.spin_det_dist.setValue(window.spin_det_dist.value() + 1.0)
    window._set_raw_open_busy(True)
    window._set_raw_open_busy(False)  # the open failed or was cancelled
    assert not window.btn_find_beam_center.isEnabled()


def test_symmetry_search_ignores_an_assumed_centre(window, monkeypatch):
    # A placeholder centre is no guess at all, and here it is off the image.
    metadata = {**GEOM, "bcx": 512.0, "bcy": 256.0, "geometry_is_placeholder": True}
    window.load_from_viewer(_ring_image(90.0, 60.0), metadata)
    offered = []
    monkeypatch.setattr(
        window, "_choose_refined_center", lambda *args: offered.append(args)
    )
    window.btn_find_beam_center.click()
    symmetric = offered[0][2]
    assert symmetric == pytest.approx((90.0, 60.0), abs=1.0), symmetric


@pytest.mark.parametrize(
    "choice,expected",
    [
        ("Apply ring fit", (1.0, 2.0)),
        ("Apply symmetry", (3.0, 4.0)),
        ("Cancel", None),
    ],
)
def test_the_dialog_returns_the_result_that_was_clicked(
    window, monkeypatch, choice, expected
):
    monkeypatch.setattr(QMessageBox, "exec", lambda box: 0)
    monkeypatch.setattr(
        QMessageBox,
        "clickedButton",
        lambda box: next(
            b for b in box.buttons() if b.text().replace("&", "") == choice
        ),
    )
    chosen = window._choose_refined_center((0.0, 0.0), (1.0, 2.0), (3.0, 4.0))
    assert chosen == expected


def test_the_dialog_has_no_button_for_a_failed_method(window, monkeypatch):
    offered = []

    def record(box):
        offered.extend(b.text().replace("&", "") for b in box.buttons())
        return 0

    monkeypatch.setattr(QMessageBox, "exec", record)
    window._choose_refined_center(None, "no ring", (3.0, 4.0))
    assert sorted(offered) == ["Apply symmetry", "Cancel"]


def test_apply_beamstop_masks_the_chosen_diameter_and_marks_unsaved(window):
    window.load_from_viewer(_peak_image(), dict(GEOM))
    assert not window.has_unsaved_changes()
    window.spin_beamstop_diameter.setValue(5)
    window.btn_apply_beamstop.click()
    assert window.has_unsaved_changes()
    disc = beamstop_disc((21, 21), (4.0, 4.0), 5.0)
    assert np.array_equal(~window.kernel.mask, disc)
    window.mark_saved()  # no close prompt at teardown


def test_a_centre_change_drops_the_pending_preview(window):
    window.load_from_viewer(_peak_image(), dict(GEOM))
    window.btn_preview_threshold.click()
    assert window._preview is not None
    window.btn_goto_max.click()
    assert window._preview is None


def test_a_centre_change_moves_the_marker(window):
    # No preview pending: dropping one would redraw and hide a missing redraw.
    window.load_from_viewer(_peak_image(), dict(GEOM))
    window.btn_goto_max.click()
    x, y = window.image_view.roi_items["center"].getData()
    expected = pixel_centre(window.image_view.imageItem, 13, 6)
    assert (x[0], y[0]) == pytest.approx(expected)


def test_vertical_swing_is_shown_and_applied(window):
    window.load_from_viewer(_peak_image(), {**SWUNG_GEOM, "swing_angle_vertical": 0.02})
    assert window.spin_swing_h.value() == 0.01
    assert window.spin_swing_v.value() == 0.02
    window.spin_swing_v.setValue(0.03)
    window._on_generate_qmap()
    assert window.kernel.metadata["swing_angle_vertical"] == 0.03
    assert window.kernel.metadata["swing_angle_horizontal"] == 0.01


def test_a_refused_value_is_marked_and_generate_does_not_replace_it(window):
    window.load_from_viewer(np.ones((8, 8)), dict(GEOM))
    window.load_from_viewer(np.ones((8, 8)), {**GEOM, "bcx": 2e6})
    assert window.label_for("bcx").text().endswith("(not shown)")
    window.kernel.qmap = None  # as after a failed build: Generate sends every field
    window._on_generate_qmap()
    assert window.kernel.metadata["bcx"] == 2e6
    window.load_from_viewer(np.ones((8, 8)), dict(GEOM))
    assert "(not shown)" not in window.label_for("bcx").text()
