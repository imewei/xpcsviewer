"""Exercise the per-pixel G2 image dialog with small synthetic cubes."""

from threading import Event
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from xpcsviewer.gui import g2_pixel_image_dialog as dialog_module
from xpcsviewer.gui.g2_pixel_image_dialog import G2PixelImageDialog
from xpcsviewer.gui.g2_regroup_dialog import G2RegroupDialog
from xpcsviewer.gui.qt_compat import QtCore, QtWidgets

pytestmark = pytest.mark.gui

CUBE_PATH = "/xpcs/multitau/unnormalized_G2"


def _write(path, cube):
    with h5py.File(path, "w") as f:
        chunks = (1, *cube.shape[1:]) if cube.size else None  # none for empty
        f.create_dataset(CUBE_PATH, data=cube, chunks=chunks)
        f["/xpcs/multitau/delay_list"] = np.arange(cube.shape[0], dtype=np.int32)
        f["/xpcs/multitau/delay_list"].attrs["units"] = "frames"
        f["/entry/instrument/detector_1/frame_time"] = 1e-3
    return path


def _ramp():  # 5 delays at 0, 1e-3 ... 4e-3 s; delay d has value d + 1
    return np.ones((5, 3, 4, 6)) * np.arange(1, 6)[:, None, None, None]


@pytest.fixture
def cube_file(tmp_path):
    return _write(tmp_path / "cube.h5", _ramp())


@pytest.fixture
def cube_file_with_zero_ip(tmp_path):
    cube = np.ones((5, 3, 4, 6))
    cube[:, 1, 0, 0] = 0.0
    return _write(tmp_path / "zero.h5", cube)


def _open(qtbot, path, start=None):
    pool = (
        QtCore.QThreadPool.globalInstance()
        if start is None
        else SimpleNamespace(start=start)  # held jobs, run by the test in any order
    )
    dlg = G2PixelImageDialog(path, pool, None)
    qtbot.addWidget(dlg)
    dlg.show()
    return dlg


def _levels(dlg):
    return tuple(dlg.image_view.ui.histogram.getLevels())


def test_slider_shows_index_and_seconds(qtbot, cube_file):
    dlg = _open(qtbot, cube_file)
    dlg.delay_slider.setValue(2)
    qtbot.waitUntil(dlg.image_is_current)
    assert "2" in dlg.delay_label.text() and "0.002" in dlg.delay_label.text()
    np.testing.assert_array_equal(dlg.image_view.image, np.full((4, 6), 3.0))


def test_invalid_pixels_are_reported(qtbot, cube_file_with_zero_ip):
    dlg = _open(qtbot, cube_file_with_zero_ip)
    dlg.target_box.setCurrentText("g2-per-pixel")
    qtbot.waitUntil(dlg.image_is_current)
    assert "1 pixel" in dlg.status.text()
    assert np.isnan(dlg.image_view.image[0, 0])


def test_rapid_slider_moves_show_the_last_delay(qtbot, cube_file):
    dlg = _open(qtbot, cube_file)
    for v in (1, 2, 3, 4):
        dlg.delay_slider.setValue(v)
    qtbot.waitUntil(dlg.image_is_current)
    assert dlg.shown_delay == 4


def test_out_of_order_results_draw_only_the_latest_request(qtbot, cube_file):
    jobs = []
    dlg = _open(qtbot, cube_file, start=jobs.append)
    dlg.delay_slider.setValue(1)  # A
    first_a = jobs[-1]
    # finish A before it is superseded: its queued result is delivered later,
    # so only the identity check (not cancellation) can drop it
    first_a.run()
    dlg.delay_slider.setValue(2)  # B
    dlg.delay_slider.setValue(1)  # A again: same (target, delay) as the first
    second_a = jobs[-1]
    qtbot.wait(50)
    assert dlg.applied_results == 0  # the first A is not the latest request
    second_a.run()
    qtbot.waitUntil(dlg.image_is_current)
    assert dlg.shown_delay == 1 and dlg.applied_results == 1


def test_image_is_oriented_as_the_saxs_view(qtbot, cube_file):
    dlg = _open(qtbot, cube_file)
    qtbot.waitUntil(dlg.image_is_current)
    item = dlg.image_view.getImageItem()
    assert item.axisOrder == "row-major"
    assert (item.width(), item.height()) == (6, 4)
    assert dlg.image_view.getView().yInverted()


@pytest.mark.parametrize("damage", ["file_gone", "no_pixels"])
def test_failed_read_clears_the_image_and_says_why(qtbot, cube_file, damage):
    dlg = _open(qtbot, cube_file)
    qtbot.waitUntil(dlg.image_is_current)
    if damage == "file_gone":
        cube_file.unlink()
    else:
        _write(cube_file, np.ones((5, 3, 0, 6)))
    dlg.delay_slider.setValue(2)
    qtbot.waitUntil(lambda: "Could not read delay 2" in dlg.status.text())
    assert dlg.image_view.image is None
    assert not len(dlg.image_view.ui.histogram.item.plot.yData)
    assert dlg.shown_delay is None and not dlg.image_is_current()
    assert "Error in worker" not in dlg.status.text()


def test_source_replaced_by_a_shorter_one_says_so(qtbot, cube_file):
    dlg = _open(qtbot, cube_file)
    qtbot.waitUntil(dlg.image_is_current)
    _write(cube_file, _ramp()[:2])
    dlg.delay_slider.setValue(4)
    qtbot.waitUntil(lambda: "Could not read delay 4" in dlg.status.text())
    assert "changed on disk" in dlg.status.text()


def test_replaced_source_is_not_shown_at_the_old_times(qtbot, cube_file):
    dlg = _open(qtbot, cube_file)
    qtbot.waitUntil(dlg.image_is_current)
    _write(cube_file, _ramp())
    with h5py.File(cube_file, "r+") as f:  # as many delays, at other times
        f["/entry/instrument/detector_1/frame_time"][()] = 5e-3
    dlg.delay_slider.setValue(2)
    qtbot.waitUntil(lambda: "changed on disk" in dlg.status.text())
    assert dlg.status.text().startswith("Could not read delay 2.")
    assert dlg.image_view.image is None and dlg.shown_delay is None
    again = _open(qtbot, cube_file)
    again.delay_slider.setValue(2)
    qtbot.waitUntil(again.image_is_current)
    assert "0.01 s" in again.delay_label.text()


def test_failure_of_a_superseded_request_is_ignored(qtbot, cube_file, monkeypatch):
    read = dialog_module.read_g2_delay

    def fail_on_delay_one(path, delay):
        if delay == 1:
            raise OSError("damaged chunk")
        return read(path, delay)

    monkeypatch.setattr(dialog_module, "read_g2_delay", fail_on_delay_one)
    jobs = []
    dlg = _open(qtbot, cube_file, start=jobs.append)
    dlg.delay_slider.setValue(1)
    jobs[-1].run()  # its queued failure is delivered after the next request
    dlg.delay_slider.setValue(2)
    qtbot.wait(50)
    assert "damaged chunk" not in dlg.status.text()
    jobs[-1].run()
    qtbot.waitUntil(dlg.image_is_current)
    assert dlg.shown_delay == 2 and "damaged chunk" not in dlg.status.text()


@pytest.mark.parametrize("damage", ["file_gone", "no_cube", "zero_delays"])
def test_unreadable_source_on_open_is_explained(qtbot, tmp_path, damage):
    path = tmp_path / "bad.h5"
    if damage == "no_cube":
        h5py.File(path, "w").close()
    elif damage == "zero_delays":
        _write(path, np.ones((0, 3, 4, 6)))
    jobs = []
    dlg = _open(qtbot, path, start=jobs.append)
    assert "Could not read" in dlg.status.text()
    assert not dlg.delay_slider.isEnabled() and not dlg.target_box.isEnabled()
    dlg.target_box.setCurrentText("IP")
    assert not jobs and dlg.image_view.image is None


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_image_without_a_finite_pixel(qtbot, tmp_path):
    cube = np.ones((5, 3, 4, 6))
    cube[:, 1] = 0.0
    dlg = _open(qtbot, _write(tmp_path / "dead.h5", cube))
    dlg.target_box.setCurrentText("g2-per-pixel")
    qtbot.waitUntil(dlg.image_is_current)
    assert "no finite pixel" in dlg.status.text()
    assert "24 pixels" in dlg.status.text()
    assert _levels(dlg) == (0.0, 1.0)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_infinite_raw_value_is_shown_blank(qtbot, tmp_path):
    cube = np.ones((5, 3, 4, 6))
    cube[:, 0, 0, 0] = np.inf
    dlg = _open(qtbot, _write(tmp_path / "inf.h5", cube))
    qtbot.waitUntil(dlg.image_is_current)
    assert np.isnan(dlg.image_view.image[0, 0])
    assert _levels(dlg) == (0.5, 1.5)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_one_finite_pixel_of_a_large_frame_is_drawn(qtbot, tmp_path):
    # Above 1e6 pixels pyqtgraph samples every second row; [1, 1] is in none.
    cube = np.ones((2, 3, 1024, 1024), np.float32)
    cube[1, 1] = 0.0
    cube[1, 1, 1, 1] = 1.0
    cube[1, 0, 1, 1] = 7.0
    dlg = _open(qtbot, _write(tmp_path / "sparse.h5", cube))
    dlg.target_box.setCurrentText("g2-per-pixel")
    qtbot.waitUntil(dlg.image_is_current)
    dlg.delay_slider.setValue(1)
    qtbot.waitUntil(lambda: dlg.shown_delay == 1)
    assert dlg.image_is_current()
    assert "1048575 pixels invalid" in dlg.status.text()
    low, high = dlg.image_view.ui.histogram.item.vb.viewRange()[1]
    assert 1.5 < low <= 7.0 <= high < 20  # of this delay, not of the one before
    curve = dlg.image_view.ui.histogram.item.plot.xData
    assert curve is None or not curve.size  # nothing sampled: not the old curve
    dlg.auto_levels_box.setChecked(False)
    dlg.auto_levels_box.setChecked(True)
    assert _levels(dlg) == (3.5, 10.5)


def test_exception_while_drawing_ends_like_a_failed_read(qtbot, cube_file, monkeypatch):
    dlg = _open(qtbot, cube_file)
    qtbot.waitUntil(dlg.image_is_current)

    def refuse(*_args, **_kwargs):
        raise ValueError("cannot draw this")

    monkeypatch.setattr(dialog_module, "set_sparse_image", refuse)
    dlg.delay_slider.setValue(1)
    qtbot.waitUntil(lambda: "cannot draw this" in dlg.status.text())
    assert "delay 1" in dlg.status.text()
    assert dlg.image_view.image is None
    assert dlg.shown_delay is None and not dlg.image_is_current()
    monkeypatch.undo()
    dlg.delay_slider.setValue(2)
    qtbot.waitUntil(dlg.image_is_current)
    assert dlg.auto_levels_box.isChecked()
    dlg.image_view.ui.histogram.item.region.setRegion((0.0, 10.0))  # a drag
    assert not dlg.auto_levels_box.isChecked()  # not mistaken for the dialog's


def test_manual_levels_last_until_auto_or_a_new_quantity(qtbot, cube_file):
    dlg = _open(qtbot, cube_file)
    qtbot.waitUntil(dlg.image_is_current)
    assert dlg.auto_levels_box.isChecked() and _levels(dlg) == (0.5, 1.5)
    dlg.image_view.ui.histogram.item.region.setRegion((0.0, 10.0))  # a drag
    assert not dlg.auto_levels_box.isChecked()
    dlg.delay_slider.setValue(2)
    qtbot.waitUntil(dlg.image_is_current)
    assert _levels(dlg) == (0.0, 10.0)
    dlg.auto_levels_box.setChecked(True)
    assert _levels(dlg) == (1.5, 4.5)
    dlg.image_view.ui.histogram.item.region.setRegion((0.0, 10.0))
    dlg.target_box.setCurrentText("IP")
    qtbot.waitUntil(dlg.image_is_current)
    assert dlg.auto_levels_box.isChecked() and _levels(dlg) == (1.5, 4.5)


def test_colormap_choice_is_applied(qtbot, cube_file):
    dlg = _open(qtbot, cube_file)
    qtbot.waitUntil(dlg.image_is_current)
    gradient = dlg.image_view.ui.histogram.item.gradient
    before = gradient.colorMap().map(0.5).tolist()
    dlg.cmap_box.setCurrentText("gray")
    assert gradient.colorMap().map(0.5).tolist() != before


def test_zoom_is_kept_when_the_delay_changes(qtbot, cube_file):
    dlg = _open(qtbot, cube_file)
    qtbot.waitUntil(dlg.image_is_current)
    view = dlg.image_view.getView()
    view.setRange(xRange=(1, 3), yRange=(1, 3), padding=0)
    zoomed = view.viewRange()
    dlg.delay_slider.setValue(3)
    qtbot.waitUntil(dlg.image_is_current)
    np.testing.assert_allclose(view.viewRange(), zoomed)


def test_closing_while_a_read_is_running(qtbot, cube_file, monkeypatch):
    read, running, release = dialog_module.read_g2_delay, Event(), Event()

    def slow_read(path, delay):
        running.set()
        assert release.wait(5)
        return read(path, delay)

    monkeypatch.setattr(dialog_module, "read_g2_delay", slow_read)
    pool = QtCore.QThreadPool()
    dlg = G2PixelImageDialog(cube_file, pool, None)  # closing deletes it
    destroyed = []
    dlg.destroyed.connect(lambda: destroyed.append(True))
    dlg.show()
    try:
        assert running.wait(5)
        dlg.reject()
        qtbot.waitUntil(lambda: bool(destroyed))
    finally:
        release.set()
        assert pool.waitForDone(5000)
    qtbot.wait(50)
    assert dlg.applied_results == 0


def test_result_queued_at_close_is_not_drawn(qtbot, cube_file):
    jobs = []
    dlg = G2PixelImageDialog(cube_file, SimpleNamespace(start=jobs.append), None)
    dlg.show()
    jobs[-1].run()
    dlg.reject()
    qtbot.wait(50)
    assert dlg.applied_results == 0


def _pixel_button(regroup):
    return next(
        button
        for button in regroup.findChildren(QtWidgets.QPushButton)
        if button.text() == "Pixel image…"
    )


def test_regroup_dialog_keeps_one_pixel_dialog(qtbot, cube_file):
    jobs = []
    regroup = G2RegroupDialog(cube_file, SimpleNamespace(start=jobs.append), None)
    qtbot.addWidget(regroup)
    regroup.open()
    _pixel_button(regroup).click()
    first = regroup.findChild(G2PixelImageDialog)
    assert first is not None and first.isVisible() and not first.isModal()
    assert regroup.open_pixel_image() is first and len(jobs) == 1
    first.reject()
    second = regroup.open_pixel_image()
    assert second is not first and second.isVisible()


def test_closing_the_regroup_dialog_closes_the_pixel_dialog(qtbot, cube_file):
    jobs = []
    regroup = G2RegroupDialog(cube_file, SimpleNamespace(start=jobs.append), None)
    regroup.open()
    pixel = regroup.open_pixel_image()
    destroyed = []
    pixel.destroyed.connect(lambda: destroyed.append(True))
    regroup.reject()
    qtbot.waitUntil(lambda: bool(destroyed))
    assert jobs[0].is_cancelled
