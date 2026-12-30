"""Outlier debug dialog: what it shows, and what it must never show."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtTest

from tests.gui_interactive.test_g2_regroup_dialog import (
    _button,
    _choose_map,
    _open_regroup,
)
from tests.gui_interactive.test_g2_regroup_dialog import input_paths as input_paths
from tests.gui_interactive.test_g2_regroup_dialog import viewer as viewer
from tests.integration.test_g2_outlier_equivalence import (
    N_DELAYS,
    SCATTERING,
    SHAPE,
    SMOOTH,
    files,
    make_cube,
    quadrant_maps,
    settings_for,
    write_qmap,
)
from xpcsviewer.fileIO.g2_regroup import HIST_BINS, BinSummary
from xpcsviewer.gui import g2_outlier_debug_dialog as debug_module
from xpcsviewer.gui.g2_outlier_debug_dialog import (
    BIN_CACHE_SIZE,
    DELAY_PAGE_SIZE,
    G2OutlierDebugDialog,
)
from xpcsviewer.gui.qt_compat import QtCore, QtWidgets

pytestmark = pytest.mark.gui


def _static(n_bins):
    return (np.arange(np.prod(SHAPE)) % n_bins + 1).reshape(SHAPE).astype(np.uint32)


@pytest.fixture
def debug_files(tmp_path):
    """Source plus two Q-maps: map A with 10 static bins, map B with 130."""
    a, b = _static(10), _static(130)
    source, qmap_a = files(tmp_path, make_cube(), a, a)
    qmap_b = write_qmap(tmp_path / "qmap_b.h5", b, b)
    return SimpleNamespace(source=source, qmap_a=qmap_a, qmap_b=qmap_b)


@pytest.fixture
def regroup_dialog(viewer, input_paths, monkeypatch):
    dialog = _open_regroup(viewer)
    _choose_map(dialog, monkeypatch, input_paths[1])  # Debug… needs a Q-map
    return dialog


def _dialog(qtbot, debug_files, qmap=None, settings=None):
    """A dialog on held jobs: the test runs them, in any order."""
    jobs = []
    current = {
        "qmap": qmap or debug_files.qmap_a,
        "settings": settings or settings_for("MeanAbsoluteDeviation"),
    }
    dlg = G2OutlierDebugDialog(
        lambda: (debug_files.source, current["qmap"], current["settings"]),
        SimpleNamespace(start=jobs.append),
        None,
    )
    qtbot.addWidget(dlg)
    dlg.show()
    return dlg, jobs, current


def _run(qtbot, dlg, job):
    before = dlg.applied_results
    job.run()
    qtbot.waitUntil(lambda: dlg.applied_results == before + 1)


def _titles(plots):
    return [plot.titleLabel.text for plot in plots]


def test_debug_uses_settings_even_when_rejection_is_off(qtbot, regroup_dialog):
    regroup_dialog._outlier_enable.setChecked(False)
    regroup_dialog._outlier_threshold.setValue(2.5)
    dbg = regroup_dialog.open_debug()
    assert dbg.settings.threshold == 2.5 and "2.5" in dbg.settings_label.text()


def test_min_tag_spinbox_masks_lower_counts(qtbot, debug_files):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    _run(qtbot, dlg, jobs[-1])  # the bad-pixel count started on open
    counts = dlg.flag_counts
    assert counts.max() >= 3  # make_cube has a pixel flagged at every delay
    dlg.min_tag_box.setValue(3)
    shown = dlg.bad_map_image()
    assert np.isnan(shown[(counts >= 0) & (counts < 3)]).all()
    np.testing.assert_array_equal(shown[counts >= 3], counts[counts >= 3])
    tagged = np.count_nonzero(counts >= 3)
    assert f"{tagged} of {counts.size} ROI pixels" in dlg.summary_label.text()
    assert f"Maximum count: {counts.max()}" in dlg.summary_label.text()


def test_delay_sweep_pages_of_60(qtbot, debug_files):
    dlg, jobs, _ = _dialog(qtbot, debug_files, qmap=debug_files.qmap_b)
    _run(qtbot, dlg, jobs[-1])
    assert dlg.delay_pager.label.text() == "page 1/3"  # 130 static bins
    dlg.delay_pager.next.click()
    assert dlg.delay_pager.label.text() == "page 2/3"


def test_empty_bin_renders_labelled_empty_axes(qtbot, debug_files):
    dlg, _, _ = _dialog(qtbot, debug_files)
    empty = BinSummary(
        0,
        0,
        None,
        float("nan"),
        np.zeros(HIST_BINS, np.int64),
        np.linspace(0, 1, HIST_BINS + 1),
    )
    plot = dlg.render_bin_histogram(empty, delay=0)
    assert "n=0" in plot.titleLabel.text
    assert not plot.items  # no bars and no lines


def test_excluded_nonfinite_values_are_reported(qtbot, debug_files):
    dlg, _, _ = _dialog(qtbot, debug_files)
    edges = np.linspace(0, 1, HIST_BINS + 1)
    counts = np.zeros(HIST_BINS, np.int64)
    counts[3] = 6
    some = BinSummary(10, 4, None, 4.0, counts, edges, 4)  # 6 drawn + 4 excluded
    all_out = BinSummary(5, 5, None, 4.0, np.zeros(HIST_BINS, np.int64), edges, 5)
    clean = BinSummary(6, 0, None, 4.0, counts, edges)
    assert "not finite=4" in dlg.render_bin_histogram(some, delay=0).titleLabel.text
    plot = dlg.render_bin_histogram(all_out, delay=0)
    text = plot.titleLabel.text
    assert "n=5" in text and "out=5" in text and "not finite=5" in text
    assert not plot.items
    assert "not finite" not in dlg.render_bin_histogram(clean, delay=0).titleLabel.text


def test_close_during_count_drops_result(qtbot, debug_files):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    jobs[-1].run()  # finished before close; its queued result arrives after it
    dlg.close()
    qtbot.wait(50)
    assert dlg.applied_results == 0


def test_refresh_with_another_qmap_drops_the_old_result(qtbot, debug_files):
    dlg, jobs, current = _dialog(qtbot, debug_files)
    old = jobs[-1]  # count for map A, generation 1
    old.run()  # finished before Refresh, delivered after it
    current["qmap"] = debug_files.qmap_b
    dlg.refresh()
    new = jobs[-1]
    qtbot.wait(50)
    assert dlg.applied_results == 0 and dlg.shown_qmap is None
    _run(qtbot, dlg, new)
    assert dlg.applied_results == 1 and dlg.shown_qmap == debug_files.qmap_b


def test_same_bin_requested_twice_draws_only_the_latest(qtbot, debug_files):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    _run(qtbot, dlg, jobs[-1])
    dlg.show_bin(1)
    jobs[-1].run()  # finished before it is superseded, delivered after
    dlg.show_bin(2)
    dlg.show_bin(1)  # same key as the first request
    second_1 = jobs[-1]
    qtbot.wait(50)
    assert list(dlg.bin_cache) == []  # the first bin-1 result is not the latest
    _run(qtbot, dlg, second_1)
    assert list(dlg.bin_cache) == [1]


def test_bin_cache_keeps_the_most_recent_bins(qtbot, debug_files):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    _run(qtbot, dlg, jobs[-1])
    for label in range(1, BIN_CACHE_SIZE + 2):  # 9 bins
        dlg.show_bin(label)
        _run(qtbot, dlg, jobs[-1])
    assert list(dlg.bin_cache) == list(range(2, BIN_CACHE_SIZE + 2))
    started = len(jobs)
    dlg.show_bin(2)  # cached: no read, and it becomes the most recent
    assert len(jobs) == started and list(dlg.bin_cache)[-1] == 2
    assert len(dlg.bin_grid.shown) == N_DELAYS
    dlg.refresh()
    assert list(dlg.bin_cache) == []


# --- tabs ------------------------------------------------------------------------


def test_only_the_visible_tab_is_swept(qtbot, debug_files):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    dlg.tabs.setCurrentIndex(1)  # before the count: nothing can be swept yet
    assert len(jobs) == 1
    _run(qtbot, dlg, jobs[-1])
    assert len(jobs) == 2 and not dlg.bin_grid.shown
    _run(qtbot, dlg, jobs[-1])
    assert _titles(dlg.bin_grid.shown)[0].startswith("delay=0 n=")
    assert len(dlg.bin_grid.shown) == N_DELAYS
    dlg.tabs.setCurrentIndex(2)
    _run(qtbot, dlg, jobs[-1])
    assert len(jobs) == 3
    assert _titles(dlg.delay_grid.shown)[0].startswith("bin 1 · delay=0 n=")
    assert len(dlg.delay_grid.shown) == 10
    dlg.tabs.setCurrentIndex(1)  # already drawn
    assert len(jobs) == 3


def test_delay_sweep_shows_the_real_sparse_labels_of_each_page(qtbot, tmp_path):
    static = _static(130) * 3
    source, qmap = files(tmp_path, make_cube(), static, static)
    paths = SimpleNamespace(source=source, qmap_a=qmap)
    dlg, jobs, _ = _dialog(qtbot, paths)
    _run(qtbot, dlg, jobs[-1])
    assert dlg.bin_box.itemText(0) == "3" and dlg.bin_box.count() == 130
    dlg.tabs.setCurrentIndex(2)
    _run(qtbot, dlg, jobs[-1])
    assert len(dlg.delay_grid.shown) == DELAY_PAGE_SIZE
    started = len(jobs)
    dlg.delay_pager.next.click()
    dlg.delay_pager.next.click()
    assert len(jobs) == started  # paging reads nothing
    assert len(dlg.delay_grid.shown) == 10
    assert _titles(dlg.delay_grid.shown)[0].startswith("bin 363 · delay=0")
    assert not dlg.delay_pager.next.isEnabled()
    dlg.delay_slider.setValue(2)
    assert not dlg.delay_grid.shown  # delay 0 must not pass for delay 2
    _run(qtbot, dlg, jobs[-1])
    assert _titles(dlg.delay_grid.shown)[0].startswith("bin 363 · delay=2")


def test_bin_sweep_over_many_delays_is_paged(qtbot, tmp_path):
    cube = np.tile(make_cube(), (10, 1, 1, 1))  # 60 delays
    cube = np.concatenate([cube, cube[:5]])  # 65
    static = _static(4)
    source, qmap = files(tmp_path, cube, static, static)
    paths = SimpleNamespace(source=source, qmap_a=qmap)
    dlg, jobs, _ = _dialog(qtbot, paths)
    _run(qtbot, dlg, jobs[-1])
    dlg.tabs.setCurrentIndex(1)
    _run(qtbot, dlg, jobs[-1])
    assert len(dlg.bin_grid.shown) == DELAY_PAGE_SIZE
    assert dlg.bin_pager.label.text() == "page 1/2"
    dlg.bin_pager.next.click()
    assert _titles(dlg.bin_grid.shown)[0].startswith("delay=60 ")
    assert len(dlg.bin_grid.shown) == 5


# --- settings ----------------------------------------------------------------------


def test_min_tag_above_the_delay_count_still_shows(qtbot, debug_files):
    settings = settings_for("MeanAbsoluteDeviation", min_tag_count=N_DELAYS + 1)
    dlg, jobs, _ = _dialog(qtbot, debug_files, settings=settings)
    _run(qtbot, dlg, jobs[-1])
    assert dlg.settings == settings and f"min tag {N_DELAYS + 1}" in (
        dlg.settings_label.text()
    )
    assert dlg.min_tag_box.value() == N_DELAYS + 1
    assert np.isnan(dlg.bad_map_image()).all()
    for tab in (1, 2):
        dlg.tabs.setCurrentIndex(tab)
        _run(qtbot, dlg, jobs[-1])


def test_min_tag_box_starts_at_one(qtbot, debug_files):
    dlg, _, _ = _dialog(qtbot, debug_files)
    assert dlg.min_tag_box.value() == 1


@pytest.mark.parametrize("tab", [1, 2])
def test_smooth_scale_is_fitted_once_per_generation(qtbot, tmp_path, monkeypatch, tab):
    static, dynamic = quadrant_maps()
    source, qmap = files(
        tmp_path, make_cube(), static, dynamic, SCATTERING, smooth=True
    )
    fitted, passed = [], []
    fit = debug_module.smooth_bkg_scale

    def counting_fit(*args, **kwargs):
        fitted.append(fit(*args, **kwargs))
        return fitted[-1]

    def spying(function):
        def spy(*args, **kwargs):
            passed.append(kwargs["scale"])
            return function(*args, **kwargs)

        return spy

    monkeypatch.setattr(debug_module, "smooth_bkg_scale", counting_fit)
    for name in (
        "outlier_flag_counts",
        "bin_sweep_summaries",
        "delay_sweep_summaries",
    ):
        monkeypatch.setattr(debug_module, name, spying(getattr(debug_module, name)))
    paths = SimpleNamespace(source=source, qmap_a=qmap)
    dlg, jobs, _ = _dialog(qtbot, paths, settings=settings_for(SMOOTH))
    _run(qtbot, dlg, jobs[-1])
    dlg.tabs.setCurrentIndex(tab)
    _run(qtbot, dlg, jobs[-1])
    assert len(fitted) == 1 and passed == fitted * 2
    dlg.refresh()
    _run(qtbot, dlg, jobs[-1])
    assert len(fitted) == 2 and len(passed) == 3


@pytest.mark.parametrize("replaced", ["source", "qmap_a"])
@pytest.mark.parametrize("tab", [1, 2])
def test_replaced_input_is_not_mixed_with_the_old_count(
    qtbot, debug_files, tab, replaced
):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    _run(qtbot, dlg, jobs[-1])
    path = getattr(debug_files, replaced)
    path.write_bytes(path.read_bytes())  # the same path, written again
    dlg.tabs.setCurrentIndex(tab)
    jobs[-1].run()
    status = dlg.status[("count", "bin", "delay")[tab]]
    qtbot.waitUntil(lambda: "changed on disk" in status.text())
    assert "Could not read" in status.text() and "Refresh" in status.text()
    assert not dlg.bin_cache and dlg._delay_summaries is None
    dlg.refresh()
    _run(qtbot, dlg, jobs[-1])  # counts the new file
    _run(qtbot, dlg, jobs[-1])  # and fills the open tab from it


def test_source_replaced_by_a_shorter_one_says_so(qtbot, debug_files):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    _run(qtbot, dlg, jobs[-1])
    files(debug_files.source.parent, make_cube()[:2], _static(10), _static(10))
    dlg.tabs.setCurrentIndex(2)
    dlg.delay_slider.setValue(N_DELAYS - 1)
    jobs[-1].run()
    qtbot.waitUntil(lambda: "Could not read" in dlg.status["delay"].text())
    assert "changed on disk" in dlg.status["delay"].text()


def test_input_replaced_during_the_count_is_refused(qtbot, debug_files):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    debug_files.source.write_bytes(debug_files.source.read_bytes())
    jobs[-1].run()
    qtbot.waitUntil(lambda: "changed on disk" in dlg.status["count"].text())
    assert dlg.flag_counts is None


def test_settings_and_qmap_shown_are_the_ones_used(qtbot, debug_files):
    dlg, jobs, current = _dialog(qtbot, debug_files)
    _run(qtbot, dlg, jobs[-1])
    current["qmap"] = debug_files.qmap_b
    current["settings"] = settings_for("StandardDeviation", threshold=5.0)
    assert str(debug_files.qmap_a) in dlg.settings_label.text()
    assert "threshold 3" in dlg.settings_label.text() and len(jobs) == 1
    assert dlg.settings_label.textFormat() == QtCore.Qt.TextFormat.PlainText
    _button(dlg, "Refresh").click()
    assert str(debug_files.qmap_b) in dlg.settings_label.text()
    assert "StandardDeviation, threshold 5" in dlg.settings_label.text()


def test_refresh_without_a_qmap_shows_nothing(qtbot, debug_files):
    dlg, jobs, current = _dialog(qtbot, debug_files)
    _run(qtbot, dlg, jobs[-1])
    current["qmap"] = None
    dlg.refresh()
    assert len(jobs) == 1 and dlg.flag_counts is None and dlg.shown_qmap is None
    assert dlg.image_view.image is None and dlg.bin_box.count() == 0
    assert all("No Q-map" in label.text() for label in dlg.status.values())


def test_refresh_while_a_sweep_runs_drops_it(qtbot, debug_files):
    dlg, jobs, current = _dialog(qtbot, debug_files)
    _run(qtbot, dlg, jobs[-1])
    dlg.tabs.setCurrentIndex(1)
    sweep = jobs[-1]
    sweep.run()  # delivered after the Refresh
    current["qmap"] = debug_files.qmap_b
    dlg.refresh()
    assert sweep.is_cancelled
    qtbot.wait(50)
    assert dlg.applied_results == 1 and not dlg.bin_cache
    assert not dlg.bin_grid.shown
    _run(qtbot, dlg, jobs[-1])  # the new count, which then sweeps the open tab
    _run(qtbot, dlg, jobs[-1])
    assert dlg.bin_box.count() == 130 and list(dlg.bin_cache) == [1]


# --- failures ----------------------------------------------------------------------


def test_failed_count_says_why_and_shows_nothing(qtbot, debug_files):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    _run(qtbot, dlg, jobs[-1])
    debug_files.source.write_bytes(b"not hdf5")
    dlg.refresh()
    jobs[-1].run()
    qtbot.waitUntil(lambda: "Could not" in dlg.status["count"].text())
    assert "file signature not found" in dlg.status["count"].text()
    assert "Error in worker" not in dlg.status["count"].text()
    assert all("Could not" in label.text() for label in dlg.status.values())
    assert dlg.image_view.image is None and dlg.flag_counts is None
    histogram = dlg.image_view.ui.histogram
    assert histogram.getLevels() == (0, 1) and not len(histogram.item.plot.yData)
    assert dlg.applied_results == 1 and dlg.shown_qmap is None


@pytest.mark.parametrize(("tab", "name"), [(1, "bin"), (2, "delay")])
def test_failed_sweep_clears_the_tab(qtbot, debug_files, monkeypatch, tab, name):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    _run(qtbot, dlg, jobs[-1])
    dlg.tabs.setCurrentIndex(tab)
    _run(qtbot, dlg, jobs[-1])
    grid = dlg.bin_grid if name == "bin" else dlg.delay_grid
    assert grid.shown

    def fail(*_args, **_kwargs):
        raise OSError("disk went away")

    monkeypatch.setattr(debug_module, f"{name}_sweep_summaries", fail)
    if name == "bin":
        dlg.show_bin(2)
    else:
        dlg.delay_slider.setValue(3)
    jobs[-1].run()
    qtbot.waitUntil(lambda: "disk went away" in dlg.status[name].text())
    assert not grid.shown and dlg.applied_results == 2
    monkeypatch.undo()
    dlg.tabs.setCurrentIndex(0)
    dlg.tabs.setCurrentIndex(tab)  # coming back tries again
    _run(qtbot, dlg, jobs[-1])
    assert grid.shown and "disk went away" not in dlg.status[name].text()


def test_cancelled_job_says_so(qtbot, debug_files):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    jobs[-1].cancel()  # by someone else, e.g. the pool shutting down
    jobs[-1].run()
    qtbot.waitUntil(lambda: "cancelled" in dlg.status["count"].text())
    assert dlg.applied_results == 0


def test_failure_of_a_superseded_job_is_ignored(qtbot, debug_files, monkeypatch):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    _run(qtbot, dlg, jobs[-1])

    def fail(*_args, **_kwargs):
        raise OSError("stale")

    with monkeypatch.context() as patch:
        patch.setattr(debug_module, "bin_sweep_summaries", fail)
        dlg.show_bin(1)
        jobs[-1].run()  # failed before it is superseded, delivered after
    dlg.show_bin(2)
    qtbot.wait(50)
    assert "stale" not in dlg.status["bin"].text()
    _run(qtbot, dlg, jobs[-1])


# --- closing ----------------------------------------------------------------------


@pytest.mark.parametrize("how", ["escape", "button", "reject"])
def test_every_way_of_closing_cancels_the_job(qtbot, debug_files, how):
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    generation = dlg.generation
    job = jobs[-1]
    job.run()
    if how == "escape":
        qtbot.keyClick(dlg.min_tag_box, QtCore.Qt.Key.Key_Escape)
    elif how == "button":
        _button(dlg, "Close").click()
    else:
        dlg.reject()
    assert job.is_cancelled and dlg.generation > generation
    qtbot.wait(50)
    assert dlg.applied_results == 0


def test_regroup_dialog_keeps_one_debug_dialog(qtbot, regroup_dialog):
    first = _button(regroup_dialog, "Debug…")
    first.click()
    dbg = regroup_dialog.findChild(QtWidgets.QDialog, "g2_outlier_debug_dialog")
    assert dbg is not None and dbg.isVisible() and not dbg.isModal()
    assert regroup_dialog.open_debug() is dbg
    dbg.reject()
    again = regroup_dialog.open_debug()
    assert again is not dbg and again.isVisible()


def test_debug_needs_a_qmap(qtbot, viewer, input_paths, monkeypatch):
    dialog = _open_regroup(viewer)
    assert not _button(dialog, "Debug…").isEnabled()
    _choose_map(dialog, monkeypatch, input_paths[1])
    assert _button(dialog, "Debug…").isEnabled()  # rejection still off


@pytest.mark.parametrize("how", ["reject", "deleteLater"])
def test_closes_with_the_regroup_dialog(
    qtbot, viewer, regroup_dialog, monkeypatch, how
):
    jobs = []
    monkeypatch.setattr(
        regroup_dialog, "_thread_pool", SimpleNamespace(start=jobs.append)
    )
    dbg = regroup_dialog.open_debug()
    destroyed = []
    dbg.destroyed.connect(lambda: destroyed.append(True))
    if how == "deleteLater":  # deleted without done(): drop the viewer's handle
        viewer._g2_regroup_dialog = None
    getattr(regroup_dialog, how)()
    qtbot.waitUntil(lambda: bool(destroyed))
    assert jobs[-1].is_cancelled


# --- drawing limits -------------------------------------------------------------


def test_the_wheel_scrolls_the_grid(qtbot, debug_files):
    dlg, jobs, _ = _dialog(qtbot, debug_files, qmap=debug_files.qmap_b)
    _run(qtbot, dlg, jobs[-1])
    dlg.tabs.setCurrentIndex(2)
    _run(qtbot, dlg, jobs[-1])
    canvas = dlg.delay_grid.widget().viewport()
    over_a_plot = canvas.mapTo(dlg, QtCore.QPoint(150, 100))
    # Through the window, as a real wheel: sendEvent does not propagate.
    QtTest.QTest.wheelEvent(
        dlg.windowHandle(), QtCore.QPointF(over_a_plot), QtCore.QPoint(0, -360)
    )
    qtbot.waitUntil(lambda: dlg.delay_grid.verticalScrollBar().value() > 0)


@pytest.mark.parametrize("flagged", [1, 0])
def test_big_sparse_map(qtbot, debug_files, monkeypatch, flagged):
    image = np.full((1024, 1024), -1, np.int32)
    image[100:900, 100:900] = 0
    image[101, 102] = 5 * flagged  # an odd row: pyqtgraph samples every second
    monkeypatch.setattr(debug_module, "outlier_flag_counts", lambda *_a, **_k: image)
    dlg, jobs, _ = _dialog(qtbot, debug_files)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _run(qtbot, dlg, jobs[-1])
        dlg.grab()
        dlg.min_tag_box.setValue(6)
        dlg.min_tag_box.setValue(1)
        dlg.grab()
    assert np.count_nonzero(np.isfinite(dlg.bad_map_image())) == flagged
    assert dlg.image_view.image.shape == image.shape
    low, high = dlg.image_view.ui.histogram.getLevels()
    assert low == 0 and high == max(1, 5 * flagged)


_BIG = np.finfo(np.float64).max


@pytest.mark.parametrize(
    ("edges", "center", "upper"),
    [
        (np.linspace(1.0, 1.7, HIST_BINS + 1) * 1e308, 1.2e308, np.inf),
        (np.linspace(-0.45, 0.45, HIST_BINS + 1) * _BIG * 2, 0.0, _BIG),
        (np.linspace(1.0, 2.0, HIST_BINS + 1) * 1e-310, None, 4.0),
        (np.linspace(1.0, 2.0, HIST_BINS + 1) * 1e-305, 1.5e-305, np.inf),
        # As narrow as the finder's histogram gets, relative to its values.
        (np.linspace(1 - 2e-14, 1 + 2e-14, HIST_BINS + 1) * 1e20, 1e20, 1e20),
    ],
)
def test_extreme_summaries_draw(qtbot, debug_files, edges, center, upper):
    dlg, _, _ = _dialog(qtbot, debug_files)
    counts = np.ones(HIST_BINS, np.int64)
    summary = BinSummary(HIST_BINS, 0, center, upper, counts, edges)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        dlg.tabs.setCurrentIndex(1)
        plot = dlg.bin_grid.plots(1)[0]
        dlg.render_bin_histogram(summary, delay=0, plot=plot)
        QtWidgets.QApplication.processEvents()
        dlg.grab()
    (low, high) = plot.viewRange()[0]
    assert np.isfinite([low, high]).all() and low < high
    lines = [item for item in plot.items if hasattr(item, "angle")]
    assert len(lines) == (center is not None) + bool(np.isfinite(upper))
