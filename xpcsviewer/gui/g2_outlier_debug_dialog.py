"""What the outlier finder sees: flag counts and per-bin histograms of a G2 cube."""

import math
import warnings
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pyqtgraph as pg

from xpcsviewer.fileIO.g2_regroup import (
    BinSummary,
    bin_sweep_summaries,
    delay_sweep_summaries,
    g2_delay_count,
    outlier_flag_counts,
    smooth_bkg_scale,
    static_bin_labels,
)
from xpcsviewer.fileIO.hdf_reader import _file_identity
from xpcsviewer.gui.qt_compat import QtCore, QtWidgets, Signal, Slot
from xpcsviewer.module.g2_outliers import SMOOTH_BKG, OutlierSettings
from xpcsviewer.plothandler.plot_constants import get_theme_colors
from xpcsviewer.plothandler.pyqtgraph_handler import ImageViewDev
from xpcsviewer.plothandler.view_utils import set_image
from xpcsviewer.threading.async_workers import BaseAsyncWorker
from xpcsviewer.utils.logging_config import get_logger

logger = get_logger(__name__)

DELAY_PAGE_SIZE = 60
BIN_CACHE_SIZE = 8
_COLUMNS = 3
_PLOT_WIDTH, _PLOT_HEIGHT = 320, 180
_NO_QMAP = "No Q-map. Choose one in the Regroup dialog, then select Refresh."


class _DebugWorker(BaseAsyncWorker):
    def __init__(
        self,
        generation: int,
        inputs: dict[Path, tuple | None],
        key: int,
        job: Callable[..., Any],
    ) -> None:
        super().__init__(f"g2-outlier-debug-{uuid4().hex}")
        self.generation = generation
        self.inputs = inputs  # path: identity when the generation started
        self.key = key  # static label or delay index
        self.job = job

    def _check_inputs(self) -> None:
        # A new file must not be mixed with the scale and counts of the old one.
        if any(_file_identity(path) != old for path, old in self.inputs.items()):
            raise ValueError("The source or the Q-map changed on disk. Select Refresh.")

    def do_work(self) -> tuple[str, int, Any]:
        self.check_cancelled()
        self._check_inputs()
        payload = self.job(check_cancelled=self.check_cancelled)
        self._check_inputs()
        return self.worker_id, self.generation, payload


def _count_outliers(
    source: Path,
    qmap: Path,
    settings: OutlierSettings,
    check_cancelled: Callable[[], None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None]:
    """Return the flag counts, static labels, delay seconds and smooth-bkg scale."""
    seconds = g2_delay_count(source)[1]
    labels = static_bin_labels(source, qmap, settings)
    scale = None
    if settings.method == SMOOTH_BKG:
        scale = smooth_bkg_scale(source, qmap, check_cancelled=check_cancelled)
    counts = outlier_flag_counts(
        source, qmap, settings, scale=scale, check_cancelled=check_cancelled
    )
    return counts, labels, seconds, scale


def _cancel_all(workers: dict[str, _DebugWorker]) -> None:
    for worker in workers.values():
        worker.cancel()
    workers.clear()


def _new_plot() -> pg.PlotItem:
    plot = pg.PlotItem(enableMenu=False)
    # The wheel then scrolls the grid instead of zooming one plot.
    plot.getViewBox().setMouseEnabled(x=False, y=False)
    plot.disableAutoRange()
    plot.hideButtons()
    return plot


class _PlotGrid(QtWidgets.QScrollArea):
    """A scrolling grid of up to a page of plots, built once and reused."""

    def __init__(self) -> None:
        super().__init__()
        self._canvas = pg.GraphicsLayoutWidget()
        self._pool: list[pg.PlotItem] = []
        self.shown: list[pg.PlotItem] = []
        self.setWidgetResizable(True)
        self.setWidget(self._canvas)

    def plots(self, count: int) -> list[pg.PlotItem]:
        if count != len(self.shown):
            self._canvas.ci.clear()
            while len(self._pool) < count:
                self._pool.append(_new_plot())
            self.shown = self._pool[:count]
            for i, plot in enumerate(self.shown):
                self._canvas.addItem(plot, row=i // _COLUMNS, col=i % _COLUMNS)
            self._canvas.setMinimumSize(
                _COLUMNS * _PLOT_WIDTH if count else 0,
                math.ceil(count / _COLUMNS) * _PLOT_HEIGHT,
            )
        return self.shown


class _Pager(QtWidgets.QWidget):
    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.page = 0
        self._pages = 1
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.prev = QtWidgets.QPushButton("◀")
        self.label = QtWidgets.QLabel()
        self.next = QtWidgets.QPushButton("▶")
        for button, name, step in (
            (self.prev, "Previous page", -1),
            (self.next, "Next page", 1),
        ):
            button.setAccessibleName(name)
            button.setToolTip(name)
            button.setAutoDefault(False)
            button.clicked.connect(partial(self._step, step))
        for widget in (self.prev, self.label, self.next):
            layout.addWidget(widget)
        self.reset(0)

    def reset(self, items: int) -> None:
        self.page = 0
        self._pages = max(1, math.ceil(items / DELAY_PAGE_SIZE))
        self._show()

    def items(self) -> slice:
        return slice(self.page * DELAY_PAGE_SIZE, (self.page + 1) * DELAY_PAGE_SIZE)

    def _step(self, step: int, _checked: bool = False) -> None:
        self.page += step
        self._show()
        self.changed.emit()

    def _show(self) -> None:
        self.label.setText(f"page {self.page + 1}/{self._pages}")
        self.prev.setEnabled(self.page > 0)
        self.next.setEnabled(self.page < self._pages - 1)


def _plain_label(text: str = "") -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class G2OutlierDebugDialog(QtWidgets.QDialog):
    """Show the outlier finder's view of one pinned source, Q-map and settings.

    ``snapshot()`` returns the source, the Q-map (or None) and the configured
    settings; it is read on opening and on Refresh only.
    """

    def __init__(
        self,
        snapshot: Callable[[], tuple[Path, Path | None, OutlierSettings]],
        thread_pool: QtCore.QThreadPool,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._snapshot = snapshot
        self._thread_pool = thread_pool
        self._workers: dict[str, _DebugWorker] = {}  # the latest one of each tab
        self.generation = 0
        self.applied_results = 0
        self.bin_cache: OrderedDict[int, list[BinSummary]] = OrderedDict()
        self.destroyed.connect(partial(_cancel_all, self._workers))

        self.setObjectName("g2_outlier_debug_dialog")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(1040, 760)

        layout = QtWidgets.QVBoxLayout(self)
        header = QtWidgets.QHBoxLayout()
        layout.addLayout(header)
        self.settings_label = _plain_label()
        self.settings_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        header.addWidget(self.settings_label, 1)
        refresh = QtWidgets.QPushButton("Refresh")
        refresh.setToolTip("Rerun with the Regroup dialog's current settings.")
        refresh.setAutoDefault(False)
        refresh.clicked.connect(self.refresh)
        header.addWidget(refresh, 0, QtCore.Qt.AlignmentFlag.AlignTop)

        self.status = {name: _plain_label() for name in ("count", "bin", "delay")}
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_map_tab(), "Bad pixels")
        self.tabs.addTab(self._build_bin_tab(), "Bin sweep")
        self.tabs.addTab(self._build_delay_tab(), "Delay sweep")
        self.tabs.currentChanged.connect(self._sweep_visible_tab)
        layout.addWidget(self.tabs, 1)

        close = QtWidgets.QPushButton("Close")
        close.setAutoDefault(False)
        close.clicked.connect(self.reject)
        layout.addWidget(close, 0, QtCore.Qt.AlignmentFlag.AlignRight)
        self.refresh()

    # --- layout ------------------------------------------------------------------

    def _build_map_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        self.min_tag_box = QtWidgets.QSpinBox()
        self.min_tag_box.setObjectName("outlier_debug_min_tag")
        self.min_tag_box.setRange(0, np.iinfo(np.int32).max)
        self.min_tag_box.setToolTip(
            "Hide pixels flagged at fewer delays than this. 0 shows every ROI pixel."
        )
        label = QtWidgets.QLabel("&Min tag count")
        label.setBuddy(self.min_tag_box)
        row.addWidget(label)
        row.addWidget(self.min_tag_box)
        row.addStretch()
        self.image_view = ImageViewDev()
        self.image_view.set_colormap("viridis")
        layout.addWidget(self.image_view, 1)
        self.summary_label = _plain_label()
        layout.addWidget(self.summary_label)
        layout.addWidget(self.status["count"])
        self.min_tag_box.valueChanged.connect(self._draw_map)
        return page

    def _sweep_tab(
        self,
        name: str,
        controls: tuple[QtWidgets.QWidget, ...],
        pager: _Pager,
        legend: QtWidgets.QLabel,
        grid: _PlotGrid,
    ) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        for widget in controls:
            row.addWidget(widget)
        row.addStretch()
        row.addWidget(pager)
        layout.addWidget(legend)
        layout.addWidget(grid, 1)
        layout.addWidget(self.status[name])
        return page

    def _build_bin_tab(self) -> QtWidgets.QWidget:
        self.bin_box = QtWidgets.QComboBox()
        self.bin_box.setObjectName("outlier_debug_static_bin")
        self.bin_box.setMinimumContentsLength(8)
        label = QtWidgets.QLabel("&Static bin")
        label.setBuddy(self.bin_box)
        self.bin_pager = _Pager()
        self.bin_legend = _plain_label()
        self.bin_grid = _PlotGrid()
        self.bin_box.currentIndexChanged.connect(self._bin_chosen)
        self.bin_pager.changed.connect(self._draw_bin)
        return self._sweep_tab(
            "bin",
            (label, self.bin_box),
            self.bin_pager,
            self.bin_legend,
            self.bin_grid,
        )

    def _build_delay_tab(self) -> QtWidgets.QWidget:
        self.delay_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.delay_slider.setObjectName("outlier_debug_delay")
        self.delay_slider.setMinimumWidth(240)
        label = QtWidgets.QLabel("&Delay")
        label.setBuddy(self.delay_slider)
        self.delay_label = QtWidgets.QLabel()
        self.delay_pager = _Pager()
        self.page_label = self.delay_pager.label
        self.next_page = self.delay_pager.next
        self.delay_legend = _plain_label()
        self.delay_grid = _PlotGrid()
        self.delay_slider.valueChanged.connect(self._request_delay)
        self.delay_pager.changed.connect(self._draw_delay)
        return self._sweep_tab(
            "delay",
            (label, self.delay_slider, self.delay_label),
            self.delay_pager,
            self.delay_legend,
            self.delay_grid,
        )

    # --- requests ------------------------------------------------------------------

    @Slot()
    def refresh(self) -> None:
        """Drop everything shown and recount with the parent's current settings."""
        source, qmap, settings = self._snapshot()
        self.generation += 1
        _cancel_all(self._workers)
        self.settings = settings
        self._source, self._qmap = source, qmap
        self._inputs = {path: _file_identity(path) for path in (source, qmap) if path}
        # The finder flags per delay; min_tag_box applies the persistence here.
        self._finder = replace(settings, min_tag_count=0)
        self._clear()
        self.setWindowTitle(f"G2 outlier debug: {source.name}")
        self.settings_label.setText(
            f"Settings: {settings.summary()}\nSource: {source}\nQ-map: {qmap or 'none'}"
        )
        self._set_legends()
        with QtCore.QSignalBlocker(self.min_tag_box):
            self.min_tag_box.setValue(max(1, settings.min_tag_count))
        if qmap is None:
            self._set_status(_NO_QMAP)
            return
        self._set_status("Waiting for the bad-pixel count…")
        self.status["count"].setText("Counting outliers at every delay…")
        self._start("count", 0, partial(_count_outliers, source, qmap, self._finder))

    def _clear(self) -> None:
        self.shown_qmap: Path | None = None
        self.flag_counts: np.ndarray | None = None
        self._labels: np.ndarray | None = None
        self._seconds = np.empty(0)
        self._scale: float | None = None
        self._bin_label: int | None = None  # shown or being read
        self._delay_key: int | None = None  # shown or being read
        self._delay_summaries: dict[int, BinSummary] | None = None
        self._map_drawn = False
        self.bin_cache.clear()
        self.image_view.clear()
        # clear() keeps the previous map's histogram and scale.
        histogram = self.image_view.ui.histogram
        histogram.item.plot.setData([], [])
        histogram.setLevels(0, 1)
        histogram.setHistogramRange(0, 1)
        self.summary_label.clear()
        with QtCore.QSignalBlocker(self.bin_box):
            self.bin_box.clear()
        with QtCore.QSignalBlocker(self.delay_slider):
            self.delay_slider.setRange(0, 0)  # until the delays are counted
        self.delay_label.clear()
        self.bin_pager.reset(0)
        self.delay_pager.reset(0)
        self.bin_grid.plots(0)
        self.delay_grid.plots(0)

    def _set_status(self, message: str) -> None:
        for label in self.status.values():
            label.setText(message)

    def _set_legends(self) -> None:
        if self.settings.method == SMOOTH_BKG:
            tested = "G2 / (scale × scattering)²"
            lines = "Dashed red line: threshold."
        else:
            tested = "G2" if self.settings.target == "G2" else "G2 / (IP × IF)"
            lines = "Solid line: center. Dashed red line: upper bound."
        text = (
            f"x: {tested}, y: pixels. {lines} "
            "out counts each delay alone, before any min tag count."
        )
        self.bin_legend.setText(text)
        self.delay_legend.setText(text)

    def _start(self, tab: str, key: int, job: Callable[..., Any]) -> None:
        self._retire(tab)
        worker = _DebugWorker(self.generation, self._inputs, key, job)
        self._workers[tab] = worker
        queued = QtCore.Qt.ConnectionType.QueuedConnection
        worker.signals.finished.connect(self._finished, queued)
        worker.signals.error.connect(self._error, queued)
        worker.signals.cancelled.connect(self._cancelled, queued)
        self._thread_pool.start(worker)

    def _retire(self, tab: str) -> None:
        worker = self._workers.pop(tab, None)
        if worker is not None:
            worker.cancel()

    @Slot()
    def _sweep_visible_tab(self, *_args: object) -> None:
        """Read what the open sweep tab asks for, unless it is shown or coming."""
        if self._labels is None:
            return
        tab = self.tabs.currentIndex()
        if tab == 1 and self.bin_box.currentData() != self._bin_label:
            self.show_bin(self.bin_box.currentData())
        elif tab == 2 and self.delay_slider.value() != self._delay_key:
            self._request_delay()

    @Slot()
    def _bin_chosen(self, *_args: object) -> None:
        self.show_bin(self.bin_box.currentData())

    def show_bin(self, label: int) -> None:
        """Show one static bin at every delay, from the cache or a new read."""
        index = self.bin_box.findData(label)
        if index < 0:  # not counted yet, or not a label of this Q-map
            return
        with QtCore.QSignalBlocker(self.bin_box):
            self.bin_box.setCurrentIndex(index)
        self._retire("bin")
        self._bin_label = label
        self.bin_pager.reset(self._seconds.size)
        if label in self.bin_cache:
            self.bin_cache.move_to_end(label)
            self._draw_bin()
            return
        self.bin_grid.plots(0)
        self.status["bin"].setText(f"Reading bin {label} at every delay…")
        self._start(
            "bin",
            label,
            partial(
                bin_sweep_summaries,
                self._source,
                self._qmap,
                self._finder,
                label,
                scale=self._scale,
            ),
        )

    @Slot()
    def _request_delay(self, *_args: object) -> None:
        if self._labels is None:
            return
        delay = self.delay_slider.value()
        self._delay_key = delay
        self._delay_summaries = None
        self._set_delay_label()
        self.delay_grid.plots(0)
        self.status["delay"].setText(f"Reading delay {delay}…")
        self._start(
            "delay",
            delay,
            partial(
                delay_sweep_summaries,
                self._source,
                self._qmap,
                self._finder,
                delay,
                scale=self._scale,
            ),
        )

    def _set_delay_label(self) -> None:
        delay = self.delay_slider.value()
        self.delay_label.setText(
            f"Index {delay} of {self.delay_slider.maximum()}, "
            f"{self._seconds[delay]:.6g} s"
        )

    # --- results ---------------------------------------------------------------------

    def _tab_of(self, worker_id: str) -> str | None:
        """The tab whose latest job is ``worker_id``; None if it is superseded."""
        return next(
            (
                tab
                for tab, worker in self._workers.items()
                if worker.worker_id == worker_id
                and worker.generation == self.generation
            ),
            None,
        )

    @Slot(object)
    def _finished(self, completed: tuple[str, int, Any]) -> None:
        worker_id, _generation, payload = completed
        tab = self._tab_of(worker_id)
        if tab is None:
            return
        worker = self._workers.pop(tab)
        apply = {
            "count": self._apply_count,
            "bin": self._apply_bin,
            "delay": self._apply_delay,
        }[tab]
        try:
            apply(worker.key, payload)
        except Exception as exc:
            logger.exception("Could not draw the outlier %s result", tab)
            self._show_failure(tab, str(exc))
            return
        self.applied_results += 1

    def _apply_count(
        self,
        _key: int,
        payload: tuple[np.ndarray, np.ndarray, np.ndarray, float | None],
    ) -> None:
        self.flag_counts, labels, self._seconds, self._scale = payload
        self._draw_map()
        self._labels = labels
        self.shown_qmap = self._qmap
        with QtCore.QSignalBlocker(self.bin_box):
            for label in labels:
                self.bin_box.addItem(str(label), int(label))
        with QtCore.QSignalBlocker(self.delay_slider):
            self.delay_slider.setRange(0, self._seconds.size - 1)
        self._set_delay_label()
        self.delay_pager.reset(labels.size)
        self._set_status("")
        self.status["count"].setText(
            f"Counted {self._seconds.size} delays, {labels.size} static bins."
        )
        self._sweep_visible_tab()

    def _apply_bin(self, label: int, summaries: list[BinSummary]) -> None:
        self.bin_cache[label] = summaries
        self.bin_cache.move_to_end(label)
        while len(self.bin_cache) > BIN_CACHE_SIZE:
            self.bin_cache.popitem(last=False)
        self._draw_bin()

    def _apply_delay(self, _delay: int, summaries: dict[int, BinSummary]) -> None:
        self._delay_summaries = summaries
        self._draw_delay()

    @Slot(str, str, str, int)
    def _error(self, worker_id: str, error: str, _traceback: str, _retry: int) -> None:
        self._failed(worker_id, error.removeprefix(f"Error in worker {worker_id}: "))

    @Slot(str, str)
    def _cancelled(self, worker_id: str, reason: str) -> None:
        self._failed(worker_id, f"Cancelled: {reason}")

    def _failed(self, worker_id: str, reason: str) -> None:
        tab = self._tab_of(worker_id)
        if tab is not None:
            del self._workers[tab]
            self._show_failure(tab, reason)

    def _show_failure(self, tab: str, reason: str) -> None:
        if tab == "count":  # without it no tab can be filled
            self._clear()
            self._set_status(f"Could not count outliers. {reason}")
        elif tab == "bin":
            self.bin_grid.plots(0)
            self.status[tab].setText(f"Could not read bin {self._bin_label}. {reason}")
            self._bin_label = None  # coming back to the tab tries again
        else:
            self._delay_summaries = None
            self.delay_grid.plots(0)
            self.status[tab].setText(
                f"Could not read delay {self._delay_key}. {reason}"
            )
            self._delay_key = None

    # --- drawing ---------------------------------------------------------------------

    def bad_map_image(self) -> np.ndarray:
        """Flag counts; NaN outside the ROI (-1) and below the min tag count."""
        counts = self.flag_counts
        if counts is None:
            return np.empty((0, 0))
        return np.where(counts >= self.min_tag_box.value(), counts, np.nan)

    @Slot()
    def _draw_map(self, *_args: object) -> None:
        counts = self.flag_counts
        if counts is None:
            return
        high = max(int(counts.max()), 1)
        # pyqtgraph keeps the old curve if it samples no finite pixel.
        self.image_view.ui.histogram.item.plot.setData([], [])
        with warnings.catch_warnings():
            # pyqtgraph takes the min and max of a sample that can be all NaN.
            warnings.filterwarnings("ignore", "All-NaN", RuntimeWarning)
            set_image(
                self.image_view,
                self.bad_map_image(),
                autoLevels=False,
                levels=(0, high),
                autoRange=not self._map_drawn,
                # pyqtgraph's own range is NaN, and raises, for such a sample.
                autoHistogramRange=False,
            )
        self.image_view.ui.histogram.setHistogramRange(0, high)
        self._map_drawn = True
        floor = max(self.min_tag_box.value(), 1)
        tagged = int(np.count_nonzero(counts >= floor))
        roi = int(np.count_nonzero(counts >= 0))
        self.summary_label.setText(
            f"Flagged at {floor} or more of {self._seconds.size} delays: "
            f"{tagged} of {roi} ROI pixels ({100 * tagged / max(roi, 1):.3g}%). "
            f"Maximum count: {int(counts.max())}."
        )

    @Slot()
    def _draw_bin(self) -> None:
        summaries = self.bin_cache.get(self._bin_label)
        if summaries is None:
            return
        page = self.bin_pager.items()
        delays = range(len(summaries))[page]
        for delay, plot in zip(delays, self.bin_grid.plots(len(delays)), strict=True):
            self.render_bin_histogram(summaries[delay], delay, plot=plot)
        self.bin_grid.verticalScrollBar().setValue(0)
        self.status["bin"].setText(f"Bin {self._bin_label} at {len(summaries)} delays.")

    @Slot()
    def _draw_delay(self) -> None:
        summaries = self._delay_summaries
        if summaries is None:
            return
        labels = self._labels[self.delay_pager.items()]
        for label, plot in zip(labels, self.delay_grid.plots(len(labels)), strict=True):
            self.render_bin_histogram(
                summaries[int(label)], self._delay_key, plot=plot, label=int(label)
            )
        self.delay_grid.verticalScrollBar().setValue(0)
        self.status["delay"].setText(
            f"Delay {self._delay_key}, {len(summaries)} static bins."
        )

    def render_bin_histogram(
        self,
        summary: BinSummary,
        delay: int,
        *,
        plot: pg.PlotItem | None = None,
        label: int | None = None,
    ) -> pg.PlotItem:
        """Draw one summary into ``plot`` (or a new one): bars, center and bound."""
        if plot is None:
            plot = _new_plot()
        plot.clear()
        title = f"delay={delay}" if label is None else f"bin {label} · delay={delay}"
        if summary.n:
            title += f" n={summary.n} out={summary.n_out}"
            if summary.n_nonfinite:
                title += f" not finite={summary.n_nonfinite}"
        else:
            title += " unchecked" if self.settings.method == SMOOTH_BKG else " n=0"

        x_range, top = (0.0, 1.0), 1.0
        if summary.n > summary.n_nonfinite:
            colors = get_theme_colors()
            lines = [
                (value, pg.mkPen(color, width=2, style=style))
                for value, color, style in (
                    (summary.center, colors["text"], QtCore.Qt.PenStyle.SolidLine),
                    (summary.upper, "r", QtCore.Qt.PenStyle.DashLine),
                )
                if value is not None and math.isfinite(value)
            ]
            marks = [value for value, _ in lines]
            ends = [float(summary.edges[0]), float(summary.edges[-1]), *marks]
            # pyqtgraph overflows, even crashes, near the float limits.
            peak = max(map(abs, ends))
            factor = 1.0
            if peak and not 1e-100 < peak < 1e100:
                factor = 10.0 ** max(math.floor(math.log10(peak)), -307)
                title += f" (x × {factor:.0e})"
            edges = summary.edges / factor
            plot.addItem(
                pg.BarGraphItem(
                    x0=edges[:-1],
                    x1=edges[1:],
                    height=summary.counts,
                    pen=None,
                    brush=colors["accent"],
                )
            )
            for value, pen in lines:
                plot.addItem(pg.InfiniteLine(value / factor, angle=90, pen=pen))
            x_range = (min(ends) / factor, max(ends) / factor)
            top = max(float(summary.counts.max()), 1.0)
        plot.setTitle(title, size="8pt")
        plot.setXRange(*x_range, padding=0.03)
        plot.setYRange(0.0, top, padding=0.03)
        return plot

    def done(self, result: int) -> None:
        """Every way of closing ends here: drop the jobs and their results."""
        self.generation += 1
        _cancel_all(self._workers)
        super().done(result)
