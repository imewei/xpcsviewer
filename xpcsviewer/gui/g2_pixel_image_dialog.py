"""Detector image of one delay of an unnormalized multi-tau G2 cube."""

import warnings
from pathlib import Path
from uuid import uuid4

import numpy as np

from xpcsviewer.fileIO.g2_regroup import g2_delay_count, read_g2_delay
from xpcsviewer.fileIO.hdf_reader import _file_identity
from xpcsviewer.gui.qt_compat import QtCore, QtWidgets, Slot
from xpcsviewer.module.g2_regroup import (
    PIXEL_TARGETS,
    pixel_g2_image,
    pixel_image_levels,
)
from xpcsviewer.plothandler.pyqtgraph_handler import ImageViewDev
from xpcsviewer.plothandler.view_utils import set_image
from xpcsviewer.threading.async_workers import BaseAsyncWorker
from xpcsviewer.utils.logging_config import get_logger

logger = get_logger(__name__)

_COLORMAPS = ("jet", "hot", "plasma", "viridis", "magma", "gray")  # as SAXS 2D


class _PixelImageWorker(BaseAsyncWorker):
    def __init__(
        self, source: Path, identity: tuple | None, delay: int, target: str
    ) -> None:
        super().__init__(f"g2-pixel-image-{uuid4().hex}")
        self.source = source
        self.identity = identity
        self.delay = delay
        self.target = target

    def _check_source(self) -> None:
        if _file_identity(self.source) != self.identity:  # its times may differ too
            raise ValueError(
                "The source changed on disk. Close and reopen this window."
            )

    def do_work(
        self,
    ) -> tuple[str, int, np.ndarray, int, tuple[float, float] | None]:
        self.check_cancelled()
        self._check_source()
        channels = read_g2_delay(self.source, self.delay)
        self._check_source()
        self.check_cancelled()
        image, bad = pixel_g2_image(channels, self.target)
        if not image.size:
            raise ValueError("the detector image is empty")
        # An infinite raw value would break the histogram; show it as blank.
        image = np.where(np.isfinite(image), image, np.nan)
        # The histogram range, from every pixel: pyqtgraph samples big frames.
        span = None  # no finite pixel
        low = float(np.fmin.reduce(image, axis=None))
        if not np.isnan(low):
            high = float(np.fmax.reduce(image, axis=None))
            span = (low, high) if low < high else pixel_image_levels(np.array([low]))
        return self.worker_id, self.delay, image, bad, span


class G2PixelImageDialog(QtWidgets.QDialog):
    """Show one delay of one pinned source as a detector image."""

    def __init__(
        self,
        source_path: Path,
        thread_pool: QtCore.QThreadPool,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.source_path = source_path
        self._thread_pool = thread_pool
        self._worker: _PixelImageWorker | None = None
        self._seconds = np.empty(0)
        self._drawing = False  # level changes made by the dialog, not the user
        self.shown_delay: int | None = None
        self.applied_results = 0

        self.setObjectName("g2_pixel_image_dialog")
        self.setWindowTitle(f"G2 pixel image: {source_path.name}")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(740, 620)

        layout = QtWidgets.QVBoxLayout(self)
        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)
        self.target_box = QtWidgets.QComboBox()
        self.target_box.setObjectName("pixel_target")
        self.target_box.addItems(PIXEL_TARGETS)
        self.cmap_box = QtWidgets.QComboBox()
        self.cmap_box.setObjectName("pixel_colormap")
        self.cmap_box.addItems(_COLORMAPS)
        for text, box in (
            ("&Quantity", self.target_box),
            ("&Colormap", self.cmap_box),
        ):
            label = QtWidgets.QLabel(text)
            label.setBuddy(box)
            controls.addWidget(label)
            controls.addWidget(box)
        self.auto_levels_box = QtWidgets.QCheckBox("&Auto levels")
        self.auto_levels_box.setObjectName("pixel_auto_levels")
        self.auto_levels_box.setToolTip(
            "Scale colours to the 1-99 percentile of each image. Dragging the "
            "levels on the histogram turns this off and keeps your levels."
        )
        self.auto_levels_box.setChecked(True)
        controls.addWidget(self.auto_levels_box)
        controls.addStretch()

        self.image_view = ImageViewDev()
        layout.addWidget(self.image_view, 1)

        delay_row = QtWidgets.QHBoxLayout()
        layout.addLayout(delay_row)
        self.delay_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.delay_slider.setObjectName("pixel_delay")
        self.delay_label = QtWidgets.QLabel()
        delay_name = QtWidgets.QLabel("&Delay")
        delay_name.setBuddy(self.delay_slider)
        delay_row.addWidget(delay_name)
        delay_row.addWidget(self.delay_slider, 1)
        delay_row.addWidget(self.delay_label)

        self.status = QtWidgets.QLabel()
        self.status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.cmap_box.currentTextChanged.connect(self.image_view.set_colormap)
        self.cmap_box.setCurrentText("viridis")
        self.auto_levels_box.toggled.connect(self._apply_auto_levels)
        self.image_view.ui.histogram.item.sigLevelChangeFinished.connect(
            self._levels_changed
        )

        self._identity = _file_identity(source_path)  # before the first read
        try:
            count, self._seconds = g2_delay_count(source_path)
        except Exception as exc:
            self.status.setText(f"Could not read G2. {exc}")
            for widget in (self.target_box, self.delay_slider):
                widget.setEnabled(False)
            return
        self.delay_slider.setRange(0, count - 1)
        self.delay_slider.valueChanged.connect(self._request)
        self.target_box.currentTextChanged.connect(self._target_changed)
        self._request()

    def image_is_current(self) -> bool:
        """Whether the image shown is the one last asked for."""
        return self._worker is None and self.shown_delay is not None

    @Slot()
    def _target_changed(self, *_args: object) -> None:
        # Manual levels of one quantity mean nothing for another.
        self.auto_levels_box.setChecked(True)
        self._request()

    @Slot()
    def _request(self, *_args: object) -> None:
        delay = self.delay_slider.value()
        self.delay_label.setText(
            f"Index {delay} of {self.delay_slider.maximum()}, "
            f"{self._seconds[delay]:.6g} s"
        )
        self._cancel_read()
        worker = _PixelImageWorker(
            self.source_path, self._identity, delay, self.target_box.currentText()
        )
        self._worker = worker
        queued = QtCore.Qt.ConnectionType.QueuedConnection
        worker.signals.finished.connect(self._finished, queued)
        worker.signals.error.connect(self._error, queued)
        worker.signals.cancelled.connect(self._cancelled, queued)
        self.status.setText(f"Reading delay {delay}…")
        self._thread_pool.start(worker)

    def _cancel_read(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self._worker = None

    def _is_latest(self, worker_id: str) -> bool:
        return self._worker is not None and worker_id == self._worker.worker_id

    @Slot(object)
    def _finished(
        self,
        completed: tuple[str, int, np.ndarray, int, tuple[float, float] | None],
    ) -> None:
        worker_id, delay, image, bad, span = completed
        if not self._is_latest(worker_id):
            return
        target = self._worker.target
        self._worker = None
        self._drawing = True
        try:
            self._draw(image, span)
        except Exception as exc:
            logger.exception("Could not draw delay %s of the pixel image", delay)
            self._show_nothing(f"Could not show delay {delay}. {exc}")
            return
        finally:
            self._drawing = False
        self.shown_delay = delay
        self.applied_results += 1
        status = f"{target} at delay {delay}."
        if target == "g2-per-pixel":
            status += f" {bad} pixel{'' if bad == 1 else 's'} invalid, left blank."
        if span is None:
            status += " There is no finite pixel."
        self.status.setText(status)

    def _draw(self, image: np.ndarray, span: tuple[float, float] | None) -> None:
        levels = (
            pixel_image_levels(image)
            if self.auto_levels_box.isChecked()
            else self.image_view.ui.histogram.getLevels()
        )
        # pyqtgraph keeps the old curve if it samples no finite pixel.
        self.image_view.ui.histogram.item.plot.setData([], [])
        with warnings.catch_warnings():
            # pyqtgraph takes the min and max of a sample that can be all NaN.
            warnings.filterwarnings("ignore", "All-NaN", RuntimeWarning)
            set_image(
                self.image_view,
                image,
                autoLevels=False,
                levels=levels,
                autoRange=self.applied_results == 0,
                # pyqtgraph's own range is NaN, and raises, for such a sample.
                autoHistogramRange=False,
            )
        if span is not None:
            self.image_view.ui.histogram.setHistogramRange(*span)

    @Slot(str, str, str, int)
    def _error(self, worker_id: str, error: str, _traceback: str, _retry: int) -> None:
        self._failed(worker_id, error.removeprefix(f"Error in worker {worker_id}: "))

    @Slot(str, str)
    def _cancelled(self, worker_id: str, reason: str) -> None:
        self._failed(worker_id, reason)

    def _failed(self, worker_id: str, reason: str) -> None:
        if not self._is_latest(worker_id):
            return
        self._worker = None
        self._show_nothing(
            f"Could not read delay {self.delay_slider.value()}. {reason}"
        )

    def _show_nothing(self, message: str) -> None:
        # The previous delay must not pass for the one asked for.
        self.image_view.clear()
        self.image_view.ui.histogram.item.plot.setData([], [])  # clear() keeps it
        self.shown_delay = None
        self.status.setText(message)

    @Slot(bool)
    def _apply_auto_levels(self, checked: bool) -> None:
        image = self.image_view.image
        if checked and image is not None:
            self._drawing = True
            try:
                self.image_view.setLevels(*pixel_image_levels(image))
            finally:
                self._drawing = False

    @Slot()
    def _levels_changed(self, *_args: object) -> None:
        if not self._drawing:
            self.auto_levels_box.setChecked(False)

    def done(self, result: int) -> None:
        """Retire the pending read when the dialog is dismissed."""
        self._cancel_read()
        super().done(result)
