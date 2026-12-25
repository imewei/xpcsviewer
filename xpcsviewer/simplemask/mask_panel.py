"""Mask panel of the SimpleMask window: preview and apply for each mask tab.

A mixin, not a separate object: the widgets and preview state stay on the
window instance, and the window inherits these methods.
"""

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray

from xpcsviewer.gui.qt_compat import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStatusBar,
    QtCore,
    QtWidgets,
)
from xpcsviewer.simplemask.area_mask import MaskParameter
from xpcsviewer.simplemask.mask_io import (
    PixelListError,
    load_pixel_file,
    parse_pixel_text,
)
from xpcsviewer.simplemask.outlier_removal import OutlierReport
from xpcsviewer.simplemask.pyqtgraph_mod import ImageViewROI
from xpcsviewer.simplemask.raw_file_worker import RawFileLoadWorker
from xpcsviewer.simplemask.roi_geometry import pixel_centre
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel
from xpcsviewer.simplemask.ui.simplemask_ui import (
    MASK_TABS,
    OUTLIER_DEFAULT_NUM,
    THRESHOLD_LIMIT,
)

logger = logging.getLogger(__name__)

# The type checker sees the window this mixes into; at run time it is a plain class.
PreviewTab = Literal["threshold", "pixels", "parameter", "outliers"]

if TYPE_CHECKING:
    _Host = QMainWindow
else:
    _Host = object

_TAB_PIXELS = MASK_TABS.index("Pixel list")
_OUTLIER_REGION = "outlier_region"  # image_view label of the box-grid rectangle


class MaskPanelMixin(_Host):
    """Threshold, pixel list, parameter and outlier tabs of the mask editor."""

    mask_tabs: QtWidgets.QTabWidget
    btn_import_mask: QPushButton
    btn_load_blemish: QPushButton
    chk_threshold_low: QtWidgets.QCheckBox
    chk_threshold_high: QtWidgets.QCheckBox
    spin_threshold_low: QDoubleSpinBox
    spin_threshold_high: QDoubleSpinBox
    combo_threshold_preset: QComboBox
    text_pixels: QtWidgets.QPlainTextEdit
    btn_pixels_load: QPushButton
    chk_pixels_row_col: QtWidgets.QCheckBox
    chk_pixels_one_based: QtWidgets.QCheckBox
    label_pixels_count: QLabel
    table_parameter: QtWidgets.QTableWidget
    btn_add_parameter_row: QPushButton
    btn_remove_parameter_row: QPushButton
    combo_outlier_target: QComboBox
    combo_outlier_method: QComboBox
    label_outlier_num: QLabel
    spin_outlier_num: QSpinBox
    spin_outlier_cutoff: QDoubleSpinBox
    btn_outlier_region: QPushButton
    plot_outliers: pg.PlotWidget

    # Provided by SimpleMaskWindow
    kernel: SimpleMaskKernel | None
    status_bar: QStatusBar
    image_view: ImageViewROI
    _preview: tuple[PreviewTab, object] | None
    _raw_file_worker: RawFileLoadWorker | None

    if TYPE_CHECKING:

        def _apply_guarded(self, what: str, apply: Callable[[], object]) -> bool: ...
        def _on_apply_drawing(self) -> bool: ...
        def _on_load_mask(self) -> None: ...
        def _on_load_blemish(self) -> None: ...
        def _ensure_mask_overlay_visible(self) -> None: ...
        def _refresh_partition_controls(self) -> None: ...
        def _refresh_display(self) -> None: ...
        def mark_unsaved(self) -> None: ...

    # ------------------------------------------------------------------
    # Mask panel: Threshold / Pixel list / Parameter tabs (preview, apply)
    # ------------------------------------------------------------------

    _PREVIEW_TABS = ("threshold", "pixels", "parameter", "outliers")

    def _connect_mask_panel(self) -> None:
        self.mask_tabs.currentChanged.connect(lambda _index: self._set_preview(None))
        self.btn_import_mask.clicked.connect(self._on_load_mask)
        self.btn_load_blemish.clicked.connect(self._on_load_blemish)
        for tab in self._PREVIEW_TABS:
            getattr(self, f"btn_preview_{tab}").clicked.connect(
                getattr(self, f"_on_preview_{tab}")
            )
            getattr(self, f"btn_apply_{tab}").clicked.connect(
                getattr(self, f"_on_apply_{tab}")
            )
            getattr(self, f"btn_discard_{tab}").clicked.connect(
                lambda _checked=False: self._set_preview(None)
            )
        self.combo_threshold_preset.currentIndexChanged.connect(
            self._on_threshold_preset
        )
        self.btn_pixels_load.clicked.connect(self._on_load_pixel_file)
        self.btn_add_parameter_row.clicked.connect(self._on_add_parameter_row)
        self.btn_remove_parameter_row.clicked.connect(self._on_remove_parameter_row)
        self.combo_outlier_target.currentTextChanged.connect(
            self._on_outlier_target_changed
        )
        self.btn_outlier_region.toggled.connect(self._on_outlier_region_toggled)
        # A preview shows the inputs it was made from: any edit drops it.
        for signal in (
            self.chk_threshold_low.toggled,
            self.chk_threshold_high.toggled,
            self.spin_threshold_low.valueChanged,
            self.spin_threshold_high.valueChanged,
            self.text_pixels.textChanged,
            self.chk_pixels_row_col.toggled,
            self.chk_pixels_one_based.toggled,
            self.combo_outlier_method.currentIndexChanged,
            self.spin_outlier_num.valueChanged,
            self.spin_outlier_cutoff.valueChanged,
        ):
            signal.connect(self._drop_preview)

    def _drop_preview(self, *_args: object) -> None:
        if self._preview is not None:
            self._set_preview(None)

    def _set_preview(self, value: tuple[PreviewTab, object] | None) -> None:
        """Make ``value`` the current preview (None: no preview) and show it."""
        had_preview = self._preview is not None
        self._preview = value
        self._sync_apply_buttons()
        if value is None:
            self.label_pixels_count.clear()
            self.plot_outliers.clear()
        if had_preview or value is not None:
            self._refresh_display()

    def _sync_apply_buttons(self) -> None:
        """Enable only the Apply button of the tab that owns the current preview."""
        for tab in self._PREVIEW_TABS:
            getattr(self, f"btn_apply_{tab}").setEnabled(
                self._preview is not None and self._preview[0] == tab
            )

    def has_pending_edits(self) -> bool:
        """True while a preview is current or drawn ROIs are not applied."""
        return self._preview is not None or (
            self.kernel is not None and bool(self.kernel.drawable_masks())
        )

    def _ask_pending_choice(
        self, action: str
    ) -> Literal["apply", "continue", "cancel"]:
        """Ask what to do with unapplied edits before ``action``.

        Headless runs (the ``closeEvent`` condition) never open the modal and
        answer ``"continue"``.
        """
        if (
            os.environ.get("XPCSVIEWER_TEST_MODE") == "1"
            or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
        ):
            return "continue"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Unapplied Mask Edits")
        box.setText(f"The mask has edits that are not applied yet.\n\nTo {action}:")
        apply_btn = box.addButton(
            "Apply and continue", QMessageBox.ButtonRole.AcceptRole
        )
        continue_btn = box.addButton(
            "Continue without applying", QMessageBox.ButtonRole.DestructiveRole
        )
        cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(apply_btn)
        box.setEscapeButton(cancel_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is apply_btn:
            return "apply"
        return "continue" if clicked is continue_btn else "cancel"

    def _apply_pending_edits(self) -> bool:
        """Apply what ``has_pending_edits`` counts, read from the same state."""
        applied = None
        if self._preview is not None:
            # The handler is named after the preview's tab, so a new tab needs no
            # entry here.
            applied = self._preview[0]
            if not getattr(self, f"_on_apply_{applied}")():
                return False
        if not self.kernel.drawable_masks() or self._on_apply_drawing():
            return True
        if applied is not None:  # the first apply stays in the history
            self.status_bar.showMessage(
                f"{self.status_bar.currentMessage()}. The {applied} edit was "
                "already applied; the action was cancelled."
            )
        return False

    def resolve_pending_edits(
        self, action: str, *, uses_partition: bool = False
    ) -> bool:
        """Ask about unapplied edits before ``action``; False means do not proceed."""
        if not self.has_pending_edits():
            return True
        choice = self._ask_pending_choice(action)
        if choice == "cancel":
            return False
        if choice == "apply":
            had_partition = self.kernel.new_partition is not None
            if not self._apply_pending_edits():
                return False
            if uses_partition and had_partition and self.kernel.new_partition is None:
                self.status_bar.showMessage(
                    "Mask changed: compute the partition again before exporting"
                )
                return False
        return True

    def pixel_list_active(self) -> bool:
        """True while the Pixel list tab is the one shown."""
        return self.mask_tabs.currentIndex() == _TAB_PIXELS

    def _ready_for_edit(self) -> bool:
        if self._raw_file_worker is not None:
            self.status_bar.showMessage("Wait for the raw file to finish loading")
            return False
        if (
            self.kernel is None
            or not self.kernel.is_ready()
            or self.kernel.mask_kernel is None
        ):
            self.status_bar.showMessage("Load data first before editing the mask")
            return False
        return True

    def _store_preview(
        self, tab: PreviewTab, what: str, evaluate: Callable[[], np.ndarray]
    ) -> bool:
        """Evaluate a layer and make it the preview; False (no preview) if refused."""
        assert self.kernel is not None and self.kernel.mask is not None
        try:
            combined = evaluate()
        except (ValueError, RuntimeError) as exc:
            self._set_preview(None)
            self.status_bar.showMessage(f"{what}: {exc}")
            return False
        if not combined.any():
            self._set_preview(None)
            self.status_bar.showMessage(
                f"{what}: this edit would exclude every pixel; nothing to apply"
            )
            return False
        newly = int(np.count_nonzero(self.kernel.mask & ~combined))
        self._ensure_mask_overlay_visible()
        self._set_preview((tab, combined))
        self.status_bar.showMessage(
            f"{what} preview: {newly} more pixel(s) excluded (red); "
            "Apply keeps it, Discard drops it"
        )
        return True

    def _apply_preview(self, tab: PreviewTab, what: str, target: str) -> bool:
        """Apply the current ``tab`` preview; True only once the mask changed state."""
        preview = self._preview
        if preview is None or preview[0] != tab or not self._ready_for_edit():
            return False
        kernel = self.kernel
        assert kernel is not None and kernel.mask_kernel is not None
        before = kernel.mask_kernel.revision
        if not self._apply_guarded(what, lambda: kernel.apply_layer(target)):
            return False
        if kernel.mask_kernel.revision != before:
            self.mark_unsaved()
        self._ensure_mask_overlay_visible()
        self._set_preview(None)
        self._refresh_partition_controls()
        self.status_bar.showMessage(f"Applied {what} to mask")
        logger.info(f"Applied {what} to mask")
        return True

    # Threshold

    def _on_threshold_preset(self, index: int) -> None:
        value = self.combo_threshold_preset.itemData(index)
        if value is None:
            return
        self.spin_threshold_high.setValue(float(value))
        self.chk_threshold_high.setChecked(True)
        previous = self.combo_threshold_preset.blockSignals(True)
        self.combo_threshold_preset.setCurrentIndex(0)
        self.combo_threshold_preset.blockSignals(previous)

    def _init_threshold_controls(self, image: NDArray) -> None:
        """Bounds off, values at the finite image extremes (range covers them)."""
        finite = image[np.isfinite(image)]
        low, high = (
            (float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0)
        )
        cast = image.dtype.type if image.dtype.kind == "f" else np.float64
        # room above and below the extremes, also where low - 1.0 == low (>= 2**53)
        margin = max(1.0, 4.0 * float(np.spacing(cast(max(abs(low), abs(high))))))
        fmax = float(np.finfo(np.float64).max)
        for check, spin, value, up in (
            (self.chk_threshold_low, self.spin_threshold_low, low, False),
            (self.chk_threshold_high, self.spin_threshold_high, high, True),
        ):
            check.setChecked(False)
            spin.setRange(
                max(-fmax, min(-THRESHOLD_LIMIT, low - margin)),
                min(fmax, max(THRESHOLD_LIMIT, high + margin)),
            )
            self._set_spin_beyond(spin, value, up, image.dtype)

    @staticmethod
    def _set_spin_beyond(
        spin: QtWidgets.QDoubleSpinBox, x: float, up: bool, dtype: np.dtype
    ) -> None:
        """Set ``spin`` to a value at or below ``x`` (``up`` False: the ``>= low``
        rule keeps ``x``), or strictly above it (``up`` True: ``< high`` keeps ``x``).

        The comparison narrows the spin value to a float image's dtype (float32 from
        the viewer),
        and the spinbox rounds to its decimals, so the test is made on the narrowed
        value and the value moves on until it holds.
        """
        cast = dtype.type if dtype.kind == "f" else np.float64
        step = 10.0 ** -spin.decimals()

        def holds(value: float) -> bool:
            return bool(cast(value) > cast(x) if up else cast(value) <= cast(x))

        spin.setValue(x)
        value = spin.value()
        for _ in range(8):
            if holds(value):
                return
            move = max(step, float(np.spacing(np.abs(cast(x)))))
            spin.setValue(value + move if up else value - move)
            if spin.value() == value:  # no finer step exists at this magnitude
                spin.setValue(float(np.nextafter(value, np.inf if up else -np.inf)))
            value = spin.value()

    def _on_preview_threshold(self) -> None:
        if not self._ready_for_edit():
            return
        kernel = self.kernel
        assert kernel is not None
        self._store_preview(
            "threshold",
            "Threshold",
            lambda: kernel.preview_layer(
                "mask_threshold",
                low=self.spin_threshold_low.value(),
                high=self.spin_threshold_high.value(),
                low_enable=self.chk_threshold_low.isChecked(),
                high_enable=self.chk_threshold_high.isChecked(),
            ),
        )

    def _on_apply_threshold(self) -> bool:
        kernel = self.kernel
        image = None if kernel is None else kernel.detector_image
        before = None if kernel is None or kernel.mask is None else kernel.mask.copy()
        applied = self._apply_preview("threshold", "threshold", "mask_threshold")
        if applied and image is not None and before is not None:
            # NaN fails every comparison, so an enabled bound excludes it; count the
            # non-finite pixels this Apply took from the valid ones.
            nonfinite = int(
                np.count_nonzero(~np.isfinite(image) & before & ~kernel.mask)
            )
            self.status_bar.showMessage(
                f"Applied threshold to mask; {nonfinite} non-finite pixel(s) excluded"
            )
        return applied

    # Pixel list

    def add_pixels(self, cols_rows: np.ndarray) -> None:
        """Append zero-based ``[[col, row], ...]`` pixels to the pixel list text.

        They are written in the order and base the two checkboxes select, so the
        text reads back as the same pixels.
        """
        pixels = np.asarray(cols_rows)
        if pixels.ndim != 2 or pixels.shape[1] != 2 or pixels.dtype.kind not in "iu":
            msg = f"cols_rows must be an integer array of shape (N, 2), got {pixels.shape}"
            raise ValueError(msg)
        offset = 1 if self.chk_pixels_one_based.isChecked() else 0
        row_col = self.chk_pixels_row_col.isChecked()
        lines = [
            f"{(row if row_col else col) + offset} {(col if row_col else row) + offset}"
            for col, row in pixels.tolist()
        ]
        if lines:
            self.text_pixels.appendPlainText("\n".join(lines))

    def _on_load_pixel_file(self) -> None:
        if self.kernel is None or self.kernel.shape is None:
            self.status_bar.showMessage("Load data first before loading a pixel list")
            return
        shape = self.kernel.shape
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Pixel List",
            str(Path.home()),
            "Pixel files (*.txt *.csv *.json);;All Files (*)",
        )
        if not path:
            return
        name = Path(path).name
        try:
            pixels = load_pixel_file(
                path,
                shape,
                row_col=self.chk_pixels_row_col.isChecked(),
                one_based=self.chk_pixels_one_based.isChecked(),
            )
        except PixelListError as exc:
            self.status_bar.showMessage(f"Pixel list {name}: {exc}")
            return
        if pixels.shape[1] == 0:
            self.status_bar.showMessage(f"Pixel list {name}: no pixels in the file")
            return
        # [rows, cols] -> [[col, row], ...]
        self.add_pixels(pixels.T[:, ::-1])
        self.status_bar.showMessage(
            f"Loaded {pixels.shape[1]} pixel(s) from {name}; Preview to check them"
        )

    def _on_preview_pixels(self) -> None:
        if not self._ready_for_edit():
            return
        kernel = self.kernel
        assert kernel is not None and kernel.shape is not None
        try:
            pixels = parse_pixel_text(
                self.text_pixels.toPlainText(),
                kernel.shape,
                row_col=self.chk_pixels_row_col.isChecked(),
                one_based=self.chk_pixels_one_based.isChecked(),
            )
        except PixelListError as exc:
            self._set_preview(None)
            self.status_bar.showMessage(f"Pixel list: {exc}")
            return
        if pixels.shape[1] == 0:
            self._set_preview(None)
            self.status_bar.showMessage("Pixel list: no pixels to preview")
            return
        if self._store_preview(
            "pixels",
            "Pixel list",
            lambda: kernel.preview_layer("mask_list", zero_loc=pixels),
        ):
            self.label_pixels_count.setText(f"{pixels.shape[1]} pixel(s)")

    def _on_apply_pixels(self) -> bool:
        applied = self._apply_preview("pixels", "pixel list", "mask_list")
        if applied:
            self.text_pixels.clear()
        return applied

    # Parameter

    def _on_add_parameter_row(self) -> None:
        kernel = self.kernel
        if kernel is None or kernel.qmap is None or kernel.qmap_unit is None:
            self.status_bar.showMessage("Generate the Q-map before adding a row")
            return
        maps = [
            name
            for name, values in kernel.qmap.items()
            if getattr(values, "shape", None) == kernel.shape
        ]
        table = self.table_parameter
        row = table.rowCount()
        table.insertRow(row)
        name_box = QComboBox()
        name_box.addItems(maps)
        logic_box = QComboBox()
        logic_box.addItems(["AND", "OR"])
        unit = QtWidgets.QTableWidgetItem()
        unit.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)  # read-only: from qmap_unit

        def show_unit(_index: int = 0) -> None:
            unit.setText((kernel.qmap_unit or {}).get(name_box.currentText(), ""))

        name_box.currentIndexChanged.connect(show_unit)
        name_box.currentIndexChanged.connect(self._drop_preview)
        logic_box.currentIndexChanged.connect(self._drop_preview)
        show_unit()
        table.setCellWidget(row, 0, name_box)
        table.setCellWidget(row, 1, logic_box)
        for column in (2, 3):  # a new row has begin == end == 0 until edited
            spin = QDoubleSpinBox()
            spin.setDecimals(6)
            spin.setRange(-THRESHOLD_LIMIT, THRESHOLD_LIMIT)
            spin.valueChanged.connect(self._drop_preview)
            table.setCellWidget(row, column, spin)
        table.setItem(row, 4, unit)
        self._drop_preview()

    def _on_remove_parameter_row(self) -> None:
        row = self.table_parameter.currentRow()
        if row >= 0:
            self.table_parameter.removeRow(row)
            self._drop_preview()

    def _parameter_constraints(self) -> list[tuple[str, str, str, float, float]]:
        """The table as constraints; ValueError names the first bad row."""
        assert self.kernel is not None and self.kernel.qmap is not None
        table = self.table_parameter
        if table.rowCount() == 0:
            raise ValueError("add a row first")
        constraints = []
        for row in range(table.rowCount()):
            name = cast(QComboBox, table.cellWidget(row, 0)).currentText()
            logic = cast(QComboBox, table.cellWidget(row, 1)).currentText()
            begin = cast(QDoubleSpinBox, table.cellWidget(row, 2)).value()
            end = cast(QDoubleSpinBox, table.cellWidget(row, 3)).value()
            unit = cast(QtWidgets.QTableWidgetItem, table.item(row, 4)).text()
            if not begin < end:
                raise ValueError(
                    f"row {row + 1}: begin must be less than end "
                    f"(begin={begin:g}, end={end:g})"
                )
            # Probe this row alone as AND: OR over an all-valid start excludes nothing.
            probe = MaskParameter(cast(tuple[int, int], self.kernel.shape))
            probe.evaluate(
                qmap=self.kernel.qmap,
                constraints=[(name, "AND", unit, begin, end)],
            )
            if probe.zero_loc is not None and probe.zero_loc.shape[1] == np.prod(
                probe.shape
            ):
                raise ValueError(
                    f"row {row + 1}: no pixel has {name} in [{begin:g}, {end:g}]"
                )
            constraints.append((name, logic, unit, begin, end))
        return constraints

    def _on_preview_parameter(self) -> None:
        if not self._ready_for_edit():
            return
        kernel = self.kernel
        assert kernel is not None
        if kernel.geometry_pending:
            self._set_preview(None)
            self.status_bar.showMessage(
                "Parameter: geometry edits are not applied; generate the Q-map first"
            )
            return
        if kernel.qmap is None:
            self._set_preview(None)
            self.status_bar.showMessage("Parameter: generate the Q-map first")
            return
        self._store_preview(
            "parameter",
            "Parameter",
            lambda: kernel.preview_layer(
                "mask_parameter", constraints=self._parameter_constraints()
            ),
        )

    def _on_apply_parameter(self) -> bool:
        return self._apply_preview("parameter", "parameter mask", "mask_parameter")

    # Outliers

    def _on_outlier_target_changed(self, target: str) -> None:
        boxes = target == "Boxes"
        self.label_outlier_num.setText("Box size (px)" if boxes else "Rings")
        self.btn_outlier_region.setEnabled(boxes)
        if not boxes:
            self.btn_outlier_region.setChecked(False)
        self.spin_outlier_num.setValue(OUTLIER_DEFAULT_NUM[target])
        self._drop_preview()

    def _on_outlier_region_toggled(self, checked: bool) -> None:
        """Show (checked) or remove the rectangle that limits the box grid."""
        self._drop_preview()
        if not checked:
            self.image_view.remove_item(_OUTLIER_REGION)
            return
        kernel = self.kernel
        if kernel is None or kernel.shape is None or not self._ready_for_edit():
            self.btn_outlier_region.setChecked(False)
            return
        rows, cols = kernel.shape
        item = self.image_view.imageItem
        # The middle half of the image, to be moved and resized.
        x0, y0 = pixel_centre(item, cols / 4, rows / 4)
        x1, y1 = pixel_centre(item, 3 * cols / 4, 3 * rows / 4)
        roi = pg.RectROI(
            (x0, y0),
            (x1 - x0, y1 - y0),
            pen=pg.mkPen("c", width=2, style=QtCore.Qt.PenStyle.DashLine),
        )
        roi.addScaleHandle([0, 0], [1, 1])
        roi.addScaleHandle([1, 1], [0, 0])
        # A preview shows the region it was made from: moving or resizing drops it.
        roi.sigRegionChangeFinished.connect(self._drop_preview)
        # Not a "roi_" label: it is no drawing and must not count as pending.
        self.image_view.add_item(roi, label=_OUTLIER_REGION)

    @staticmethod
    def _outlier_summary(report: OutlierReport) -> str:
        text = (
            f"examined {report.examined}, degenerate {report.degenerate}, "
            f"flagged {report.flagged}"
        )
        if report.degenerate:
            text += " (a degenerate region has no usable spread and flags nothing)"
        return text

    def _plot_outliers(self, report: OutlierReport, boxes: bool) -> None:
        plot = self.plot_outliers
        plot.clear()
        unit = (self.kernel.qmap_unit or {}).get("q", "") if self.kernel else ""
        plot.setLabel("bottom", "box rank" if boxes else f"q ({unit})")
        x, reference, threshold, maximum, _mean = report.curve
        if x.size:
            for y, name, color in (
                (reference, "reference", "b"),
                (threshold, "threshold", "g"),
                (maximum, "maximum", "r"),
            ):
                plot.plot(x, y, pen=color, name=name)

    def _on_preview_outliers(self) -> None:
        if not self._ready_for_edit():
            return
        kernel = self.kernel
        assert kernel is not None
        boxes = self.combo_outlier_target.currentText() == "Boxes"
        region = None
        if boxes and self.btn_outlier_region.isChecked():
            region = kernel.roi_region(_OUTLIER_REGION)
            if region is None or not region.any():
                self._set_preview(None)
                self.status_bar.showMessage(
                    "Outliers: the region covers no pixel; move it over the image"
                )
                return
        found: list[OutlierReport] = []

        def evaluate() -> np.ndarray:
            report = kernel.find_outliers(
                "boxes" if boxes else "rings",
                num=self.spin_outlier_num.value(),
                method="mad"
                if self.combo_outlier_method.currentText() == "MAD"
                else "percentile",
                cutoff=self.spin_outlier_cutoff.value(),
                region=region,
            )
            found.append(report)
            if report.flagged == 0:  # an empty layer is reported, never applied
                msg = f"{self._outlier_summary(report)}; nothing to apply"
                raise ValueError(msg)
            assert kernel.mask_kernel is not None
            combined = kernel.mask_kernel.combined_with("mask_outlier")
            if not combined.any():
                msg = f"{self._outlier_summary(report)}; this would exclude every pixel"
                raise ValueError(msg)
            return combined

        stored = self._store_preview("outliers", "Outliers", evaluate)
        if found:
            self._plot_outliers(found[0], boxes)
        if stored:
            self.status_bar.showMessage(
                f"Outliers preview: {self._outlier_summary(found[0])}; flagged pixels "
                "show red; Apply keeps them, Discard drops them"
            )

    def _on_apply_outliers(self) -> bool:
        applied = self._apply_preview("outliers", "outliers", "mask_outlier")
        if applied:
            self.btn_outlier_region.setChecked(False)  # removes the rectangle
        return applied
