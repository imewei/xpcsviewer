"""SimpleMask window for mask editing.

This module provides the main QMainWindow for SimpleMask integration
with XPCS Viewer. The mask panel's tab handlers are in ``mask_panel``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray

from xpcsviewer.backends._conversions import ensure_numpy
from xpcsviewer.fileIO.qmap_utils import Q_UNIT_DISPLAY

# Qt imports via compatibility layer
from xpcsviewer.gui.qt_compat import (
    QAction,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QtCore,
    QThreadPool,
    QToolBar,
    QtWidgets,
    QVBoxLayout,
    QWidget,
    Signal,
    Slot,
)
from xpcsviewer.simplemask.area_mask import EmptyMaskError
from xpcsviewer.simplemask.calibration import max_intensity_pixel
from xpcsviewer.simplemask.center_symmetry import find_center_symmetric
from xpcsviewer.simplemask.drawing_tools import (
    DRAWING_TOOLS,
    ERASER_TOOL,
    get_tool_color,
)
from xpcsviewer.simplemask.mask_io import (
    H5_EXTENSIONS,
    MaskFileError,
    list_mask_datasets,
    read_mask,
)
from xpcsviewer.simplemask.mask_panel import MaskPanelMixin, PreviewTab
from xpcsviewer.simplemask.partition_file import PartitionUnavailableError
from xpcsviewer.simplemask.partition_options import (
    ANGULAR_AXES,
    MODES,
    PartitionOptions,
    excluded_notes,
    least_multiple,
)
from xpcsviewer.simplemask.partition_report import (
    for_report,
    render_partition_report,
    report_format,
)
from xpcsviewer.simplemask.pyqtgraph_mod import ImageViewROI
from xpcsviewer.simplemask.raw_file_worker import (
    RawFileLoadResult,
    RawFileLoadWorker,
    RawFramePreviewResult,
    RawFramePreviewWorker,
)
from xpcsviewer.simplemask.reader import (
    RAW_SOURCES,
    RawSource,
    name_filter,
    source_for_filter,
)
from xpcsviewer.simplemask.reader.file_handler import classify_hdf
from xpcsviewer.simplemask.roi_geometry import pixel_centre, pixel_index_at
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel
from xpcsviewer.simplemask.ui.simplemask_ui import (
    setup_ui,
)
from xpcsviewer.simplemask.utils import PartitionValidationError
from xpcsviewer.utils.atomic_publish import (
    FileIdentity,
    check_destination,
    check_file_name,
    file_identity,
)
from xpcsviewer.utils.export_guard import ExportCollisionError, ExportGuard

if TYPE_CHECKING:
    from pyqtgraph.GraphicsScene.mouseEvents import MouseClickEvent

logger = logging.getLogger(__name__)


def _is_raw_file(filename: str, source: RawSource) -> bool:
    name = Path(filename).name.casefold()
    return name.endswith(source.suffixes) and not name.endswith("_metadata.hdf")


class _RawFileFilter(QtCore.QSortFilterProxyModel):
    def __init__(self, source: RawSource, parent: QtCore.QObject) -> None:
        super().__init__(parent)
        self._source = source

    def select_filter(self, text: str) -> None:
        """Show the files of the source behind the dialog's name filter."""
        self._source = source_for_filter(text)
        self.invalidate()

    def filterAcceptsRow(
        self, source_row: int, source_parent: QtCore.QModelIndex
    ) -> bool:
        model = self.sourceModel()
        if not isinstance(model, QtWidgets.QFileSystemModel):
            return False
        index = model.index(source_row, 0, source_parent)
        return model.isDir(index) or _is_raw_file(model.fileName(index), self._source)


class SimpleMaskWindow(MaskPanelMixin, QMainWindow):
    """Main window for SimpleMask mask editor.

    This window provides mask creation and editing tools integrated
    with XPCS Viewer. The Threshold, Pixel list, Parameter and Outliers tabs
    (preview and apply) are inherited from ``MaskPanelMixin``.

    Signals:
        mask_exported: Emitted with mask array when user clicks "Apply to Viewer"
        mask_applied: The same click, with the context the viewer needs to tell
            the user's edits from the file's own exclusions: (mask, seed mask the
            editor started from or None, path of the file the editor displays or
            None). Both are None for a raw file, whose detector gaps belong in
            every target. Emitted right after ``mask_exported``.
        qmap_exported: Emitted with partition dict when user exports Q-map
    """

    mask_exported = Signal(np.ndarray)
    mask_applied = Signal(np.ndarray, object, object)
    qmap_exported = Signal(dict)

    # UI Components (injected by setup_ui)
    status_bar: QStatusBar
    raw_notes_label: QLabel
    image_view: ImageViewROI
    info_label: QLabel
    tool_actions: dict[str, QAction]
    combo_draw_mode: QComboBox
    toolbar: QToolBar
    splitter: QSplitter
    left_panel: QWidget
    right_panel: QWidget
    right_layout: QVBoxLayout
    file_menu: QMenu
    raw_frame_display: QComboBox
    raw_frame_start: QSpinBox
    raw_frame_count: QSpinBox
    raw_frame_range_label: QLabel

    # Buttons (partition panel only - other controls are toolbar actions)
    btn_compute_partition: QPushButton
    btn_toggle_partition: QPushButton
    btn_export_partition: QPushButton
    btn_save_partition: QPushButton
    btn_save_report: QPushButton

    btn_find_beam_center: QPushButton
    btn_goto_max: QPushButton
    btn_swap_xy: QPushButton
    btn_apply_beamstop: QPushButton
    spin_beamstop_diameter: QDoubleSpinBox

    # SpinBoxes
    spin_alpha_i: QDoubleSpinBox
    spin_spec_x: QDoubleSpinBox
    spin_spec_y: QDoubleSpinBox
    spin_bcx: QDoubleSpinBox
    spin_bcy: QDoubleSpinBox
    spin_det_dist: QDoubleSpinBox
    spin_pix_dim: QDoubleSpinBox
    spin_energy: QDoubleSpinBox
    spin_swing_h: QDoubleSpinBox
    spin_swing_v: QDoubleSpinBox
    spin_dq_num: QSpinBox
    spin_sq_num: QSpinBox
    spin_dp_num: QSpinBox
    spin_sp_num: QSpinBox
    spin_phi_offset: QDoubleSpinBox
    spin_symmetry_fold: QSpinBox

    combo_partition_mode: QComboBox
    combo_axis0: QComboBox
    combo_axis1: QComboBox
    combo_partition_style: QComboBox
    check_per_group: QCheckBox

    # Actions
    action_eraser: QAction
    action_apply: QAction
    action_undo: QAction
    action_redo: QAction
    action_reset: QAction
    action_apply_viewer: QAction
    action_generate_qmap: QAction
    action_toggle_qmap: QAction
    action_toggle_mask: QAction
    action_show_center: QAction
    action_log_scale: QAction
    combo_colormap: QComboBox
    action_save_mask: QAction
    action_load_mask: QAction
    action_open_raw_file: QAction
    action_apply_to_viewer: QAction
    action_close: QAction

    def __init__(self, parent_viewer: Any = None, *, standalone: bool = False):
        """Initialize SimpleMask window.

        Args:
            parent_viewer: Reference to parent XPCS Viewer instance
            standalone: Run without a viewer: nothing can be sent back to one
        """
        super().__init__()
        self.parent_viewer = parent_viewer
        self._standalone = standalone
        self._start_directory: str | None = None
        self.kernel: SimpleMaskKernel | None = None
        # The one current preview as (tab, result); later set only by _set_preview.
        self._preview: tuple[PreviewTab, object] | None = None
        self._unsaved_changes = False
        self._detector_image: NDArray[np.float64] | None = None
        self._current_tool: str | None = None
        self._show_mask_overlay = False
        self._show_qmap_overlay = False
        self._show_partition_overlay = False
        self._last_save_path: str | None = None
        # Closing the window must not destroy a pool that is still reading frames.
        self.thread_pool = QThreadPool.globalInstance()
        self._raw_file_worker: RawFileLoadWorker | None = None
        self._raw_open_committing = False
        self._pending_viewer_load: (
            tuple[NDArray[np.float64] | None, dict[str, Any] | None] | None
        ) = None
        self._close_after_raw_open = False
        self._raw_source_path: str | None = None
        self._raw_source_is_result = False  # a result file, not a raw one
        self._raw_source_filter: str | None = None  # last accepted name filter
        self._raw_source_frame_count: int | None = None
        self._raw_input_paths: tuple[str, ...] = ()
        self._raw_input_ids: tuple[tuple[int, int], ...] = ()
        # False: the raw data comes from files that cannot all be listed (VDS,
        # unresolved links or external storage).
        self._raw_inputs_complete = True
        self._raw_preview_worker: RawFramePreviewWorker | None = None
        self._raw_preview_pending: tuple[str, int, int, int] | None = None
        self._raw_preview_request_id = 0
        self._raw_preview_image: np.ndarray | None = None
        self._raw_preview_timer = QtCore.QTimer(self)
        self._raw_preview_timer.setSingleShot(True)
        self._raw_preview_timer.setInterval(100)

        self.setWindowTitle("Mask Editor")

        # Set up the UI
        setup_ui(self)
        # the bar cuts a long message off; the tooltip shows all of it
        self.status_bar.messageChanged.connect(self.status_bar.setToolTip)
        self._sync_apply_buttons()
        self._geometry_fields = {
            "bcx": self.spin_bcx,
            "bcy": self.spin_bcy,
            "det_dist": self.spin_det_dist,
            "pix_dim": self.spin_pix_dim,
            "energy": self.spin_energy,
            "swing_angle_horizontal": self.spin_swing_h,
            "swing_angle_vertical": self.spin_swing_v,
        }
        self._reflection_fields = {
            "alpha_i_deg": self.spin_alpha_i,
            "specular_x": self.spin_spec_x,
            "specular_y": self.spin_spec_y,
        }
        self._ring_tool_tips = {
            button: button.toolTip()
            for button in (self.btn_find_beam_center, self.btn_goto_max)
        }
        self._committed_geometry: dict[str, float] = {}
        self._refresh_geometry_rows()
        if standalone:
            self.action_apply_viewer.setEnabled(False)
            self.action_apply_to_viewer.setEnabled(False)
        self._ring_fit_note = ""  # convergence text for the refinement dialog

        # Connect signals
        self._connect_signals()
        self._refresh_partition_controls()
        self._refresh_ring_tool_buttons()

    def _connect_signals(self) -> None:
        """Connect UI signals to handlers."""
        # Drawing tool actions (toolbar)
        for tool_key, action in self.tool_actions.items():
            action.triggered.connect(
                lambda checked, k=tool_key: self._on_tool_selected(k)
            )

        # Eraser action (toolbar)
        self.action_eraser.triggered.connect(lambda: self._on_eraser_selected())

        # Apply drawing action (toolbar)
        self.action_apply.triggered.connect(self._on_apply_drawing)

        # Mask actions (toolbar)
        self.action_undo.triggered.connect(lambda: self._on_mask_action("undo"))
        self.action_redo.triggered.connect(lambda: self._on_mask_action("redo"))
        self.action_reset.triggered.connect(lambda: self._on_mask_action("reset"))

        # Toggle mask overlay (toolbar)
        self.action_toggle_mask.triggered.connect(self._on_toggle_mask)

        # File menu actions
        self.action_save_mask.triggered.connect(self._on_save_mask)
        self.action_load_mask.triggered.connect(self._on_load_mask)
        self.action_open_raw_file.triggered.connect(self._on_open_raw_file)
        self.action_apply_to_viewer.triggered.connect(self.export_mask_to_viewer)
        self.action_close.triggered.connect(self.close)
        self.raw_frame_display.currentIndexChanged.connect(self._on_raw_display_changed)
        self.raw_frame_start.valueChanged.connect(self._queue_raw_preview)
        self.raw_frame_count.valueChanged.connect(self._queue_raw_preview)
        self._raw_preview_timer.timeout.connect(self._start_raw_preview)

        # Toolbar Apply to Viewer button
        self.action_apply_viewer.triggered.connect(self.export_mask_to_viewer)

        # Q-Map controls (toolbar)
        self.action_generate_qmap.triggered.connect(self._on_generate_qmap)
        self.action_toggle_qmap.triggered.connect(self._on_toggle_qmap)

        for spinbox in (self._geometry_fields | self._reflection_fields).values():
            spinbox.valueChanged.connect(self._on_geometry_changed)

        # Auto beam-center finder
        self.btn_find_beam_center.clicked.connect(self._on_find_beam_center)
        self.btn_goto_max.clicked.connect(self._on_goto_max)
        self.btn_swap_xy.clicked.connect(self._on_swap_xy)
        self.btn_apply_beamstop.clicked.connect(self._on_apply_beamstop)
        self.image_view.scene.sigMouseClicked.connect(self._on_scene_clicked)

        self._default_gradient = self.image_view.ui.histogram.gradient.saveState()
        self.combo_colormap.currentTextChanged.connect(self._on_colormap_changed)
        self.action_show_center.toggled.connect(self._draw_center_marker)
        self.action_log_scale.toggled.connect(lambda _on: self._refresh_display())

        self._connect_mask_panel()

        # Partition controls
        self.btn_compute_partition.clicked.connect(self._on_compute_partition)
        self.btn_toggle_partition.clicked.connect(self._on_toggle_partition)
        self.btn_export_partition.clicked.connect(self.export_partition_to_viewer)
        self.btn_save_partition.clicked.connect(self._on_save_partition)
        self.btn_save_report.clicked.connect(self._on_save_report)
        for spinbox in (
            self.spin_dq_num,
            self.spin_sq_num,
            self.spin_dp_num,
            self.spin_sp_num,
            self.spin_phi_offset,
            self.spin_symmetry_fold,
        ):
            spinbox.valueChanged.connect(self._on_partition_bins_changed)
        # Also without a kernel, where invalidation does nothing
        self.combo_partition_mode.currentTextChanged.connect(
            self._sync_partition_controls
        )
        for combo in (
            self.combo_partition_mode,
            self.combo_axis0,
            self.combo_axis1,
            self.combo_partition_style,
        ):
            combo.currentTextChanged.connect(self._on_partition_bins_changed)
        self.check_per_group.toggled.connect(self._on_partition_bins_changed)

    def _on_tool_selected(self, tool_key: str) -> None:
        """Handle drawing tool selection.

        Args:
            tool_key: Key of selected tool from DRAWING_TOOLS
        """
        if self._raw_file_worker is not None:
            return
        if self.kernel is None or not self.kernel.is_ready():
            self.status_bar.showMessage("Load data first before drawing")
            return

        tool = DRAWING_TOOLS.get(tool_key)
        if tool is None:
            return

        self._current_tool = tool_key
        mode = self.combo_draw_mode.currentData()
        color = get_tool_color(mode)

        # Add ROI to the view
        roi = self.kernel.add_drawing(
            sl_type=tool.tool_type,
            sl_mode=mode,
            color=color,
        )

        if roi is not None:
            self.status_bar.showMessage(
                f"Added {tool.name} - drag to position, click Apply when done"
            )
            logger.debug(f"Added {tool.name} ROI")

        # Sync button states
        self._sync_tool_buttons(tool_key)

    def _on_eraser_selected(self) -> None:
        """Handle eraser tool selection."""
        if self._raw_file_worker is not None:
            return
        if self.kernel is None or not self.kernel.is_ready():
            self.status_bar.showMessage("Load data first before drawing")
            return

        self._current_tool = "eraser"
        color = get_tool_color(ERASER_TOOL.default_mode)

        # Add inclusive ROI (eraser)
        roi = self.kernel.add_drawing(
            sl_type=ERASER_TOOL.tool_type,
            sl_mode=ERASER_TOOL.default_mode,
            color=color,
        )

        if roi is not None:
            self.status_bar.showMessage(
                "Added Eraser region - drag to position, click Apply to remove from mask"
            )
            logger.debug("Added Eraser ROI")

        # Sync button states
        self._sync_tool_buttons("eraser")

    def _sync_tool_buttons(self, selected_tool: str | None) -> None:
        """Synchronize toolbar action checked states.

        Args:
            selected_tool: Currently selected tool key, or None
        """
        # Uncheck all tool actions
        for action in self.tool_actions.values():
            action.setChecked(False)

        self.action_eraser.setChecked(False)

        # Check the selected tool
        if selected_tool == "eraser":
            self.action_eraser.setChecked(True)
        elif selected_tool in self.tool_actions:
            self.tool_actions[selected_tool].setChecked(True)

    def _apply_guarded(self, what: str, apply: Callable[[], object]) -> bool:
        """Run ``apply``; False if it was refused or reported failure.

        An ``EmptyMaskError`` (the edit would exclude every pixel) shows a
        status message. A result of exactly ``False`` fails silently: the loaders
        return it and the caller reports its own failure.
        """
        try:
            result = apply()
        except EmptyMaskError:
            self.status_bar.showMessage(
                f"{what}: this edit would exclude every pixel; nothing applied"
            )
            return False
        return result is not False

    def _on_apply_drawing(self) -> bool:
        """Apply all pending drawings to the mask.

        Returns:
            True only when the drawings were committed.
        """
        if self._raw_file_worker is not None:
            return False
        if self.kernel is None or not self.kernel.is_ready():
            self.status_bar.showMessage("No data loaded")
            return False

        # An empty Apply must not replace (and so wipe) the previous draw layer.
        drawn = self.kernel.drawable_masks()
        if not drawn:
            self.status_bar.showMessage("No drawings to apply")
            return False

        # The ROIs stay until the commit succeeds.
        if not self._apply_guarded(
            "Drawings", lambda: self.kernel.commit_drawing(drawn)
        ):
            return False
        self.kernel.clear_drawings()

        self.mark_unsaved()
        self._ensure_mask_overlay_visible()
        self._set_preview(None)
        self._refresh_mask_display()
        self.status_bar.showMessage("Applied drawings to mask")
        logger.info("Applied drawings to mask")
        return True

    def _on_mask_action(self, action: Literal["undo", "redo", "reset"]) -> None:
        """Handle undo/redo/reset mask action.

        Args:
            action: Action type
        """
        if self._raw_file_worker is not None:
            return
        if self.kernel is None:
            logger.debug(f"_on_mask_action({action}): No kernel loaded")
            return

        logger.debug(f"Mask action: {action}")
        self._set_preview(None)
        history = self.kernel.mask_kernel
        revision = None if history is None else history.revision
        self.kernel.mask_action(action)
        # not an array comparison: blemish sources and group labels are state too
        if history is not None and history.revision != revision:
            self.mark_unsaved()

        if action == "reset":
            if self.kernel.mask is not None and not self.kernel.mask.all():
                # The initial state is the file's own mask: keep showing it.
                self._ensure_mask_overlay_visible()
            else:
                # All-True initial state: nothing to visualize
                self._show_mask_overlay = False
                self.action_toggle_mask.setChecked(False)
                self.action_toggle_mask.setText("Show Mask")
            self._refresh_mask_display()
            self.status_bar.showMessage("Mask reset to initial state")
            logger.info("Mask reset to initial state")
        else:
            # Auto-enable overlay so undo/redo results are visible
            self._ensure_mask_overlay_visible()
            self._refresh_mask_display()
            # Check if mask is all-True (no masked pixels)
            if self.kernel.mask is not None and np.all(self.kernel.mask):
                self.status_bar.showMessage(
                    f"Mask {action} - no masked pixels (all pixels valid)"
                )
            else:
                self.status_bar.showMessage(f"Mask {action}")

    def _on_save_mask(self) -> None:
        """Handle save mask action with file dialog."""
        if self.kernel is None or self.kernel.mask is None:
            self.status_bar.showMessage("No mask to save")
            return
        if not self.resolve_pending_edits("save the mask"):
            return

        choice = self._choose_destination(
            "Save Mask",
            "mask.h5",
            suffixes=(".h5", ".hdf5", ".tif", ".tiff"),
            file_filter="Mask files (*.h5 *.hdf5 *.tif *.tiff);;All Files (*)",
            what="mask",
        )
        if choice is None:
            return
        path, identity = choice
        fmt = "tiff" if path.lower().endswith((".tif", ".tiff")) else "hdf5"
        try:
            self.kernel.save_mask(
                path,
                input_paths=self._protected_paths(),
                fmt=fmt,
                replace=identity is not None,
                confirmed_identity=identity,
                input_identities=self._raw_input_ids,
            )
        except (OSError, ExportCollisionError) as exc:
            self._report_failed_save("mask", path, exc)
            return

        self._last_save_path = path
        self.mark_saved()
        self.status_bar.showMessage(f"Mask saved to {Path(path).name}")
        logger.info(f"Saved mask to {path}")

    def _choose_destination(
        self,
        title: str,
        default_name: str,
        *,
        suffixes: tuple[str, ...] = (".h5", ".hdf5"),
        file_filter: str = "HDF5 Files (*.h5 *.hdf5);;All Files (*)",
        what: str = "partition",
    ) -> tuple[str, FileIdentity | None] | None:
        """Ask for an output file; ``None`` when cancelled, refused or declined.

        Returns the final path and the identity of the existing file the user
        agreed to replace (``None`` for a new name). A name that ends in none of
        ``suffixes`` gets the suffix of the selected filter (``suffixes[0]`` when none
        matches); ``what`` names the output in a refusal.
        """
        # A partition and a report are built from the loaded masks too: none may be
        # replaced. A saved mask may replace the mask file it was loaded from.
        from_masks = what in ("partition", "report")
        inputs = [
            *self._protected_paths(),
            *(self.kernel.mask_inputs if self.kernel and from_masks else ()),
        ]
        start = str(Path.home())
        # never start the dialog on a file this save would refuse
        for candidate in (self._last_save_path, str(Path.home() / default_name)):
            if not candidate:
                continue
            try:
                self._export_guard(inputs, masks=from_masks).claim(candidate)
            except (OSError, ExportCollisionError):
                continue
            start = candidate
            break
        file_path, selected = QFileDialog.getSaveFileName(
            self,
            title,
            start,
            file_filter,
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not file_path:
            return None
        # the suffix of the filter the user selected, else the first one
        default = next(
            (x for x in suffixes if f"*{x}" in selected.lower()), suffixes[0]
        )
        if what == "report":
            report_path = self._report_name(file_path, default)
            if report_path is None:
                return None
            file_path = report_path
            # Collected after the dialog, like the record: a load may have finished.
            inputs = [
                *self._protected_paths(),
                *(self.kernel.mask_inputs if self.kernel else ()),
            ]
        elif not file_path.lower().endswith(suffixes):
            file_path += default

        try:
            self._export_guard(inputs, masks=from_masks).claim(file_path)
            identity = file_identity(file_path)
        except (OSError, ExportCollisionError) as exc:
            self._report_failed_save(what, file_path, exc)
            return None

        if identity is not None and self._refuse_replacing_with_unlisted_inputs(
            what, file_path
        ):
            return None
        if identity is not None:
            reply = QMessageBox.question(
                self,
                "Overwrite File",
                f"{Path(file_path).name} already exists.\n\nReplace it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return None
        return file_path, identity

    def _report_name(self, file_path: str, default_suffix: str) -> str | None:
        """The report's final name, or ``None`` (after a warning) when refused.

        ``default_suffix`` goes only to an ordinary suffix-less name: a bare ``.pdf``
        or ``.png`` has no suffix to ``Path`` but is a missing stem, not a name to
        extend. The shared ``report_format`` rule then validates the final name.
        """
        try:
            # the spelling as chosen: "dir/." has the name "dir" and would become
            # "dir/..pdf"
            check_file_name(file_path)
        except ValueError as exc:
            QMessageBox.warning(self, "Report Not Saved", str(exc))
            return None
        name = Path(file_path).name
        if name.lower() not in (".pdf", ".png") and Path(name).suffix == "":
            file_path += default_suffix
        try:
            # the destination as it will be written: "scan" may be a directory
            # while "scan.pdf" is free
            check_destination(file_path)
            report_format(file_path)
        except ValueError as exc:
            QMessageBox.warning(self, "Report Not Saved", str(exc))
            return None
        return file_path

    def _on_save_partition(self) -> None:
        """Save the partition as a standalone Q-map file."""
        if self.kernel is None:
            return
        if not self.resolve_pending_edits("save the partition", uses_partition=True):
            return
        choice = self._choose_destination("Save Partition", "qmap.h5")
        if choice is None:
            return
        path, identity = choice
        try:
            self.kernel.save_partition(
                path,
                input_paths=self._protected_paths(),
                replace=identity is not None,
                input_identities=self._raw_input_ids,
                confirmed_identity=identity,
            )
        except PartitionUnavailableError as exc:
            QMessageBox.warning(self, "Partition Not Saved", str(exc))
            return
        except PartitionValidationError as exc:
            QMessageBox.warning(self, "Partition Not Saved", f"{path}: {exc}")
            return
        except (OSError, ExportCollisionError) as exc:
            self._report_failed_save("partition", path, exc)
            return
        except (RuntimeError, TypeError, ValueError) as exc:
            # h5py reports some write failures this way (see SimpleMaskKernel.save_mask).
            self._report_failed_save("partition", path, exc)
            return
        self.status_bar.showMessage(f"Partition saved to {Path(path).name}")
        logger.info(f"Saved partition to {path}")

    def _on_save_report(self) -> None:
        """Save a one-page PDF or PNG report of the partition."""
        if self.kernel is None:
            return
        if not self.resolve_pending_edits("save the report", uses_partition=True):
            return
        choice = self._choose_destination(
            "Save Report",
            "qmap_report.pdf",
            suffixes=(".pdf", ".png"),
            file_filter="PDF (*.pdf);;PNG (*.png);;All Files (*)",
            what="report",
        )
        if choice is None:
            return
        path, identity = choice
        kernel = self.kernel
        try:
            # The record and the protections are taken together, after the dialog,
            # so both describe the data current now (a raw load may have finished).
            record = for_report(kernel.build_partition_record())
            input_paths = [*self._protected_paths(), *kernel.mask_inputs]
            input_identities = [
                *self._partition_identities(),
                *kernel.blemish_input_ids,
            ]
            # A load that finished during the overwrite question may have left
            # inputs unlisted; a new destination cannot be one of them.
            if identity is not None and self._refuse_replacing_with_unlisted_inputs(
                "report", path
            ):
                return
            render_partition_report(
                record,
                path,
                image_registration="file",
                replace=identity is not None,
                confirmed_identity=identity,
                input_paths=input_paths,
                input_identities=input_identities,
            )
        except PartitionUnavailableError as exc:
            QMessageBox.warning(self, "Report Not Saved", str(exc))
            return
        except PartitionValidationError as exc:
            QMessageBox.warning(self, "Report Not Saved", f"{path}: {exc}")
            return
        except (
            OSError,
            ExportCollisionError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            # h5py and matplotlib report some failures as the last three.
            self._report_failed_save("report", path, exc)
            return
        self.status_bar.showMessage(f"Report saved to {Path(path).name}")
        logger.info(f"Saved report to {path}")

    def _refuse_replacing_with_unlisted_inputs(self, what: str, path: str) -> bool:
        """Refuse replacing an existing file when an input's files are unknown."""
        unlisted = []
        if not self._raw_inputs_complete:
            unlisted.append("raw input")
        kernel = self.kernel
        if (
            what in ("partition", "report")
            and kernel
            and not kernel.mask_inputs_complete
        ):
            unlisted.append("loaded mask")
        # a report draws the blemish, a saved mask carries it
        if what in ("mask", "report") and kernel and not kernel.blemish_inputs_complete:
            unlisted.append("loaded blemish")
        if not unlisted:
            return False
        self._report_failed_save(
            what,
            path,
            RuntimeError(
                f"The {' and the '.join(unlisted)} "
                f"{'has' if len(unlisted) == 1 else 'have'} source files that "
                "cannot all be determined (virtual datasets or unresolved links); "
                "choose a new file name instead of replacing an existing file."
            ),
        )
        return True

    def _export_guard(self, inputs: list[str], *, masks: bool = False) -> ExportGuard:
        """A guard over ``inputs`` and the inodes of the installed source and the raw
        loader's and the loaded blemish files (a rename); ``masks`` adds the loaded
        mask files' inodes (a partition or a report is built from them; a saved mask
        may replace the mask file it was loaded from, but not a blemish file)."""
        if not self.kernel:
            return ExportGuard(inputs)
        if masks:
            return ExportGuard(
                inputs, (*self._partition_identities(), *self.kernel.blemish_input_ids)
            )
        return ExportGuard(
            inputs,
            (
                *self.kernel.source_identities(),
                *self._raw_input_ids,
                *self.kernel.blemish_input_ids,
            ),
        )

    def _partition_identities(self) -> tuple[tuple[int, int], ...]:
        """Inodes a partition is built from: the image source, the raw loader's
        files and the loaded masks, whatever they were renamed to since."""
        kernel_ids = self.kernel.input_identities() if self.kernel else ()
        return (*kernel_ids, *self._raw_input_ids)

    def _protected_paths(self) -> list[str]:
        """Files the editor or the viewer has open: no export may write to them.

        ``metadata["source_file"]`` (the analysis file the editor was opened on)
        stays protected for as long as the editor displays its data, whether or
        not the viewer still holds that file; only loading other data clears it.
        """
        paths = [self._raw_source_path] if self._raw_source_path else []
        paths += self._raw_input_paths
        if self.kernel:
            paths += self.kernel.source_inputs()
            paths += self.kernel.blemish_inputs
        vk = getattr(self.parent_viewer, "vk", None)
        if vk is not None:
            paths += [os.path.join(vk.path, name) for name in vk.target.copy()]
            paths += list(vk.cache)
        return paths

    def _report_failed_save(self, what: str, destination: str, exc: Exception) -> None:
        """Say which destination failed; the edits stay unsaved."""
        reason = getattr(exc, "strerror", None) or str(exc)
        logger.error(f"Failed to save {what} to {destination}: {exc}")
        self.status_bar.showMessage(f"Could not save {what} to {destination}: {reason}")

    def _on_load_mask(self) -> None:
        """Import a mask file (File > Load Mask and the Files tab)."""
        self._pick_and_import("Load Mask", blemish=False)

    def _on_load_blemish(self) -> None:
        """Import a blemish file; its source is recorded with the layer."""
        self._pick_and_import("Load Blemish", blemish=True)

    def _pick_and_import(self, title: str, *, blemish: bool) -> None:
        if self._raw_file_worker is not None:
            return
        if self.kernel is None or not self.kernel.is_ready():
            self.status_bar.showMessage("Load data first before loading a mask")
            return

        # Start from last save location or home
        start_path = self._last_save_path or str(Path.home())

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            title,
            start_path,
            "Mask files (*.h5 *.hdf5 *.hdf *.tif *.tiff);;All Files (*)",
        )

        if not file_path:
            return

        if self._raw_file_worker is not None:
            return  # type: ignore[unreachable]  # file dialog runs a nested event loop

        self._import_mask_file(file_path, blemish=blemish)

    def _choose_dataset(self, paths: list[str]) -> str | None:
        """Ask which HDF5 dataset to read; None when cancelled."""
        item, accepted = QtWidgets.QInputDialog.getItem(
            self, "Choose Mask Dataset", "Dataset:", paths, 0, False
        )
        return item if accepted else None

    def _import_failure_reason(self) -> str:
        """Why the last ``load_mask``/``load_blemish`` returned False."""
        reason = self.kernel.last_load_error if self.kernel is not None else None
        return reason or "unknown error, see the log"

    def _unusable_file_reason(self, path: str) -> str:
        """Why an HDF5 file with no usable dataset cannot be imported (re-read)."""
        assert self.kernel is not None and self.kernel.shape is not None
        try:
            read_mask(path, self.kernel.shape)
        except Exception as exc:  # a Qt slot must not raise while reporting
            return str(exc)
        return "unknown error, see the log"

    def _import_mask_file(self, path: str, *, blemish: bool) -> bool:
        """Apply a mask or blemish file in one step; False changes nothing.

        An HDF5 file with one usable dataset loads at once, with several it asks
        through ``_choose_dataset``; a TIFF has no dataset.
        """
        kernel = self.kernel
        if kernel is None or kernel.shape is None or kernel.mask_kernel is None:
            self.status_bar.showMessage("Load data first before loading a mask")
            return False
        name = Path(path).name
        extension = os.path.splitext(path)[1].lower()
        dataset: str | None = None
        auto_picked = False
        if extension in H5_EXTENSIONS:
            try:
                candidates = list_mask_datasets(path, kernel.shape)
            except MaskFileError as exc:
                return self._report_import_failure(name, str(exc))
            if not candidates:
                return self._report_import_failure(
                    name, self._unusable_file_reason(path)
                )
            auto_picked = len(candidates) == 1
            # new data replaces kernel.mask_kernel, not the outer kernel
            mask_kernel = kernel.mask_kernel
            dataset = candidates[0] if auto_picked else self._choose_dataset(candidates)
            if dataset is None:
                self.status_bar.showMessage(f"Import of {name} cancelled")
                return False
            # the chooser is modal: data may have been replaced meanwhile
            if (
                self._raw_file_worker is not None
                or self.kernel is not kernel
                or kernel.mask_kernel is not mask_kernel
            ):
                self.status_bar.showMessage(
                    f"Import of {name} abandoned: the data changed while you chose"
                )
                return False

        before = kernel.mask_kernel.revision
        if blemish:
            source = f"{name}:{dataset}" if dataset is not None else name
            applied = self._apply_guarded(
                "Blemish import",
                lambda: kernel.load_blemish(path, dataset, source=source),
            )
        else:
            applied = self._apply_guarded(
                "Mask import", lambda: kernel.load_mask(path, dataset)
            )
        if not applied:
            return self._report_import_failure(name, self._import_failure_reason())

        self._set_preview(None)
        if kernel.mask_kernel.revision != before:
            self.mark_unsaved()
        if not blemish:
            self._last_save_path = path
        self._ensure_mask_overlay_visible()
        self._refresh_mask_display()
        what = "blemish" if blemish else "mask"
        note = (
            ", transposed to match the detector" if kernel.last_load_transposed else ""
        )
        # a dataset the user did not choose is named, so a wrong pick shows
        shown = f"{name}:{dataset}" if auto_picked else name
        self.status_bar.showMessage(f"Loaded {what} from {shown}{note}")
        logger.info(f"Loaded {what} from {path}")
        return True

    def _report_import_failure(self, name: str, reason: str) -> bool:
        """Name the file and the reason; always returns False."""
        self.status_bar.showMessage(f"Failed to load mask from {name}: {reason}")
        logger.warning(f"Failed to load mask from {name}: {reason}")
        return False

    def set_start_directory(self, path: str) -> None:
        """Start the Open Raw File dialog in ``path`` until a file is chosen."""
        self._start_directory = path

    def _on_open_raw_file(self) -> None:
        """Choose a detector file and its averaging range."""
        if not self._can_start_raw_open():
            return

        last_path = self._raw_source_path or self._last_save_path
        start_path = (
            Path(last_path).parent
            if last_path
            else Path(self._start_directory or Path.home())
        )
        dialog = QFileDialog(self, "Open Raw File", str(start_path))
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        filters = [name_filter(source) for source in RAW_SOURCES]
        dialog.setNameFilters(filters)
        current = filters[0]
        remembered = self._raw_source_filter
        if remembered is not None and remembered in filters:
            current = remembered
            dialog.selectNameFilter(current)
        proxy = _RawFileFilter(source_for_filter(current), dialog)
        dialog.filterSelected.connect(proxy.select_filter)
        dialog.setProxyModel(proxy)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        name = dialog.selectedNameFilter()
        selected = dialog.selectedFiles()
        dialog.deleteLater()
        if not accepted or not selected:
            return
        source = source_for_filter(name)
        if not self._validate_raw_path(selected[0], source.beamline):
            return
        self._raw_source_filter = name

        if classify_hdf(selected[0]) == "result":  # a stored mean: no frames to pick
            self.load_from_raw_file(selected[0], source.beamline)
            return
        frame_range = self._choose_raw_frame_range()
        if frame_range is not None:
            begin_idx, num_frames = frame_range
            self.load_from_raw_file(
                selected[0],
                source.beamline,
                begin_idx=begin_idx,
                num_frames=num_frames,
            )

    def _validate_raw_path(self, file_path: str, beamline: str) -> bool:
        sources = [s for s in RAW_SOURCES if s.beamline == beamline]
        if any(_is_raw_file(file_path, s) for s in sources):
            return True
        problem = (
            f"select a detector file ({Path(file_path).name})"
            if sources
            else f"unsupported beamline: {beamline}"
        )
        self.status_bar.showMessage(f"Failed to load raw file: {problem}", 8000)
        return False

    def _choose_raw_frame_range(self) -> tuple[int, int] | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Average Detector Frames")
        form = QFormLayout(dialog)
        mode = QComboBox(dialog)
        for label, count in (
            ("Representative sample", -1),
            ("All frames", 0),
            ("Custom", None),
        ):
            mode.addItem(label, count)
        start = QSpinBox(dialog)
        count = QSpinBox(dialog)
        for control in (start, count):
            control.setRange(0, 2_147_483_647)
            control.setEnabled(False)
        count.setValue(1)

        def set_custom_enabled() -> None:
            custom = mode.currentData() is None
            start.setEnabled(custom)
            count.setEnabled(custom)

        mode.currentIndexChanged.connect(set_custom_enabled)
        form.addRow("Frames", mode)
        form.addRow("Start frame (zero-based)", start)
        form.addRow("Frame count (0 for remaining)", count)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            parent=dialog,
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        preset_count = mode.currentData()
        frame_range = (
            (start.value(), count.value())
            if preset_count is None
            else (0, preset_count)
        )
        dialog.deleteLater()
        return frame_range if accepted else None

    def load_from_raw_file(
        self, file_path: str, beamline: str, *, begin_idx: int = 0, num_frames: int = -1
    ) -> None:
        """Read a candidate raw detector image on the thread pool."""
        if not self._can_start_raw_open() or not self._validate_raw_path(
            file_path, beamline
        ):
            return

        if self.has_unsaved_changes():
            reply = QMessageBox.question(
                self,
                "Unsaved Changes",
                "You have unsaved mask changes. Replace this image and discard its mask?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if (
                reply != QMessageBox.StandardButton.Yes
                or not self._can_start_raw_open()
            ):
                return

        worker = RawFileLoadWorker(
            file_path, beamline, uuid4().hex, begin_idx=begin_idx, num_frames=num_frames
        )
        self._raw_file_worker = worker
        self._set_raw_open_busy(True)
        if not self._owns_raw_open(worker.worker_id):
            return
        self.status_bar.showMessage(f"Loading {Path(file_path).name}...")
        worker.signals.finished.connect(self._on_raw_file_loaded)
        worker.signals.error.connect(self._on_raw_file_error)
        worker.signals.cancelled.connect(self._on_raw_file_cancelled)
        if self._owns_raw_open(worker.worker_id):
            self.thread_pool.start(worker)

    def _can_start_raw_open(self) -> bool:
        return (
            not self._raw_open_committing
            and self._raw_file_worker is None
            and self.action_open_raw_file.isEnabled()
        )

    def _set_raw_open_busy(self, busy: bool) -> None:
        worker = self._raw_file_worker
        self._refresh_ring_tool_buttons()
        for control in (
            self.action_load_mask,
            self.action_undo,
            self.action_redo,
            self.action_reset,
            self.action_eraser,
            self.action_apply,
            *self.tool_actions.values(),
            self.image_view,
            self.btn_swap_xy,
            self.btn_apply_beamstop,
            # Enabling Open can synchronously start a new request.
            self.action_open_raw_file,
        ):
            if self._raw_file_worker is not worker:
                return
            control.setEnabled(not busy)
        if not busy:
            self._on_geometry_changed()

    def _owns_raw_open(self, request_id: str) -> bool:
        worker = self._raw_file_worker
        return worker is not None and worker.worker_id == request_id

    def _release_raw_open(self, request_id: str) -> bool:
        if not self._owns_raw_open(request_id):
            return False
        self._raw_file_worker = None
        self._set_raw_open_busy(False)
        return True

    def _cancel_raw_open(self) -> None:
        worker = self._raw_file_worker
        if worker is not None and self._release_raw_open(worker.worker_id):
            worker.cancel()

    @Slot(object)
    def _on_raw_file_loaded(self, result: RawFileLoadResult) -> None:
        """Handle a completed RawFileLoadWorker result on the GUI thread."""
        request_id = result["request_id"]
        if self._raw_open_committing or not self._owns_raw_open(request_id):
            return
        self._raw_open_committing = True
        try:
            metadata = {
                **result["metadata"],
                "geometry_is_placeholder": result["metadata_is_placeholder"],
                "source_file": result["source_path"],
            }
            if result["frame_range"] is not None:
                begin, end = result["frame_range"]
                metadata["source_frames"] = {
                    "begin": begin,
                    "end": end,
                    "total": result["frame_count"],
                }
            if result["frame_note"]:
                metadata["source_frame_note"] = result["frame_note"]
            try:
                self._install_detector_image(
                    result["scattering"],
                    metadata,
                    qmap_result=result["qmap_result"],
                )
            finally:
                released = self._release_raw_open(request_id)
            if not released or self._pending_viewer_load is not None:
                return
            self._set_raw_source(
                result["source_path"],
                result["frame_count"],
                input_paths=result["input_paths"],
                inputs_complete=result["inputs_complete"],
                input_ids=result["input_ids"],
                is_result=result["geometry_group"] is not None,
                notes=result.get("notes", []),
            )
            # blocked: the loader's default must not queue a preview by itself
            with QtCore.QSignalBlocker(self.raw_frame_count):
                default = result.get("default_frame_average", 1)
                self.raw_frame_count.setValue(
                    max(1, min(default, result["frame_count"] or 1))
                )
            notes = result.get("notes", [])
            if result["geometry_group"] is not None:  # a result file
                self._restore_result_partition(result)
            elif result["metadata_is_placeholder"]:
                text = (
                    "Loaded with placeholder geometry: no metadata could be "
                    "read; edit the geometry fields by hand."
                )
                self.status_bar.showMessage(
                    "; ".join([text, *notes]), 0 if notes else 8000
                )
            else:
                warning = self._geometry_warning()
                parts = ["Raw file loaded", *notes, warning]
                self.status_bar.showMessage(
                    "; ".join(filter(None, parts)),
                    0 if warning or notes else 3000,  # both stay up
                )
        finally:
            self._raw_open_committing = False
            pending = self._pending_viewer_load
            self._pending_viewer_load = None
            close_after_install = self._close_after_raw_open
            self._close_after_raw_open = False
            if pending is not None:
                self.load_from_viewer(*pending)
            if close_after_install:
                self.close()

    def _restore_result_partition(self, result: RawFileLoadResult) -> None:
        """Restore a result file's partition and say what was, or was not, loaded."""
        assert self.kernel is not None
        status, problem = result["partition_status"], result["partition_problem"]
        record = result["saved_partition"]
        if status == "complete" and record is not None:
            try:
                self.kernel.restore_partition(record)
            except ValueError as exc:
                status, problem = "invalid", str(exc)
        if status == "complete":
            text = "Loaded; saved partition restored"
            self._refresh_partition_controls()
            if not self._show_partition_overlay:
                self._on_toggle_partition()
        elif status == "invalid":
            logger.warning(f"Partition not restored: {problem}")
            text = f"Loaded; partition not restored: {problem}"
            if "mask" not in result["metadata"]:
                text += " (no file mask applied)"
        else:
            text = "Loaded; file has no saved partition"
        swing = "/".join(
            f"{self.kernel.metadata.get(f'swing_angle_{axis}') or 0.0:g}"
            for axis in ("horizontal", "vertical")
        )
        notes = [
            f"{text} (geometry from {result['geometry_group']}, swing {swing} deg)",
            self._geometry_warning(),
        ]
        message = ". ".join(filter(None, notes))
        read_notes = result.get("notes", [])
        self.status_bar.showMessage(
            "; ".join([message, *read_notes]), 0 if read_notes else 8000
        )

    @Slot(str, str, str, int)
    def _on_raw_file_error(
        self, worker_id: str, error_msg: str, tb_str: str, retry_count: int
    ) -> None:
        """Handle a failed RawFileLoadWorker on the GUI thread."""
        if not self._owns_raw_open(worker_id):
            return
        logger.error(f"Raw file load failed: {error_msg}\n{tb_str}")
        self.status_bar.showMessage(f"Failed to load raw file: {error_msg}", 8000)
        self._release_raw_open(worker_id)

    @Slot(str, str)
    def _on_raw_file_cancelled(self, worker_id: str, message: str) -> None:
        if self._owns_raw_open(worker_id):
            self.status_bar.showMessage(f"Raw file load cancelled: {message}", 3000)
            self._release_raw_open(worker_id)

    def _set_raw_source(
        self,
        path: str | None,
        frame_count: int | None,
        input_paths: tuple[str, ...] = (),
        inputs_complete: bool = True,
        input_ids: tuple[tuple[int, int], ...] = (),
        is_result: bool = False,
        notes: Sequence[str] = (),
    ) -> None:
        self._invalidate_raw_preview()
        self.raw_notes_label.setText(f"Reader notes: {len(notes)}")
        self.raw_notes_label.setToolTip("; ".join(notes))
        self.raw_notes_label.setVisible(bool(notes))
        self._raw_source_path = path
        self._raw_source_is_result = is_result
        self._raw_input_paths = tuple(input_paths)
        self._raw_input_ids = tuple(input_ids)
        self._raw_inputs_complete = inputs_complete
        self._raw_source_frame_count = frame_count
        with (
            QtCore.QSignalBlocker(self.raw_frame_display),
            QtCore.QSignalBlocker(self.raw_frame_start),
            QtCore.QSignalBlocker(self.raw_frame_count),
        ):
            self.raw_frame_display.setCurrentIndex(0)
            self.raw_frame_display.setEnabled(frame_count is not None)
            self.raw_frame_start.setMaximum(min((frame_count or 1) - 1, 2_147_483_647))
            self.raw_frame_start.setValue(0)
            self.raw_frame_count.setValue(1)
            self.raw_frame_start.setEnabled(False)
            self.raw_frame_count.setEnabled(False)

    def _invalidate_raw_preview(self) -> None:
        self._raw_preview_request_id += 1
        self._raw_preview_timer.stop()
        self._raw_preview_pending = None
        self._raw_preview_image = None
        self.raw_frame_range_label.clear()
        if self._raw_preview_worker is not None:
            self._raw_preview_worker.cancel()

    @Slot()
    def _on_raw_display_changed(self) -> None:
        raw = self.raw_frame_display.currentData() is not None
        self.raw_frame_start.setEnabled(raw)
        self.raw_frame_count.setEnabled(raw)
        if not raw:
            self._invalidate_raw_preview()
        elif (
            self._raw_preview_image is None
            and self._raw_preview_pending is None
            and not self._is_current_raw_preview(self._raw_preview_worker)
        ):
            self._queue_raw_preview()
        self._refresh_display()

    @Slot()
    def _queue_raw_preview(self) -> None:
        path = self._raw_source_path
        if (
            path is None
            or self.raw_frame_display.currentData() is None
            or self._raw_open_committing
        ):
            return
        self._raw_preview_request_id += 1
        self._raw_preview_pending = (
            path,
            self.raw_frame_start.value(),
            self.raw_frame_count.value(),
            self._raw_preview_request_id,
        )
        self._raw_preview_timer.start()
        if self._raw_preview_worker is not None:
            self._raw_preview_worker.cancel()

    @Slot()
    def _start_raw_preview(self) -> None:
        if (
            self._raw_preview_worker is not None
            or self._raw_preview_pending is None
            or self._raw_preview_timer.isActive()
            or self._raw_open_committing
        ):
            return
        worker = RawFramePreviewWorker(*self._raw_preview_pending)
        self._raw_preview_pending = None
        self._raw_preview_worker = worker
        worker.signals.finished.connect(self._on_raw_preview_loaded)
        worker.signals.error.connect(self._on_raw_preview_error)
        worker.signals.cancelled.connect(self._on_raw_preview_cancelled)
        self.thread_pool.start(worker)

    def _is_current_raw_preview(self, worker: RawFramePreviewWorker | None) -> bool:
        return (
            worker is not None
            and worker.source_path == self._raw_source_path
            and worker.request_id == self._raw_preview_request_id
            and self.raw_frame_display.currentData() is not None
            and not self._raw_open_committing
        )

    @Slot(object)
    def _on_raw_preview_loaded(self, result: RawFramePreviewResult) -> None:
        worker = self._raw_preview_worker
        if (
            worker is None
            or result["source_path"] != worker.source_path
            or result["request_id"] != worker.request_id
        ):
            return
        self._raw_preview_worker = None
        if self._is_current_raw_preview(worker) and self._detector_image is not None:
            image = result["image"]
            if image.shape == self._detector_image.shape:
                begin, last = result["begin_idx"], result["end_idx"] - 1
                self._raw_preview_image = image
                self.raw_frame_range_label.setText(
                    f"Frame {begin}" if begin == last else f"Frames {begin} to {last}"
                )
                self._refresh_display()
            elif self._raw_file_worker is None:
                self.status_bar.showMessage(
                    "Failed to preview frames: detector dimensions changed", 8000
                )
        self._start_raw_preview()

    @Slot(str, str, str, int)
    def _on_raw_preview_error(
        self, worker_id: str, error_msg: str, tb_str: str, retry_count: int
    ) -> None:
        worker = self._raw_preview_worker
        if worker is None or worker.worker_id != worker_id:
            return
        self._raw_preview_worker = None
        if self._is_current_raw_preview(worker) and self._raw_file_worker is None:
            self.status_bar.showMessage(f"Failed to preview frames: {error_msg}", 8000)
        self._start_raw_preview()

    @Slot(str, str)
    def _on_raw_preview_cancelled(self, worker_id: str, message: str) -> None:
        worker = self._raw_preview_worker
        if worker is not None and worker.worker_id == worker_id:
            self._raw_preview_worker = None
            self._start_raw_preview()

    def _ensure_mask_overlay_visible(self) -> None:
        """Enable mask overlay and sync all toggle states.

        Called after mask-modifying operations (apply, undo, redo) so
        users can immediately see the result of their action.
        """
        if not self._show_mask_overlay:
            self._show_mask_overlay = True
            self._show_qmap_overlay = False
            self._show_partition_overlay = False
            self.action_toggle_mask.setChecked(True)
            self.action_toggle_mask.setText("Hide Mask")
            self.action_toggle_qmap.setChecked(False)
            self.action_toggle_qmap.setText("Show Q-Map")
            self.btn_toggle_partition.setChecked(False)
            self.btn_toggle_partition.setText("Show Partition")

    def _on_toggle_mask(self) -> None:
        """Toggle mask overlay visibility."""
        self._show_mask_overlay = not self._show_mask_overlay
        if self._show_mask_overlay:
            self._show_qmap_overlay = False  # Can only show one overlay at a time

        # Sync action states
        self.action_toggle_mask.setChecked(self._show_mask_overlay)
        self.action_toggle_qmap.setChecked(False)

        # Update action text
        text = "Hide Mask" if self._show_mask_overlay else "Show Mask"
        self.action_toggle_mask.setText(text)
        self.action_toggle_qmap.setText("Show Q-Map")

        self._refresh_display()

    def _on_toggle_qmap(self) -> None:
        """Toggle Q-map overlay visibility."""
        if self.kernel is None or self.kernel.qmap is None:
            self.status_bar.showMessage("Generate Q-map first")
            return

        self._show_qmap_overlay = not self._show_qmap_overlay
        if self._show_qmap_overlay:
            self._show_mask_overlay = False  # Can only show one overlay at a time

        # Sync action states
        self.action_toggle_qmap.setChecked(self._show_qmap_overlay)
        self.action_toggle_mask.setChecked(False)

        # Update action text
        text = "Hide Q-Map" if self._show_qmap_overlay else "Show Q-Map"
        self.action_toggle_qmap.setText(text)
        self.action_toggle_mask.setText("Show Mask")

        self._refresh_display()

    def _on_generate_qmap(self) -> None:
        """Generate Q-map from current geometry parameters."""
        if self.kernel is None or not self.kernel.is_ready():
            self.status_bar.showMessage("Load data first")
            return

        # A refused field still shows an older value: send it only once edited.
        fields = self._active_geometry_fields()
        refused = self._unshowable_geometry()
        new_metadata = {
            key: field.value()
            for key, field in fields.items()
            if (self.kernel.qmap is None and key not in refused)
            or field.value() != self._committed_geometry[key]
        }
        # Pressing Generate accepts the shown value of every assumed field.
        for key in self.kernel.assumed_geometry():
            new_metadata[key] = fields[key].value()

        shown_center = self.kernel.display_center()
        try:
            self.kernel.update_parameters(new_metadata)
        except ValueError as e:
            # Handle missing/invalid parameters
            logger.warning(f"Q-map generation failed: {e}")
            self.status_bar.showMessage("Q-map failed: check geometry values")
            QMessageBox.warning(
                self,
                "Q-Map Generation Failed",
                f"Failed to generate Q-map:\n\n{e}",
            )
            return

        self._set_preview(None)  # a geometry commit
        self._update_geometry_spinboxes()
        self._refresh_axis_combos()
        moved = shown_center != self.kernel.display_center()
        qmap = self.kernel.qmap
        # Initialize mask_kernel if this is the first successful Q-map computation
        # (happens when initial load failed due to missing geometry)
        if (
            self.kernel.mask_kernel is None
            and self.kernel.detector_image is not None
            and self.kernel.shape is not None
        ):
            from xpcsviewer.simplemask.area_mask import MaskAssemble

            self.kernel.mask_kernel = MaskAssemble(
                self.kernel.shape, self.kernel.detector_image
            )
            if self.kernel.qmap is not None:
                self.kernel.mask_kernel.update_qmap(self.kernel.qmap)
            logger.info("Initialized mask kernel after successful Q-map generation")

        if qmap is not None and "q" in qmap:
            q_min = np.nanmin(qmap["q"])
            q_max = np.nanmax(qmap["q"])
            self.status_bar.showMessage(
                f"Q-map generated: {q_min:.4f} - {q_max:.4f} {Q_UNIT_DISPLAY}"
            )
            logger.info(
                f"Generated Q-map: q range [{q_min:.4f}, {q_max:.4f}] {Q_UNIT_DISPLAY}"
            )

            # Update info label to show successful state
            if self._detector_image is not None:
                shape = self._detector_image.shape
                bcx, bcy = self.kernel.get_center()
                self.info_label.setText(
                    f"Image: {shape[1]} x {shape[0]} pixels\n"
                    f"Beam center: ({bcx:.1f}, {bcy:.1f})"
                )
        else:
            self.status_bar.showMessage("Q-map generation failed")
        # Both are drawn from the geometry just committed. The plain image is not,
        # and redrawing it would reset its levels.
        if self._show_qmap_overlay:
            self._render_display()
        self._draw_center_marker()
        if moved:
            self._note_beamstop_left_behind()

    def _on_geometry_changed(self) -> None:
        """Track unapplied edits against the last displayed geometry values."""
        self._refresh_ring_tool_buttons()
        if self.kernel is None or not self.kernel.is_ready():
            return

        pending = self._has_pending_edits()
        self.kernel.set_geometry_pending(pending)
        self.btn_compute_partition.setEnabled(not pending)
        self._refresh_partition_controls()

    def _has_pending_edits(self) -> bool:
        """Whether a field differs from the value it last displayed."""
        return any(
            key in self._committed_geometry
            and field.value() != self._committed_geometry[key]
            for key, field in self._active_geometry_fields().items()
        )

    def _is_reflection(self) -> bool:
        return (
            self.kernel is not None
            and self.kernel.metadata.get("stype") == "Reflection"
        )

    def _active_geometry_fields(self) -> dict[str, QDoubleSpinBox]:
        """The geometry fields the loaded scattering type reads."""
        if not self._is_reflection():
            return self._geometry_fields
        # the reflection engine reads no swing angle
        shared = {
            key: field
            for key, field in self._geometry_fields.items()
            if not key.startswith("swing_angle_")
        }
        return shared | self._reflection_fields

    def _refresh_geometry_rows(self) -> None:
        """Show the form rows of the active geometry fields only."""
        active = self._active_geometry_fields()
        layout = cast(QFormLayout, cast(QWidget, self.spin_bcx.parentWidget()).layout())
        for key, field in (self._geometry_fields | self._reflection_fields).items():
            layout.setRowVisible(field, key in active)

    def _refresh_ring_tool_buttons(self) -> None:
        """The one place that enables Find Beam Center and Go to Maximum."""
        allowed = self._ring_tools_allowed()
        enabled = (
            self._raw_file_worker is None
            and self.kernel is not None
            and self.kernel.qmap is not None
            and allowed
            and not self._has_pending_edits()
        )
        for button, tip in self._ring_tool_tips.items():
            button.setEnabled(enabled)
            button.setToolTip(
                tip
                if allowed
                else "Beam-centre fitting and Go to Maximum assume a transmission "
                "pattern; set the centre by hand"
            )

    def _on_find_beam_center(self) -> None:
        """Compare two centre searches and commit the one the user picks."""
        if self._raw_file_worker is not None:
            return
        if not self._ring_tools_allowed():
            self.status_bar.showMessage("Not available for reflection geometry")
            return
        kernel = self.kernel
        if kernel is None or kernel.detector_image is None or not kernel.is_ready():
            self.status_bar.showMessage("Load data first")
            return

        ring: tuple[float, float] | str
        symmetric: tuple[float, float] | str
        self._ring_fit_note = ""
        shown = kernel.display_center()
        current = None if None in shown else cast(tuple[float, float], shown)
        try:
            x, y, diagnostics = kernel.ring_fit_center()
            ring = (x, y)
            state = (
                "converged"
                if diagnostics.get("converged")
                else "stopped at max iterations"
            )
            self._ring_fit_note = (
                f"{state} after {diagnostics.get('iterations', 0)} iterations"
            )
        except Exception as e:  # either method may fail; the other still counts
            logger.warning(f"Ring fit failed: {e}", exc_info=True)
            ring = str(e)
        try:
            # An assumed centre is no guess; the search starts at the centroid.
            guess = None
            if not {"bcx", "bcy"} & kernel.assumed_geometry():
                guess = current
            symmetric = find_center_symmetric(kernel.detector_image, kernel.mask, guess)
        except Exception as e:
            logger.warning(f"Symmetry search failed: {e}", exc_info=True)
            symmetric = str(e)

        image, metadata = kernel.detector_image, kernel.metadata
        mask = np.array(kernel.mask)  # a copy
        chosen = self._choose_refined_center(current, ring, symmetric)
        if chosen is None:
            return
        # The dialog runs an event loop: a load can finish while it is open.
        if (
            kernel.detector_image is not image
            or kernel.metadata is not metadata
            or not np.array_equal(np.asarray(kernel.mask), mask)
        ):
            self.status_bar.showMessage(
                "Beam center not applied: the data changed, run it again"
            )
            return
        try:
            kernel.set_display_center(*chosen, source="fit")
        except ValueError as e:
            self.status_bar.showMessage(str(e))
            QMessageBox.warning(self, "Beam Center Not Applied", str(e))
            return
        cx, cy = kernel.get_center()
        self.status_bar.showMessage(f"Beam center: ({cx:.2f}, {cy:.2f})")
        self._after_center_change()

    def _choose_refined_center(
        self,
        current: tuple[float, float] | None,
        ring: tuple[float, float] | str,
        symmetric: tuple[float, float] | str,
    ) -> tuple[float, float] | None:
        """Show both results and return the one to apply, or None."""
        box = QMessageBox(self)
        box.setWindowTitle("Find Beam Center")
        lines = [
            "Positions on the image.",
            "Current: unknown"
            if current is None
            else f"Current: ({current[0]:.2f}, {current[1]:.2f})",
        ]
        buttons: dict[object, tuple[float, float]] = {}
        for name, result, note in (
            ("Ring fit", ring, self._ring_fit_note),
            ("Symmetry", symmetric, ""),
        ):
            if isinstance(result, str):
                lines.append(f"{name}: failed ({result})")
                continue
            x, y = result
            line = f"{name}: ({x:.2f}, {y:.2f})"
            if current is not None:
                line += f", shift {np.hypot(x - current[0], y - current[1]):.2f} px"
            lines.append(f"{line}, {note}" if note else line)
            button = box.addButton(
                f"Apply {name.lower()}", QMessageBox.ButtonRole.AcceptRole
            )
            buttons[button] = result
        box.setText("\n".join(lines))
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        return buttons.get(box.clickedButton())

    def _ring_tools_allowed(self) -> bool:
        """Whether ring and maximum searches suit the loaded pattern."""
        return not self._is_reflection()

    def _on_goto_max(self) -> None:
        """Put the beam centre on the brightest unmasked pixel."""
        if self._raw_file_worker is not None:
            return
        if not self._ring_tools_allowed():
            self.status_bar.showMessage("Not available for reflection geometry")
            return
        kernel = self.kernel
        if kernel is None or kernel.detector_image is None or kernel.mask is None:
            self.status_bar.showMessage("No image loaded")
            return
        try:
            col, row = max_intensity_pixel(kernel.detector_image, kernel.mask)
            kernel.set_display_center(col, row, source="user")
        except ValueError as e:
            self.status_bar.showMessage(str(e))
            return
        self._after_center_change()

    def _on_swap_xy(self) -> None:
        """Exchange the stored beam-centre X and Y."""
        if self._raw_file_worker is not None:
            return
        if self.kernel is None or self.kernel.detector_image is None:
            self.status_bar.showMessage("No image loaded")
            return
        try:
            self.kernel.swap_center()
        except ValueError as e:
            self.status_bar.showMessage(str(e))
            return
        self._after_center_change()

    def _on_scene_clicked(self, event: MouseClickEvent) -> None:
        """Double-click: Shift sets the centre, plain picks a pixel."""
        if not event.double() or self._raw_file_worker is not None:
            return
        kernel = self.kernel
        if kernel is None or kernel.shape is None:
            return
        point = self.image_view.getView().mapSceneToView(event.scenePos())
        col, row = pixel_index_at(self.image_view.imageItem, point.x(), point.y())
        if not (0 <= row < kernel.shape[0] and 0 <= col < kernel.shape[1]):
            return
        if event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier:
            try:
                kernel.set_display_center(col, row, source="user")
            except ValueError as e:
                self.status_bar.showMessage(str(e))
                return
            self._after_center_change()
        elif self.pixel_list_active():
            self.add_pixels(np.array([[col, row]]))

    def _after_center_change(self) -> None:
        """Show a centre the kernel has just committed."""
        self._set_preview(None)  # a geometry commit
        self._update_geometry_spinboxes()
        self._refresh_display()
        self._note_beamstop_left_behind()

    def _note_beamstop_left_behind(self) -> None:
        """Say that an applied beamstop does not follow a moved centre."""
        kernel = self.kernel
        if (
            kernel is not None
            and kernel.mask_kernel is not None
            and kernel.mask_kernel.current_layer("mask_beamstop") is not None
        ):
            self.status_bar.showMessage(
                "Beamstop not moved: apply it again to follow the new centre"
            )

    def _on_apply_beamstop(self) -> None:
        """Mask a disc around the beam centre."""
        if self._raw_file_worker is not None:
            return
        kernel = self.kernel
        if kernel is None or kernel.detector_image is None:
            self.status_bar.showMessage("No image loaded")
            return
        diameter = self.spin_beamstop_diameter.value()
        try:
            applied = self._apply_guarded(
                "Beamstop", lambda: kernel.apply_beamstop(diameter)
            )
        except ValueError as e:
            self.status_bar.showMessage(str(e))
            return
        if not applied:
            return
        self.mark_unsaved()
        self._ensure_mask_overlay_visible()
        self._set_preview(None)
        self._refresh_mask_display()
        self.status_bar.showMessage("Applied beamstop to mask")

    def _on_compute_partition(self) -> None:
        """Compute partition from current Q-map and binning parameters."""
        if self.kernel is None or not self.kernel.is_ready():
            self.status_bar.showMessage("Load data first")
            return

        if self.kernel.qmap is None:
            self.status_bar.showMessage("Generate Q-map first")
            return
        if not self.resolve_pending_edits("compute the partition"):
            return

        # The kernel rejects non-multiples, so round here and say so
        notes = []
        axes = self._selected_axes()
        for spin, dynamic, axis in (
            (self.spin_sq_num, self.spin_dq_num.value(), axes[0]),
            (self.spin_sp_num, self.spin_dp_num.value(), axes[1]),
        ):
            old = spin.value()
            new = least_multiple(dynamic, old)
            if new != old:
                spin.blockSignals(True)
                # the multiple may exceed the maximum (600, 1000 -> 1200)
                spin.setMaximum(max(spin.maximum(), new))
                spin.setValue(new)
                spin.blockSignals(False)
                notes.append(
                    f"Static {axis} bins raised from {old} to {new} "
                    "(must be a multiple of dynamic bins)"
                )

        try:
            partition = self.kernel.compute_partition(options=self._partition_options())
        except PartitionValidationError as e:
            logger.warning(f"Partition not valid: {e}")
            partition = None
            self._refresh_partition_controls()  # before the modal dialog
            QMessageBox.warning(self, "Partition Not Valid", str(e))
        except ValueError as e:  # a failure no validation named: keep the traceback
            logger.exception("Partition computation failed")
            partition = None
            self._refresh_partition_controls()  # before the modal dialog
            QMessageBox.warning(self, "Partition Failed", str(e))
        finally:
            self._refresh_partition_controls()

        if partition is not None:
            dq_count = (
                partition.get("dynamic_roi_map", np.array([])).max()
                if "dynamic_roi_map" in partition
                else 0
            )
            excluded = cast(dict, self.kernel.partition_options)["excluded_pixels"]
            notes += excluded_notes(excluded, axes[0])
            summary = f"Partition computed: {dq_count} dynamic bins"
            self.status_bar.showMessage(". ".join([summary, *notes]))
            logger.info(
                f"Computed partition: {dq_count} dynamic bins, "
                f"{self.spin_sq_num.value()} x {self.spin_sp_num.value()} static bins"
            )
        else:
            self.status_bar.showMessage(
                ". ".join(["Partition computation failed", *notes])
            )

    def _on_partition_bins_changed(self) -> None:
        """Discard the partition computed with the previous settings."""
        if self.kernel is not None:
            self.kernel.invalidate_partition()
            self._refresh_partition_controls()

    def _selected_axes(self) -> tuple[str, str]:
        mode = self.combo_partition_mode.currentText()
        return MODES[mode] or (
            self.combo_axis0.currentText(),
            self.combo_axis1.currentText(),
        )

    def _partition_options(self) -> PartitionOptions:
        """The panel's settings; a disabled control contributes its default."""
        axes = self._selected_axes()
        angular = bool(ANGULAR_AXES & set(axes))
        style = self.combo_partition_style.currentText()
        return PartitionOptions(
            axes=axes,
            dq_num=self.spin_dq_num.value(),
            sq_num=self.spin_sq_num.value(),
            dp_num=self.spin_dp_num.value(),
            sp_num=self.spin_sp_num.value(),
            style=cast(Literal["linear", "logarithmic"], style),
            phi_offset=self.spin_phi_offset.value() if angular else 0.0,
            symmetry_fold=self.spin_symmetry_fold.value() if angular else 1,
            per_group=self.check_per_group.isEnabled()
            and self.check_per_group.isChecked(),
        )

    def _sync_partition_controls(self) -> None:
        """Enable and label the partition controls for the current selection."""
        general = self.combo_partition_mode.currentText() == "general"
        for combo in (self.combo_axis0, self.combo_axis1):
            combo.setEnabled(general and combo.count() > 0)
        axes = self._selected_axes()
        angular = bool(ANGULAR_AXES & set(axes))
        self.spin_phi_offset.setEnabled(angular)
        self.spin_symmetry_fold.setEnabled(angular)
        self.check_per_group.setEnabled(
            self.kernel is not None and self.kernel.has_group_labels()
        )
        group = cast(QWidget, self.spin_dq_num.parentWidget())
        layout = cast(QFormLayout, group.layout())
        # general mode has no axis names until there is a Q-map
        first, second = (axis or f"axis {i}" for i, axis in enumerate(axes))
        for spin, kind, axis in (
            (self.spin_dq_num, "Dynamic", first),
            (self.spin_sq_num, "Static", first),
            (self.spin_dp_num, "Dynamic", second),
            (self.spin_sp_num, "Static", second),
        ):
            cast(QLabel, layout.labelForField(spin)).setText(f"{kind} {axis}:")

    def _refresh_axis_combos(self) -> None:
        """Offer the current Q-map's keys, keeping a still-valid selection."""
        qmap = None if self.kernel is None else self.kernel.qmap
        names = sorted(qmap) if qmap else []
        combos = (self.combo_axis0, self.combo_axis1)
        chosen = [combo.currentText() for combo in combos]
        for i, (combo, default) in enumerate(zip(combos, ("q", "phi"), strict=True)):
            if chosen[i] not in names:  # fall back without repeating the other axis
                other = chosen[1 - i]
                chosen[i] = next(
                    (n for n in (default, *names) if n in names and n != other), ""
                )
            # a refill is not a user change; a new map already invalidates
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            combo.setCurrentText(chosen[i])
            combo.blockSignals(False)
        self._sync_partition_controls()

    def _refresh_partition_controls(self) -> None:
        """Synchronize the overlay and export controls with the current result."""
        self._sync_partition_controls()
        available = self.kernel is not None and self.kernel.new_partition is not None
        self.btn_export_partition.setEnabled(available and not self._standalone)
        self.btn_save_partition.setEnabled(available)
        self.btn_save_report.setEnabled(available)
        self.btn_toggle_partition.setEnabled(available)
        if self._show_partition_overlay:
            if not available:
                self._show_partition_overlay = False
                self.btn_toggle_partition.setChecked(False)
                self.btn_toggle_partition.setText("Show Partition")
            self._refresh_display()

    def _on_toggle_partition(self) -> None:
        """Toggle partition overlay visibility."""
        if self.kernel is None or self.kernel.new_partition is None:
            self.status_bar.showMessage("Compute partition first")
            self.btn_toggle_partition.setChecked(False)
            return

        self._show_partition_overlay = not self._show_partition_overlay
        if self._show_partition_overlay:
            self._show_mask_overlay = False
            self._show_qmap_overlay = False

        # Sync button/action states
        self.btn_toggle_partition.setChecked(self._show_partition_overlay)
        self.action_toggle_mask.setChecked(False)
        self.action_toggle_qmap.setChecked(False)

        # Update button/action text
        text = "Hide Partition" if self._show_partition_overlay else "Show Partition"
        self.btn_toggle_partition.setText(text)
        self.action_toggle_mask.setText("Show Mask")
        self.action_toggle_qmap.setText("Show Q-Map")

        self._refresh_display()

    def _update_geometry_spinboxes(self) -> None:
        """Display committed geometry and remember the rounded field values."""
        if self.kernel is None:
            return

        self._refresh_geometry_rows()
        refused = self._unshowable_geometry()
        # rebuilt, so a change of scattering type leaves no stale key
        self._committed_geometry.clear()
        for key, field in self._active_geometry_fields().items():
            value = self.kernel.metadata.get(key)
            # A file without swing keys means no swing, not the last file's.
            if value is None and key.startswith("swing_angle_"):
                value = 0.0
            if value is not None and key not in refused:
                previous = field.blockSignals(True)
                try:
                    field.setValue(float(value))
                finally:
                    field.blockSignals(previous)
            self._committed_geometry[key] = field.value()
        self._on_geometry_changed()
        self._refresh_assumed_markers()
        if refused:
            self._show_geometry_warning()

    def _unshowable_geometry(self) -> list[str]:
        """Geometry keys whose value its field cannot hold without clamping."""
        if self.kernel is None:
            return []
        return [
            key
            for key, field in self._active_geometry_fields().items()
            if (value := self.kernel.metadata.get(key)) is not None
            and not field.minimum() <= float(value) <= field.maximum()
        ]

    def label_for(self, key: str) -> QLabel:
        """Return the form label of a geometry field."""
        field = self._active_geometry_fields()[key]
        layout = cast(QFormLayout, cast(QWidget, field.parentWidget()).layout())
        return cast(QLabel, layout.labelForField(field))

    def _refresh_assumed_markers(self) -> None:
        """Mark the labels of assumed keys and of values their field cannot hold."""
        assumed = self.kernel.assumed_geometry() if self.kernel else frozenset()
        refused = self._unshowable_geometry()
        for key in self._active_geometry_fields():
            label = self.label_for(key)
            text = label.text().removesuffix(" (assumed)").removesuffix(" (not shown)")
            if key in refused:
                text += " (not shown)"
            elif key in assumed:
                text += " (assumed)"
            label.setText(text)

    def _show_geometry_warning(self) -> None:
        """Name assumed and unshown geometry in the status bar, if any."""
        if warning := self._geometry_warning():
            self.status_bar.showMessage(warning)

    def _geometry_warning(self) -> str:
        """The assumed and unshown geometry as one line; "" if there is none."""
        if self.kernel is None:
            return ""
        notes = []
        if refused := self._unshowable_geometry():
            notes.append(f"outside the field range, not shown: {', '.join(refused)}")
        if assumed := sorted(self.kernel.assumed_geometry()):
            notes.append(f"assumed: {', '.join(assumed)}")
        return "Geometry " + "; ".join(notes) if notes else ""

    def _refresh_mask_display(self) -> None:
        """Refresh display with optional mask overlay (legacy method)."""
        self._refresh_partition_controls()
        self._refresh_display()

    def _preview_mask(self) -> np.ndarray | None:
        """The current preview's keep-mask, if it can be drawn over the mask."""
        preview = None if self._preview is None else self._preview[1]
        if (
            isinstance(preview, np.ndarray)
            and preview.dtype == bool
            and self.kernel is not None
            and self.kernel.mask is not None
            and preview.shape == self.kernel.mask.shape
        ):
            return preview
        return None

    def _refresh_display(self) -> None:
        """Redraw the image with its overlays and the centre marker."""
        self._render_display()
        self._draw_center_marker()

    def _draw_center_marker(self, _checked: bool = False) -> None:
        """Mark the beam centre, if wanted and near the image."""
        self.image_view.remove_item("center")  # never leave a stale one
        if (
            not self.action_show_center.isChecked()
            or self.kernel is None
            or self._detector_image is None
        ):
            return
        x, y = self.kernel.display_center()
        if x is None or y is None:
            return
        rows, cols = self._detector_image.shape
        if not (-cols < x < 2 * cols and -rows < y < 2 * rows):
            return
        px, py = pixel_centre(self.image_view.imageItem, x, y)
        marker = pg.ScatterPlotItem(
            x=[px], y=[py], symbol="+", size=15, pen=pg.mkPen("r", width=2)
        )
        self.image_view.add_item(marker, label="center")

    def _on_colormap_changed(self, name: str) -> None:
        if name == "Default":
            self.image_view.ui.histogram.gradient.restoreState(self._default_gradient)
        else:
            self.image_view.set_colormap(name)

    def _render_display(self) -> None:
        """Refresh display with optional overlays (mask, Q-map, or partition)."""
        if self._detector_image is None:
            return

        channel = self.raw_frame_display.currentData()
        if channel is not None and self._raw_preview_image is not None:
            display = self._log_detector_image(self._raw_preview_image)
            if (
                channel == "masked"
                and self.kernel is not None
                and self.kernel.mask is not None
            ):
                preview = self._preview_mask()
                display = (
                    self._create_masked_display(display, self.kernel.mask)
                    if preview is None
                    else self._create_preview_display(
                        display, self.kernel.mask, preview
                    )
                )
                self.image_view.setImage(
                    ensure_numpy(display),
                    autoLevels=False,
                    autoRange=False,
                    levels=(0, 1),
                )
            else:
                self.image_view.setImage(display, autoLevels=True, autoRange=False)
            return

        # Base image (log scale)
        log_image = self._log_detector_image(self._detector_image)

        if (
            self._show_partition_overlay
            and self.kernel is not None
            and self.kernel.new_partition is not None
        ):
            # Show partition overlay
            display_image = self._create_partition_display(self.kernel.new_partition)
            # Ensure NumPy at PyQtGraph boundary (BUG-027)
            self.image_view.setImage(
                ensure_numpy(display_image), autoLevels=True, autoRange=False
            )
        elif (
            self._show_qmap_overlay
            and self.kernel is not None
            and self.kernel.qmap is not None
        ):
            # Show Q-map overlay
            display_image = self._create_qmap_display(log_image, self.kernel.qmap)
            # Ensure NumPy at PyQtGraph boundary (BUG-027)
            self.image_view.setImage(
                ensure_numpy(display_image), autoLevels=True, autoRange=False
            )
        elif (
            self._show_mask_overlay
            and self.kernel is not None
            and self.kernel.mask is not None
        ):
            preview = self._preview_mask()
            if preview is not None:
                display_image = self._create_preview_display(
                    log_image, self.kernel.mask, preview
                )
                self.image_view.setImage(
                    ensure_numpy(display_image),
                    autoLevels=False,
                    autoRange=False,
                    levels=(0, 1),
                )
                return
            # Create image with mask overlay
            # Masked pixels (False in mask) shown darker
            display_image = self._create_masked_display(log_image, self.kernel.mask)
            # Ensure NumPy at PyQtGraph boundary (BUG-027)
            self.image_view.setImage(
                ensure_numpy(display_image), autoLevels=False, autoRange=False
            )
        else:
            # Ensure NumPy at PyQtGraph boundary (BUG-027)
            self.image_view.setImage(
                ensure_numpy(log_image), autoLevels=True, autoRange=False
            )

    def _create_qmap_display(self, image: NDArray, qmap: dict[str, NDArray]) -> NDArray:
        """Create display image with Q-map overlay.

        Args:
            image: Base image (2D)
            qmap: Q-map dictionary with 'q' key

        Returns:
            Q-map visualization
        """
        if "q" not in qmap:
            return image

        q_array = qmap["q"]

        # Return Q-map values directly for visualization
        # Apply mask if available
        if self.kernel is not None and self.kernel.mask is not None:
            display = q_array.copy()
            display[~self.kernel.mask] = np.nan
            return display

        return q_array

    def _create_partition_display(self, partition: dict) -> NDArray:
        """Create display image with partition overlay.

        Args:
            partition: Partition dictionary from kernel

        Returns:
            Partition visualization (color-coded by Q-bin)
        """
        # Use dynamic ROI map for visualization
        if "dynamic_roi_map" in partition:
            roi_map = partition["dynamic_roi_map"].astype(np.float64)
        elif "static_roi_map" in partition:
            roi_map = partition["static_roi_map"].astype(np.float64)
        else:
            return (
                np.zeros(self._detector_image.shape)
                if self._detector_image is not None
                else np.array([])
            )

        # The partition's effective mask also drops pixels the options excluded
        if self.kernel is not None and self.kernel.mask is not None:
            display = roi_map.copy()
            display[~partition.get("mask", self.kernel.mask)] = np.nan
            return display

        return roi_map

    def _log_detector_image(self, image: NDArray) -> NDArray:
        """Render nonfinite counts and counts at or below -1 at the zero-count level."""
        counts = np.where(np.isfinite(image) & (image > -1), image, 0.0)
        return np.log10(counts + 1) if self.action_log_scale.isChecked() else counts

    def _create_masked_display(self, image: NDArray, mask: NDArray) -> NDArray:
        """Create display image with mask overlay.

        Args:
            image: Base image (2D)
            mask: Boolean mask array (True = keep, False = masked)

        Returns:
            Image with mask overlay visualization
        """
        # Normalize image to 0-1 range, guarding against all-NaN or constant
        vmin, vmax = np.nanmin(image), np.nanmax(image)
        if np.isnan(vmin) or np.isnan(vmax) or vmax <= vmin:
            normalized = np.zeros_like(image)
        else:
            normalized = (image - vmin) / (vmax - vmin)

        # Create display - masked pixels shown darker/red-tinted
        display = normalized.copy()

        # Darken masked pixels
        masked_pixels = ~mask
        display[masked_pixels] = display[masked_pixels] * 0.3

        return display

    def _create_preview_display(
        self, image: NDArray, mask: NDArray, preview: NDArray
    ) -> NDArray:
        """RGB: already excluded pixels dark, pixels the preview adds in red."""
        gray = self._create_masked_display(image, mask)
        rgb = np.repeat(gray[..., None], 3, axis=2)
        rgb[mask & ~preview] = (1.0, 0.0, 0.0)
        return rgb

    def load_from_viewer(
        self,
        detector_image: NDArray[np.float64] | None,
        metadata: dict[str, Any] | None,
    ) -> None:
        """Load data from XPCS Viewer.

        Args:
            detector_image: 2D detector image array, or None for empty canvas
            metadata: Geometry metadata dict containing:
                - bcx, bcy: Beam center in pixels
                - det_dist: Sample-to-detector distance in mm
                - pix_dim: Pixel dimension in mm
                - energy: X-ray energy in keV
                - shape: Detector shape (height, width)
        """
        if self._raw_open_committing:
            self._pending_viewer_load = detector_image, metadata
            return
        self._cancel_raw_open()
        self._set_raw_source(None, None)
        if detector_image is None:
            if self.kernel is not None:
                self.kernel.clear_data()
                self._refresh_geometry_rows()
                self._refresh_assumed_markers()
            self._detector_image = None
            self._set_preview(None)
            self._committed_geometry.clear()
            self._reset_image_controls()
            self.btn_compute_partition.setEnabled(False)
            self._refresh_ring_tool_buttons()
            self._refresh_partition_controls()
            self._refresh_axis_combos()
            # clear() drops the region rectangle too; the button must follow
            self.btn_outlier_region.setChecked(False)
            self.image_view.clear()
            self.mark_saved()
            logger.info("No detector image provided, starting with empty canvas")
            self.info_label.setText(
                "No data loaded.\n\n"
                "Open an HDF5 file in XPCS Viewer first,\n"
                "then click the Mask Editor tab again."
            )
            self.status_bar.showMessage("No data - load file in XPCS Viewer first")
            return

        self._install_detector_image(detector_image, metadata or {})

    def _install_detector_image(
        self,
        detector_image: NDArray[np.float64],
        metadata: dict[str, Any],
        *,
        qmap_result: tuple[dict[str, np.ndarray], dict[str, str]] | None = None,
    ) -> None:
        self._set_preview(None)
        # Initialize kernel with image view handle
        if self.kernel is None:
            self.kernel = SimpleMaskKernel(
                pg_hdl=self.image_view, infobar=self.status_bar
            )

        try:
            success = self.kernel.read_data(
                detector_image, metadata, qmap_result=qmap_result
            )
        except ValueError as e:
            if qmap_result is not None:
                raise
            if metadata.get("stype") == "Reflection":
                # read_data kept the previous dataset, and a refused image installs
                # nothing: empty the editor rather than show one beside the other
                self.load_from_viewer(None, None)
                self.status_bar.showMessage(f"Image not loaded: {e}")
                return
            # Handle missing geometry parameters gracefully
            logger.warning(f"Failed to initialize Q-map: {e}")

            # Display the image anyway
            self._detector_image = detector_image
            self._display_image(detector_image)

            # Show info about missing parameters
            shape = detector_image.shape
            self.info_label.setText(
                f"Image: {shape[1]} x {shape[0]} pixels\n\n"
                f"Warning: Missing geometry parameters.\n"
                f"Set values in Geometry panel,\n"
                f"then click 'Generate Q-Map'."
            )
            self.status_bar.showMessage(
                "Loaded image - set geometry parameters manually"
            )

            # Populate spinboxes with any available values
            self._update_geometry_spinboxes()
            self._show_geometry_warning()

            logger.info(
                f"Loaded detector image {shape} without Q-map (missing geometry)"
            )
            self._refresh_axis_combos()  # read_data already dropped the old map
            return

        if success:
            logger.info(f"Loaded detector image with shape {detector_image.shape}")
            self._detector_image = detector_image
            self._reset_image_controls()
            self._init_threshold_controls(detector_image)
            self.spin_beamstop_diameter.setMaximum(
                float(np.hypot(*detector_image.shape))
            )
            self.image_view.remove_rois()
            self.btn_outlier_region.setChecked(False)  # its ROI went with the rest

            # Display the image
            self._display_image(detector_image)
            if self.kernel.mask is not None and not self.kernel.mask.all():
                # Seeded with the file's own exclusions: show them from the start.
                self._ensure_mask_overlay_visible()
                self._refresh_mask_display()

            # Update info label
            shape = detector_image.shape
            bcx, bcy = self.kernel.get_center()
            self.info_label.setText(
                f"Image: {shape[1]} x {shape[0]} pixels\nBeam center: ({bcx}, {bcy})"
            )
            # Populate geometry spinboxes from metadata
            self._update_geometry_spinboxes()
            if qmap_result is None:
                self.status_bar.showMessage(
                    f"Loaded {shape[1]}x{shape[0]} detector image"
                )
                self._show_geometry_warning()
            # Title-change listeners can synchronously load a different image.
            self.mark_saved()
        self._refresh_axis_combos()

    def _reset_image_controls(self) -> None:
        self._current_tool = None
        self._sync_tool_buttons(None)
        self._show_mask_overlay = False
        self._show_qmap_overlay = False
        self._show_partition_overlay = False
        for control, label in (
            (self.action_toggle_mask, "Show Mask"),
            (self.action_toggle_qmap, "Show Q-Map"),
            (self.btn_toggle_partition, "Show Partition"),
        ):
            control.setChecked(False)
            control.setText(label)

    def _display_image(self, image: NDArray[np.float64]) -> None:
        """Display detector image in the ImageView.

        Args:
            image: 2D detector image array
        """
        log_image = self._log_detector_image(image)

        # Ensure NumPy at PyQtGraph boundary (BUG-027)
        self.image_view.setImage(
            ensure_numpy(log_image),
            autoLevels=True,
            autoRange=True,
        )

        # Set aspect ratio to 1:1 (square pixels)
        self.image_view.getView().setAspectLocked(True)
        self._draw_center_marker()

    def refresh_display(self) -> None:
        """Refresh the image display with current mask overlay."""
        self._refresh_mask_display()

    def export_mask_to_viewer(self) -> None:
        """Emit current mask via mask_exported signal."""
        if self.kernel is not None and self.kernel.mask is not None:
            if not self.resolve_pending_edits("export the mask"):
                return
            mask = self.kernel.mask
            if not isinstance(mask, np.ndarray) or mask.ndim != 2:
                logger.warning(
                    f"Invalid mask: expected 2D ndarray, got "
                    f"{'non-array' if not isinstance(mask, np.ndarray) else f'{mask.ndim}D'}"
                )
                return
            self.mask_exported.emit(mask)
            # A raw file is no viewer target and sends no seed: the viewer treats None
            # as "every target", so its detector gaps and the user's edits reach all.
            # A result file seeds its own mask, so it is named: the other targets
            # then get only the user's edits, not this file's exclusions.
            seed = self.kernel.seed_mask
            source = self.kernel.metadata.get("source_file")
            if self._raw_source_path and (
                not self._raw_source_is_result or seed is None
            ):
                seed, source = None, None
            self.mask_applied.emit(mask, seed, source)
            logger.info("Mask exported to viewer")
            self.status_bar.showMessage("Mask exported to XPCS Viewer")

    def export_partition_to_viewer(self) -> None:
        """Emit current partition via qmap_exported signal."""
        if self.kernel is not None and self.kernel.new_partition is not None:
            if not self.resolve_pending_edits(
                "export the partition", uses_partition=True
            ):
                return
            partition = self.kernel.new_partition
            if not isinstance(partition, dict):
                logger.warning(  # type: ignore[unreachable]
                    f"Invalid partition: expected dict, got {type(partition).__name__}"
                )
                return
            required_keys = {"dynamic_roi_map", "static_roi_map"}
            missing = required_keys - set(partition.keys())
            if missing:
                logger.warning(f"Partition missing required keys: {missing}")
                return
            self.qmap_exported.emit(partition)
            logger.info("Partition exported to viewer")
            self.status_bar.showMessage("Partition exported to XPCS Viewer")

    def has_unsaved_changes(self) -> bool:
        """Check if there are unsaved mask modifications.

        Returns:
            True if there are unsaved changes
        """
        return self._unsaved_changes

    def mark_unsaved(self) -> None:
        """Mark that there are unsaved changes."""
        self._unsaved_changes = True
        if not self.windowTitle().endswith("*"):
            self.setWindowTitle(self.windowTitle() + " *")

    def mark_saved(self) -> None:
        """Mark that changes have been saved."""
        self._unsaved_changes = False
        title = self.windowTitle()
        if title.endswith(" *"):
            self.setWindowTitle(title[:-2])

    def closeEvent(self, event) -> None:
        """Handle window close with unsaved changes prompt.

        Args:
            event: Close event
        """
        if self._raw_open_committing:
            self._close_after_raw_open = True
            event.ignore()
            return

        # Skip confirmation dialog in test/headless mode to prevent blocking
        import os

        is_test_mode = (
            os.environ.get("XPCSVIEWER_TEST_MODE") == "1"
            or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
        )

        if self._unsaved_changes and not is_test_mode:
            reply = QMessageBox.question(
                self,
                "Unsaved Changes",
                "You have unsaved mask changes.\n\nClose without saving?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.No:
                event.ignore()
                return

        self._cancel_raw_open()
        self.raw_frame_display.setCurrentIndex(0)

        # Clear parent reference to allow garbage collection
        if self.parent_viewer is not None:
            self.parent_viewer._simplemask_window = None

        event.accept()
