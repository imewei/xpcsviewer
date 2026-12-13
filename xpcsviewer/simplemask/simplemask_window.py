"""SimpleMask window for mask editing.

This module provides the main QMainWindow for SimpleMask integration
with XPCS Viewer.
"""

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray

from xpcsviewer.backends._conversions import ensure_numpy
from xpcsviewer.fileIO.qmap_utils import Q_UNIT_DISPLAY

# Qt imports via compatibility layer
from xpcsviewer.gui.qt_compat import (
    QAction,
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
from xpcsviewer.simplemask.area_mask import EmptyMaskError, MaskParameter
from xpcsviewer.simplemask.drawing_tools import (
    DRAWING_TOOLS,
    ERASER_TOOL,
    get_tool_color,
)
from xpcsviewer.simplemask.mask_io import (
    H5_EXTENSIONS,
    MaskFileError,
    PixelListError,
    list_mask_datasets,
    load_pixel_file,
    parse_pixel_text,
    read_mask,
)
from xpcsviewer.simplemask.outlier_removal import OutlierReport
from xpcsviewer.simplemask.partition_file import PartitionUnavailableError
from xpcsviewer.simplemask.pyqtgraph_mod import ImageViewROI
from xpcsviewer.simplemask.raw_file_worker import (
    RawFileLoadResult,
    RawFileLoadWorker,
    RawFramePreviewResult,
    RawFramePreviewWorker,
)
from xpcsviewer.simplemask.reader.formats import HDF5_SUFFIXES
from xpcsviewer.simplemask.roi_geometry import pixel_centre
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel
from xpcsviewer.simplemask.ui.simplemask_ui import (
    MASK_TABS,
    OUTLIER_DEFAULT_NUM,
    THRESHOLD_LIMIT,
    setup_ui,
)
from xpcsviewer.simplemask.utils import PartitionValidationError
from xpcsviewer.utils.atomic_publish import FileIdentity, file_identity
from xpcsviewer.utils.export_guard import ExportCollisionError, ExportGuard

logger = logging.getLogger(__name__)

_TAB_PIXELS = MASK_TABS.index("Pixel list")
_OUTLIER_REGION = "outlier_region"  # image_view label of the box-grid rectangle


def _is_raw_file(filename: str) -> bool:
    name = Path(filename).name.casefold()
    return name.endswith(HDF5_SUFFIXES) and not name.endswith("_metadata.hdf")


class _RawFileFilter(QtCore.QSortFilterProxyModel):
    def filterAcceptsRow(
        self, source_row: int, source_parent: QtCore.QModelIndex
    ) -> bool:
        model = self.sourceModel()
        if not isinstance(model, QtWidgets.QFileSystemModel):
            return False
        index = model.index(source_row, 0, source_parent)
        return model.isDir(index) or _is_raw_file(model.fileName(index))


class SimpleMaskWindow(QMainWindow):
    """Main window for SimpleMask mask editor.

    This window provides mask creation and editing tools integrated
    with XPCS Viewer.

    Signals:
        mask_exported: Emitted with mask array when user clicks "Apply to Viewer"
        mask_applied: The same click, with the context the viewer needs to tell
            the user's edits from the file's own exclusions: (mask, seed mask the
            editor started from or None, path of the file the editor displays or
            None). Emitted right after ``mask_exported``.
        qmap_exported: Emitted with partition dict when user exports Q-map
    """

    mask_exported = Signal(np.ndarray)
    mask_applied = Signal(np.ndarray, object, object)
    qmap_exported = Signal(dict)

    # UI Components (injected by setup_ui)
    status_bar: QStatusBar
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

    btn_find_beam_center: QPushButton

    # Mask panel (tabs Files, Threshold, Pixel list, Parameter, Outliers)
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

    # SpinBoxes
    spin_bcx: QDoubleSpinBox
    spin_bcy: QDoubleSpinBox
    spin_det_dist: QDoubleSpinBox
    spin_pix_dim: QDoubleSpinBox
    spin_energy: QDoubleSpinBox
    spin_dq_num: QSpinBox
    spin_sq_num: QSpinBox
    spin_dp_num: QSpinBox
    spin_sp_num: QSpinBox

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
    action_save_mask: QAction
    action_load_mask: QAction
    action_open_raw_file: QAction
    action_apply_to_viewer: QAction
    action_close: QAction

    def __init__(self, parent_viewer: Any = None):
        """Initialize SimpleMask window.

        Args:
            parent_viewer: Reference to parent XPCS Viewer instance
        """
        super().__init__()
        self.parent_viewer = parent_viewer
        self.kernel: SimpleMaskKernel | None = None
        # The one current preview as (tab, result); assigned only by _set_preview.
        self._preview: tuple[str, object] | None = None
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
        self._sync_apply_buttons()
        self._geometry_fields = {
            "bcx": self.spin_bcx,
            "bcy": self.spin_bcy,
            "det_dist": self.spin_det_dist,
            "pix_dim": self.spin_pix_dim,
            "energy": self.spin_energy,
        }
        self._committed_geometry: dict[str, float] = {}

        # Connect signals
        self._connect_signals()
        self._refresh_partition_controls()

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

        for spinbox in self._geometry_fields.values():
            spinbox.valueChanged.connect(self._on_geometry_changed)

        # Auto beam-center finder
        self.btn_find_beam_center.clicked.connect(self._on_find_beam_center)

        self._connect_mask_panel()

        # Partition controls
        self.btn_compute_partition.clicked.connect(self._on_compute_partition)
        self.btn_toggle_partition.clicked.connect(self._on_toggle_partition)
        self.btn_export_partition.clicked.connect(self.export_partition_to_viewer)
        self.btn_save_partition.clicked.connect(self._on_save_partition)
        for spinbox in (
            self.spin_dq_num,
            self.spin_sq_num,
            self.spin_dp_num,
            self.spin_sp_num,
        ):
            spinbox.valueChanged.connect(self._on_partition_bins_changed)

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
        ``suffixes`` gets ``suffixes[0]``; ``what`` names the output in a refusal.
        """
        # A partition is built from the loaded masks too: none may be replaced.
        # A saved mask may replace the mask file it was loaded from (as before).
        from_masks = what == "partition"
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
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            title,
            start,
            file_filter,
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not file_path:
            return None
        if not file_path.lower().endswith(suffixes):
            file_path += suffixes[0]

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

    def _refuse_replacing_with_unlisted_inputs(self, what: str, path: str) -> bool:
        """Refuse replacing an existing file when an input's files are unknown."""
        unlisted = []
        if not self._raw_inputs_complete:
            unlisted.append("raw input")
        if what == "partition" and self.kernel and not self.kernel.mask_inputs_complete:
            unlisted.append("loaded mask")
        elif what == "mask" and self.kernel and not self.kernel.blemish_inputs_complete:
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
        mask files' inodes (a partition is built from them; a saved mask may
        replace the mask file it was loaded from, but not a blemish file)."""
        if not self.kernel:
            return ExportGuard(inputs)
        if masks:
            return ExportGuard(inputs, self._partition_identities())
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

    def _set_preview(self, value: tuple[str, object] | None) -> None:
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
        self, tab: str, what: str, evaluate: Callable[[], np.ndarray]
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

    def _apply_preview(self, tab: str, what: str, target: str) -> bool:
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

        The comparison narrows the spin value to the image dtype (float32 images),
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

    def _on_open_raw_file(self) -> None:
        """Choose an HDF5 detector file and its averaging range."""
        if not self._can_start_raw_open():
            return

        last_path = self._raw_source_path or self._last_save_path
        start_path = Path(last_path).parent if last_path else Path.home()
        dialog = QFileDialog(self, "Open Raw File", str(start_path))
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setNameFilter(
            f"HDF5 Files ({' '.join(f'*{suffix}' for suffix in HDF5_SUFFIXES)})"
        )
        dialog.setProxyModel(_RawFileFilter(dialog))
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        selected = dialog.selectedFiles()
        dialog.deleteLater()
        if not accepted or not selected or not self._validate_raw_path(selected[0]):
            return

        frame_range = self._choose_raw_frame_range()
        if frame_range is not None:
            begin_idx, num_frames = frame_range
            self.load_from_raw_file(
                selected[0], "APS_8IDI", begin_idx=begin_idx, num_frames=num_frames
            )

    def _validate_raw_path(self, file_path: str) -> bool:
        if _is_raw_file(file_path):
            return True
        self.status_bar.showMessage(
            f"Failed to load raw file: select an HDF5 detector file ({Path(file_path).name})",
            8000,
        )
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
        if not self._can_start_raw_open() or not self._validate_raw_path(file_path):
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
        for control in (
            self.action_load_mask,
            self.action_undo,
            self.action_redo,
            self.action_reset,
            self.action_eraser,
            self.action_apply,
            *self.tool_actions.values(),
            self.image_view,
            # Enabling Open can synchronously start a new request.
            self.action_open_raw_file,
        ):
            if self._raw_file_worker is not worker:
                return
            control.setEnabled(not busy)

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
            )
            if result["metadata_is_placeholder"]:
                self.status_bar.showMessage(
                    "Loaded with placeholder geometry — the file's metadata "
                    "could not be read; edit the geometry fields by hand.",
                    8000,
                )
            else:
                self.status_bar.showMessage("Raw file loaded", 3000)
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
    ) -> None:
        self._invalidate_raw_preview()
        self._raw_source_path = path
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

        new_metadata = {
            key: field.value()
            for key, field in self._geometry_fields.items()
            if self.kernel.qmap is None
            or field.value() != self._committed_geometry[key]
        }
        # Pressing Generate accepts the shown value of every assumed field.
        for key in self.kernel.assumed_geometry():
            new_metadata[key] = self._geometry_fields[key].value()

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

    def _on_geometry_changed(self) -> None:
        """Track unapplied edits against the last displayed geometry values."""
        if self.kernel is None or not self.kernel.is_ready():
            return

        pending = any(
            field.value() != self._committed_geometry[key]
            for key, field in self._geometry_fields.items()
        )
        self.kernel.set_geometry_pending(pending)
        self.btn_compute_partition.setEnabled(not pending)
        self.btn_find_beam_center.setEnabled(
            not pending and self.kernel.qmap is not None
        )
        self._refresh_partition_controls()

    def _on_find_beam_center(self) -> None:
        """Auto-detect beam center from the diffraction ring pattern."""
        if self.kernel is None or not self.kernel.is_ready():
            self.status_bar.showMessage("Load data first")
            return

        try:
            cx, cy, diagnostics = self.kernel.find_beam_center()
        except RuntimeError as e:
            logger.warning(f"Beam center detection unavailable: {e}")
            self.status_bar.showMessage("Beam center detection unavailable")
            QMessageBox.warning(self, "Beam Center Detection Unavailable", str(e))
            return
        except ValueError as e:
            logger.warning(f"Beam center detection failed: {e}")
            self._refresh_partition_controls()
            self.status_bar.showMessage("Beam center detection failed")
            QMessageBox.warning(self, "Beam Center Detection Failed", str(e))
            return

        self._set_preview(None)  # a geometry commit
        self._update_geometry_spinboxes()

        converged = diagnostics.get("converged", False)
        iterations = diagnostics.get("iterations", 0)
        state = "converged" if converged else "stopped at max iterations"
        self.status_bar.showMessage(
            f"Beam center: ({cx:.2f}, {cy:.2f}) [{state} after {iterations} iterations]"
        )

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

        # Get binning parameters from spinboxes
        dq_num = self.spin_dq_num.value()
        sq_num = self.spin_sq_num.value()
        dp_num = self.spin_dp_num.value()
        sp_num = self.spin_sp_num.value()

        try:
            partition = self.kernel.compute_partition(
                mode="q-phi",
                dq_num=dq_num,
                sq_num=sq_num,
                dp_num=dp_num,
                sp_num=sp_num,
            )
        except PartitionValidationError as e:
            logger.warning(f"Partition not valid: {e}")
            partition = None
            self._refresh_partition_controls()
            QMessageBox.warning(self, "Partition Not Valid", str(e))
        except ValueError as e:
            logger.warning(f"Partition computation failed: {e}")
            partition = None
        finally:
            self._refresh_partition_controls()

        if partition is not None:
            dq_count = (
                partition.get("dynamic_roi_map", np.array([])).max()
                if "dynamic_roi_map" in partition
                else 0
            )
            self.status_bar.showMessage(
                f"Partition computed: {dq_count} dynamic Q-bins"
            )
            logger.info(
                f"Computed partition: {dq_count} dynamic Q-bins, {sq_num} static Q-bins"
            )
        else:
            self.status_bar.showMessage("Partition computation failed")

    def _on_partition_bins_changed(self) -> None:
        """Discard the partition computed with the previous bin counts."""
        if self.kernel is not None:
            self.kernel.invalidate_partition()
            self._refresh_partition_controls()

    def _refresh_partition_controls(self) -> None:
        """Synchronize the overlay and export controls with the current result."""
        available = self.kernel is not None and self.kernel.new_partition is not None
        self.btn_export_partition.setEnabled(available)
        self.btn_save_partition.setEnabled(available)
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

        for key, field in self._geometry_fields.items():
            value = self.kernel.metadata.get(key)
            if value is not None:
                previous = field.blockSignals(True)
                try:
                    field.setValue(float(value))
                finally:
                    field.blockSignals(previous)
            self._committed_geometry[key] = field.value()
        self._on_geometry_changed()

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

        # Apply mask if available
        if self.kernel is not None and self.kernel.mask is not None:
            display = roi_map.copy()
            display[~self.kernel.mask] = np.nan
            return display

        return roi_map

    @staticmethod
    def _log_detector_image(image: NDArray) -> NDArray:
        """Render nonfinite counts and counts at or below -1 at the zero-count level."""
        counts = np.where(np.isfinite(image) & (image > -1), image, 0.0)
        return np.log10(counts + 1)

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
            self._detector_image = None
            self._set_preview(None)
            self._committed_geometry.clear()
            self._reset_image_controls()
            self.btn_compute_partition.setEnabled(False)
            self.btn_find_beam_center.setEnabled(False)
            self._refresh_partition_controls()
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

            logger.info(
                f"Loaded detector image {shape} without Q-map (missing geometry)"
            )
            return

        if success:
            logger.info(f"Loaded detector image with shape {detector_image.shape}")
            self._detector_image = detector_image
            self._reset_image_controls()
            self._init_threshold_controls(detector_image)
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
            # Title-change listeners can synchronously load a different image.
            self.mark_saved()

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
            # A raw file is no viewer target: the viewer treats None as "every target".
            source = (
                None
                if self._raw_source_path
                else self.kernel.metadata.get("source_file")
            )
            self.mask_applied.emit(mask, self.kernel.seed_mask, source)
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
