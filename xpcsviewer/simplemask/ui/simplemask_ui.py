"""SimpleMask window UI setup.

This module provides the setupUi function for SimpleMaskWindow layout.
"""

import pyqtgraph as pg

# Qt imports via compatibility layer
from xpcsviewer.gui.qt_compat import (
    QAction,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QKeySequence,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStatusBar,
    Qt,
    QTabWidget,
    QToolBar,
    QtWidgets,
    QVBoxLayout,
    QWidget,
)
from xpcsviewer.gui.theme.style_helpers import (
    set_button_style,
    set_density,
    set_settings_panel,
)
from xpcsviewer.simplemask.drawing_tools import DRAWING_TOOLS, ERASER_TOOL
from xpcsviewer.simplemask.outlier_removal import MAX_RINGS
from xpcsviewer.simplemask.partition_options import MODES
from xpcsviewer.simplemask.pyqtgraph_mod import ImageViewROI

# Integer saturation values offered as the high threshold.
THRESHOLD_PRESETS = (
    ("uint8", 255),
    ("int8", 127),
    ("uint16", 65535),
    ("int16", 32767),
    ("uint24", 16777215),
    ("int24", 8388607),
    ("uint32", 4294967295),
    ("int32", 2147483647),
)
# Tab names in index order; the preview/apply/discard buttons are named by tab.
MASK_TABS = ("Files", "Threshold", "Pixel list", "Parameter", "Outliers")
# Wide enough for any preset; the window widens it to cover the image's range.
THRESHOLD_LIMIT = 1e12

# Outlier tab: ring count / box edge in pixels (the tab's count spinbox).
OUTLIER_DEFAULT_NUM = {"Rings": 180, "Boxes": 32}


def setup_ui(window) -> None:
    """Set up the SimpleMask window UI.

    Creates a layout with:
    - Toolbar: Drawing tools, mask actions
    - Left panel: ImageView for detector display with ROI support
    - Right panel: Control panels for tools and parameters
    - Status bar for messages

    Args:
        window: SimpleMaskWindow instance to set up
    """
    # Central widget
    central_widget = QWidget()
    window.setCentralWidget(central_widget)

    # Main layout with splitter for resizable panels
    main_layout = QHBoxLayout(central_widget)
    main_layout.setContentsMargins(4, 4, 4, 4)
    main_layout.setSpacing(4)

    splitter = QSplitter(Qt.Orientation.Horizontal)
    main_layout.addWidget(splitter)

    # Left panel: Image display
    left_panel = QWidget()
    left_layout = QVBoxLayout(left_panel)
    left_layout.setContentsMargins(0, 0, 0, 0)

    frames = QHBoxLayout()
    window.raw_frame_display = QComboBox()
    window.raw_frame_display.addItem("Scattering")
    window.raw_frame_display.addItem("Raw frames", "raw")
    window.raw_frame_display.addItem("Masked raw frames", "masked")
    window.raw_frame_display.setAccessibleName("Detector display")
    window.raw_frame_display.setEnabled(False)
    frames.addWidget(window.raw_frame_display)

    window.raw_frame_start = QSpinBox()
    window.raw_frame_start.setToolTip("Zero-based start frame")
    window.raw_frame_count = QSpinBox()
    window.raw_frame_count.setRange(1, 2_147_483_647)
    for text, control in (
        ("&Start frame", window.raw_frame_start),
        ("Frame &count", window.raw_frame_count),
    ):
        label = QLabel(text)
        label.setBuddy(control)
        frames.addWidget(label)
        frames.addWidget(control)
        control.setEnabled(False)

    window.raw_frame_range_label = QLabel()
    frames.addWidget(window.raw_frame_range_label)
    frames.addStretch()
    left_layout.addLayout(frames)

    # PyQtGraph ImageView with ROI support
    window.image_view = ImageViewROI()
    window.image_view.ui.histogram.hide()  # Hide histogram by default
    window.image_view.ui.roiBtn.hide()  # Hide ROI button (we use our own tools)
    window.image_view.ui.menuBtn.hide()  # Hide menu button
    left_layout.addWidget(window.image_view)

    splitter.addWidget(left_panel)

    # Right panel: Controls
    right_panel = QWidget()
    right_layout = QVBoxLayout(right_panel)
    right_layout.setContentsMargins(4, 4, 4, 4)

    # Info label at top
    window.info_label = QLabel("Load data from XPCS Viewer to begin")
    window.info_label.setWordWrap(True)
    right_layout.addWidget(window.info_label)

    # Geometry Parameters Group
    geometry_group = QGroupBox("Geometry Parameters")
    geometry_layout = QFormLayout(geometry_group)

    # Beam center X
    window.spin_bcx = QDoubleSpinBox()
    # a swung detector's centre can lie far off the image, on either side
    window.spin_bcx.setRange(-1e6, 1e6)
    window.spin_bcx.setDecimals(2)
    window.spin_bcx.setSuffix(" px")
    window.spin_bcx.setToolTip("Beam center X (column)")
    geometry_layout.addRow("Beam X:", window.spin_bcx)

    # Beam center Y
    window.spin_bcy = QDoubleSpinBox()
    window.spin_bcy.setRange(-1e6, 1e6)
    window.spin_bcy.setDecimals(2)
    window.spin_bcy.setSuffix(" px")
    window.spin_bcy.setToolTip("Beam center Y (row)")
    geometry_layout.addRow("Beam Y:", window.spin_bcy)

    # Auto beam-center finder (gradient-based ring refinement)
    window.btn_find_beam_center = QPushButton("Find Beam Center")
    window.btn_find_beam_center.setToolTip(
        "Auto-detect beam center from the diffraction ring pattern"
    )
    geometry_layout.addRow(window.btn_find_beam_center)

    window.btn_goto_max = QPushButton("Go to Maximum")
    window.btn_goto_max.setToolTip(
        "Put the beam center on the brightest unmasked pixel"
    )
    window.btn_swap_xy = QPushButton("Swap X/Y")
    window.btn_swap_xy.setToolTip("Exchange the beam center X and Y values")
    center_row = QHBoxLayout()
    center_row.addWidget(window.btn_goto_max)
    center_row.addWidget(window.btn_swap_xy)
    geometry_layout.addRow(center_row)

    window.spin_beamstop_diameter = QDoubleSpinBox()
    window.spin_beamstop_diameter.setRange(1, 100000)  # narrowed on each load
    window.spin_beamstop_diameter.setDecimals(1)
    window.spin_beamstop_diameter.setSuffix(" px")
    window.spin_beamstop_diameter.setToolTip("Beamstop diameter")
    window.btn_apply_beamstop = QPushButton("Apply Beamstop")
    window.btn_apply_beamstop.setToolTip(
        "Mask a disc of this diameter around the beam center"
    )
    beamstop_row = QHBoxLayout()
    beamstop_row.addWidget(window.spin_beamstop_diameter)
    beamstop_row.addWidget(window.btn_apply_beamstop)
    geometry_layout.addRow("Beamstop:", beamstop_row)

    # Reflection only; the window hides these rows for transmission data
    window.spin_alpha_i = QDoubleSpinBox()
    window.spin_alpha_i.setRange(0.0001, 89.9999)
    window.spin_alpha_i.setDecimals(4)
    window.spin_alpha_i.setSuffix(" deg")
    window.spin_alpha_i.setToolTip("Incident angle")
    geometry_layout.addRow("Incident Angle:", window.spin_alpha_i)

    window.spin_spec_x = QDoubleSpinBox()
    window.spin_spec_x.setRange(-1e6, 1e6)
    window.spin_spec_x.setDecimals(3)
    window.spin_spec_x.setSuffix(" px")
    window.spin_spec_x.setToolTip("Specular spot X (column)")
    geometry_layout.addRow("Specular X:", window.spin_spec_x)

    window.spin_spec_y = QDoubleSpinBox()
    window.spin_spec_y.setRange(-1e6, 1e6)
    window.spin_spec_y.setDecimals(3)
    window.spin_spec_y.setSuffix(" px")
    window.spin_spec_y.setToolTip("Specular spot Y (row)")
    geometry_layout.addRow("Specular Y:", window.spin_spec_y)

    # Detector distance
    window.spin_det_dist = QDoubleSpinBox()
    window.spin_det_dist.setRange(1, 100000)
    window.spin_det_dist.setDecimals(1)
    window.spin_det_dist.setSuffix(" mm")
    window.spin_det_dist.setValue(5000.0)
    window.spin_det_dist.setToolTip("Sample-to-detector distance")
    geometry_layout.addRow("Distance:", window.spin_det_dist)

    # Pixel size
    window.spin_pix_dim = QDoubleSpinBox()
    window.spin_pix_dim.setRange(0.001, 10)
    window.spin_pix_dim.setDecimals(4)
    window.spin_pix_dim.setSuffix(" mm")
    window.spin_pix_dim.setValue(0.075)
    window.spin_pix_dim.setToolTip("Pixel dimension")
    geometry_layout.addRow("Pixel Size:", window.spin_pix_dim)

    # X-ray energy
    window.spin_energy = QDoubleSpinBox()
    window.spin_energy.setRange(0.1, 100)
    window.spin_energy.setDecimals(3)
    window.spin_energy.setSuffix(" keV")
    window.spin_energy.setValue(10.0)
    window.spin_energy.setToolTip("X-ray energy")
    geometry_layout.addRow("Energy:", window.spin_energy)

    # Detector swing angles
    for name, text, axis in (
        ("spin_swing_h", "Swing H:", "horizontal"),
        ("spin_swing_v", "Swing V:", "vertical"),
    ):
        spin = QDoubleSpinBox()
        spin.setRange(-89.9, 89.9)
        spin.setDecimals(6)
        spin.setSuffix(" deg")
        spin.setToolTip(f"Detector swing angle, {axis}")
        setattr(window, name, spin)
        geometry_layout.addRow(text, spin)

    right_layout.addWidget(geometry_group)

    window.mask_tabs = _build_mask_tabs(window)
    right_layout.addWidget(window.mask_tabs)

    # Partition (Q-Binning) Group
    partition_group = QGroupBox("Partition (Q-Binning)")
    partition_layout = QFormLayout(partition_group)

    # Partition mode and axis settings
    window.combo_partition_mode = QComboBox()
    window.combo_partition_mode.addItems(list(MODES))
    window.combo_partition_mode.setToolTip("Pair of axes to partition on")
    partition_layout.addRow("Mode:", window.combo_partition_mode)

    # Filled from the Q-map keys; enabled in general mode only
    for index, name in enumerate(("combo_axis0", "combo_axis1")):
        combo = QComboBox()
        combo.setToolTip(f"Q-map key for axis {index} (general mode)")
        setattr(window, name, combo)
        partition_layout.addRow(f"Axis {index}:", combo)

    window.combo_partition_style = QComboBox()
    window.combo_partition_style.addItems(["linear", "logarithmic"])
    window.combo_partition_style.setToolTip("Bin spacing on axis 0")
    partition_layout.addRow("Style:", window.combo_partition_style)

    # Dynamic bins on axis 0 (the bin rows are relabelled with the axis names)
    window.spin_dq_num = QSpinBox()
    window.spin_dq_num.setRange(1, 1000)
    window.spin_dq_num.setValue(10)
    window.spin_dq_num.setToolTip("Number of dynamic bins on axis 0")
    partition_layout.addRow("Dynamic q:", window.spin_dq_num)

    # Static bins on axis 0
    window.spin_sq_num = QSpinBox()
    window.spin_sq_num.setRange(1, 1000)
    window.spin_sq_num.setValue(100)
    window.spin_sq_num.setToolTip("Number of static bins on axis 0")
    partition_layout.addRow("Static q:", window.spin_sq_num)

    # Dynamic bins on axis 1
    window.spin_dp_num = QSpinBox()
    window.spin_dp_num.setRange(1, 360)
    window.spin_dp_num.setValue(36)
    window.spin_dp_num.setToolTip("Number of dynamic bins on axis 1")
    partition_layout.addRow("Dynamic phi:", window.spin_dp_num)

    # Static bins on axis 1
    window.spin_sp_num = QSpinBox()
    window.spin_sp_num.setRange(1, 360)
    window.spin_sp_num.setValue(360)
    window.spin_sp_num.setToolTip("Number of static bins on axis 1")
    partition_layout.addRow("Static phi:", window.spin_sp_num)

    window.spin_phi_offset = QDoubleSpinBox()
    window.spin_phi_offset.setRange(-180, 180)
    window.spin_phi_offset.setSuffix(" deg")
    window.spin_phi_offset.setToolTip("Offset added to the angular axis")
    partition_layout.addRow("Phi offset:", window.spin_phi_offset)

    window.spin_symmetry_fold = QSpinBox()
    window.spin_symmetry_fold.setRange(1, 360)
    window.spin_symmetry_fold.setToolTip("Symmetry fold of the angular axis")
    partition_layout.addRow("Fold:", window.spin_symmetry_fold)

    window.check_per_group = QCheckBox("Per group")
    window.check_per_group.setToolTip("Bin each applied group on its own")
    partition_layout.addRow(window.check_per_group)

    # Compute Partition button
    partition_buttons_layout = QHBoxLayout()
    window.btn_compute_partition = QPushButton("Compute Partition")
    window.btn_compute_partition.setToolTip(
        "Compute Q-space partition from current settings"
    )
    partition_buttons_layout.addWidget(window.btn_compute_partition)
    partition_layout.addRow(partition_buttons_layout)

    # Save partition to a standalone Q-map file
    save_partition_layout = QHBoxLayout()
    window.btn_save_partition = QPushButton("Save Partition...")
    window.btn_save_partition.setToolTip(
        "Save the partition as a standalone Q-map file"
    )
    save_partition_layout.addWidget(window.btn_save_partition)
    partition_layout.addRow(save_partition_layout)

    # Save a one-page report of the partition
    save_report_layout = QHBoxLayout()
    window.btn_save_report = QPushButton("Save Report...")
    window.btn_save_report.setToolTip(
        "Save a one-page PDF or PNG report of the partition"
    )
    save_report_layout.addWidget(window.btn_save_report)
    partition_layout.addRow(save_report_layout)

    # Show partition overlay toggle
    partition_overlay_layout = QHBoxLayout()
    window.btn_toggle_partition = QPushButton("Show Partition")
    window.btn_toggle_partition.setCheckable(True)
    window.btn_toggle_partition.setToolTip("Toggle the partition overlay in Scattering")
    partition_overlay_layout.addWidget(window.btn_toggle_partition)
    partition_layout.addRow(partition_overlay_layout)

    # Export partition button
    export_layout = QHBoxLayout()
    window.btn_export_partition = QPushButton("Export to Viewer")
    window.btn_export_partition.setToolTip("Export partition to XPCS Viewer")
    export_layout.addWidget(window.btn_export_partition)
    partition_layout.addRow(export_layout)

    right_layout.addWidget(partition_group)

    # Stretch to push remaining controls to bottom
    right_layout.addStretch()

    # Apply theme-aware styling to group boxes and controls
    set_settings_panel(geometry_group)
    set_settings_panel(partition_group)
    set_density(right_panel, "compact")
    set_button_style(window.btn_export_partition, "secondary")
    set_button_style(window.btn_save_partition, "secondary")
    set_button_style(window.btn_save_report, "secondary")
    set_button_style(window.btn_toggle_partition, "secondary")

    # The panel scrolls when the window is short, instead of squeezing its fields.
    right_scroll = QtWidgets.QScrollArea()
    right_scroll.setWidgetResizable(True)
    right_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    right_scroll.setWidget(right_panel)
    right_scroll.setMinimumWidth(
        right_panel.minimumSizeHint().width()
        + right_scroll.verticalScrollBar().sizeHint().width()
    )
    splitter.addWidget(right_scroll)

    # Set splitter sizes (70% image, 30% controls)
    splitter.setSizes([700, 300])
    splitter.setStretchFactor(0, 7)
    splitter.setStretchFactor(1, 3)

    # Store references
    window.splitter = splitter
    window.left_panel = left_panel
    window.right_panel = right_panel
    window.right_layout = right_layout

    # Create menu bar
    _setup_menubar(window)

    # Create toolbar
    _setup_toolbar(window)

    # Status bar
    window.status_bar = QStatusBar()
    window.setStatusBar(window.status_bar)
    window.status_bar.showMessage("Ready")
    # stays when a mouse move or a menu replaces the message
    window.raw_notes_label = QLabel()
    window.raw_notes_label.hide()
    window.status_bar.addPermanentWidget(window.raw_notes_label)

    # Set window properties
    window.setMinimumSize(1000, 700)
    window.resize(1200, 800)


def _action_row(window, tab: str) -> QHBoxLayout:
    """Preview / Apply / Discard buttons of ``tab`` (``btn_<action>_<tab>``)."""
    row = QHBoxLayout()
    for action in ("preview", "apply", "discard"):
        button = QPushButton(action.capitalize())
        setattr(window, f"btn_{action}_{tab}", button)
        row.addWidget(button)
    return row


def _bound_row(window, name: str, label: str) -> QHBoxLayout:
    """``chk_threshold_<name>`` enabling ``spin_threshold_<name>``."""
    check = QCheckBox(label)
    spin = QDoubleSpinBox()
    spin.setDecimals(6)
    spin.setRange(-THRESHOLD_LIMIT, THRESHOLD_LIMIT)
    spin.setEnabled(False)
    check.toggled.connect(spin.setEnabled)
    setattr(window, f"chk_threshold_{name}", check)
    setattr(window, f"spin_threshold_{name}", spin)
    row = QHBoxLayout()
    row.addWidget(check)
    row.addWidget(spin, 1)
    return row


def _build_mask_tabs(window) -> QTabWidget:
    """Files / Threshold / Pixel list / Parameter / Outliers mask tabs."""
    tabs = QTabWidget()
    pages = {name: QWidget() for name in MASK_TABS}
    for name, page in pages.items():
        tabs.addTab(page, name)

    files = QVBoxLayout(pages["Files"])
    window.btn_import_mask = QPushButton("Import Mask...")
    window.btn_import_mask.setToolTip(
        "Apply a mask from an HDF5 or TIFF file (> 0 = valid)"
    )
    window.btn_load_blemish = QPushButton("Load Blemish...")
    window.btn_load_blemish.setToolTip(
        "Apply a blemish mask from an HDF5 or TIFF file; its source is recorded"
    )
    files.addWidget(window.btn_import_mask)
    files.addWidget(window.btn_load_blemish)
    files.addStretch()

    threshold = QVBoxLayout(pages["Threshold"])
    threshold.addLayout(_bound_row(window, "low", "Low (exclude below)"))
    threshold.addLayout(_bound_row(window, "high", "High (exclude at or above)"))
    window.combo_threshold_preset = QComboBox()
    window.combo_threshold_preset.addItem("High preset...", None)
    for name, value in THRESHOLD_PRESETS:
        window.combo_threshold_preset.addItem(f"{name} ({value})", float(value))
    threshold.addWidget(window.combo_threshold_preset)
    threshold.addLayout(_action_row(window, "threshold"))
    threshold.addStretch()

    pixels = QVBoxLayout(pages["Pixel list"])
    window.text_pixels = QtWidgets.QPlainTextEdit()
    window.text_pixels.setPlaceholderText("x y pairs, e.g. 12 40, (7, 9)")
    window.text_pixels.setMaximumHeight(80)
    pixels.addWidget(window.text_pixels)
    window.chk_pixels_row_col = QCheckBox("row, col order")
    window.chk_pixels_one_based = QCheckBox("1-based")
    options = QHBoxLayout()
    options.addWidget(window.chk_pixels_row_col)
    options.addWidget(window.chk_pixels_one_based)
    pixels.addLayout(options)
    window.btn_pixels_load = QPushButton("Load File...")
    window.label_pixels_count = QLabel("")
    loading = QHBoxLayout()
    loading.addWidget(window.btn_pixels_load)
    loading.addWidget(window.label_pixels_count, 1)
    pixels.addLayout(loading)
    pixels.addLayout(_action_row(window, "pixels"))
    pixels.addStretch()

    parameter = QVBoxLayout(pages["Parameter"])
    window.table_parameter = QtWidgets.QTableWidget(0, 5)
    window.table_parameter.setHorizontalHeaderLabels(
        ["Map", "Logic", "Begin", "End", "Unit"]
    )
    window.table_parameter.setMaximumHeight(130)
    parameter.addWidget(window.table_parameter)
    rows = QHBoxLayout()
    window.btn_add_parameter_row = QPushButton("Add Row")
    window.btn_remove_parameter_row = QPushButton("Remove Row")
    rows.addWidget(window.btn_add_parameter_row)
    rows.addWidget(window.btn_remove_parameter_row)
    parameter.addLayout(rows)
    parameter.addLayout(_action_row(window, "parameter"))
    parameter.addStretch()

    outliers = QVBoxLayout(pages["Outliers"])
    form = QFormLayout()
    window.combo_outlier_target = QComboBox()
    window.combo_outlier_target.addItems(["Rings", "Boxes"])
    window.combo_outlier_method = QComboBox()
    window.combo_outlier_method.addItems(["Percentile", "MAD"])
    window.label_outlier_num = QLabel("Rings")
    window.spin_outlier_num = QSpinBox()
    window.spin_outlier_num.setRange(1, MAX_RINGS)
    window.spin_outlier_num.setValue(OUTLIER_DEFAULT_NUM["Rings"])
    window.spin_outlier_cutoff = QDoubleSpinBox()
    window.spin_outlier_cutoff.setRange(0.1, 1000.0)
    window.spin_outlier_cutoff.setDecimals(2)
    window.spin_outlier_cutoff.setSingleStep(0.5)
    window.spin_outlier_cutoff.setValue(3.0)
    window.spin_outlier_cutoff.setToolTip(
        "Flag pixels this many spreads from the centre"
    )
    form.addRow("Target", window.combo_outlier_target)
    form.addRow("Method", window.combo_outlier_method)
    form.addRow(window.label_outlier_num, window.spin_outlier_num)
    form.addRow("Cutoff", window.spin_outlier_cutoff)
    outliers.addLayout(form)
    window.btn_outlier_region = QPushButton("Draw Region")
    window.btn_outlier_region.setCheckable(True)
    window.btn_outlier_region.setEnabled(False)  # Boxes only
    window.btn_outlier_region.setToolTip(
        "Boxes only: limit the box grid to a rectangle (removed on Apply)"
    )
    outliers.addWidget(window.btn_outlier_region)
    outliers.addLayout(_action_row(window, "outliers"))
    window.plot_outliers = pg.PlotWidget()
    window.plot_outliers.setMaximumHeight(140)
    window.plot_outliers.setLogMode(y=True)
    window.plot_outliers.addLegend(offset=(5, 5))
    outliers.addWidget(window.plot_outliers)
    outliers.addStretch()
    return tabs


def _setup_toolbar(window) -> None:
    """Set up the main toolbar with drawing tools and actions.

    Args:
        window: SimpleMaskWindow instance
    """
    toolbar = QToolBar("Main Toolbar")
    toolbar.setMovable(False)
    window.addToolBar(toolbar)

    # Drawing tool actions
    window.tool_actions = {}
    for tool_key, tool in DRAWING_TOOLS.items():
        action = QAction(tool.name, window)
        action.setToolTip(tool.tooltip)
        action.setCheckable(True)
        if tool.shortcut:
            action.setShortcut(QKeySequence(tool.shortcut))
        window.tool_actions[tool_key] = action
        toolbar.addAction(action)

    # Mode of the next shape drawn with the five shape tools (Eraser is always "erase")
    window.combo_draw_mode = QComboBox()
    window.combo_draw_mode.addItem("Exclude", "exclusive")
    window.combo_draw_mode.addItem("Include", "inclusive")
    window.combo_draw_mode.setToolTip(
        "Exclude masks the shape; Include keeps only the shapes drawn "
        "(each separate shape becomes a group)"
    )
    toolbar.addWidget(window.combo_draw_mode)

    toolbar.addSeparator()

    # Eraser action
    window.action_eraser = QAction(ERASER_TOOL.name, window)
    window.action_eraser.setToolTip(ERASER_TOOL.tooltip)
    window.action_eraser.setCheckable(True)
    if ERASER_TOOL.shortcut:
        window.action_eraser.setShortcut(QKeySequence(ERASER_TOOL.shortcut))
    toolbar.addAction(window.action_eraser)

    toolbar.addSeparator()

    # Apply drawing action
    window.action_apply = QAction("Apply", window)
    window.action_apply.setToolTip("Apply all drawings to mask")
    toolbar.addAction(window.action_apply)

    toolbar.addSeparator()

    # Mask actions
    window.action_undo = QAction("Undo", window)
    window.action_undo.setShortcut(QKeySequence.StandardKey.Undo)
    window.action_undo.setToolTip("Undo last mask change (Ctrl+Z)")
    toolbar.addAction(window.action_undo)

    window.action_redo = QAction("Redo", window)
    window.action_redo.setShortcut(QKeySequence.StandardKey.Redo)
    window.action_redo.setToolTip("Redo mask change (Ctrl+Y)")
    toolbar.addAction(window.action_redo)

    # Reset action
    window.action_reset = QAction("Reset", window)
    window.action_reset.setToolTip("Reset mask to initial state")
    toolbar.addAction(window.action_reset)

    toolbar.addSeparator()

    # Apply to Viewer button
    window.action_apply_viewer = QAction("Apply to Viewer", window)
    window.action_apply_viewer.setToolTip(
        "Export current mask to XPCS Viewer for analysis"
    )
    toolbar.addAction(window.action_apply_viewer)

    toolbar.addSeparator()

    # Generate Q-Map action
    window.action_generate_qmap = QAction("Generate Q-Map", window)
    window.action_generate_qmap.setToolTip("Compute Q-map from geometry parameters")
    toolbar.addAction(window.action_generate_qmap)

    # Toggle Q-Map overlay
    window.action_toggle_qmap = QAction("Show Q-Map", window)
    window.action_toggle_qmap.setCheckable(True)
    window.action_toggle_qmap.setToolTip("Toggle the Q-map overlay in Scattering")
    toolbar.addAction(window.action_toggle_qmap)

    toolbar.addSeparator()

    # Toggle mask overlay
    window.action_toggle_mask = QAction("Show Mask", window)
    window.action_toggle_mask.setCheckable(True)
    window.action_toggle_mask.setToolTip("Toggle the mask overlay in Scattering")
    toolbar.addAction(window.action_toggle_mask)

    toolbar.addSeparator()

    window.action_show_center = QAction("Show Centre", window)
    window.action_show_center.setCheckable(True)
    window.action_show_center.setChecked(True)
    window.action_show_center.setToolTip("Mark the beam centre on the image")
    toolbar.addAction(window.action_show_center)

    window.action_log_scale = QAction("Log Scale", window)
    window.action_log_scale.setCheckable(True)
    window.action_log_scale.setChecked(True)
    window.action_log_scale.setToolTip("Show log10(counts + 1); off shows counts")
    toolbar.addAction(window.action_log_scale)

    window.combo_colormap = QComboBox()
    window.combo_colormap.addItems(
        ["Default", "viridis", "jet", "gray", "magma", "plasma", "inferno"]
    )
    window.combo_colormap.setToolTip("Image colormap")
    window.combo_colormap.setAccessibleName("Colormap")
    toolbar.addWidget(window.combo_colormap)

    window.toolbar = toolbar


def _setup_menubar(window) -> None:
    """Set up the menu bar with File menu.

    Args:
        window: SimpleMaskWindow instance
    """
    menubar = window.menuBar()

    # File menu
    file_menu = menubar.addMenu("&File")

    # Save Mask action
    window.action_save_mask = QAction("&Save Mask...", window)
    window.action_save_mask.setShortcut(QKeySequence.StandardKey.Save)
    window.action_save_mask.setToolTip("Save mask to an HDF5 or TIFF file (Ctrl+S)")
    file_menu.addAction(window.action_save_mask)

    # Load Mask action
    window.action_load_mask = QAction("&Load Mask...", window)
    window.action_load_mask.setShortcut(QKeySequence.StandardKey.Open)
    window.action_load_mask.setToolTip("Load mask from an HDF5 or TIFF file (Ctrl+O)")
    file_menu.addAction(window.action_load_mask)

    # Open Raw File action
    window.action_open_raw_file = QAction("Open &Raw File...", window)
    window.action_open_raw_file.setToolTip(
        "Open a raw detector file (HDF5) directly, independent of XPCS Viewer"
    )
    file_menu.addAction(window.action_open_raw_file)

    file_menu.addSeparator()

    # Apply to Viewer action
    window.action_apply_to_viewer = QAction("&Apply to Viewer", window)
    window.action_apply_to_viewer.setToolTip("Export current mask to XPCS Viewer")
    file_menu.addAction(window.action_apply_to_viewer)

    file_menu.addSeparator()

    # Close action
    window.action_close = QAction("&Close", window)
    window.action_close.setShortcut(QKeySequence.StandardKey.Close)
    window.action_close.setToolTip("Close mask editor window")
    file_menu.addAction(window.action_close)

    window.file_menu = file_menu
