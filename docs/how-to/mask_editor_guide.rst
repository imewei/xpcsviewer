=================
Mask Editor Guide
=================

Task-oriented reference for the Mask Editor (SimpleMask) GUI. For a
learning-oriented tutorial that explains concepts step by step, see
:doc:`/tutorials/mask_editor`.

.. include:: /_includes/mask_editor_overview.rst

Launching the Mask Editor
=========================

1. Load an HDF5 file in XPCS Viewer
2. Click the toolbar button whose tooltip is **Open Mask Editor window**
3. The SimpleMask window opens with the detector image

If no file is loaded, the Mask Editor opens with an empty canvas.

Opening and Browsing Raw Frames
===============================

Choose **File > Open Raw File...**, pick the file type in the dialog's filter
list, and select the file. Then select the frame range used to create the
scattering image.

* **APS 8-ID-I HDF5** and **APS 9-ID-D HDF5 (reflection)**: ``.h5``,
  ``.hdf5``, ``.hdf``.
* **APS 8-ID-I IMM**: ``.imm``.
* **APS 8-ID-I Rigaku**: ``.bin``, ``.bix`` and 3M sets ``.bin.000`` to
  ``.bin.005``. Pick any one file of a 3M set to load all six. The frames in
  a Rigaku file must be in order. The gaps between the modules of a 3M set
  start masked. A Rigaku load sets the preview
  **Frame count** to 100, or to the number of frames if there are fewer.
* **APS 8-ID-I Timepix (optional package)**: ``.tpx`` and ``.tpx.000``. Needs
  the separate package ``timepix_dataset``. The averaged frame range is unknown
  and there is no frame preview. The package itself decides which frames
  **Representative sample** averages. Not tested with the real package or a real
  file.
* **TIFF image (enter geometry by hand)**: ``.tif``, ``.tiff``, a single image
  or a grayscale stack. A TIFF carries no geometry, so enter it by hand.

Notes from the reader, such as data it left out, appear in the status bar.
**Reader notes** at its right end stays while the file is open; point at it to
read them in full.

The frame range:

* **Representative sample** averages the first 1,000 frames or the first
  fifth of the stack, whichever is larger, up to the full stack.
* **All frames** averages the full stack.
* **Custom** averages from a zero-based start frame for the specified count.
  Use a count of ``0`` to average all remaining frames. If a positive count
  extends past the end of the stack, the average stops at the final frame.

For a frame stack, choose **Raw frames** or **Masked raw frames** above the
image. Set **Start frame** and **Frame count** to preview an average from the
full stack. A count of ``1`` previews a single frame. The range label shows
the frames read, stopping at the final frame when necessary. Use **Scattering**
to return to the opening average.

You can draw and apply masks while browsing. **Masked raw frames** darkens
the excluded pixels using the current Boolean mask. The mask, Q-map, and
partition overlay toggles control the **Scattering** view. The opening
average remains the input for mask calculations and beam center calibration.

Drawing Tools
=============

The toolbar provides several drawing tools for creating mask regions:

.. include:: /_includes/drawing_tools_table.rst

Tool Modes
----------

* **Exclusive mode** (default): Drawn regions are excluded from analysis (masked out)
* **Inclusive mode** (Eraser): Drawn regions are included in analysis (unmask)

Creating Masks
==============

Basic Workflow
--------------

1. Select a drawing tool from the toolbar
2. Draw on the detector image to define mask regions
3. Click **Apply Drawing** to apply the ROIs to the mask
4. Toggle **Show Mask** to visualize masked regions (semi-transparent red overlay)

The mask shows excluded regions in red. Pixels in masked regions will be ignored during
XPCS correlation analysis.

Undo/Redo
---------

* **Undo** (``Ctrl+Z``): Revert the last mask change
* **Redo** (``Ctrl+Y``): Restore an undone change
* **Reset**: Clear all mask changes and return to initial state

Saving and Loading Masks
========================

Save Mask
---------

1. Click **File > Save Mask...** (``Ctrl+S``)
2. Choose a location and filename (HDF5 ``.h5``/``.hdf5`` or TIFF ``.tif``/``.tiff``)
3. The mask is saved with shape information and version metadata

Load Mask
---------

1. Click **File > Load Mask...** (``Ctrl+O``)
2. Select a mask file (HDF5 or TIFF; see *Mask file layouts* in the tutorial)
3. The mask dimensions are validated against the current detector shape
4. If dimensions match, the mask is loaded and displayed

.. note::
   A mask that cannot be loaded (wrong shape, unsupported file) is reported in
   the status bar and the log, and the current mask is kept. A transposed mask
   is accepted. Ensure the mask was created for the same detector geometry.

Geometry Parameters
===================

The right panel provides geometry parameter inputs for Q-map computation:

.. include:: /_includes/geometry_parameters_table.rst

These values are automatically populated from the loaded HDF5 file metadata when available.

Q-Map Generation
================

The Q-map shows the momentum transfer (Q) value at each detector pixel.

Generate Q-Map
--------------

1. Verify or adjust the geometry parameters
2. Click **Generate Q-Map**
3. Toggle **Show Q-Map** to display the Q-map overlay

The Q-map is color-coded from low Q (dark) to high Q (bright).

Q-Binning (Partition)
=====================

Partition divides the detector into Q-bins for correlation analysis.

Partition Parameters
--------------------

.. list-table::
   :widths: 20 15 40
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - Dynamic Q
     - 10
     - Number of dynamic Q-bins (for g2 analysis)
   * - Static Q
     - 100
     - Number of static Q-bins (finer resolution)
   * - Dynamic Phi
     - 36
     - Number of azimuthal bins for dynamic analysis
   * - Static Phi
     - 360
     - Number of azimuthal bins for static analysis

Compute Partition
-----------------

1. Set the partition parameters
2. Click **Compute Partition**
3. Toggle **Show Partition** to display the partition overlay

The partition overlay shows color-coded Q-bins.

Exporting to XPCS Viewer
========================

Export Mask
-----------

Click **Apply to Viewer** in the toolbar to send the current mask to XPCS Viewer.
The mask will be used for subsequent analysis operations.

Export Partition
----------------

Click **Export to Viewer** in the Partition panel to send the Q-map partition to XPCS Viewer.
This includes:

* Dynamic ROI map (for g2 correlation)
* Static ROI map (for static analysis)
* Beam center coordinates
* Mask array

Keyboard Shortcuts
==================

.. list-table::
   :widths: 20 40
   :header-rows: 1

   * - Shortcut
     - Action
   * - ``Ctrl+S``
     - Save mask
   * - ``Ctrl+O``
     - Load mask
   * - ``Ctrl+Z``
     - Undo
   * - ``Ctrl+Y``
     - Redo
   * - ``Ctrl+W``
     - Close window
   * - ``R``
     - Rectangle tool
   * - ``C``
     - Circle tool
   * - ``P``
     - Polygon tool
   * - ``L``
     - Line tool
   * - ``E``
     - Ellipse tool
   * - ``X``
     - Eraser tool

Troubleshooting
===============

Mask dimension mismatch
-----------------------

If you see "Mask dimensions do not match" when loading a mask:

* The mask was created for a different detector size
* Recreate the mask with the current detector geometry

Q-map not displaying
--------------------

* Ensure data is loaded (not empty canvas)
* Click **Generate Q-Map** first before toggling display
* Verify geometry parameters are reasonable values

Performance with large detectors
--------------------------------

For detectors larger than 2048x2048:

* Partition computation may take several seconds
* The status bar shows progress during computation
* Performance is optimized for up to 4096x4096 images

See Also
========

- :doc:`/tutorials/mask_editor` -- Step-by-step mask editor tutorial
- :doc:`/tutorials/fitting_guide` -- G2 fitting workflow
- :doc:`/api/index` -- Python API reference
