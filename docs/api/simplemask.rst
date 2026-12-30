==========
SimpleMask
==========

The ``xpcsviewer.simplemask`` module provides mask editing and Q-map functionality
for XPCS analysis.

Module Overview
===============

.. automodule:: xpcsviewer.simplemask
   :members:
   :undoc-members:
   :show-inheritance:

SimpleMaskWindow
================

The main window class for mask editing.

.. autoclass:: xpcsviewer.simplemask.SimpleMaskWindow
   :members:
   :undoc-members:
   :show-inheritance:

   **Signals**

   .. py:attribute:: mask_exported
      :type: Signal(np.ndarray)

      Emitted when mask is exported to XPCS Viewer.

   .. py:attribute:: qmap_exported
      :type: Signal(dict)

      Emitted when partition is exported to XPCS Viewer.

   **Key Methods**

   .. py:method:: load_from_viewer(detector_image, metadata)

      Load detector image and metadata from XPCS Viewer.

      :param detector_image: 2D numpy array of detector data
      :param metadata: Dictionary with geometry parameters (bcx, bcy, det_dist, pix_dim, energy)

   .. py:method:: export_mask_to_viewer()

      Export current mask via mask_exported signal.

   .. py:method:: export_partition_to_viewer()

      Export current partition via qmap_exported signal.

SimpleMaskKernel
================

Core computation logic for mask operations.

.. autoclass:: xpcsviewer.simplemask.simplemask_kernel.SimpleMaskKernel
   :members:
   :no-index:

   **Key Methods**

   .. py:method:: read_data(det_image, parameters)

      Initialize kernel with detector data and geometry.

   .. py:method:: add_drawing(drawing_type, params)

      Add a drawing ROI to the kernel.

      :param drawing_type: One of 'rectangle', 'circle', 'polygon', 'line', 'ellipse'
      :param params: Dictionary with ROI parameters

   .. py:method:: apply_drawing(inclusive=False)

      Apply all drawings to create/update the mask.

   .. py:method:: mask_action(action='apply')

      Perform mask action (apply, undo, redo, reset).

   .. py:method:: compute_partition(mode="q-phi", dq_num=10, sq_num=100, dp_num=36, sp_num=360, style="linear", phi_offset=0.0, symmetry_fold=1, *, options=None)

      Compute Q-space partition for correlation analysis. Pass either the
      arguments below or ``options``, a ``PartitionOptions`` object. Each static
      count must be a multiple of its dynamic count; other values raise
      ``PartitionValidationError``. Pixels with a non-finite axis value, outside
      every group in a per-group partition, or with axis 0 ``<= 0`` in
      logarithmic style, are left out of the partition's ``mask``; the editor's
      mask is unchanged.

      :param mode: ``"q-phi"``, ``"x-y"``, ``"ellipse"`` (fitted to the valid
                   pixels) or ``"A-B"`` for two Q-map keys
      :param dq_num: Number of dynamic bins on axis 0
      :param sq_num: Number of static bins on axis 0
      :param dp_num: Number of dynamic bins on axis 1
      :param sp_num: Number of static bins on axis 1
      :param style: Axis 0 binning, ``"linear"`` or ``"logarithmic"``
      :param phi_offset: Offset in degrees of an angular axis
      :param symmetry_fold: Symmetry fold of an angular axis
      :param options: A ``PartitionOptions`` object, in place of all the arguments
                      above
      :returns: Dictionary with partition data, or ``None`` without data

   .. py:method:: save_mask(file_path)

      Save mask to HDF5 file.

   .. py:method:: load_mask(file_path)

      Load mask from HDF5 file.

Q-Map Module
============

Q-map computation from detector geometry.

.. automodule:: xpcsviewer.simplemask.qmap
   :members:
   :no-index:

   **Key Functions**

   .. py:function:: compute_qmap(stype, metadata)

      Compute Q-map for detector geometry.

      :param stype: ``"Transmission"`` or ``"Reflection"``
      :param metadata: ``energy`` (keV), ``bcx``, ``bcy`` (beam center column
          and row, pixels), ``shape`` (rows, cols), ``pix_dim`` (mm) and
          ``det_dist`` (mm). Reflection also requires ``alpha_i_deg`` and
          ``specular_x``, ``specular_y`` (specular spot column and row, pixels).
      :returns: Tuple of (qmap, units) dictionaries

Area Mask Module
================

Mask assembly with undo/redo history.

.. automodule:: xpcsviewer.simplemask.area_mask
   :members:
   :no-index:

   **Key Classes**

   .. py:class:: MaskAssemble

      Manages mask with undo/redo history.

      .. py:method:: apply(mask_component)

         Apply a mask component and add to history.

      .. py:method:: undo()

         Undo the last mask change.

      .. py:method:: redo()

         Redo a previously undone change.

      .. py:method:: reset()

         Reset mask to initial state.

      .. py:method:: get_mask()

         Get the current combined mask.

Drawing Tools Module
====================

Tool definitions for mask drawing.

.. automodule:: xpcsviewer.simplemask.drawing_tools
   :members:
   :no-index:

   **Available Tools**

   * ``DRAWING_TOOLS['rectangle']`` - Rectangle ROI
   * ``DRAWING_TOOLS['circle']`` - Circle ROI
   * ``DRAWING_TOOLS['polygon']`` - Polygon ROI
   * ``DRAWING_TOOLS['line']`` - Line ROI with width
   * ``DRAWING_TOOLS['ellipse']`` - Ellipse ROI
   * ``ERASER_TOOL`` - Eraser (inclusive mode)

Utils Module
============

Partition utilities for Q-binning.

.. automodule:: xpcsviewer.simplemask.utils
   :members:
   :no-index:

PyQtGraph Modifications
=======================

Custom ROI classes for drawing tools.

.. automodule:: xpcsviewer.simplemask.pyqtgraph_mod
   :members:
   :no-index:

   **Key Classes**

   .. py:class:: LineROI

      Custom line ROI with adjustable width for mask drawing.

Calibration Module
==================

Beam center refinement and detector geometry calibration utilities.

.. automodule:: xpcsviewer.simplemask.calibration
   :members:
   :no-index:

Raw File Reader
================

Qt-free reader stack for loading raw detector files directly (bypassing
pre-processed XPCS HDF5 output), dispatched by beamline. The GUI and CLI offer
``APS_8IDI`` (HDF5, IMM, Rigaku), ``APS_9IDD`` (HDF5, reflection) and
``NativeFiles`` (TIFF, placeholder geometry). Timepix files under ``APS_8IDI``
need the separate package ``timepix_dataset``; the averaged frame range is
unknown, there is no frame preview, and it is untested with the real package or
a real file.

An ``APS_8IDI`` file that does not hold its own metadata takes the geometry from a
metadata file in the same folder: ``<name>_metadata.hdf`` for ``<name>.h5``,
``<name>.bin.000`` or ``<name>_00001-01000.imm``, or the folder's only
``*_metadata.hdf``. If there are several and none has that name, the geometry is a
placeholder. A reader note says why, or names a metadata file of another name.

The ``APS_9IDD`` geometry has not been independently calibrated: the direct-beam
and specular pixels are the ones recorded in the file. Only the direction from
the direct beam to the specular pixel enters the Q-map, so the specular pixel
shown in the editor need not be where the reflected beam is. A raw file without an incident energy needs
a metadata file in the same folder: ``<name>_metadata.hdf`` for ``<name>.h5``, or
the folder's only ``*_metadata.hdf``. A value labelled with a unit other than m,
keV or degrees is refused.

.. automodule:: xpcsviewer.simplemask.reader
   :members:
   :no-index:

.. autoclass:: xpcsviewer.simplemask.reader.base_reader.FileReader
   :members:
   :no-index:

.. autoclass:: xpcsviewer.simplemask.reader.base_reader.LoaderReader
   :members:
   :no-index:

.. autoclass:: xpcsviewer.simplemask.reader.beamlines.aps_8idi.APS8IDIReader
   :members:
   :no-index:

.. autoclass:: xpcsviewer.simplemask.reader.beamlines.aps_9idd.APS9IDDReader
   :members:
   :no-index:

.. autoclass:: xpcsviewer.simplemask.reader.formats.base.ScatteringDataset
   :members:
   :no-index:

.. autoclass:: xpcsviewer.simplemask.reader.formats.hdf.HdfDataset
   :members:
   :no-index:

.. automodule:: xpcsviewer.simplemask.reader.adapter
   :members:
   :no-index:

.. automodule:: xpcsviewer.simplemask.reader.metadata
   :members:
   :no-index:

.. automodule:: xpcsviewer.simplemask.reader.io_utils
   :members:
   :no-index:

.. autoclass:: xpcsviewer.simplemask.reader.exceptions.RawDataReadError
   :no-index:

Raw File Load Worker
=====================

Off-GUI-thread worker that runs a raw-file read through the reader stack
and adapts the result to :class:`~xpcsviewer.simplemask.simplemask_kernel.SimpleMaskKernel`'s
metadata schema.

.. automodule:: xpcsviewer.simplemask.raw_file_worker
   :members:
   :no-index:
