Mask Editor and Q-Map Tutorial
===============================

This tutorial shows how to use the SimpleMask module to create detector masks,
compute Q-maps from geometry metadata, and generate Q-space partitions for
XPCS analysis.

.. admonition:: What you'll learn

   - Initialize the SimpleMask kernel in headless (no-GUI) mode
   - Load detector data with geometry metadata
   - Inspect and visualize the Q-map
   - Create and modify masks programmatically
   - Save and load masks in HDF5 or TIFF format
   - Compute Q-phi partitions for correlation analysis
   - Validate Q-map data with the schema system

For a task-oriented reference of the GUI tools and shortcuts, see
:doc:`/how-to/mask_editor_guide`.

Overview
--------

The mask editor pipeline has three stages:

1. **Load detector data** -- Provide a 2D detector image and geometry metadata.
2. **Create a mask** -- Mark bad pixels, beamstop regions, and detector gaps.
3. **Compute partition** -- Bin the detector into Q-phi regions for correlation.

The kernel class :class:`~xpcsviewer.simplemask.simplemask_kernel.SimpleMaskKernel`
handles all computation. The GUI-level ``SimpleMaskWindow`` wraps it with
interactive drawing tools.

Step 1 -- Initialize the Kernel
---------------------------------

The kernel can run without a GUI, which is useful for scripted pipelines and
batch processing:

.. code-block:: python

   import numpy as np
   from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

   # Create kernel without GUI handles (headless mode)
   kernel = SimpleMaskKernel(pg_hdl=None, infobar=None)

Step 2 -- Load Detector Data
------------------------------

Provide a detector image and a metadata dictionary describing the geometry.
The geometry parameters control how pixel positions are converted to Q values:

.. code-block:: python

   # Example: 256x256 detector with synthetic data
   detector_image = np.random.poisson(lam=100, size=(256, 256)).astype(np.float64)

   metadata = {
       "bcx": 128.0,        # Beam center X (column), pixels
       "bcy": 128.0,        # Beam center Y (row), pixels
       "det_dist": 5000.0,  # Detector distance, mm
       "pix_dim": 0.075,    # Pixel size, mm
       "energy": 10.0,      # X-ray energy, keV
       "stype": "Transmission",
   }

   success = kernel.read_data(detector_image, metadata)
   print(f"Data loaded: {success}")
   print(f"Detector shape: {kernel.shape}")
   print(f"Q-map keys: {list(kernel.qmap.keys())}")

The :meth:`~xpcsviewer.simplemask.simplemask_kernel.SimpleMaskKernel.read_data`
method automatically computes the Q-map from the geometry and initializes a
mask of all ones (all pixels valid).

Geometry Parameters
~~~~~~~~~~~~~~~~~~~~

.. include:: /_includes/geometry_parameters_table.rst

Step 3 -- Inspect the Q-Map
-----------------------------

The ``qmap`` dictionary contains momentum-transfer and angle maps. Visualizing
the Q-map helps verify that the geometry parameters are correct -- the Q rings
should be centered on the beam position:

.. code-block:: python

   import matplotlib.pyplot as plt

   fig, axes = plt.subplots(1, 3, figsize=(14, 4))

   # Q magnitude map
   im0 = axes[0].imshow(kernel.qmap["q"], origin="lower")
   axes[0].set_title(f"Q ({kernel.qmap_unit['q']})")
   plt.colorbar(im0, ax=axes[0])

   # Azimuthal angle map
   im1 = axes[1].imshow(kernel.qmap["phi"], origin="lower")
   axes[1].set_title(f"phi ({kernel.qmap_unit['phi']})")
   plt.colorbar(im1, ax=axes[1])

   # Detector image
   im2 = axes[2].imshow(np.log1p(detector_image), origin="lower")
   axes[2].set_title("log(1 + I)")
   plt.colorbar(im2, ax=axes[2])

   plt.tight_layout()
   plt.show()

Step 4 -- Modify the Mask
---------------------------

The mask is a boolean array where ``True`` means valid (unmasked). You modify
it by setting regions to ``False`` to exclude them from analysis. Common
reasons to mask pixels include beamstop shadows, dead pixels, and hot pixels:

.. code-block:: python

   # Mask a rectangular beamstop region
   kernel.mask[120:136, 120:136] = False

   # Mask pixels with zero counts
   kernel.mask[detector_image == 0] = False

   # Mask hot pixels (intensity > threshold)
   hot_threshold = np.percentile(detector_image, 99.9)
   kernel.mask[detector_image > hot_threshold] = False

   valid_pixels = kernel.mask.sum()
   total_pixels = kernel.mask.size
   print(f"Valid pixels: {valid_pixels}/{total_pixels} "
         f"({100 * valid_pixels / total_pixels:.1f}%)")

In the GUI, you use the drawing tools instead of array indexing:

.. include:: /_includes/drawing_tools_table.rst

Mask editing
~~~~~~~~~~~~

The mask panel of the editor has the tabs **Files**, **Threshold**,
**Pixel list**, **Parameter** and **Outliers**. Each of the last four has
**Preview**, **Apply** and **Discard**: Preview shows the pixels the edit would
newly exclude in red without changing the mask, Apply commits them as one undo
step, Discard drops the preview. Only one preview exists at a time, and
**Apply** is enabled only on the tab that owns it. Changing an input of a tab,
switching tabs, or any other mask change drops the preview.

**Polarity.** ``True`` (or a file value ``> 0``) is a valid pixel; ``False``
(a file value ``<= 0``) is masked. Masks are written with 1 for valid and 0 for
masked.

**Refused Apply.** An Apply (drawings, threshold, pixel list, parameter,
outliers, or an imported mask or blemish file) that would leave no valid pixel
is refused with a status-bar message and changes nothing; pending drawings stay
on the image.

**Threshold.** *Low* excludes pixels below the value and *High* excludes pixels
at or above it. A NaN pixel fails every comparison, so either bound excludes it;
positive infinity is excluded by *High* only and negative infinity by *Low* only.
The status bar reports how many non-finite pixels the Apply newly excluded, also
when that is none. The bounds start at the
finite image minimum (rounded down to the spin box precision) and the first value
above the maximum that survives the spin box rounding and, for a float32 image,
the narrowing to float32, so enabling a bound at its start value excludes no
finite pixel.

**Pixel list.** Pixels are typed or loaded as pairs of integers. By default a
pair is ``x y``, that is ``column row``, counted from zero. *row, col order*
reads a pair as ``row column``, and *1-based* subtracts one from every value.
Brackets, parentheses, commas and whitespace all separate values. An integer
may be typed as ``3``, ``3.0`` or ``1e2``; a value that is not exactly an
integer (``2.5``, ``2.9999999999999999``), a value that is not plain ASCII
decimal notation (``1_0``), an odd number of values, or a pixel outside the
detector is an error that names the value as typed; nothing is rounded or
clipped. Duplicate pixels count once. A text or CSV file may start with a UTF-8
byte order mark. A file may be ``.txt`` or ``.csv`` (same syntax) or ``.json`` as
``{"Bad pixels": [{"Pixel": [x, y]}, ...]}``, read with the same two options.

**Mask file layouts.** *Writing*: an HDF5 file holds a ``uint8`` dataset
``/mask`` (LZF-compressed, 1 valid, 0 masked); the attributes ``shape`` and
``version`` belong to the file root, not to ``/mask``. A TIFF holds one LZW-compressed ``uint8`` page with the same
values. *Reading* accepts a single-page TIFF (not a ``MINISWHITE`` one, where 0
is white and the polarity would be inverted), or an HDF5 file with a dataset of
shape ``(H, W)``, ``(W, H)``, ``(1, H, W)`` or ``(1, W, H)`` at most five levels deep, of
type bool, integer or float (a float dataset must be finite). The paths
``/qmap/mask``, ``/xpcs/qmap/mask`` and ``/mask`` are listed first; when the
file has several candidates the editor asks which dataset to use, and nothing
is chosen silently. An array that is the exact transpose of the detector shape
is transposed back and the status bar says so; an ``(H, W)`` array of a square
detector is taken as written. **Load Blemish** reads the same layouts and
records the file and dataset, which are saved with the partition as
``blemish_sources``.

**Group labels.** Shapes drawn in *inclusive* mode keep only their own region.
Overlapping inclusive shapes merge into one group; the groups are labelled
``1..N`` (``int32``, 0 outside every inclusive shape), and a group is numbered
by the earliest-created shape it contains. The labels are stored with the
editor's mask history (undo and redo restore them) and are not written to mask
files.

**Outliers.** The tab flags pixels that deviate from their neighbours in
equal-width q rings (*Rings*, 180 by default) or in adjacent square boxes
(*Boxes*, 32 pixels by default; **Draw Region** limits the grid to the bounding
box of a rectangle, and the rectangle is removed on Apply). Pixels that are
already masked, and non-finite pixels, are not used for the statistics and are
never flagged; boxes also ignore pixels with a value of zero or less. Within
each region, a pixel is flagged when

- *Percentile*: ``|x - mean| >= cutoff * std``, where mean and (population)
  std are taken over the values between the 5th and 95th percentile of the
  region;
- *MAD*: ``|x - median| >= cutoff * MAD``, where ``MAD`` is the raw median
  absolute deviation, ``median(|x - median|)``, without the 1.4826 scale factor.

The default cutoff is 3. The flagged pixels are both tails: hot and dead
pixels. The plot shows the reference (mean or median), the threshold and the
maximum of each region against q (rings) or the box rank (the position of a
box among the examined boxes, counted from 0 row by row), and the status bar
shows ``examined <n>, degenerate <n>, flagged <n>``. A region with a spread
below ``1e-16`` flags nothing; it is *degenerate* and is counted. This includes
a region that is not constant, such as the values ``1, 1, 1, 100`` (median 1,
MAD 0): its outlier is not flagged. In *Percentile* mode a region is also
degenerate when no value lies between its 5th and 95th percentile, as with two
pixels of distinct values: the clipped set is empty, so there is no spread to
compare with. The rule is the one of pySimpleMask, whose
outlier removal this is ported from, and the degenerate count is the check that
no region was skipped unnoticed. A preview that flags no pixel is reported and
cannot be applied. The search is refused while geometry edits are not applied to the
Q-map, and when no pixel is eligible.

Step 5 -- Save and Load Masks
-------------------------------

Masks are saved to HDF5 or TIFF files for reuse across sessions and scripts:

.. code-block:: python

   # Save mask
   kernel.save_mask("my_mask.h5")

   # Load mask in a new kernel
   kernel2 = SimpleMaskKernel(pg_hdl=None, infobar=None)
   kernel2.read_data(detector_image, metadata)
   kernel2.load_mask("my_mask.h5", key="mask")

Step 6 -- Recompute Q-Map
---------------------------

If geometry parameters change (for example, after refining the beam center),
recompute the Q-map:

.. code-block:: python

   # Update beam center
   kernel.metadata["bcx"] = 130.0
   kernel.metadata["bcy"] = 126.0

   qmap, qmap_unit = kernel.compute_qmap()
   print(f"Recomputed Q range: [{qmap['q'].min():.4f}, {qmap['q'].max():.4f}] {qmap_unit['q']}")

Step 7 -- Compute a Q-Phi Partition
-------------------------------------

The partition divides the detector into Q-phi bins for correlation analysis.
There are two levels: **dynamic** (fewer bins, used for G2 correlation) and
**static** (finer bins, used for SAXS averaging).

.. code-block:: python

   partition = kernel.compute_partition(
       mode="q-phi",       # Partition in Q and phi
       dq_num=10,          # 10 dynamic Q bins
       sq_num=100,         # 100 static Q bins
       dp_num=1,           # 1 dynamic phi bin (full azimuthal average)
       sp_num=1,           # 1 static phi bin
       style="linear",     # Linear Q spacing ("logarithmic" also supported)
   )

   if partition is not None:
       print(f"Partition keys: {list(partition.keys())}")
       print(f"Dynamic ROI map shape: {partition['dynamic_roi_map'].shape}")
       print(f"Number of dynamic bins: {partition['dynamic_roi_map'].max()}")

       # Visualize the dynamic partition
       fig, ax = plt.subplots()
       roi = partition["dynamic_roi_map"].astype(float)
       roi[roi == 0] = np.nan  # Hide masked regions
       ax.imshow(roi, origin="lower", cmap="tab20")
       ax.set_title("Dynamic Q-Phi Partition")
       plt.tight_layout()
       plt.show()

The dynamic partition determines how many G2 curves you get -- one per bin.
More bins give finer Q resolution but fewer pixels per bin, increasing
statistical noise. A good starting point is 10-20 dynamic Q bins with 1 phi
bin (full azimuthal average).

Saved Partition File
~~~~~~~~~~~~~~~~~~~~~~

In the editor, press **Save Partition...** (under Compute Partition; it is
enabled exactly when **Export to Viewer** is, that is, while the partition is
fresh). If the mask has edits that are not applied (a current preview or drawn
regions), the editor first asks whether to apply them, continue without them
or cancel. Applying them changes the mask and so discards the partition: the
save is then abandoned with the message "Mask changed: compute the partition
again before exporting". Compute Partition, Export to Viewer and Save Mask ask
the same question. Choose the file name; ``.h5`` is appended when the name has no
``.h5``/``.hdf5`` suffix. If the final name already exists the editor asks once
whether to replace it; a file that appears or changes after the question is
never overwritten. A name that is an input is refused, and the dialog does not
start on an input it can identify: the raw file and its metadata sidecar, files they link to
(external links, external storage), every mask loaded with **Load Mask**, every blemish
file loaded with **Load Blemish**,
and the files open in the Viewer. When the raw data, a metadata field or a loaded mask
is an HDF5 virtual dataset, or reaches data through links or external storage
that cannot be resolved, so that its source files cannot all be listed, an
existing file is never replaced, even when the dialog offers its name. Geometry still at an assumed default is refused with a message naming
the destination.

Opening a Result File
~~~~~~~~~~~~~~~~~~~~~~

**Open Raw File** also accepts an XPCS result file. No frame range is asked:
the image is the file's stored temporal mean, and its mask and geometry come
from the file. A saved partition is restored as it was written, without being
recomputed. The status bar names the geometry group and the swing angles used,
and says either that the partition was restored, that the file has none, or why
it was not restored. ``build-qmap`` computes its own partition and never
restores one; it prints to stderr when the file's saved partition or mask
cannot be read.

A partition is restored only if it describes the loaded data: image shape,
applied mask, geometry, map names and blemish. Only the file's **mask** is
loaded, not its blemish, so a partition drawn with a blemish does not restore
from its own result file; compute it again. Saving a restored partition writes
back the partition options, blemish-source list and combine notes the file had.
``source_file``, ``geometry_source`` and the frame note describe this load
instead: ``source_file`` is the result file. What the file never had is listed
in the ``restored_unknown`` attribute and is not filled in, except the blemish:
one is always written (the loaded one), and ``blemish`` in ``restored_unknown``
means the source file had none.

Saved Report
~~~~~~~~~~~~

**Save Report...** (under Save Partition...; enabled exactly when it is, that
is, while the partition is fresh) writes a one-page report of the partition as
a PDF or PNG file. The report shows the blemish, the scattering image with the
mask applied (log scale), the mask, a crop around the beam centre, the static
and the dynamic maps, a header with the geometry, and a footer with the
provenance: the partition options, the content digest, the layout version, the
source file and the averaged frame range. The name must end in ``.pdf`` or
``.png`` (``.pdf`` is appended to a name without a suffix; any case is
accepted, and a bare ``.pdf`` is refused). The editor asks the same pending-edit
question as Save Partition, asks once before replacing an existing file, and
refuses a name that is an input (raw file, metadata sidecar, loaded masks and
blemish files). An existing report is never replaced while the files an input
was read from cannot all be listed. Geometry still at an assumed default
is refused, as for Save Partition.

The same is available from Python: a fresh partition is written to a standalone
HDF5 file, atomically, with
:meth:`~xpcsviewer.simplemask.simplemask_kernel.SimpleMaskKernel.save_partition`.
The method refuses (``PartitionUnavailableError``) when no fresh partition
exists, refuses while any geometry value is still an assumed default
(``PartitionValidationError``), never writes through an input file, and
never replaces an existing file unless ``replace=True`` is passed.

.. code-block:: python

   from xpcsviewer.simplemask.partition_file import read_partition_file

   kernel.save_partition("partition.h5")
   record = read_partition_file("partition.h5")

The file holds one group, ``/qmap`` (layout version 1; 2 for a reflection
partition, which adds ``alpha_i_deg``, ``specular_x`` and ``specular_y``):

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - Dataset
     - dtype
     - Meaning
   * - ``mask``
     - uint8
     - 1 = pixel in the partition, 0 = excluded; detector shape
   * - ``blemish``
     - uint8
     - 1 = valid pixel, 0 = known blemish; detector shape
   * - ``dynamic_roi_map``, ``static_roi_map``
     - smallest unsigned integer
     - 0 = excluded, compact labels 1..K
   * - ``dynamic_num_pts``, ``static_num_pts``
     - int64[2]
     - bins per axis ``[n0, n1]``
   * - ``{dynamic,static}_v_list_dim{0,1}``
     - float64
     - bin centres; attributes ``unit``, ``name``, ``size``
   * - ``{dynamic,static}_index_mapping``
     - int64[K]
     - label ``L``, stored at array index ``L - 1``, maps to the flat grid
       index ``i0 * n1 + i1`` (``0 <= g < n0 * n1``)
   * - ``map_names``, ``map_units``
     - variable-length UTF-8 string[2]
     - for example ``["q", "phi"]``, ``["Å⁻¹", "deg"]``
   * - ``beam_center_x``, ``beam_center_y``
     - float64
     - pixels (column, row), swing-corrected; ``unit="pixel"``
   * - ``pixel_size``, ``detector_distance``
     - float64
     - **metres**; ``unit="m"`` (the kernel itself works in millimetres)
   * - ``energy``
     - float64
     - keV; ``unit="keV"``
   * - ``alpha_i_deg``
     - float64
     - reflection only: incident angle in degrees, in (0, 90); ``unit="deg"``
   * - ``specular_x``, ``specular_y``
     - float64
     - reflection only: column and row of the specular spot; ``unit="pixel"``
   * - ``source_file``
     - variable-length UTF-8 string
     - absolute path of the image source, ``""`` if none
   * - ``scattering``
     - float32
     - the 2-D image the partition was drawn on

Group attributes: ``content_sha256``, ``layout_version`` (1, or 2 for
reflection),
``xpcsviewer_artifact`` (``"partition"``), ``version``, ``partition_options``
(JSON), ``stype``, ``swing_angle_horizontal``, ``swing_angle_vertical``,
``mask_source`` (``"applied"``), ``geometry_source`` (JSON: per geometry key
``"file"``, ``"user"`` or ``"fit"``), ``blemish_sources`` (JSON list of the
source label of each blemish file applied, in load order; ``[]`` when none),
and the frame provenance of an averaged
image. ``source_frames`` is JSON ``{"begin", "end", "total"}``: the zero-based,
half-open range averaged (``end - begin`` frames) and ``total``, the frames in
the stack, with ``0 <= begin < end <= total``. It is absent for a single 2-D
image and for a Viewer source. When the range averaged is not known (a reader
that cannot report it), ``source_frame_note`` holds the reason in text instead,
for example ``"averaged frame range unknown"``; the two never appear together
and no file carries invented bounds. Any other attribute is read back unchanged.

``read_partition_file(path, length_unit=None)`` validates the file: shapes
and dtypes, label maps (integers, no negative label), bin tables, finite
positive geometry, a scattering image of the mask's shape, ``source_frames``,
and for a versioned file the exact units, an absolute or empty
``source_file`` and the digest. A failure names the file. A ``layout_version`` it does
not know is refused. The three reflection datasets are required, finite, when
``stype`` is ``Reflection`` and refused otherwise; a version 1 file with ``stype``
``Reflection`` is refused. A reflection record stores swing angles of 0, and its
beam centre is the direct-beam pixel. It cannot be restored from a result file.
A file without ``layout_version`` (written by older
code, in millimetres, or by other tools, in metres) is read leniently, and
if it carries no ``unit`` attribute on ``pixel_size`` and
``detector_distance`` the caller must say which with ``length_unit="m"`` or
``"mm"``; the answer is kept in ``length_unit_source``.

The digest ``content_sha256`` is the SHA-256 of a canonical encoding of the
record, not of the file bytes: integer widths and byte order do not change
it, any value does. It covers the arrays, ``map_names``, ``map_units``, the
geometry and ``scattering``; ``source_file`` and the group attributes are
provenance and are not part of it. ``partition_digest(record)`` computes it.

Step 8 -- Validate with Schemas
---------------------------------

Use :class:`~xpcsviewer.schemas.QMapSchema` to validate Q-map data at
I/O boundaries:

.. code-block:: python

   from xpcsviewer.schemas import QMapSchema

   # Create a validated QMapSchema from the compute_qmap output
   qmap_schema = QMapSchema.from_compute_qmap(kernel.qmap, kernel.qmap_unit)

   print(f"Schema sqmap shape: {qmap_schema.sqmap.shape}")
   print(f"Schema unit: {qmap_schema.sqmap_unit}")

   # Convert back to dict for legacy interfaces
   qmap_dict = qmap_schema.to_dict()

.. note::

   The :class:`~xpcsviewer.schemas.QMapSchema` is a frozen dataclass. It
   validates shapes, dtypes, NaN values, and units at construction time.
   Arrays are defensively copied to prevent external mutation.

GUI Workflow
--------------

In the full GUI application, the mask editor is launched with the
toolbar button whose tooltip is **Open Mask Editor window**. It provides:

- **Drawing tools**: Rectangle, Circle, Polygon, Line, Ellipse, Eraser
- **Undo/redo history** via the ``MaskAssemble`` class
- **Export signals**: ``mask_exported(np.ndarray)`` and ``qmap_exported(dict)``

The GUI calls the same :class:`~xpcsviewer.simplemask.simplemask_kernel.SimpleMaskKernel`
methods demonstrated above. See :doc:`/how-to/mask_editor_guide` for the
full GUI reference with keyboard shortcuts and parameter tables.

Next Steps
----------

- :doc:`getting_started` -- Load data and perform basic G2 analysis
- :doc:`fitting_guide` -- Fit G2 curves with NLSQ and Bayesian inference
- :doc:`cookbook` -- Batch processing and advanced patterns
