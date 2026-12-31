=====
Usage
=====

XPCS Viewer provides both a graphical user interface (GUI) and a command-line interface (CLI)
for analyzing X-ray Photon Correlation Spectroscopy data.

Command-Line Entry Points
=========================

The package provides several entry points:

.. list-table:: Entry Points
   :widths: 25 15 60
   :header-rows: 1

   * - Command
     - Type
     - Description
   * - ``xpcsviewer-gui``
     - GUI
     - Launch the graphical interface
   * - ``xpcsviewer``
     - CLI
     - Command-line interface (requires subcommand)

GUI Usage
=========

Launch the GUI
--------------

.. code-block:: bash

   # Launch GUI in current directory
   xpcsviewer-gui

   # Launch GUI with specific data path
   xpcsviewer-gui /path/to/hdf/data

   # Using --path option
   xpcsviewer-gui --path /path/to/data

   # With custom label style
   xpcsviewer-gui --path /data --label_style 0,2

   # Enable debug logging
   xpcsviewer-gui --log-level DEBUG

GUI Options
-----------

.. code-block:: text

   usage: xpcsviewer-gui [-h] [--version] [--path PATH]
                         [--label_style LABEL_STYLE]
                         [--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}]
                         [positional_path]

   positional arguments:
     positional_path       Path to the result folder

   options:
     -h, --help            Show help message and exit
     --version             Show program's version number and exit
     --path PATH           Path to the result folder (default: ./)
     --label_style STYLE   Plot labels from the _-separated file name parts
                           at these positions, e.g. 0,2
     --log-level LEVEL     Set logging level (default: INFO)

GUI Workflow
------------

1. **Load Data**: Launch with a directory containing HDF5 files
2. **Select Files**: Files appear in the Source list; select and add to Target
3. **Choose Analysis**: Select an analysis tab (SAXS 2D, g₂, Two-Time, etc.)
4. **View Results**: Interactive plots display in the main area

Keyboard Shortcuts
~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 20 40
   :header-rows: 1

   * - Shortcut
     - Action
   * - ``Ctrl+O``
     - Open folder
   * - ``Ctrl+R``
     - Reload data
   * - ``Ctrl+P``
     - Open Command Palette
   * - ``Ctrl+Shift+A``
     - Add to target selection
   * - ``Ctrl+Tab``
     - Next tab
   * - ``Ctrl+Shift+Tab``
     - Previous tab
   * - ``Ctrl+L``
     - View logs
   * - ``Esc``
     - Clear selection
   * - ``F1``
     - Show documentation

Analysis Tabs
~~~~~~~~~~~~~

.. list-table::
   :widths: 20 50
   :header-rows: 1

   * - Tab
     - Description
   * - SAXS 2D
     - Integrated 2D scattering patterns with ROI support
   * - SAXS 1D
     - Radial averages of the selected files (see `Selecting files`_)
   * - Stability
     - Sample stability monitoring over time
   * - I(t)
     - Time-series intensity analysis
   * - g₂
     - Multi-tau correlation curves
   * - g₂ Fit
     - Fitting of the g2 curves
   * - g₂ Map
     - g2 of every q bin as a map, with the curve of one bin
   * - Diffusion
     - Diffusion analysis and fitting
   * - Two-Time
     - Two-time correlation maps (q-phi selection)
   * - Q-Map
     - Q-space mapping visualization
   * - Average
     - File averaging tools for batch processing (see `Average tab options`_)
   * - Metadata
     - Dataset information and parameters
   * - g₂ Stability
     - g2 of each segment of one file (see `g₂ Stability tab`_)

The Mask Editor (mask creation, Q-map generation and Q-binning) is not a tab.
Open it with the toolbar button whose tooltip is **Open Mask Editor window**;
see :doc:`how-to/mask_editor_guide`.

Selecting files
~~~~~~~~~~~~~~~

The open tab is drawn again when the selection in the Target list changes, and
when files are added, moved or removed. With nothing selected, a tab that shows
several files uses the whole list, and a tab that shows one file, such as
SAXS 2D or Q-Map, uses the first one.

A fit on the **g₂ Fit** or **Diffusion** tab belongs to the files it was made
from. When the tab is shown with other files selected, with the files in another
order, or after a new g₂ fit replaced the one used, the fit is cleared; press
the fit button again to fit the new selection.

**SAXS 1D** draws the selected files only, and its export writes the same files.
A selected file that cannot be drawn, for example because its Q axis has another
unit, is named in the status bar and is still exported. A file that cannot be
opened or written is named too; the others are still exported.

Double-exponential g₂ fit
~~~~~~~~~~~~~~~~~~~~~~~~~

``f`` is the share of the first component. Its lower limit is 0.501 by default,
so the first component is always the larger one. When a fit ends with ``f`` at
0.501, the limit can be lowered, down to 0. The two components can then change
places from one q to the next. **Diffusion** uses the time (``b``) of the first
component only, so check the order before you fit it.

SAXS 2D zoom and pan
~~~~~~~~~~~~~~~~~~~~

Zooming in stops when the shorter side of the view shows 4 image pixels, and
dragging keeps the image in view: a view wider than the image keeps all of it
inside, and a narrower one stays inside the image. **View All** and ranges typed
into the axis menu are not limited.

g₂ Stability tab
~~~~~~~~~~~~~~~~

Some result files hold, besides the g2 of the whole run, one g2 curve for each
segment of the run: the partial g2, stored as
``/xpcs/multitau/normalized_g2_partial`` or under the earlier name
``normalized_g2_segments``. The **g₂ Stability** tab, the last tab, overlays
these curves, so you can see whether the sample changed during the measurement.
Curves, errors and labels are all read under one of the two names:
``normalized_g2_partial`` when the file has it, else ``normalized_g2_segments``.

The tab shows one file: the first multi-tau file among the files selected in the
Target list, or, with nothing selected, the first multi-tau file in the list.
The status bar names it. The tab is disabled for two-time format files.

Each curve is named ``segment <label>``, with the label as the file stores it.
In files written by boost_corr the label is the number of frames in the segment.
A file without labels gives ``segment 0 (unlabeled)``,
``segment 1 (unlabeled)`` and so on. With ``single`` the names are the panel
titles and the legends (**show labels**) list the q bins; with the other plot
types the names are in the legends.

The curves are g2 against the delay tau in seconds, on a logarithmic axis, with
the file's partial errors as error bars.

.. list-table::
   :widths: 20 60
   :header-rows: 1

   * - Control
     - What it does
   * - ``q:``, ``t (s):``, ``g2:``
     - Minimum and maximum of the q bins, delays and vertical axis shown. All
       three start on **auto**; clear **auto** to type a range.
   * - **Plot type**
     - ``multiple`` (default): one panel per q bin, one curve per segment.
       ``single``: one panel per segment, one curve per q bin.
       ``single-combined``: every curve in one panel, with a color per q bin
       and a symbol per segment.
   * - **show labels**
     - Adds a legend to each panel.
   * - **Columns**
     - Number of panel columns (default 4).
   * - **Offset**
     - Raises each segment's curve by this much above the one before it, to
       separate curves that lie on each other (default 0).
   * - **Marker size**
     - Size of the points (default 5).
   * - **Update**
     - Draws the plot again.

**Columns**, **Offset**, **show labels** and **Plot type** take effect at once
(**Columns** and **Offset** when you finish editing). The three ranges, their
**auto** boxes and **Marker size** take effect when you press **Update**.
**Update** always redraws. Clicking a file in the Target list, or switching back
to the tab, redraws only if something changed.

The status bar says what happened. Except when the curves are drawn, the plot is
left empty.

.. list-table::
   :widths: 45 45
   :header-rows: 1

   * - Status bar
     - Meaning
   * - ``g2 stability: no Multitau file selected``
     - There is no multi-tau file to show.
   * - ``<file>: no partial g2 (segments) in this file``
     - The file holds no partial g2. An average whose partial g2 was left out
       (see `Averaging partial g2`_) reads the same.
   * - ``<file>: partial g2 unusable: <reason>``
     - The partial data cannot be read or does not fit the file, for example its
       shape differs from that of g2 or the number of labels from the number of
       segments.
   * - ``<file>: no plottable data in the selected ranges``
     - The q or delay range, or the data itself, leaves no point to draw. Only
       finite values at positive delays can be drawn.
   * - ``segments of <file>``
     - The curves are drawn. ``; no error data`` is added when the file has no
       partial errors (no error bars are drawn), and ``; unlabeled segments``
       when it has no labels.
   * - ``Error plotting g2 stability: <reason>``
     - Drawing failed for another reason; see the log.

Average tab options
~~~~~~~~~~~~~~~~~~~

- **save name**: ``.hdf`` is added unless the name ends in ``.hdf`` or ``.h5``,
  because the Source list shows only such files. The field shows the final name.
- **G2/IP/IF** can be ticked only if every file in the Target list has a usable
  ``G2`` dataset. The tooltip names the first file without one. The files are
  checked again when the job is sent; if one has lost its ``G2``, the job runs
  without G2/IP/IF and the status bar says so. If nothing else was ticked, no
  job is started.
- **reader threads**: how many threads read the files of one job, at most 4.
  **auto** decides from the number of files and processor cores; 1 reads the
  files one by one.

Averaging partial g2
~~~~~~~~~~~~~~~~~~~~

When the **Average** tab averages g2, it also averages the partial g2 curves,
segment by segment, with the errors combined in quadrature like those of g2.
The average has partial g2 only if every file that goes into it

- has partial curves and partial errors that fit its own g2,
- has the same number of segments, and
- has the same segment labels, or no file has labels.

Otherwise the output has no partial g2 at all. g2 itself is still averaged, and
no file is left out of the average for this reason. The output stores its
partial g2 under the ``normalized_g2_partial`` names, whichever names the inputs
used. Segments are averaged in their stored order. When no file has labels, the log warns
``partial g2 averaged by segment position: inputs carry no labels``.

When at least one file has partial curves and the average leaves them out, the
log (**Help → View Logs**) says why:

- ``partial g2 left out: segment labels differ between <first> and <file>``
- ``partial g2 of <file> left out: <reason>``, for a file whose partial data
  cannot be used, for example ``no partial errors``
- ``partial g2 is not in every input; leaving it out``, when some files have
  usable partial curves and others do not, or their numbers of segments differ

When no file has partial curves, nothing is logged.

CLI Usage
=========

The CLI provides batch processing capabilities without launching the GUI.

CLI Help
--------

.. code-block:: bash

   # Show available commands
   xpcsviewer --help

   # Show version
   xpcsviewer --version

CLI Output:

.. code-block:: text

   usage: xpcsviewer [-h] [--version]
                     [--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}]
                     {mask-editor,twotime,build-qmap,combine-qmap,qmap-report} ...

   XPCS Viewer CLI: Command-line tools for XPCS data analysis

   positional arguments:
     {mask-editor,twotime,build-qmap,combine-qmap,qmap-report}
                           Available commands
       mask-editor         Open the mask editor
       twotime             Batch process twotime correlation data
       build-qmap          Build a Q-map partition file from a raw detector file
       combine-qmap        Combine Q-map partition files of disjoint pixels into
                           one file
       qmap-report         Write a PDF or PNG report of a Q-map partition file

   options:
     -h, --help            show this help message and exit
     --version             show program's version number and exit
     --log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}
                           set logging level (default: INFO)

   Use 'xpcsviewer-gui' to launch the graphical interface.

Mask Editor
------------------------

Open the mask editor on its own, without the viewer.

.. code-block:: bash

   # Start empty
   xpcsviewer mask-editor

   # Open a raw HDF5 file (APS 8-ID-I)
   xpcsviewer mask-editor --path /path/to/raw.h5

   # Start the Open Raw File dialog in a folder
   xpcsviewer --log-level DEBUG mask-editor --path /path/to/data

``--path`` also opens IMM, Rigaku and TIFF files, and Timepix files with the
optional package, by their file ending. The path must exist. Apply to Viewer and Export to Viewer are
disabled, because no viewer is running.

Twotime Batch Processing
------------------------

Generate twotime correlation images from HDF5 files.

.. code-block:: bash

   # Process all phi angles at a specific q-value
   xpcsviewer twotime --input /path/to/data --output /results --q 0.05

   # Process all q values at a specific phi angle
   xpcsviewer twotime --input /path/to/data --output /results --phi 45

   # Process a specific q-phi pair (single image)
   xpcsviewer twotime --input file.h5 --output /results --q-phi "0.05,45"

   # Full example with all options
   xpcsviewer twotime \
       --input /experiment_data \
       --output /results/plots \
       --q 0.05 \
       --dpi 300 \
       --format pdf \
       --log-level INFO

Twotime Options
~~~~~~~~~~~~~~~

.. code-block:: text

   usage: xpcsviewer twotime [-h] --input INPUT --output OUTPUT
                             (--q Q | --phi PHI | --q-phi Q_PHI)
                             [--dpi DPI] [--format {png,jpg,jpeg,pdf,svg}]

   options:
     -h, --help            Show help message and exit
     --input, -i INPUT     HDF file path or directory containing HDF files
     --output, -o OUTPUT   Output directory for generated images
     --q Q                 Q-value to process (generates all phi angles)
     --phi PHI             Phi-value to process (generates all q values)
     --q-phi Q_PHI         Specific q-phi pair as 'q,phi' (single image)
     --dpi DPI             Image resolution in DPI (default: 300)
     --format FORMAT       Image format: png, jpg, pdf, svg (default: png)

Building a Q-map File
---------------------

Build a standalone Q-map partition file from a raw detector file, without the
GUI. The averaged frame range is recorded in the file as ``source_frames``;
when the reader cannot report the range, the file records a
``source_frame_note`` saying so and no numeric range.

The raw file may be HDF5, IMM (``.imm``), Rigaku (``.bin``, ``.bix``, or any
one of a ``.bin.000`` to ``.bin.005`` set) or TIFF. IMM and Rigaku use the
default ``--beamline APS_8IDI``. For TIFF, pass ``--beamline NativeFiles`` and
all five geometry flags. Notes from the reader are printed to stderr. Timepix
(``.tpx``, ``.tpx.000``) needs the separate package ``timepix_dataset``: the
averaged frame range is unknown, there is no frame preview, and it has not been
tested with the real package or a real file.

.. code-block:: bash

   xpcsviewer build-qmap scan.h5 -o qmap.h5 --mask mask.h5 \
       --dq-num 10 --sq-num 100 --dp-num 36 --sp-num 360

   # Geometry the raw file does not carry must be given (and so is confirmed)
   xpcsviewer build-qmap scan.h5 -o qmap.h5 \
       --bcx 512 --bcy 480 --det-dist-mm 4000 --pix-dim-mm 0.075 --energy-kev 10

   # Also write a PDF or PNG report of the saved partition
   xpcsviewer build-qmap scan.h5 -o qmap.h5 --report qmap.pdf

Build-qmap Options
~~~~~~~~~~~~~~~~~~

.. code-block:: text

   usage: xpcsviewer build-qmap [-h] -o OUTPUT
                                [--beamline {APS_8IDI,APS_9IDD,NativeFiles}]
                                [--begin-idx N] [--num-frames N]
                                [--mask FILE] [--mask-key KEY]
                                [--bcx PX] [--bcy PX] [--det-dist-mm MM]
                                [--pix-dim-mm MM] [--energy-kev KEV]
                                [--mode {q-phi,x-y,ellipse,general}]
                                [--axes A,B] [--style {linear,logarithmic}]
                                [--phi-offset DEG] [--symmetry-fold N]
                                [--dq-num N] [--sq-num N] [--dp-num N]
                                [--sp-num N] [--report FILE]
                                [--overwrite] raw

   --num-frames N    frames to average (>= 1; default: all from --begin-idx)
   --mask FILE       HDF5 or single-page TIFF mask (1 = valid); refused if it has
                     non-finite values or would exclude every pixel
   --mask-key KEY    HDF5 mask dataset key (default: mask; ignored for TIFF)
   --bcx, --bcy      beam center, pixels; each geometry flag is independent
   --mode MODE       partition axes (default: q-phi). ellipse fits an ellipse to
                     the valid pixels and bins its radius (eq) and angle (ephi)
   --axes A,B        two different Q-map keys (phi, TTH, q, qx, qy, x, y; a
                     reflection map also has tth, alpha_f, qz, qr);
                     required with, and only valid with, --mode general
   --style STYLE     linear (default) or logarithmic binning of the first axis;
                     logarithmic leaves pixels with a value <= 0 out of the saved
                     partition mask and is refused on an angular axis (phi)
   --phi-offset DEG  offset of the angular axis, degrees (default: 0)
   --symmetry-fold N symmetry fold of the angular axis (default: 1)
   --dq-num ...      bins (defaults 10, 100, 36, 360): --dq-num/--sq-num are the
                     dynamic/static counts of the first axis, --dp-num/--sp-num
                     those of the second; a static count must be a multiple of
                     its dynamic count and is not rounded
   --report FILE     also write a PDF or PNG report of the saved partition (the
                     name must end in .pdf or .png; checked before anything is
                     read). An existing OUTPUT or FILE is refused before the
                     partition is written unless --overwrite is given
   --overwrite       replace an existing output file (and report)

Any geometry value the raw file does not provide must be given by its flag;
otherwise the command fails and names the assumed values. The raw file, its
metadata sidecar, the files behind an HDF5 external link or external storage
(for the data, a metadata field or the mask) and the mask file are never
overwritten. When the raw data, a metadata field or the mask is an HDF5
virtual dataset, or reaches data through links or external storage that cannot
be resolved, its source files cannot all be determined, so ``--overwrite``
is refused (write to a new file instead); without ``--overwrite`` an existing
output is never replaced. A nonzero ``--phi-offset`` or a ``--symmetry-fold``
other than 1 is refused when neither axis is angular. Per-group partitions are
available in the Mask Editor only.

Exit status: 0 on success, 1 on a load, validation or write failure (exactly
one line on stderr, naming the file; line breaks in a path are escaped), 2 on
bad arguments, 130 if interrupted. A static bin count that is not a multiple of
its dynamic count is a validation failure (status 1); the message gives the
next valid value. Status 2 includes ``--axes`` missing with ``--mode general``,
given with another mode or not naming exactly two axes, and ``eq`` or ``ephi``
in ``--axes`` (use ``--mode ellipse``); these are reported before the raw file
is read.

The report is never written over the raw file, its metadata sidecar, the mask
files or the partition. If the report cannot be written after the partition was
published, the partition stays and the command exits 1 with
``partition saved to OUT; report not written: <reason>`` on one stderr line,
followed by the note about excluded pixels, if there is one.

Combining Q-map Files
---------------------

Combine two or more partition files whose masks do not overlap (for example the
regions of one detector built separately) into one file. The inputs must share
the detector shape, the map names and units, the ``phi_offset`` and
``symmetry_fold``, and every geometry field (text and swing angles exactly, other
numbers within a relative tolerance of 1e-9). That includes ``alpha_i_deg``,
``specular_x`` and ``specular_y`` of reflection partitions, and a reflection
partition cannot be combined with a transmission one. ``layout_version`` must match only
where both inputs state one; an input without it (an upstream file) is accepted
next to a versioned one. The second axis is judged on the stored data: the number
of its bins and its stored bin-centre table (within the same tolerance: the
inputs agree within 1e-9, and the stored float64 table, taken per element from
the input of smallest magnitude, is within 1e-9 plus float64 rounding of every
input, whatever the order of the inputs). Inputs holding an ellipse (``eq`` or
``ephi``) axis, and partitions built per group (``per_group`` true in
``partition_options``), are refused. A Q-map
file holds no bin edges, so equal centres cannot prove equal edges, and two
regions binned over different extents that share centres are not detected. Any
difference, an overlap of the valid pixels, or a pixel valid in one input and
bad in another input's blemish, is refused and nothing is written.

.. code-block:: bash

   xpcsviewer combine-qmap left.h5 right.h5 -o combined.h5

   # Replace an existing output; units for files that state none
   xpcsviewer combine-qmap a.h5 b.h5 c.h5 -o combined.h5 --overwrite \
       --assume-length-unit mm

The output is required (``-o``), so a missing argument cannot turn an input into
the output. An input, or a file an input is linked to, is never overwritten;
``--overwrite`` is refused when an input's source files cannot all be determined
(virtual datasets or unresolved links). Fewer than two inputs exit with status 2;
any other failure exits 1 with one line on stderr. A successful run prints
nothing on stdout and nothing on stderr, except one stderr line when an input
carried a scattering image or frame range that the combined file does not keep:
``combine-qmap: scattering image not kept (the inputs' images differ or are
missing)`` (followed by ``; source_frames omitted`` when an input had a range),
or ``combine-qmap: source_frames omitted (the inputs' frame ranges differ or
are missing)`` when the image is kept. The same text is stored in the file as the
``combine_note`` attribute and shown in the report footer; each input's own range
stays in ``combined_from``. An output whose name differs
from an input or another output of the same run only in letter case or Unicode
form is refused on every file system, because a case-insensitive one (macOS,
Windows) would treat the two names as one file.

Q-map Reports
-------------

Write a one-page PDF or PNG report of a partition file: the geometry, the mask,
the scattering image, the beam-centre crop, the static and dynamic maps and the
provenance of the file.

.. code-block:: bash

   # qmap.pdf next to the file
   xpcsviewer qmap-report qmap.h5

   # Show the image of a raw dataset instead of the one stored in the file
   xpcsviewer qmap-report qmap.h5 --dataset scan.h5 --begin-idx 100 \
       --num-frames 50 -o report.png --orientation portrait

``--dataset`` averages the raw frames (all by default) and refuses an image
whose acquisition does not match the file (``--accept-unregistered-image``
reports it anyway, and the footer says it is not registered). ``QMAP``, the raw
file and its metadata sidecar are never overwritten; ``--overwrite`` is refused
when their source files cannot all be determined. ``--num-frames`` must be at
least 1; the exit status is 0, 1 (one line on stderr) or 2 (bad arguments).

Python API
==========

Import the Package
------------------

.. code-block:: python

   import xpcsviewer

Load XPCS Data
--------------

.. code-block:: python

   from xpcsviewer import XpcsFile

   # Load a single HDF5 file
   xf = XpcsFile('/path/to/data.h5')

   # Check analysis type
   print(f"Analysis type: {xf.atype}")

   # Access data attributes
   print(f"G2 shape: {xf.g2.shape}")
   print(f"Delay times: {xf.tel}")

G2 Analysis
-----------

.. code-block:: python

   from xpcsviewer.module import g2mod

   # Load multiple files
   xf_list = [XpcsFile(f) for f in ['file1.h5', 'file2.h5']]

   # Get G2 correlation data
   q, tel, g2, g2_err, labels = g2mod.get_data(xf_list)

SAXS Analysis
-------------

.. code-block:: python

   # Get SAXS 1D data (q, intensity, axis labels)
   q, Iq, xlabel, ylabel = xf.get_saxs1d_data()

   # Or access the raw dictionary directly
   q_values = xf.saxs_1d["q"]
   intensities = xf.saxs_1d["Iq"]

Configuration
=============

Configuration files are stored in ``~/.xpcsviewer/``:

- **Theme preferences**: Light/dark/system mode
- **Session state**: Workspace persistence
- **Recent paths**: Recently opened directories
- **Keyboard shortcuts**: Custom key bindings
- **Logs**: Application logs in ``~/.xpcsviewer/logs/``

Logging
-------

Control logging verbosity:

.. code-block:: bash

   # Debug level (most verbose)
   xpcsviewer-gui --log-level DEBUG

   # Warning level (errors and warnings only)
   xpcsviewer twotime -i data -o out --q 0.05 --log-level WARNING

View logs:

.. code-block:: bash

   # From GUI: Help → View Logs (Ctrl+L)
   # Or directly:
   ls ~/.xpcsviewer/logs/

Exit Codes
----------

.. list-table::
   :widths: 10 50
   :header-rows: 1

   * - Code
     - Meaning
   * - 0
     - Success
   * - 1
     - General failure
   * - 2
     - Missing GUI dependencies
