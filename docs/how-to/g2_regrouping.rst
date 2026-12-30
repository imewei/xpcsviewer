Regroup multi-tau G2 with an external Q-map
===========================================

1. Add the APS result to the Target list, select its row, and choose
   :menuselection:`File --> Regroup G2…`.
2. Click **Choose Q-map…** and select an HDF5 Q-map file. Confirm that its
   pixels match the source detector's coordinates and orientation. The Viewer
   checks shape and bin membership. Confirm the registration yourself, even
   when the detector and Q-map dimensions match.
3. Click **Preview** and select a **Dynamic bin** by its ID. The plot shows
   positive delays in seconds on a logarithmic axis, with G2 and its error for
   that bin. A new Q-map needs its own preview before it can be saved. If
   validation fails, the previous plot remains visible.
4. Click **Save as…** and choose a new HDF5 filename. Canceling the picker
   creates no file. When the picker returns a filename, the Viewer accepts
   the save only if the preview still matches the registered source and Q-map.
   An accepted save finishes even if you close the dialog or switch datasets.
   The Viewer reports success after the complete file appears at the destination.
   If the destination exists or its filesystem cannot publish atomically,
   choose another destination.

Input files and normalization
-----------------------------

- The APS result must contain ``/xpcs/multitau/unnormalized_G2`` with shape
  ``(delays, 3, y, x)`` and channels ``G2``, ``IP``, and ``IF`` in that order.
  Combined multi-tau and two-time results are eligible when the unnormalized
  cube was saved. Normalized curves alone do not contain the pixel data needed
  for regrouping.
- ``/xpcs/multitau/delay_list`` can have shape ``(n,)``, ``(1, n)``, or ``(n, 1)``.
  Its finite, nonnegative frame delays must match the cube and include at least
  one positive delay. Elapsed seconds are the frame delays times the positive
  detector frame time at ``/entry/instrument/detector_1/frame_time``. If timing
  factors are present, both ``stride_frame`` and ``avg_frame`` must be positive
  integers under ``/xpcs/multitau/config`` and are also multiplied in.
- The Q-map must contain ``static_roi_map`` and ``dynamic_roi_map`` together
  under ``/qmap`` or ``/xpcs/qmap``. The Viewer uses ``/qmap`` when both groups
  contain a pair. Both maps must match the detector shape, use nonnegative
  integer IDs, and cover the same nonempty set of pixels with positive IDs.
  Each positive static bin must belong to one dynamic bin. Calibration metadata
  in the external Q-map is optional.

For each delay, the Viewer averages the three channels within each static bin
and divides the mean G2 by the product of the mean IP and mean IF. Each dynamic
bin is the unweighted mean of its normalized static bins. Its error is the
population standard deviation of the included pixel ratios ``G2 / (IP * IF)``,
divided by the square root of the number of included pixels. A single-pixel
bin has zero error. The Viewer rejects the preview at the first delay with
nonfinite included channels or normalization values, or a nonpositive
normalization product. Pixels outside the shared map support are ignored.

Outlier rejection
-----------------

The **Outlier rejection** group box in the dialog leaves flagged pixels out of
the static-bin means. It is off by default; with rejection off and the default
``per-pixel`` error model, the result is bit-identical to a regroup without
this feature. A pixel is flagged when its value lies above an upper bound for
its static bin and delay.

- **Reject outliers** enables Method, Threshold, Target and Min tag count
  (Target is off for ``G2-smooth-bkg``). Error model applies with or without
  rejection.
- **Method** sets the bound: ``MeanAbsoluteDeviation`` or
  ``StandardDeviation`` use the per-(static bin, delay) center plus
  **Threshold** times the spread. ``MeanAbsoluteDeviation`` is the median plus
  **Threshold** times the raw median absolute deviation, not scaled by 1.4826.
  ``StandardDeviation`` is the mean plus **Threshold** times the population
  standard deviation. Zero-valued pixels are left out of the center and spread
  and are never flagged by the bound itself (a **Min tag count** above 0 can
  still reject one that is flagged at other delays). A spread of zero is
  replaced by 1.0.
  ``G2-smooth-bkg`` compares the numerator G2 channel with the smooth
  scattering background, ``(scale * scattering_1d) ** 2``, and flags pixels
  whose ratio exceeds **Threshold**.
- **Target** chooses the tested quantity, ``g2-per-pixel`` (the normalized
  pixel ratio) or ``G2`` (the raw numerator channel). ``G2-smooth-bkg``
  ignores it.
- **Min tag count** is a persistence filter. A pixel flagged at this many
  delays or more is rejected at every delay. ``0`` keeps independent
  per-delay flags. A value above the number of delays is an error, because the
  filter could not reject anything.
- **Error model** selects the dynamic-bin error: ``per-pixel`` uses the scatter
  of the pixel ratios in the bin, ``sq-group`` the scatter of the static-bin
  values. It applies with or without rejection. ``sq-group`` is a different
  uncertainty estimate: the g2 curve is unchanged, only the error bars differ.
  The ``per-pixel`` error is computed over all included pixels, rejected pixels
  included, whereas the g2 curve excludes the rejected pixels.

The settings are read when you click **Preview**. Editing any control after a
preview clears the pending save and shows ``Settings changed. Select Preview to
recalculate.``; preview again before saving.

``G2-smooth-bkg`` is available only when the Q-map is the source file itself,
so that the ROI maps come from its native ``/xpcs/qmap`` group. Its static
labels must be compact (``1..N``), with ``N`` equal to the size of
``/xpcs/temporal_mean/scattering_1d``, which must have shape ``(N,)`` or
``(1, N)``. If ``/xpcs/qmap/static_index_mapping`` exists, its size must also
be ``N``. The scale is fitted from the mean IP and IF intensity over all
delays.

A static bin whose ``scattering_1d`` entry is not finite, or whose scaled
reference ``scale * scattering_1d`` is not positive, has no usable reference, so
its pixels are never flagged. The result is otherwise
unchanged, and the Viewer logs a warning with the number of populated bins
skipped.

A threshold that rejects every pixel of a static bin at some delay is an
error. The preview fails with a message that names the delay index and the
static bin.

Check what the settings flag
----------------------------

**Debug…**, in the **Outlier rejection** group box, shows what the settings
would flag, without saving anything. It is enabled once you have chosen a Q-map
and confirmed its registration. It uses **Method**, **Threshold**, **Target**
and **Min tag count** as they are set, even when **Reject outliers** is off. The
window is titled ``G2 outlier debug: <file>`` and lists the settings, source and
Q-map it used.

Later changes in the Regroup dialog do not update the window; press
**Refresh**. Closing the Regroup dialog closes it. On opening, and on each
**Refresh**, it reads every delay to count the flags. With ``G2-smooth-bkg`` it
also reads every delay once to fit the scale, which it then keeps until
**Refresh**.

It has three tabs.

**Bad pixels**
   A detector image of the number of delays at which each pixel is flagged.
   Pixels outside the Q-map's regions are transparent. **Min tag count** hides
   pixels flagged at fewer delays; it starts at the Regroup dialog's value, or 1
   if that is 0, and 0 shows every pixel in the regions. It changes only this
   view. The line below reads
   ``Flagged at <n> or more of <N> delays: <k> of <m> ROI pixels (<p>%). Maximum count: <c>.``

**Bin sweep**
   Choose a **Static bin** to see one histogram per delay, 60 per page (turn
   pages with ◀ and ▶). The last 8 bins viewed are kept; any other bin is read
   from every delay, which can take seconds on a large detector.

**Delay sweep**
   Move the **Delay** slider to see one histogram per static bin at that delay,
   60 per page.

A histogram counts pixels against the tested value: ``G2``, ``G2 / (IP × IF)``,
or for ``G2-smooth-bkg`` ``G2 / (scale × scattering)²``. The solid line is the
center and the dashed red line the upper bound; ``G2-smooth-bkg`` has only the
dashed line, at the threshold. A title such as ``delay=3 n=1200 out=4`` gives
the pixels tested and the pixels flagged at that delay alone, before any min tag
count. In the delay sweep it starts with ``bin <label>``.

Missing data is marked, not filled in:

.. list-table::
   :header-rows: 1
   :widths: 45 45

   * - Shown
     - Meaning
   * - ``n=0`` in a title
     - The bin has no value to test at that delay (pixels at 0 are not tested).
       Not used by ``G2-smooth-bkg``.
   * - ``unchecked`` in a title
     - ``G2-smooth-bkg`` has no usable scattering reference for the bin.
   * - ``not finite=<k>`` in a title
     - ``<k>`` tested values are not finite and are not in the histogram.
   * - ``Could not count outliers. <reason>``
     - No tab can be filled.
   * - ``Could not read bin <label>. <reason>``
     - The bin sweep failed.
   * - ``Could not read delay <index>. <reason>``
     - The delay sweep failed.
   * - ``The source or the Q-map changed on disk. Select Refresh.``
     - A file was replaced or modified since the last count. Old and new data
       are not mixed; **Refresh** reads the new file. This follows one of the
       three messages above.
   * - ``No Q-map. Choose one in the Regroup dialog, then select Refresh.``
     - **Refresh** was pressed while no Q-map was registered.

Look at the pixels of one delay
-------------------------------

**Pixel image…**, next to **Preview**, shows one delay of the source's
``unnormalized_G2`` cube as a detector image. It needs no Q-map and shows the
whole detector. The window is titled ``G2 pixel image: <file>``.

- **Quantity** is ``G2`` (default), ``IP``, ``IF`` or ``g2-per-pixel``, which is
  ``G2 / (IP × IF)`` pixel by pixel.
- **Delay** selects the delay, shown as its index and its time in seconds.
- **Colormap** sets the colors (default ``viridis``).
- **Auto levels** (on by default) scales the colors to the 1-99 percentile of
  each image. Dragging the levels on the histogram turns it off and keeps your
  levels. Choosing another **Quantity** turns it on again.

The line below the image reads, for example, ``G2 at delay 3.`` For
``g2-per-pixel`` it adds ``<k> pixels invalid, left blank.``: a pixel is invalid
where ``IP × IF`` is not finite and positive or the ratio is not finite. Values
that are not finite are left blank in every quantity, and an image with no
finite value adds ``There is no finite pixel.`` If the data cannot be read or
shown, the image is cleared and the line starts with ``Could not read G2.``,
``Could not read delay <index>.`` or ``Could not show delay <index>.`` If the
file was replaced or modified while the window was open, the line ends with
``The source changed on disk. Close and reopen this window.``

Export file layout
------------------

The standalone HDF5 file has the root attribute ``xpcsviewer_artifact`` set to
``g2_regroup``. The viewer does not load it and says that it is a derived G2
export for downstream analysis: in the status bar when you add it to the Target
list and in a warning, also when a saved session restores it. On the Average tab
it stays in the Target list and the average job lists it as left out. Under
``/xpcs/multitau`` it contains these datasets.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Dataset
     - Contents
   * - ``delay_list``
     - One-dimensional native frame delays, with the source ``units``
       attribute when supplied.
   * - ``delay_seconds``
     - One-dimensional elapsed delays, with the ``units`` attribute ``s``.
   * - ``dynamic_bin_ids``
     - Sorted positive IDs present in the dynamic ROI map.
   * - ``normalized_g2``
     - G2 as a float64 array with shape ``(delay_count, dynamic_bin_count)``.
   * - ``normalized_g2_err``
     - G2 error as a float64 array with the same shape.

The ``/xpcs/multitau`` group also records the regroup settings as attributes:

- ``error_model``: ``per-pixel`` or ``sq-group``.
- ``outlier_rejection``: ``on`` or ``off``.
- When rejection is on: ``outlier_method``, ``outlier_threshold``,
  ``outlier_min_tag_count``, and ``outlier_target``. ``outlier_target`` is
  omitted for ``G2-smooth-bkg``.

Columns in both G2 arrays follow ``dynamic_bin_ids``. All delays are exported,
including zero. The correlation group has ``source_filename`` and
``qmap_filename`` provenance attributes containing the input filenames.
``/qmap/static_roi_map`` and ``/qmap/dynamic_roi_map`` contain the validated
ROI maps in their original integer dtypes. The source and Q-map files are
read-only inputs.
