# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added

- Average: a **reader threads** box caps the threads that read the files of one job (auto by default, at most 4)
- **g₂ Stability** tab (the last tab): the g2 of each segment (partial g2) of one multi-tau file, with its own q, delay and g2 ranges, layout and marker controls; the status bar names the file and says when errors, labels or the partial g2 are missing
- Regroup G2: **Debug…** shows what the outlier settings flag, as a bad-pixel map and per-bin histograms over delays and over static bins
- Regroup G2: **Pixel image…** shows one delay of `G2`, `IP`, `IF` or the per-pixel `G2/(IP*IF)` as a detector image
- Mask Editor and `build-qmap`: open IMM, Rigaku (`.bin`, `.bix`, 3M `.bin.000` to `.bin.005`) and TIFF files. TIFF has no geometry, so enter it by hand (`build-qmap --beamline NativeFiles` with the geometry flags). A Rigaku load sets the preview to 100 frames, or to all of them if there are fewer. Reader notes appear in the status bar, where a "Reader notes" label keeps them while the file is open, and on the stderr of `build-qmap` and `qmap-report`. `mask-editor --path` opens these files too. Timepix files (`.tpx`, `.tpx.000`) open if the separate package `timepix_dataset` is installed; the averaged frame range is unknown and there is no frame preview. This has not been tested with the real package or a real file
- Regroup G2: optional outlier rejection (MeanAbsoluteDeviation, StandardDeviation, G2-smooth-bkg; persistence filter via min tag count; per-pixel or sq-group error model), with settings recorded as /xpcs/multitau attributes in the exported file
- Image views: on the SAXS 2D, q-map, G2 map and two-time C2 views, scroll-wheel or right-drag zoom-out stops when the visible range is about four times the range that fits all the visible content of the view, image and overlays (magnification about one quarter of the fit); "View All", panning and typed axis ranges are not limited
- Two-time: a "g2 style" control switches the g2 trace plot between a log time axis (`semilogx`, default) and a linear time axis (`linear`)
- Mask Editor: ROI vertex rasteriser ported from pySimpleMask (Apache-2.0); the wheel now ships `NOTICE` and `LICENSE-APACHE-2.0`
- Q-map: transmission geometry accepts horizontal and vertical detector swing angles (degrees, from the optional `swing_angle_horizontal`/`swing_angle_vertical` metadata keys; the APS 8-ID-I reader supplies them, other readers do not); zero swing leaves TTH, phi, qx, qy, x and y unchanged

- Two-time batch CLI: `--q-unit` states the unit of the q selector
- Every export refuses to write through a path that is one of its inputs, or a file already written in the same run
- Mask Editor: partition options: mode (`q-phi`, `x-y`, `ellipse` fitted to the valid pixels, or `general` with any two Q-map keys), linear or logarithmic binning of the first axis, phi offset and symmetry fold for an angular axis, and per-group partitions when pixel groups are defined; static bin counts are rounded up to a multiple of the dynamic counts and the status message says so; pixels a partition cannot bin (non-finite values, outside every group, values <= 0 in logarithmic style) are left out of the saved partition mask and counted in the status message
- `build-qmap`: `--mode`, `--axes`, `--style`, `--phi-offset` and `--symmetry-fold`; per-group partitions are not available on the command line
- `build-qmap`: when the saved partition leaves pixels out (non-finite values, or values <= 0 in logarithmic style), one line on stderr gives the counts; the exit code stays 0

### Changed

- g₂ Fit and Diffusion: a shown fit is cleared when other files are selected, their order changes, or a new g₂ fit replaces the one it shows or was made from
- Diffusion: without a Bayesian fit, which still comes first, τ(q) comes from the fit shown on the g₂ Fit tab when the settings are unchanged; otherwise the g₂ is fitted again with the solver of that tab. Before, it was always fitted again with another solver, which could end in another minimum of a double exponential and give another τ
- g₂ and Diffusion export: the status bar names each selected file that was not exported, and why
- A tab that cannot draw the selected files (unreadable, without the data the tab shows, or a plot that fails) is cleared and the status bar says why; it used to keep the previous plot
- g₂ Fit: the lower limit of `f` in the double-exponential fit can be set below 0.501, down to 0; the default is unchanged
- g₂ and g₂ Fit: redrawing the same layout takes less than half the time without fits (28 files with 27 q bins), and about two thirds with fits shown
- g₂, g₂ Fit and g₂ Stability: the "Plot Options" menu of a panel no longer offers FFT, derivatives, "Y vs. Y'", Subtract Mean, Downsample, Average and Alpha
- Target list: the open tab is redrawn, once, whenever the selection or the list changes, also from the keyboard
- SAXS 1D: only the selected files are drawn and exported; before, all files were, with the unselected ones dimmed. Selected files that cannot be drawn, opened or written are named in the status bar
- SAXS 2D: zooming in stops at 4 image pixels, and dragging keeps the image in view
- Average: `.hdf` is added to an output name that does not end in `.hdf` or `.h5`, so the file shows in the Source list
- Average: G2/IP/IF can be chosen only if every target file has a usable `G2`
- Averaging: the g2 error of an average is the quadrature sum of the input errors divided by the number of files, `sqrt(sum(sigma_i^2))/N`, instead of the mean error divided by `sqrt(N)`; the two differ when the input errors differ
- Averaging: choosing IP or IF averages the `G2` dataset that holds them
- Averaging: when a selected file has fewer Q bins than the baseline Q index, the index is lowered to the smallest file's last bin and the status bar says so; the job information lists every file left out and why
- Fits that did not converge, are rank-deficient or have fewer observations than free parameters are reported as failed; failed and non-converged bins are left out of plots, exports and tau-q, and an unavailable uncertainty is NaN
- Diffusion fits (NLSQ and Bayesian) run in inverse angstrom, and the export states the unit
- Importing a partition changes what the map views show, not the data the analysis uses
- Exports are named after the source file, and G2 exports and the all-Q CSV carry the absolute bin ID, q and azimuth
- Add `scikit-image>=0.26.0` dependency (used by the ROI rasteriser)
- Worker processes: simplemask frame averaging (when a caller does not request a single process), `do_average` and the two-time C2 helpers now start their workers from the fork server on Linux and spawn them elsewhere, and initialised workers exit when the process that owns the pool dies; by default simplemask and `do_average` size their pool from physical cores and available memory (an explicit process count is still honoured); the viewer's own loading path is unchanged; a script that starts one of these pools needs an `if __name__ == "__main__":` guard on Linux too
- Mask Editor and `build-qmap`: an APS 8-ID-I raw file without its own metadata takes its geometry from the `*_metadata.hdf` named after it (a trailing frame range such as `_00001-01000` may be left out), or from the only one in the folder. With several and none of that name, the geometry is a placeholder instead of the first file's. A reader note says why the geometry is a placeholder, or names the metadata file if it is not named after the raw file; `build-qmap` and `qmap-report` add it when they refuse placeholder geometry
- Mask Editor: a custom frame range outside a single 2-D HDF5 image (start other than 0, or more than one frame) is now an error instead of being ignored
- Q-map: `q` is now the momentum-transfer magnitude `2*k0*sin(alpha/2)` instead of `k0*sin(alpha)`; `qx`/`qy` keep the `k0*sin(alpha)` projection. Saved zero-swing transmission Q-maps and q-based partitions shift slightly, by about `alpha^2/8` relative (more at wide angle). The interactive viewer's hover q readout (`fileIO/qmap_utils.py`, used via `xpcs_file`) still uses `k0*sin(alpha)` like upstream pyXpcsViewer, so at wide angle (about 1.5% at 20 deg) it no longer equals the SimpleMask partition q; aligning the viewer is a separate decision
- Partitions (`compute_partition` and `build-qmap`): a static bin count that is not a multiple of its dynamic count is now refused (`PartitionValidationError`; `build-qmap` exits 1 and names the next valid value, without rounding), also where the two binnings happened to nest before; for example `--dq-num 3` with the default `--sq-num 100`
- Partitions: now refused with `PartitionValidationError`: a bin count below 1; a nonzero phi offset or a symmetry fold other than 1 with no angular axis (previously ignored); a symmetry fold that is not an integer, is below 1 (previously meant no fold) or is 2**32 or more; 2**32 or more static bins (times the group count); and an ellipse fit on an image too large for exact moments
- `generate_partition`: on an angular axis, a non-finite `phi_offset` or a `symmetry_fold` that is fractional, non-finite, below 1 (previously meant no fold) or 2**32 or more now raises `PartitionValidationError`
- `compute_partition`: now also refused with `PartitionValidationError`: the same axis twice (such as `q-q`), logarithmic style with an angular first axis (such as `phi-q`), both of which used to succeed, and a style other than `linear` or `logarithmic` (previously treated as linear)
- `compute_partition`: logarithmic style now applies to the first axis, whatever its name, and the second axis is always linear; logarithmic `x-y` now bins x logarithmically instead of linearly and leaves the x = 0 column out, and with logarithmic style a second-axis `q` (such as `x-q`) is now binned linearly
- `build-qmap`: exits 2 when `--axes` does not match `--mode`, including `--mode general` naming `eq` or `ephi` (use `--mode ellipse`)
- Partitions: in every partition the editor or `build-qmap` computes on an angular axis (and in direct `generate_partition` calls that pass an offset) an angle of exactly +180 is now binned as -180, so it can move from the last bin to the first; with a fold, pixels exactly on a sector boundary all fold to 0 and share a bin (the lowest, when the region also has pixels inside the sector; a region of all-equal values still takes the last bin)
- Partitions of float32 maps and of folded angles can differ from earlier releases
- Direct callers of `generate_partition` get different results for logarithmic bins (binned in `log10`, so values within rounding distance of an edge and very small or large values can move) and for offsets outside `[0, 360)` that are equivalent modulo 360 (they now give the same result)

### Fixed

- SAXS 1D, g₂ and Diffusion export: a link with the name of an output file could make the export overwrite the SAXS background file, and for g₂ and Diffusion also a Target list file that was not part of it
- Removing the last target file clears the two-time and g2 map plots
- g₂ Bayesian fits: with the delay range on "auto" every delay is used; before, the values left in the delay boxes, which can be those of another file, cut the data
- g₂ Fit: the highlighted panel is the Q bin that the Bayesian fit takes, also after the column count, the Q range or the file order changed
- g₂ Fit and Diffusion: the Q range is read in the unit of the first selected file, like the g₂ plot, also when that file cannot be fitted
- g₂: a plot drawn in the background names the files in its legend and titles, like one drawn with the Plot button
- g₂: curves of a two-time file with only some Q bins processed are drawn in the panel of their own azimuth
- g₂ Fit: the first fit of a session takes its `τ` bounds from the data, unless you typed some or hold `τ` fixed; before, it used the default bounds and changed the boxes afterwards. Files that cannot be fitted do not set the bounds
- g₂: with "auto" on, a plot drawn in the background updates the Q and delay boxes
- g₂ Map: the status bar names the file on the maps, and the selected files without multi-tau data
- SAXS 1D: one file that cannot be written no longer stops the export of the others
- g2: drawing a plot no longer makes the next update draw it again
- **G2 error bars were drawn at the wrong delays** in 0.1.9 and 0.1.10, on the logarithmic delay axis of the g₂ tab and the g₂ Fit tab: the bar of a point at τ seconds stood at 10^τ seconds (the bars of sub-second delays bunched between 1 and 10 s). Values, errors and fits were right, only the drawing was wrong; images of these plots made with those versions show the bars in the wrong places
- Partitions: static bins could fail to nest in dynamic bins although the static count was a multiple of the dynamic count, so the partition could not be computed
- Partitions: linear bins of float32 maps could get different labels on the NumPy and JAX backends, and the NumPy backend could leave the largest value unlabeled
- Partitions: phi offsets equivalent modulo 360 (such as 180 and -180) could give different labels
- Partitions: a pixel with a bin on the first axis but none on the second could get a nonzero combined label, and direct callers of `combine_partitions` could have very large indices (near 1e16) merged
- Partitions: `combine_partitions` now refuses packs whose partitions differ in shape or are not integers, whose bin counts are not integers or are below 1, whose labels are negative or exceed their `num_pts` (such a label merged with a neighbouring bin's index), or whose bin counts multiply beyond int64; `generate_partition` and `generate_group_partitions` refuse a bin count below 1 and a fine grid beyond 32-bit labels, and an unusable logarithmic range raises `PartitionValidationError` (still a `ValueError`).
- Partitions: with a phi offset or a symmetry fold, an angle beyond 180 degrees is now reduced to one turn first with an exact `fmod`: a finite angle near the float maximum overflowed to NaN under a fold, and a huge angle lost its phase to rounding when the offset was added. Angles within 180 degrees give the same result as before; larger ones now keep their exact phase, where the earlier code rounded it away once the offset was added (2**60 degrees with a 0 offset landed 284 degrees from its phase). The fold is converted to a Python int after validation, so a NumPy `float16` fold of 256 no longer overflows the sector period, and an array (even 0-d), a string, a complex number, an infinity or a non-integral `Decimal` fold is a `PartitionValidationError`, and the check no longer depends on the `Decimal` context or `np.errstate` (a one-element array used to fail later, or pass with a warning on older NumPy). A bin with no pixel in any fold keeps `v_list` 0.0, as the 2026-11-22 spec says; the `generate_partition` docstring now states it.
- Partitions: a pixel whose map value is NaN or infinite now takes label 0 and no longer enters the bin range (an infinite value gave NaN or infinite bin edges and put every pixel in the last bin), and a mask with no finite value raises `PartitionValidationError`. Linear binning no longer overflows near the float limits: values around 1e300 all fell in the last bin because rounding to 12 decimals overflows beyond about 1e296 (and merges neighbouring floats well below that; from 2**13 up the rounding is now skipped, as it cannot change a float64), and a range wider than the float maximum, or bin centres summing past it, gave infinite edges or centres.
- Partitions: logarithmic style was silently ignored for a first axis not named `q`
- Partitions: logarithmic `q-phi` failed when a pixel had q = 0; logarithmic `q` bins of very small values (around 1e-12 and below) could merge, and bin centres of extreme values (such as 1e-200 or 1e200) came out as 0 or infinity
- Averaging `G2`/IP/IF alone left `g2`, `g2_err` and the partial g2 of one input in the output; they are now averaged with `G2` (the partial g2 under the rule for partial g2 below). Averages made that way before should be redone
- Mask Editor, swung detector: Find Beam Center stored the on-image centre as the unswung one, so the swing offset was applied twice; the centre marker and new shapes were drawn at the unswung position; the Beam X/Y fields clamped negative values to 0
- Mask Editor: a failed Save Mask no longer destroys the file it was replacing. The mask is written beside the target and renamed over it, following a link and keeping the file's permissions; a read-only target is refused, and a directory the user cannot write keeps the old in-place write
- A file that cannot be added to the Target list, such as a regrouped G2 export, now says why in the status bar and in a warning instead of only in the log, also when the load is deferred (Average tab, more than 256 files)
- `--label_style` now changes the plot labels; it was accepted and ignored. Fit summaries, the diffusion refit notice and the SAXS 1D left-out list keep every file when two share a label
- Partial g2 (stability) data is read from `/xpcs/multitau/normalized_g2_partial*`, with the earlier `normalized_g2_segments*` names as a fallback; curves, errors and labels all come from the same one of the two
- Averaging g2 also averages the partial g2 curves (errors in quadrature) instead of keeping one input's. The output has partial g2 only when every file averaged has curves and errors of the same shape with the same segment labels, or none has labels (then averaged by segment position, with a warning in the log); otherwise it has no partial g2, and g2 itself is still averaged
- Mask Editor and SAXS 2D view: a removed ROI is now destroyed by Qt; leaving it to Python's garbage collector could crash the application (segmentation fault, reproduced in the Mask Editor on Python 3.12)
- Averaging: an output path that is (a link to) one of the job's input files is refused, before the job starts and again right before the output is replaced
- Averaging: the staging file is private (0600) from its first byte, a destination key whose parent is an external link fails the job before anything is written, and a replaced output keeps its permission bits
- Averaging: a killed or removed job can no longer publish its output once the kill has returned (the kill and the final rename share one lock); a new job kills every live job writing the same file, while a replaced job writing another file is kept and finishes; a replaced job's late progress signals no longer reach the current job, and a detached job's end is shown in the status bar
- Averaging: a file whose g2 baseline cannot be tested at the chosen Q bin (it has fewer bins) is left out instead of being tested on bin 0
- Averaging: a file that differs from the first accepted file in a coordinate the averaged fields depend on is left out with a logged reason (delay axis and dynamic Q lists/index mapping for g2 and G2/IP/IF; static Q lists/index mapping for SAXS 1D; axis names and units for all of these; detector geometry and pixel maps for SAXS 2D and G2/IP/IF); the output's metadata comes from that first accepted file
- Averaging: on Windows an average can now replace an output the viewer has open
- Averaging: running out of memory while reading or summing fails the job with no output instead of publishing an average without that file; the readers of the averaged fields no longer turn a `MemoryError` into a missing value or a default Q-map
- Averaging: an output folder or path that cannot be used is reported in the status bar
- Files that were replaced or rewritten on disk are read again: pooled handles, read caches, Q-maps and C2 results are tied to the file revision (on Windows an in-place rewrite that keeps size and modification time is not detected)
- Q-maps: Q values are aligned with occupied bins on sparse maps, a Q-map is shared only between files with the same partition and calibration, and a file that falls back to a placeholder calibration is marked in the status bar and in exports
- Q units: SAXS 1D overlays, G2 data, fits and Q ranges of files with different units are converted to one unit; files whose axes cannot be compared are left out and named
- Two-time: Q bins are resolved through the processed-bin list, and a saved or remembered bin that is no longer in the file is announced
- G2: panels of several files are matched by bin, the baseline is fit parameter 3 only, and a Bayesian result is only shown with the data it was fitted to
- SAXS 2D and ROI: the beam-centre marker, cursor readout and ROI export use the same pixel frame, also when rotated
- Mask Editor: unsigned raw counts are no longer read as signed, the eraser subtracts from the drawn layer, an applied mask never re-enables pixels the target file excludes, and Save Mask refuses to overwrite an input
- Viewer: stale background plot results are dropped, Reload and partition import redraw, and the session restores the two-time bin by file and bin ID
- Command line: output names are unique per input and Q bin, and non-finite selectors are rejected
- Averaging: the standalone `do_average` no longer accumulates into the first input file's own array
- File loading: result files that lack `t1`, `start_time` or the two-time `c2_stride_frame`/`c2_avg_frame` fields now open (a missing `t1` or `start_time` reads as no value, `None`; a missing two-time stride or average counts as 1 with a logged warning); the two-time C2 maps now use the strided C2 frame time instead of the raw frame time
- G2: in the "single" layout (one panel per file) each curve is now labelled with its q value in the legend, in the g2 plot and the stability plot
- Averaging: a job that raises is now logged with its traceback and ends as failed (killed if it was cancelled) instead of staying running; the status bar says so; the log tells a file outside the baseline window from one that could not be read and records the read error with its traceback, on the sequential and the parallel path alike
- Source list: double-clicking a file now adds it to the target list, like the Add button
- Intensity vs time: replotting no longer keeps the previous plots alive; the region selector and zoom plot are linked through weak references
- File dialogs: Load, export and background-file dialogs now open in the folder being browsed instead of the start-up folder or the last-used location; the two average dialogs (save path, save name) open in the chosen average save path when it is an existing folder, and in the browsed folder otherwise; cancelling the average save-path or save-name dialog no longer clears the field
- Mask Editor: APS 8-ID-I raw scans now carry their detector swing angles (`flightpath_swing`, `flightpath_swing_vertical`) into the Q-map; a swung scan previously opened with an unswung Q-map; a saved partition records the swing-shifted beam centre (centre plus `D*tan(swing)/pixel`) as pySimpleMask does, unchanged for unswung scans
- Version: `xpcsviewer.__version__` previously fell back to a hard-coded `0.1.10` (and the log banner to `unknown`); it is now looked up from the `xpcsviewer-gui` distribution, so installed wheels report their real version, with `0+unknown` only when package metadata is absent
- Fitting: in the G2 fit panel an unchecked parameter is still held at the midpoint of its min/max bounds (the geometric mean when the tau bounds are positive). Scripts calling `fit_with_fixed*` directly must now pass an explicit, finite `p0` whenever a parameter is fixed (`ValueError` otherwise) instead of getting a silent bounds-midpoint fallback; failed-fit placeholders keep the explicit fixed values
- Fitting: `fit_with_fixed*` treat integer `fit_flag` values such as `[1, 1, 0]` as booleans; integer flags previously gave wrong parameters
- Fitting: tau-q ignores samples with non-positive tau or q (or infinite q) for the starting values, the fit and the plot grid, and logs how many it dropped; such samples previously made the starting values NaN, biased the fitted amplitude or failed the fit
- Averaging: a job whose inputs are all rejected (by the baseline criteria or because they fail to load) now ends `finished` with no output file (it stayed `running` and kept polling); killed jobs stay `killed`, and the empty result is reported in the status bar
- Averaging: with 8 or more files (the parallel path) a scan is averaged only when all its fields match the shapes already accepted, as on the sequential path, and the job reports the number of scans actually averaged; a scan with a different lag count previously diluted G2 and its error bars
- Averaging: a second Start click on a queued, running, finished or killed job is ignored (it could crash the application)
- Averaging: an integer-typed first file no longer makes the sum fail or truncate on the sequential or parallel path (sums are float64), and a file is counted as accepted only after all of its fields were added
- Averaging: a queued job can now be killed with the Kill button; it ends `killed` without opening any file
- G2 fit panel: delay ranges so short that the tau bounds would round to an empty or inverted range no longer initialise the bounds, so a later, slower scan can still set usable defaults
- Fitting: tau-q with fewer than two distinct positive q values and both parameters free now reports a failed fit instead of raising a linear-algebra error or reporting the bounds midpoint as a success
- G2 regroup: a positive delay whose elapsed time underflows to zero seconds is now rejected with an error
- Q-map: the q-bin label lookup returns "invalid qbin" for booleans, non-integral numbers and non-numeric values, and accepts integral floats and NumPy integers
- Mask Editor: raw-frame averaging accumulates in float64 on every path, so one and several processes give the same image, and the averaged frame range (with a note when fewer frames than the dataset holds are used) is logged
- Mask Editor: a rejected mask import is reported as a failure in the status bar and log, without a modal dialog; datasets of unsupported type (strings, bytes, complex) are rejected the same way, and upper-case `.H5`/`.HDF5` extensions are accepted
- Mask Editor: parameter edits replace their own mask layer instead of accumulating; drawn exclusions add up across Applies (the eraser subtracts from them, an inclusive shape keeps only its region); Apply with nothing drawable is a no-op
- Mask Editor: ROIs are rasterised through their transform, so rotated shapes match pySimpleMask geometry; line ROIs (vertical and angled) created programmatically or as pyqtgraph `LineROI` items are rasterised the same way; the toolbar Line tool creates an editable strip; degenerate and off-image ROIs are ignored
- Mask Editor: Apply on a large curved ROI is slower than in 0.1.10 (about 2.4 s for a 2000-pixel ellipse on a 2167x2070 detector), because shapes are now rasterised as polygons to match pySimpleMask geometry

## [0.1.10] - 2026-08-11

### Added

- Mask Editor: Open Raw File action with off-thread loading and status-bar error reporting
- Mask Editor: APS 8-ID-I raw scattering-format reader stack (HDF5 loader, reader dispatch, NeXus metadata helpers, frame-range/parallel averaging)
- Mask Editor: automatic beam center detection UI wired to kernel

### Changed

- Add `optimistix` dependency, update CUDA install flow
- README: dynamic PyPI version badge
- SAXS-2D: debounce selection spinbox and tune two-time splitter ratios

### Fixed

- Two-time: preserve per-file q-bin selection across dataset switches
- Deps: keep `jax`/`jaxlib` lower bound at `>=0.8` (`interpax<=0.3.14` transitively caps `jax<0.11`; a `>=0.11` bound is unresolvable via a real `pip install`)
- CI: fix smoke-test collection gap, ruff format drift, missing Qt system libraries in smoke-test job
- Tests: stub startup dialog prompt in GUI conftest fixture; prune redundant GPU migration test classes; restore missing `ViewerKernel` mock fixture attributes
- pyproject.toml: `Changelog` project URL pointed at nonexistent `HISTORY.rst`; now points to `CHANGELOG.md`

## [0.1.9] - 2026-06-26

### Added

- CLI: `xv` and `xv-gui` short command aliases for `xpcsviewer` / `xpcsviewer-gui`
- Python 3.14 support
- OSTI GitLab mirror CI workflow
- Docs: README now covers command aliases and batch all-Q Bayesian fitting

### Changed

- Refine GUI tab availability logic
- Remove over-engineering and unused modules per repo-wide audit

### Fixed

- Session: persist absolute target paths so sessions restore correctly regardless of working directory
- GUI: resolve 13 verified defects from combined code-review pass
- Backends: drop stale `optimize` re-exports from `scipy_replacements`
- Resolve verified defects surfaced by multi-tool and adversarial review
- Docs (API): remove stale `backend` and `performance_monitor` module references

## [0.1.8] - 2026-05-07

### Changed

- Threading: fix race condition in `AsyncDataPreloader` — connect `@Slot` targets before worker submission to prevent signal loss under load
- Threading: add `threading.Lock` to `ViewerKernel` dataset cache to prevent `WeakValueDictionary` corruption under concurrent access
- Threading: LRU eviction in `WorkerManager` result/error storage (cap: 100 entries) to prevent unbounded memory growth
- Threading: optimised `UnifiedThreadingManager` shutdown — cancel pending futures before `pool.shutdown(wait=False)` to avoid hang on exit
- Schema: `G2Data.to_dict()` now returns defensive copies of all mutable array fields
- Performance benchmarks: mark `TestBottleneck*` with `@pytest.mark.flaky(reruns=3)` to tolerate CI timing variance
- Plothandler: `LazyMplCanvasBarV` in `plothandler/lazy_proxy.py` defers Matplotlib import until `showEvent` to reduce startup latency

## [0.1.7] - 2026-05-01

### Changed

- Constrain JAX versions and optimize performance benchmarks
- Add codecov configuration to ignore non-code paths

## [0.1.6] - 2026-03-12

### Fixed

- Python syntax error in Makefile `gpu-check` target (inline `if` with line continuations)

### Changed

- CI: bump `astral-sh/setup-uv` from v4 to v7 across all GitHub Actions workflows
- CI: bump GitHub Actions to latest majors (`checkout` v5→v6, `upload-artifact` v4→v7, `download-artifact` v5→v8, `cache` v4→v5, `codecov-action` v4→v5, `action-gh-release` v1→v2)

## [0.1.5] - 2026-03-04

### Added

- GPU acceleration setup: `gpu_cuda12` and `gpu_cuda13` optional dependency groups in pyproject.toml
- `check_plugin_conflicts()` in `utils/device.py` for detecting dual-plugin and version-mismatch issues
- `make gpu-diagnose` target for troubleshooting GPU plugin conflicts, version mismatches, and system CUDA
- `make gpu-check` now includes SVD computation test to verify GPU compute works end-to-end
- `make env-info` now includes GPU diagnostics output
- GPU troubleshooting table and platform support table in README.rst and installation docs

### Fixed

- P0: `trange(executor.map(...))` crash in averaging toolbox (trange expects int, not iterator)
- P0: `xf.at(key)` crash in averaging toolbox (XpcsFile has no `.at()` method)
- P1: Twotime HDF5 index off-by-one (`idx[3:]` → `idx[4:]` for `"dq_001"` keys)
- P1: `_computation_cache` attribute missing in XpcsFile tauq path (use `cache_put` instead)
- P1: Missing bounds `None` check before `assert len(bounds) == 2` in XpcsFile
- P1: `np.linspace` used for fit_x on log-x G2 plots in bayesian_assembly (use `np.logspace`)
- P1: `Normalize(vmin, vmax)` crash when `q_min == q_max` in fitting viz
- P1: `threading.Lock` deadlock in CleanupScheduler on re-entry (switched to `RLock`)
- P1: Race condition in singleton initialization for cleanup system (double-checked locking)
- P1: `_restore_session` crashes when `self.vk` is None due to missing data path
- P1: Missing leading `/` in `c2_g2` HDF5 path in `aps_8idi.py` key map
- P2: `statusbar()` call fails when statusbar is a QStatusBar widget, not callable
- P2: Null parent chain crash in matplot_qt and pyqtgraph plothandlers
- P2: Null `child_layout` access in `layout_helpers.py`
- P2: `self.vk` accessed without None check in 11 GUI methods (averaging, session, saxs2d, etc.)
- P2: `xf.__getattr__(key)` bypasses `@property` lazy-load in average_toolbox (use `getattr`)
- P2: `assert` on inconsistent C2 sampling rates replaced with warning + fallback
- P2: Division by zero in C2 statistics for 1x1 matrices
- P2: `saxs_2d_data.size` crash when saxs_2d_data is None
- P2: Off-by-one in `get_qbin_label` bounds check (`>` → `>=`)
- P2: `_connection_lock` held across `yield` in EnhancedHDF5Reader blocks all concurrent threads
- P2: Unhandled OSError in SimpleMask `save_mask()` h5py write
- P3: Dead `len()` call in `state_validator.py`
- Flaky window state signal test in GUI interactive tests

### Changed

- GPU install targets now uninstall all 6 JAX/CUDA packages before reinstalling (prevents PJRT plugin conflicts)
- `_print_gpu_warning()` in `utils/device.py` now shows full uninstall command and detected plugin issues
- `get_device_info()` returns `plugin_issues` field for runtime plugin conflict detection
- ArviZ `InferenceData` migrated to xarray `DataTree` for ArviZ 1.0+ compatibility (`FitResult.arviz_data`, `compute_bfmi`, `generate_arviz_diagnostics`, `bayesian_diagnosis`)
- 59 ruff auto-fixes: unused imports, `Callable` migration, unnecessary `else` after `return`
- Ruff auto-formatting applied across codebase

### Removed

- 16 flaky GUI tests: always-pass assertions (`assert True`, `len >= 0`, `or True`), race conditions (5–10 ms waits), and empty test bodies from `tests/gui_interactive/`
- Obsolete test frameworks, legacy validation scripts, and unused goldens (20+ files deleted)
- Offscreen golden snapshot test execution from CI workflow

### Documentation

- API docs coverage expanded: 8 utils modules (atomic_io, device, health_monitor, memory_predictor, reliability_manager, startup_optimizer, state_validator, visualization_optimizer), 3 scipy_replacements submodules, fitting sampler, fitting visualization, and schema validators
- LaTeX/PDF build configured: XeLaTeX engine with Unicode character support
- Fixed `curve_fit` docstring RST emphasis warning in scipy_replacements

### Build

- Consolidated `dev`, `docs`, and `test` dependency extra groups into base requirements
- CI: skip local hooks in pre-commit.ci, remove obsolete documentation group references
- Updated offscreen plotting golden image for snapshot tests
- Updated `sphinx-autodoc-typehints` and `tifffile` dependencies in `uv.lock`

## [0.1.3] - 2026-02-23

### Added

- "Plot All Q" button in G2 Fit tab for all-Q Bayesian overlay visualization
- Export button: CSV parameters, PDF/PNG figures, netCDF ArviZ diagnostics
- Sampler config spinboxes (warmup, samples, chains) for batch Bayesian fitting
- `fitting.viz` module: `plot_bayesian_all_q`, `export_bayesian_csv`, `export_bayesian_diagnostics`
- Batch all-Q Bayesian fitting with GUI integration
  - `fitting/bayesian_assembly.py` coordinator for per-Q NUTS sampling
  - Batch fitting dialog in G2 Fit tab with progress tracking
  - `assemble_fit_summary()` converts Bayesian posteriors to legacy format
- NLSQ 0.6.0 adoption with full feature delegation
  - Statistical metrics: R², adjusted R², RMSE, MAE, AIC, BIC
  - Confidence intervals (95% level) and prediction intervals
  - `workflow` parameter replacing presets ('auto', 'auto_global', 'hpc')
  - `stability`, `fallback`, `compute_diagnostics`, `show_progress` parameters
  - NLSQResult property delegation to native CurveFitResult
- SVG icon system with theme-aware `currentColor` replacement and caching
- Category tab bar with separator lines between tab groups
- 12-tab layout: G2 View, G2 Fit, G2 Map as separate tabs
- Bayesian inference worker with NUTS diagnosis dialog
- Q-bin spinbox with per-Q navigation and subplot highlight in G2 Fit tab
- ROI handles and Q-map colormap selector in SimpleMask
- `Q_UNIT_DISPLAY` constant and unit normalization helpers for consistent Q-unit rendering
- Comprehensive structured logging (rate limiting, JSON aggregation, `@log_timing`)
- Type-safe schema dataclasses for HDF5 data validation
- HDF5 facade with connection pooling and batch reading
- HDF5 connection pool (`max_size=25`, health checks)
- JAX GPU installation targets for system CUDA
- 91+ new tests (Phase 1 test suite update)
- Performance profiling and bottleneck analysis test suite

### Changed

- G2 tab split into three tabs (G2 View, G2 Fit, G2 Map)
- Compact layout for G2 Fit (2-column grid), Diffusion (3-column controls, 80px tauq_msg), and G2 Map tabs
- NLSQ `preset` parameter renamed to `workflow`
- Fitting backend migrated from scipy to NLSQ 0.6.0 library
- NLSQ sampler falls back to `init_to_uniform` with 1.5x warmup when health score is low
- `param_names` field added to NLSQResult and FitResult for canonical parameter ordering
- Exception-based validation replaces tuple-return pattern (`XPCSValidationError`)
- Lambda slots replaced with named functions in async kernel
- `NoFontMerging` font strategy restricted to macOS only (fixes Unicode glyph rendering on Linux)
- `scripts/` reorganized into `build/`, `screenshots/`, `validation/` subdirectories
- `examples/` directory removed (content covered by notebooks)
- `validation/` directory consolidated into `scripts/validation/`

### Fixed

- Bayesian fit results now stored on `bayesian_fit_summary` (no longer overwritten by NLSQ)
- G2 Fit tab auto-refreshes after "Fit All Q" batch completes
- Diffusion tab prefers Bayesian fit results when available
- Sampler kwargs (warmup, samples, chains) now forwarded to batch workers
- NLSQResult delegation: handle `confidence_intervals` as method or property
- NLSQResult delegation: handle `prediction_interval` returning `(n, 2)` array
- NLSQ fallback to uniform initialization when warm-start params are unreliable
- `param_names` ordering: prevent alphabetical dict-key scrambling in posterior predictive plots
- Q-unit double-encoded UTF-8 Angstrom bytes from HDF5 (Latin-1 fallback decode)
- JAX `TracerArrayConversionError` in model functions (use `jnp.exp` not `np.exp`)
- MCMC warm-start: use `init_to_value` instead of partial `init_params`
- Power-law fitting: correct `tau_err` and `bounds` API
- Legacy fitter: use initial guess for fixed parameters
- HDF5 fork-safety and float64 type coercions
- Qt main thread safety and resource leak prevention
- 38 P0/P1/P2 GUI issues from deep RCA analysis
- Batch coordinator initialization order (before `load_path`)
- Deterministic GPU fallback tests and PyQt6 compatibility coverage
- Type safety improvements across widgets and threading modules
- Concurrency deadlocks and signal safety in threading layer

### Performance

- G2, SAXS 1D, and twotime hot paths optimized (reduced array copies)
- Mask handling and file I/O: fewer intermediate array allocations
- `@jax.jit` applied to NLSQ model functions
- `vmap`/`scan`/`fori_loop` added to JAX backend
- HDF5 connection pooling and batch reading
- Tighter container margins and reduced splitter handles across all tabs

### Documentation

- Tutorial notebooks rewritten as self-contained with synthetic data
- Gallery screenshots refreshed for 12-tab compact layout
- API docs added for icons, category tab bar, Bayesian worker, exceptions
- Fitting and threading Sphinx references updated
- Fitting module Sphinx docs with NLSQResult metric docstrings
- Architecture docs: dependency analysis, integration catalog
- Installation docs updated to `xpcsviewer-gui` package name
- Dark-theme gallery screenshots
- Furo toctree cleanup (hidden sidebar navigation)
- Legacy redirect pages removed
- AGENTS.md and CONTRIBUTING.md modernized

## [0.1.2] - 2026-01-06

### Added

- SimpleMask module for interactive mask editing and Q-map generation
  - Drawing tools: Rectangle, Circle, Polygon, Line, Ellipse, Eraser
  - Q-map computation from detector geometry
  - Partition (Q-binning) utilities with dynamic/static partition support
  - Undo/redo history for mask operations
  - Export masks and partitions to XPCS Viewer via signals

### Documentation

- Comprehensive SimpleMask documentation added to Sphinx
- AST-based documentation analysis and updates

## [0.1.1] - 2026-01-06

### Added

- G2 Map tab with dynamic UI creation for visualizing g2 values across Q-space
- G2 stability visualization ported from upstream
- XPCS Viewer logo with Qt icon resources

### Changed

- Window title changed from "XPCS Toolkit" to "XPCS Viewer"
- G2 Map tab positioned after G2 tab for logical workflow
- Python target version updated to 3.13
- Session manager updated to support 11 tabs
- Sphinx documentation theme switched to Furo

### Documentation

- RST documentation files converted to Markdown
- Logo added to Sphinx header

### Fixed

- Session manager properly handles increased tab count
- Qt error regression test fixture added
- Method renamed from `plot_g2map` to `plot_g2_map` for consistency
- Bandit false positive B608 suppressed with nosec comment
- Ruff linting issues resolved across codebase
- CI breakages fixed: UI generation and missing assets repaired
- Invalid file scanning paths guarded
- Performance test stabilized

## [0.1.0] - 2026-01-05

### Initial Release - xpcsviewer package

This is the first release under the new package name `xpcsviewer`.

### Features

- G2 correlation analysis with single/double exponential fitting
- SAXS 1D/2D visualization and analysis
- Two-time correlation analysis with batch processing
- HDF5/NeXus data support (APS-8IDI beamline format)
- Sample stability monitoring
- File averaging with parallel processing

### GUI Modernization

- Light/dark theme support with automatic system detection
- Session persistence - resume work where you left off
- Command palette (Ctrl+Shift+P) for quick access to all commands
- Toast notifications for non-intrusive status updates
- Keyboard shortcut manager with customizable keybindings
- Drag-and-drop file handling with visual feedback
- Theme-aware PyQtGraph and Matplotlib plot backends

### Technical

- Python 3.12+ with PySide6 GUI framework
- Centralized constants module for configuration
- Comprehensive test coverage
- CI/CD with GitHub Actions
- Sphinx documentation
