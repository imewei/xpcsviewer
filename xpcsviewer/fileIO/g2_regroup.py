"""Read, regroup, and export multi-tau G2 from APS HDF5 files."""

import errno
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from operator import index
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import h5py
import hdf5plugin  # noqa: F401 - registers HDF5 compression filters
import numpy as np

from xpcsviewer.module.g2_outliers import (
    ERROR_MODELS,
    SMOOTH_BKG,
    ErrorModel,
    OutlierSettings,
    find_g2_pixel_outliers,
    find_g2_smooth_bkg_outliers,
    pixel_bin_bounds,
    scale_from_mean_intensity,
    smooth_bkg_reference,
)
from xpcsviewer.module.g2_regroup import G2Regrouping

from .aps_8idi import key

_NEXUS = key["nexus"]
HIST_BINS = 40
_FLOAT = np.finfo(np.float64)


@dataclass(frozen=True)
class G2RegroupResult:
    """Regrouped curves and the native delays and maps used to compute them."""

    source_path: Path
    qmap_path: Path
    delay_unit: str | bytes | None
    delay_list: np.ndarray
    delay_seconds: np.ndarray
    dynamic_bin_ids: np.ndarray
    normalized_g2: np.ndarray
    normalized_g2_err: np.ndarray
    static_roi_map: np.ndarray
    dynamic_roi_map: np.ndarray
    outliers: OutlierSettings | None = None
    error_model: ErrorModel = "per-pixel"

    def __post_init__(self) -> None:
        if self.error_model not in ERROR_MODELS:
            raise ValueError(f"error_model must be one of {ERROR_MODELS}")


@dataclass(frozen=True)
class BinSummary:
    """What the outlier finder saw in one static bin at one delay.

    ``n`` tested values, ``n_out`` of them above ``upper``. ``counts`` and
    ``edges`` histogram the finite ones; ``n_nonfinite`` counts the others.
    ``center`` is None for ``G2-smooth-bkg``. An empty or unchecked bin has
    ``n == 0`` and ``upper`` NaN.
    """

    n: int
    n_out: int
    center: float | None
    upper: float
    counts: np.ndarray  # int64, (HIST_BINS,)
    edges: np.ndarray  # float64, (HIST_BINS + 1,)
    n_nonfinite: int = 0


def _numeric_dataset(source: h5py.File, path: str) -> h5py.Dataset:
    dataset = source.get(path)
    if not isinstance(dataset, h5py.Dataset) or dataset.dtype.kind not in "iuf":
        raise ValueError(f"Expected a real numeric dataset at {path}")
    return dataset


def _positive_scalar(
    source: h5py.File, path: str, *, integral: bool = False
) -> np.integer | np.floating:
    dataset = _numeric_dataset(source, path)
    if dataset.size != 1:
        raise ValueError(f"Expected one timing value at {path}")
    value = np.asarray(dataset[()]).reshape(-1)[0]
    if not np.isfinite(value) or value <= 0 or (integral and value % 1 != 0):
        requirement = "a positive integer" if integral else "a finite positive number"
        raise ValueError(f"Expected {requirement} at {path}")
    return value


def _read_delays(
    source: h5py.File, delay_count: int
) -> tuple[np.ndarray, np.ndarray, str | bytes | None]:
    dataset = _numeric_dataset(source, _NEXUS["tau"])
    if not delay_count or dataset.shape not in (
        (delay_count,),
        (1, delay_count),
        (delay_count, 1),
    ):
        raise ValueError(
            "delay_list must be a nonempty vector matching the G2 delay count"
        )
    delays = dataset[()].reshape(-1)
    if not np.isfinite(delays).all() or np.any(delays < 0) or not np.any(delays > 0):
        raise ValueError(
            "delay_list must be finite and nonnegative with a positive delay"
        )

    frame_time = _positive_scalar(source, _NEXUS["t0"])
    stride_path, average_path = _NEXUS["stride_frame"], _NEXUS["avg_frame"]
    if (stride_path in source) != (average_path in source):
        raise ValueError(
            "Incomplete timing metadata: both stride_frame and avg_frame are required together"
        )
    if stride_path in source:
        stride = _positive_scalar(source, stride_path, integral=True)
        average = _positive_scalar(source, average_path, integral=True)
    else:
        stride = average = np.int64(1)
    timing_dtype = np.result_type(np.float64, delays, frame_time, stride, average)
    with np.errstate(over="ignore", invalid="ignore"):
        seconds = delays * (timing_dtype.type(frame_time) * stride * average)
    if not np.isfinite(seconds).all():
        raise ValueError("Elapsed delay seconds must be finite")
    if np.any((delays > 0) & (seconds == 0)):
        raise ValueError("Elapsed delay seconds underflow to zero")

    unit = dataset.attrs.get("units")
    return delays, seconds, unit if isinstance(unit, (str, bytes)) else None


def _read_roi_maps(
    qmap: h5py.File, detector_shape: tuple[int, int], *, native_only: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    static_path, dynamic_path = _NEXUS["sqmap"], _NEXUS["dqmap"]
    for prefix in ("",) if native_only else ("/xpcs", ""):
        static = qmap.get(static_path.removeprefix(prefix))
        dynamic = qmap.get(dynamic_path.removeprefix(prefix))
        if isinstance(static, h5py.Dataset) and isinstance(dynamic, h5py.Dataset):
            if static.shape != detector_shape or dynamic.shape != detector_shape:
                raise ValueError(
                    f"Both ROI maps must match detector shape {detector_shape}"
                )
            return static[()], dynamic[()]
    if native_only:
        raise ValueError("Expected both ROI maps in /xpcs/qmap")
    raise ValueError("Expected both ROI maps in /qmap or /xpcs/qmap")


def _read_scattering_1d(source: h5py.File, static_labels: np.ndarray) -> np.ndarray:
    """Return ``scattering_1d`` (label n -> entry n-1) for compact static labels."""
    path = _NEXUS["saxs_1d"]
    if path not in source:
        raise ValueError(f"G2-smooth-bkg requires scattering_1d at {path}")
    dataset = _numeric_dataset(source, path)
    size = dataset.size
    if dataset.shape not in ((size,), (1, size)):
        raise ValueError(f"scattering_1d at {path} must have shape (K,) or (1, K)")
    labels = np.unique(static_labels)
    if not np.array_equal(labels, np.arange(1, labels.size + 1)):
        raise ValueError(
            "G2-smooth-bkg requires compact static labels 1..K in the Q-map"
        )
    if labels.size != size:
        raise ValueError(
            f"scattering_1d has {size} entries but the Q-map has "
            f"{labels.size} static bins"
        )
    mapping_path = _NEXUS["static_index_mapping"]
    mapping = _numeric_dataset(source, mapping_path) if mapping_path in source else None
    if mapping is not None and mapping.size != size:
        raise ValueError(
            f"static_index_mapping has {mapping.size} entries but scattering_1d "
            f"has {size}"
        )
    return np.asarray(dataset[()], dtype=np.float64).reshape(-1)


@contextmanager
def _delay_context(delay_index: int) -> Iterator[None]:
    try:
        yield
    except ValueError as exc:
        raise ValueError(f"Invalid G2 at delay index {delay_index}: {exc}") from exc


def _for_each_delay(
    cube: h5py.Dataset,
    chunk_size: int,
    check_cancelled: Callable[[], None] | None,
    fn: Callable[[int, np.ndarray], None],
) -> None:
    """Read ``cube`` in bounded slices and call ``fn(delay_index, channels)``.

    Not a generator: a consumer's loop variable would keep the previous chunk
    alive while the next one is read.
    """
    delay_count = cube.shape[0]
    for start in range(0, delay_count, chunk_size):
        if check_cancelled is not None:
            check_cancelled()
        stop = min(start + chunk_size, delay_count)
        chunk = cube[start:stop]
        for delay_index in range(start, stop):
            with _delay_context(delay_index):
                fn(delay_index, chunk[delay_index - start])
        del chunk


def _pixel_values(settings: OutlierSettings, active: np.ndarray) -> np.ndarray:
    """Return the per-pixel statistic that the MAD/STD finder tests."""
    if settings.target != "g2-per-pixel":
        return active[0]
    values = active[0] / (active[1] * active[2])
    if not np.isfinite(values).all():
        raise ValueError("Normalized pixel G2 must be finite")
    return values


def _detect_delay(
    grouping: G2Regrouping,
    settings: OutlierSettings,
    channels: np.ndarray,
    scale: float,
    scattering: np.ndarray | None,
    warn_skipped: bool = True,
) -> np.ndarray:
    """Return the bool ``(n_included,)`` outlier mask for one delay."""
    active = grouping.active_pixels(channels)
    with np.errstate(all="ignore"):
        if settings.method == SMOOTH_BKG:
            if scattering is None:
                raise ValueError("G2-smooth-bkg detection requires scattering_1d")
            return find_g2_smooth_bkg_outliers(
                grouping.static_dense_ids,
                active[0][None],
                scattering,
                scale,
                settings.threshold,
                warn_skipped=warn_skipped,
            )[0]
        values = _pixel_values(settings, active)
        return find_g2_pixel_outliers(
            grouping.static_dense_ids,
            np.asarray(values, dtype=np.float64)[None],
            settings.threshold,
            settings.method,
        )[0]


class _Inputs(NamedTuple):
    cube: h5py.Dataset
    delay_list: np.ndarray
    delay_seconds: np.ndarray
    delay_unit: str | bytes | None
    static_map: np.ndarray
    dynamic_map: np.ndarray
    regrouping: G2Regrouping
    scattering: np.ndarray | None  # G2-smooth-bkg only


@contextmanager
def _open_inputs(
    source_path: Path, qmap_path: Path, outliers: OutlierSettings | None
) -> Iterator[_Inputs]:
    """Open and validate the source and Q-map; no cube data is read."""
    smooth = outliers is not None and outliers.method == SMOOTH_BKG
    if smooth and not os.path.samefile(source_path, qmap_path):
        raise ValueError(
            "G2-smooth-bkg requires the Q-map to be the source file, "
            "whose scattering_1d matches its own ROI maps"
        )

    with (
        h5py.File(source_path, "r") as source,
        # smooth-bkg: the Q-map is the source, so take it from the same handle.
        nullcontext(source) if smooth else h5py.File(qmap_path, "r") as qmap,
    ):
        cube = _g2_cube(source)
        delay_count = cube.shape[0]
        if outliers is not None and outliers.min_tag_count > delay_count:
            # Flag counts are at most delay_count, so nothing could be rejected.
            raise ValueError(
                f"min_tag_count {outliers.min_tag_count} exceeds the "
                f"{delay_count} delays: the persistence filter would reject nothing"
            )
        delays, seconds, unit = _read_delays(source, delay_count)
        static_map, dynamic_map = _read_roi_maps(
            qmap, cube.shape[-2:], native_only=smooth
        )
        regrouping = G2Regrouping(static_map, dynamic_map)
        scattering = (
            _read_scattering_1d(source, regrouping.static_labels) if smooth else None
        )
        yield _Inputs(
            cube,
            delays,
            seconds,
            unit,
            static_map,
            dynamic_map,
            regrouping,
            scattering,
        )


def _scale_pass(
    inputs: _Inputs,
    chunk_size: int,
    check_cancelled: Callable[[], None] | None,
) -> float:
    """Fit the ``G2-smooth-bkg`` scale from the mean IP/IF of every delay."""
    regrouping = inputs.regrouping
    total = np.zeros(regrouping.static_labels.size)
    comp = np.zeros_like(total)

    def accumulate(_: int, channels: np.ndarray) -> None:
        # shortcut: first-order compensation; nested cancellation beyond
        # ~2**53 dynamic range is not recovered, upgrade to a fully
        # exact reduction if signed intensities of that range appear.
        active = regrouping.active_pixels(channels)
        with np.errstate(all="ignore"):
            x = (active[1] + active[2]) / 2
            t = total + x
            comp[:] += np.where(
                np.abs(total) >= np.abs(x), (total - t) + x, (x - t) + total
            )
            total[:] = t

    _for_each_delay(inputs.cube, chunk_size, check_cancelled, accumulate)
    if inputs.scattering is None:
        raise ValueError("G2-smooth-bkg requires scattering_1d")
    with np.errstate(all="ignore"):
        mean = (total + comp) / inputs.cube.shape[0]
    return scale_from_mean_intensity(
        mean, regrouping.static_dense_ids, inputs.scattering
    )


def _detector(
    inputs: _Inputs, settings: OutlierSettings, scale: float
) -> Callable[[np.ndarray], np.ndarray]:
    """Bind ``_detect_delay``, logging the skipped-bin warning only once."""
    first_detection = [True]  # the skipped-bin warning is the same per delay

    def detect(channels: np.ndarray) -> np.ndarray:
        warn, first_detection[0] = first_detection[0], False
        return _detect_delay(
            inputs.regrouping, settings, channels, scale, inputs.scattering, warn
        )

    return detect


def _count_flags(
    inputs: _Inputs,
    detect: Callable[[np.ndarray], np.ndarray],
    chunk_size: int,
    check_cancelled: Callable[[], None] | None,
) -> np.ndarray:
    """Return the int32 ``(n_included,)`` number of delays flagging each pixel."""
    counts = np.zeros(inputs.regrouping.static_labels.size, dtype=np.int32)

    def count(_: int, channels: np.ndarray) -> None:
        counts[:] += detect(channels)

    _for_each_delay(inputs.cube, chunk_size, check_cancelled, count)
    return counts


def _chunk_size(delays_per_chunk: int) -> int:
    chunk_size = index(delays_per_chunk)
    if chunk_size <= 0:
        raise ValueError("delays_per_chunk must be positive")
    return chunk_size


def read_g2_regroup(
    source_path: Path,
    qmap_path: Path,
    *,
    delays_per_chunk: int = 1,
    check_cancelled: Callable[[], None] | None = None,
    outliers: OutlierSettings | None = None,
    error_model: ErrorModel = "per-pixel",
) -> G2RegroupResult:
    """Regroup APS multi-tau G2 using bounded reads and an external Q-map.

    With ``outliers`` set, flagged pixels are left out of the static-bin means.
    Every pass reads at most ``delays_per_chunk`` delays at a time: a scale pass
    for ``G2-smooth-bkg``, a flag-count pass when ``min_tag_count > 0``, then
    the regroup pass.
    """
    chunk_size = _chunk_size(delays_per_chunk)
    if error_model not in ERROR_MODELS:
        raise ValueError(f"error_model must be one of {ERROR_MODELS}")

    with _open_inputs(source_path, qmap_path, outliers) as inputs:
        regrouping = inputs.regrouping
        delay_count = inputs.cube.shape[0]
        bin_ids = regrouping.dynamic_bin_ids
        g2 = np.empty((delay_count, bin_ids.size), dtype=np.float64)
        error = np.empty_like(g2)

        def for_each_delay(fn: Callable[[int, np.ndarray], None]) -> None:
            _for_each_delay(inputs.cube, chunk_size, check_cancelled, fn)

        def regroup(
            delay_index: int, channels: np.ndarray, reject: np.ndarray | None = None
        ) -> None:
            g2[delay_index], error[delay_index] = regrouping.compute_delay(
                channels, reject, error_model
            )

        if outliers is None:
            for_each_delay(regroup)
        else:
            scale = (
                _scale_pass(inputs, chunk_size, check_cancelled)
                if outliers.method == SMOOTH_BKG
                else 0.0
            )
            detect = _detector(inputs, outliers, scale)
            if outliers.min_tag_count > 0:
                counts = _count_flags(inputs, detect, chunk_size, check_cancelled)
                reject = counts >= outliers.min_tag_count
                for_each_delay(lambda i, channels: regroup(i, channels, reject))
            else:
                for_each_delay(
                    lambda i, channels: regroup(i, channels, detect(channels))
                )

    return G2RegroupResult(
        source_path=source_path,
        qmap_path=qmap_path,
        delay_unit=inputs.delay_unit,
        delay_list=inputs.delay_list,
        delay_seconds=inputs.delay_seconds,
        dynamic_bin_ids=bin_ids,
        normalized_g2=g2,
        normalized_g2_err=error,
        static_roi_map=inputs.static_map,
        dynamic_roi_map=inputs.dynamic_map,
        outliers=outliers,
        error_model=error_model,
    )


def _provenance_filename(path: Path) -> str | bytes:
    name = path.name
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return os.fsencode(name)
    return name


def export_g2_regroup(result: G2RegroupResult, destination: Path) -> None:
    """Write a standalone regrouped HDF5 artifact to a new destination."""
    if os.path.lexists(destination):
        raise FileExistsError(errno.EEXIST, "Destination already exists", destination)

    temporary = NamedTemporaryFile(
        dir=destination.parent, prefix=".g2-regroup-", suffix=".tmp", delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary, h5py.File(temporary, "w") as artifact:
            artifact.attrs["xpcsviewer_artifact"] = "g2_regroup"
            multitau = artifact.create_group("/xpcs/multitau")
            multitau.attrs["source_filename"] = _provenance_filename(result.source_path)
            multitau.attrs["qmap_filename"] = _provenance_filename(result.qmap_path)
            multitau.attrs["error_model"] = result.error_model
            if result.outliers is None:
                multitau.attrs["outlier_rejection"] = "off"
            else:
                multitau.attrs["outlier_rejection"] = "on"
                multitau.attrs["outlier_method"] = result.outliers.method
                multitau.attrs["outlier_threshold"] = float(result.outliers.threshold)
                multitau.attrs["outlier_min_tag_count"] = int(
                    result.outliers.min_tag_count
                )
                if result.outliers.method != SMOOTH_BKG:
                    multitau.attrs["outlier_target"] = result.outliers.target
            delay_list = multitau.create_dataset("delay_list", data=result.delay_list)
            if result.delay_unit is not None:
                delay_list.attrs["units"] = result.delay_unit
            delay_seconds = multitau.create_dataset(
                "delay_seconds", data=result.delay_seconds
            )
            delay_seconds.attrs["units"] = "s"
            multitau["dynamic_bin_ids"] = result.dynamic_bin_ids
            multitau["normalized_g2"] = result.normalized_g2
            multitau["normalized_g2_err"] = result.normalized_g2_err
            qmap = artifact.create_group("/qmap")
            qmap["static_roi_map"] = result.static_roi_map
            qmap["dynamic_roi_map"] = result.dynamic_roi_map

        try:
            os.link(temporary_path, destination)
        except FileExistsError:
            raise
        except OSError as exc:
            raise OSError(
                exc.errno,
                f"Could not publish G2 export atomically ({exc.strerror}). "
                "Please choose another destination",
                destination,
            ) from exc
    finally:
        temporary_path.unlink(missing_ok=True)


def _g2_cube(source: h5py.File) -> h5py.Dataset:
    cube = _numeric_dataset(source, _NEXUS["G2"])
    if cube.ndim != 4 or cube.shape[1] != 3:
        raise ValueError("unnormalized_G2 must have shape (delays, 3, y, x)")
    return cube


def _check_delay_index(delay_index: int, delay_count: int) -> None:
    if not 0 <= delay_index < delay_count:
        raise IndexError(f"delay index {delay_index} is outside [0, {delay_count})")


def read_g2_delay(source_path: Path, delay_index: int) -> np.ndarray:
    """Return the ``(3, y, x)`` channels of one delay, as stored."""
    with h5py.File(source_path, "r") as source:
        cube = _g2_cube(source)
        _check_delay_index(delay_index, cube.shape[0])
        return cube[delay_index : delay_index + 1][0]


def g2_delay_count(source_path: Path) -> tuple[int, np.ndarray]:
    """Return the delay count and the elapsed seconds of each delay."""
    with h5py.File(source_path, "r") as source:
        count = _g2_cube(source).shape[0]
        return count, _read_delays(source, count)[1]


# --- outlier debug data -------------------------------------------------------


def smooth_bkg_scale(
    source_path: Path,
    qmap_path: Path,
    *,
    delays_per_chunk: int = 1,
    check_cancelled: Callable[[], None] | None = None,
) -> float:
    """Fit the ``G2-smooth-bkg`` scale as the driver does, reading every delay once."""
    chunk_size = _chunk_size(delays_per_chunk)
    with _open_inputs(source_path, qmap_path, OutlierSettings(SMOOTH_BKG)) as inputs:
        return _scale_pass(inputs, chunk_size, check_cancelled)


def static_bin_labels(
    source_path: Path, qmap_path: Path, settings: OutlierSettings
) -> np.ndarray:
    """Return the sorted static labels of the Q-map that detection would use."""
    with _open_inputs(source_path, qmap_path, settings) as inputs:
        return inputs.regrouping.static_bin_ids


def outlier_flag_counts(
    source_path: Path,
    qmap_path: Path,
    settings: OutlierSettings,
    *,
    scale: float | None = None,
    delays_per_chunk: int = 1,
    check_cancelled: Callable[[], None] | None = None,
) -> np.ndarray:
    """Return how many delays flag each pixel, int32 detector image, -1 outside."""
    chunk_size = _chunk_size(delays_per_chunk)
    with _open_inputs(source_path, qmap_path, settings) as inputs:
        if scale is None:
            scale = (
                _scale_pass(inputs, chunk_size, check_cancelled)
                if settings.method == SMOOTH_BKG
                else 0.0
            )
        detect = _detector(inputs, settings, scale)
        counts = _count_flags(inputs, detect, chunk_size, check_cancelled)
        mask = inputs.regrouping.included_mask
    image = np.full(mask.shape, -1, dtype=np.int32)
    image[mask] = counts
    return image


def _histogram(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``HIST_BINS`` counts of nonempty finite ``values`` over finite, rising edges."""
    low, high = float(values.min()), float(values.max())
    # np.histogram refuses a range with only a few float spacings per bin.
    step = max(4 * _FLOAT.eps * max(abs(low), abs(high)), _FLOAT.tiny)
    if high - low <= HIST_BINS * step:
        pad = max(0.5, HIST_BINS * step)
        low = max(low - pad, -_FLOAT.max)
        high = min(high + pad, _FLOAT.max)
    # A range wider than float64 is binned at half scale.
    factor = 1.0 if np.isfinite(high - low) else 0.5
    counts, edges = np.histogram(
        values * factor, bins=HIST_BINS, range=(low * factor, high * factor)
    )
    return counts.astype(np.int64), edges / factor


def _summary(
    tested: np.ndarray, n_out: int, center: float | None, upper: float
) -> BinSummary:
    finite = tested[np.isfinite(tested)]
    if finite.size:
        counts, edges = _histogram(finite)
    else:
        counts = np.zeros(HIST_BINS, dtype=np.int64)
        edges = np.linspace(0.0, 1.0, HIST_BINS + 1)
    return BinSummary(
        tested.size, n_out, center, upper, counts, edges, tested.size - finite.size
    )


def _bin_summary(
    settings: OutlierSettings,
    values: np.ndarray,
    n_out: int,
    reference: np.ndarray | None,
) -> BinSummary:
    """Summarize one bin: ``values`` is the tested statistic, or G2 for smooth-bkg."""
    if reference is None:
        center, upper, empty = pixel_bin_bounds(
            values[None], settings.threshold, settings.method
        )
        if not empty[0]:
            tested = values[values != 0]
            return _summary(tested, n_out, float(center[0]), float(upper[0]))
    elif reference[0] > 0:  # one reference per static bin
        ratio = values / reference**2
        return _summary(ratio, n_out, None, float(settings.threshold))
    return _summary(np.empty(0), 0, None, np.nan)


def _summarizer(
    inputs: _Inputs, settings: OutlierSettings, scale: float
) -> Callable[[np.ndarray, list[np.ndarray]], list[BinSummary]]:
    """Return ``f(channels, bins)``; ``bins`` holds included-pixel indices."""
    regrouping = inputs.regrouping
    detect = _detector(inputs, settings, scale)
    reference: np.ndarray | None = None
    if settings.method == SMOOTH_BKG:
        if inputs.scattering is None:
            raise ValueError("G2-smooth-bkg requires scattering_1d")
        with np.errstate(all="ignore"):
            reference = smooth_bkg_reference(
                regrouping.static_dense_ids, inputs.scattering, scale
            )

    def summarize(channels: np.ndarray, bins: list[np.ndarray]) -> list[BinSummary]:
        flags = detect(channels)
        active = regrouping.active_pixels(channels)
        with np.errstate(all="ignore"):
            values = _pixel_values(settings, active) if reference is None else active[0]
            return [
                _bin_summary(
                    settings,
                    values[pixels],
                    int(np.count_nonzero(flags[pixels])),
                    None if reference is None else reference[pixels],
                )
                for pixels in bins
            ]

    return summarize


def bin_sweep_summaries(
    source_path: Path,
    qmap_path: Path,
    settings: OutlierSettings,
    static_label: int,
    *,
    scale: float | None = None,
    delays_per_chunk: int = 1,
    check_cancelled: Callable[[], None] | None = None,
) -> list[BinSummary]:
    """Summarize one static bin at every delay."""
    chunk_size = _chunk_size(delays_per_chunk)
    label = index(static_label)
    with _open_inputs(source_path, qmap_path, settings) as inputs:
        pixels = np.flatnonzero(inputs.regrouping.static_labels == label)
        if not pixels.size:
            raise ValueError(f"Static label {label} is not in the Q-map")
        if scale is None:
            scale = (
                _scale_pass(inputs, chunk_size, check_cancelled)
                if settings.method == SMOOTH_BKG
                else 0.0
            )
        summarize = _summarizer(inputs, settings, scale)
        summaries: list[BinSummary] = []
        _for_each_delay(
            inputs.cube,
            chunk_size,
            check_cancelled,
            lambda _, channels: summaries.extend(summarize(channels, [pixels])),
        )
    return summaries


def delay_sweep_summaries(
    source_path: Path,
    qmap_path: Path,
    settings: OutlierSettings,
    delay_index: int,
    *,
    scale: float | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> dict[int, BinSummary]:
    """Summarize every static bin, keyed by its label, at one delay."""
    delay_index = index(delay_index)
    with _open_inputs(source_path, qmap_path, settings) as inputs:
        _check_delay_index(delay_index, inputs.cube.shape[0])
        if scale is None:
            scale = (
                _scale_pass(inputs, 1, check_cancelled)
                if settings.method == SMOOTH_BKG
                else 0.0
            )
        summarize = _summarizer(inputs, settings, scale)
        if check_cancelled is not None:
            check_cancelled()
        channels = inputs.cube[delay_index : delay_index + 1][0]
        ids = inputs.regrouping.static_dense_ids
        bins = np.split(
            np.argsort(ids, kind="stable"), np.cumsum(np.bincount(ids)[1:-1])
        )
        with _delay_context(delay_index):
            summaries = summarize(channels, bins)
        labels = inputs.regrouping.static_bin_ids
    return {int(k): v for k, v in zip(labels, summaries, strict=True)}
