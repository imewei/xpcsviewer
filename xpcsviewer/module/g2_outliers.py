"""Pure NumPy G2 outlier detection (ported from upstream ``g2_utils``).

Detection is upper-bound only. With ``min_tag_count == 0`` it is independent per
(static bin, delay); a positive ``min_tag_count`` couples delays through a
flag-count filter applied at every delay.
Zero-valued pixels are excluded from the statistics and never generate initial
tags; the persistence filter can still reject such a pixel at a zero-valued delay
when it was tagged at other delays.
"""

import math
import numbers
import warnings
from dataclasses import dataclass
from typing import Final, Literal, get_args

import numpy as np

from xpcsviewer.utils.logging_config import get_logger

logger = get_logger(__name__)

OutlierMethod = Literal["MeanAbsoluteDeviation", "StandardDeviation", "G2-smooth-bkg"]
OutlierTarget = Literal["g2-per-pixel", "G2"]
ErrorModel = Literal["per-pixel", "sq-group"]

OUTLIER_METHODS: tuple[OutlierMethod, ...] = get_args(OutlierMethod)
OUTLIER_TARGETS: tuple[OutlierTarget, ...] = get_args(OutlierTarget)
ERROR_MODELS: tuple[ErrorModel, ...] = get_args(ErrorModel)
SMOOTH_BKG: Final = "G2-smooth-bkg"
PIXEL_METHODS = tuple(m for m in OUTLIER_METHODS if m != SMOOTH_BKG)
_MAX_TAG_COUNT = int(np.iinfo(np.int32).max)  # flag counts are int32


@dataclass(frozen=True)
class OutlierSettings:
    """Validated outlier-rejection settings."""

    method: OutlierMethod = "MeanAbsoluteDeviation"
    threshold: float = 3.0
    target: OutlierTarget = "g2-per-pixel"
    min_tag_count: int = 0

    def __post_init__(self) -> None:
        if self.method not in OUTLIER_METHODS:
            raise ValueError(f"Unknown outlier method: {self.method!r}")
        if self.target not in OUTLIER_TARGETS:
            raise ValueError(f"Unknown outlier target: {self.target!r}")
        t: object = self.threshold
        try:
            valid_threshold = (
                not isinstance(t, bool)
                and isinstance(t, numbers.Real)
                and math.isfinite(t)
                and not t < 0
            )
        except OverflowError:  # e.g. 10**400 has no float representation
            valid_threshold = False
        if not valid_threshold:
            raise ValueError(f"threshold must be a finite number >= 0, got {t!r}")
        n: object = self.min_tag_count
        if (
            isinstance(n, bool)
            or not isinstance(n, numbers.Integral)
            or n < 0
            or int(n) > _MAX_TAG_COUNT
        ):
            raise ValueError(
                f"min_tag_count must be an integer in [0, {_MAX_TAG_COUNT}], got {n!r}"
            )

    def summary(self) -> str:
        """One-line description for logs and UI."""
        target = "" if self.method == SMOOTH_BKG else f", target {self.target}"
        return (
            f"{self.method}, threshold {self.threshold:.10g}{target}, "
            f"min tag {self.min_tag_count}"
        )


def average_by_qindex(idx_map: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """Average each row of ``arr`` over the pixels of each dense id ``1..max``.

    Ids absent from ``idx_map`` average to 0 (count clipped to 1).
    """
    if arr.ndim != 2:
        raise ValueError("Array must be 2D")
    idx = np.asarray(idx_map).ravel().astype(np.intp)
    if idx.size != arr.shape[1]:
        raise ValueError("Index map size must match array columns")
    size = int(idx.max()) + 1
    count = np.clip(np.bincount(idx, minlength=size)[1:], 1, None)
    return np.array(
        [np.bincount(idx, weights=row, minlength=size)[1:] / count for row in arr]
    )


def _apply_persistence_filter(bad: np.ndarray, min_tag_count: int) -> np.ndarray:
    """Keep only pixels flagged at ``min_tag_count`` delays or more, at every delay.

    Modifies ``bad`` in place. ``min_tag_count == 0`` keeps per-delay flags.
    """
    if min_tag_count > 0:
        bad[:] = bad.sum(axis=0) >= min_tag_count
    return bad


def _require_pixel_method(method: str) -> None:
    if method not in PIXEL_METHODS:
        raise ValueError(f"method must be one of {PIXEL_METHODS}, got {method!r}")


def pixel_bin_bounds(
    vals_roi: np.ndarray, threshold: float, method: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-delay ``center``, ``upper`` and ``empty`` of one static bin.

    Args:
        vals_roi: The bin's pixel values, shape ``(n_delays, n_pix)``.
        threshold: Spreads above the center that reject a pixel.
        method: One of the pixel-statistic methods.

    Returns:
        ``center``, ``upper = center + threshold * spread`` and ``empty`` (no
        nonzero non-NaN value), each ``(n_delays,)``. An empty row keeps the
        placeholders center 0 and spread 1.
    """
    _require_pixel_method(method)
    vals_roi_nan = np.where(vals_roi == 0, np.nan, vals_roi)

    with warnings.catch_warnings():
        # An all-zero row is an all-NaN row: legitimate, handled via nan_to_num.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        if method == "StandardDeviation":
            center = np.nanmean(vals_roi_nan, axis=1, keepdims=True)
            spread = np.nanstd(vals_roi_nan, axis=1, keepdims=True)
        else:
            center = np.nanmedian(vals_roi_nan, axis=1, keepdims=True)
            spread = np.nanmedian(np.abs(vals_roi_nan - center), axis=1, keepdims=True)

    center = np.nan_to_num(center, nan=0.0)
    spread = np.nan_to_num(spread, nan=1.0)
    spread[spread == 0] = 1.0
    hi = center + threshold * spread
    return center[:, 0], hi[:, 0], np.isnan(vals_roi_nan).all(axis=1)


def find_g2_pixel_outliers(
    sqmap: np.ndarray,
    values: np.ndarray,
    threshold: float = 3.0,
    method: str = "MeanAbsoluteDeviation",
    min_tag_count: int = 0,
) -> np.ndarray:
    """Flag per-pixel, per-delay outliers of ``values`` within each static bin.

    Args:
        sqmap: Static ids, shape ``(n_pixels,)``; dense or sparse positive integers
            of any width, 0 = outside every bin.
        values: Per-pixel statistic, shape ``(n_delays, n_pixels)``.
        threshold: Spreads above the center that reject a pixel.
        method: ``"MeanAbsoluteDeviation"`` (median/MAD) or ``"StandardDeviation"``.
        min_tag_count: Persistence filter (see :func:`_apply_persistence_filter`).

    Returns:
        Boolean mask with the shape of ``values``.

    Raises:
        ValueError: If ``method`` is not a pixel-statistic method
            (``G2-smooth-bkg`` has its own finder).
    """
    _require_pixel_method(method)  # here too: with no occupied bin, nothing else would
    sqmap = np.asarray(sqmap)
    bad = np.zeros(values.shape, dtype=bool)

    # Group by occupied id via a stable sort; never loop over arange(max id).
    order = np.argsort(sqmap, kind="stable")
    sorted_sq = sqmap[order]
    uniq, first = np.unique(sorted_sq, return_index=True)
    bounds = np.append(first, sorted_sq.size)

    for k, label in enumerate(uniq):
        if label == 0:
            continue
        pix_idx = order[bounds[k] : bounds[k + 1]]
        vals_roi = values[:, pix_idx]
        hi = pixel_bin_bounds(vals_roi, threshold, method)[1][:, None]

        # Zeros are never flagged, even when hi < 0 (mixed-sign bin).
        bad[:, pix_idx] = (vals_roi > hi) & (vals_roi != 0)

    return _apply_persistence_filter(bad, min_tag_count)


def scale_from_mean_intensity(
    combined_mean: np.ndarray, sqmap_1d: np.ndarray, scattering_1d: np.ndarray
) -> float:
    """Closed-form least-squares scale between mean IP/IF intensity and scattering_1d.

    ``scale = sum(combined_sq * s) / sum(s**2)`` over populated static bins with
    finite ``s``, where ``combined_sq`` is ``combined_mean`` averaged per bin.
    Dense-only: static labels must be compact ``1..K``.

    Args:
        combined_mean: ``(n_pixels,)`` mean over delays of ``(IP + IF) / 2``.
        sqmap_1d: Dense static ids, ``(n_pixels,)``.
        scattering_1d: Indexed by label - 1; at least ``max(sqmap_1d)`` entries.

    Raises:
        ValueError: On bad sizes, non-finite inputs or fitted scale, or when no
            populated bin has a positive ``scale * scattering_1d`` reference.
    """
    sqmap_1d = np.asarray(sqmap_1d)
    combined_mean = np.asarray(combined_mean, dtype=np.float64)
    if combined_mean.shape != (sqmap_1d.size,):
        raise ValueError("combined_mean must be 1-D with one entry per pixel")
    if not np.all(np.isfinite(combined_mean[sqmap_1d.ravel() > 0])):
        raise ValueError("combined_mean must be finite over pixels in a static bin")
    n_sq = int(sqmap_1d.max())
    scattering_1d = np.asarray(scattering_1d)
    if scattering_1d.size < n_sq:
        raise ValueError(
            f"scattering_1d has {scattering_1d.size} entries, "
            f"fewer than the {n_sq} sq bins in sqmap"
        )
    scattering_1d = scattering_1d[:n_sq].astype(float)

    combined_sq = average_by_qindex(sqmap_1d, combined_mean[None, :])[0]
    count = np.bincount(sqmap_1d.ravel().astype(np.intp), minlength=n_sq + 1)[
        1 : n_sq + 1
    ]
    valid = (count > 0) & np.isfinite(scattering_1d)
    if not np.any(valid):
        raise ValueError(
            "no populated sq bin has a finite scattering_1d value; cannot fit scale"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        denom = np.sum(scattering_1d[valid] ** 2)
        if denom == 0:
            raise ValueError(
                "scattering_1d is all zero over the populated sq bins; cannot fit scale"
            )
        scale = float(np.sum(combined_sq[valid] * scattering_1d[valid]) / denom)
    if not math.isfinite(scale):
        raise ValueError("fitted scale is not finite")
    if not np.any(scale * scattering_1d[valid] > 0):
        raise ValueError(
            "no populated static bin has a positive scale * scattering_1d reference"
        )
    return scale


def fit_scattering_scale(
    G2: np.ndarray, sqmap_1d: np.ndarray, scattering_1d: np.ndarray
) -> float:
    """Fit the scale from a full cube; ``G2`` is ``(n_delays, n_channels, ...)``."""
    G2 = G2.reshape(G2.shape[0], G2.shape[1], -1)
    ip = G2[:, 1].astype(np.float64)
    if_ = G2[:, 2].astype(np.float64)
    combined_mean = np.mean((ip + if_) / 2.0, axis=0)
    return scale_from_mean_intensity(combined_mean, sqmap_1d, scattering_1d)


def smooth_bkg_reference(
    sqmap_1d: np.ndarray, scattering_1d: np.ndarray, scale: float
) -> np.ndarray:
    """Per-pixel ``scale * scattering_1d[bin]``, the ``G2-smooth-bkg`` reference.

    0 outside every bin and where ``scattering_1d`` is not finite. Arguments as in
    :func:`find_g2_smooth_bkg_outliers`.
    """
    sqmap_1d = np.asarray(sqmap_1d).astype(np.intp)
    n_sq = int(sqmap_1d.max())
    scattering_1d = np.asarray(scattering_1d)[:n_sq].astype(float)

    smooth_by_bin = np.zeros(n_sq + 1)
    finite = np.isfinite(scattering_1d)
    smooth_by_bin[1:][finite] = scale * scattering_1d[finite]
    return smooth_by_bin[sqmap_1d]


def find_g2_smooth_bkg_outliers(
    sqmap_1d: np.ndarray,
    G2_channel0: np.ndarray,
    scattering_1d: np.ndarray,
    scale: float,
    threshold: float = 3.0,
    min_tag_count: int = 0,
    warn_skipped: bool = True,
) -> np.ndarray:
    """Flag pixels where ``G2_channel0 / (scale * scattering_1d[bin]) ** 2 > threshold``.

    Pixels outside every bin, or in a bin whose reference is not positive
    (non-finite, zero, negative or masked ``scattering_1d``), are never flagged.
    Detection is unchanged by that; with ``warn_skipped`` the number of populated
    bins left unchecked is logged as a warning.
    """
    sqmap_1d = np.asarray(sqmap_1d).astype(np.intp)
    ipif_smooth = smooth_bkg_reference(sqmap_1d, scattering_1d, scale)

    live = ipif_smooth > 0
    if warn_skipped:
        counts = np.bincount(sqmap_1d)[1:]
        unchecked = np.bincount(sqmap_1d[~live], minlength=counts.size + 1)[1:]
        skipped = int(np.count_nonzero((counts > 0) & (unchecked > 0)))
        if skipped:
            logger.warning(
                "G2-smooth-bkg: %d populated static bins have a non-finite or "
                "non-positive scattering_1d reference and are never flagged",
                skipped,
            )
    bad = np.zeros(G2_channel0.shape, dtype=bool)
    bad[:, live] = (G2_channel0[:, live] / ipif_smooth[live] ** 2) > threshold
    return _apply_persistence_filter(bad, min_tag_count)
