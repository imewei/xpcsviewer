# Copyright © UChicago Argonne LLC
# See LICENSE-APACHE-2.0 for details (Apache License 2.0).
#
# Ported from pySimpleMask 56245b4 `src/pysimplemask/core/outlier_removal.py`;
# modified for xpcsviewer.
"""Outlier detection in q rings and in adjacent boxes (Qt-free).

Two statistics, as in pySimpleMask:

* ``"percentile"``: the region's values are clipped to the ``percentile`` range;
  a pixel is flagged when ``|x - mean_clipped| >= cutoff * std_clipped``
  (population standard deviation of the clipped values).
* ``"mad"``: a pixel is flagged when ``|x - median| >= cutoff * MAD`` with the raw
  median absolute deviation (no 1.4826 scaling).

A region whose spread (clipped std or MAD) is below ``eps`` flags nothing. This
includes a non-constant region such as ``[1, 1, 1, 100]`` (median 1, MAD 0); it
is pySimpleMask's rule, kept for parity. Such regions are counted in
``OutlierReport.degenerate`` so that the skipped regions are visible.

Statistics use eligible pixels only: finite values in the ring or box (rings:
label > 0; boxes: valid in the mask and strictly positive).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

Method = Literal["percentile", "mad"]

#: Upper bounds that keep the search responsive on the GUI thread: the box
#: search is a Python loop over tiles, the ring search builds one partition.
MAX_BOX_TILES = 250_000
MAX_RINGS = 10_000

#: Row order of ``OutlierReport.curve``.
CURVE_ROWS = ("x", "reference", "threshold", "maximum", "mean")


@dataclass(frozen=True, eq=False)
class OutlierReport:
    """Result of an outlier search.

    Attributes:
        curve: ``(5, k)`` rows ``[x, reference, threshold, maximum, mean]``, one
            column per examined region whose reference is positive. ``x`` is q in
            the q-map's unit for rings and the box rank (0-based, raster order
            among the examined boxes) for boxes; the other rows are image counts.
        zero_loc: ``(2, M)`` integer ``[rows, cols]`` of the flagged pixels.
        examined: Regions with at least one eligible pixel.
        degenerate: Examined regions with no usable spread (zero spread, or no
            value inside the percentile bounds), where nothing is flagged.
    """

    curve: np.ndarray
    zero_loc: np.ndarray
    examined: int
    degenerate: int

    def __post_init__(self) -> None:
        if self.curve.ndim != 2 or self.curve.shape[0] != len(CURVE_ROWS):
            msg = (
                f"curve must have shape ({len(CURVE_ROWS)}, k), got {self.curve.shape}"
            )
            raise ValueError(msg)
        if self.zero_loc.ndim != 2 or self.zero_loc.shape[0] != 2:
            msg = f"zero_loc must have shape (2, M), got {self.zero_loc.shape}"
            raise ValueError(msg)
        if not 0 <= self.degenerate <= self.examined:
            msg = f"degenerate ({self.degenerate}) exceeds examined ({self.examined})"
            raise ValueError(msg)
        # The kernel stages zero_loc as the mask_outlier layer: it must stay what
        # was reported.
        self.curve.flags.writeable = False
        self.zero_loc.flags.writeable = False

    @property
    def flagged(self) -> int:
        """Number of flagged pixels."""
        return int(self.zero_loc.shape[1])


def _validate(
    method: str, cutoff: float, percentile: tuple[float, float], eps: float
) -> None:
    if method not in ("percentile", "mad"):
        msg = f"method must be 'percentile' or 'mad', got {method!r}"
        raise ValueError(msg)
    if not (np.isfinite(cutoff) and cutoff > 0):
        msg = f"cutoff must be a positive finite number, got {cutoff!r}"
        raise ValueError(msg)
    low, high = percentile
    if not 0 <= low < high <= 100:
        msg = f"percentile must satisfy 0 <= low < high <= 100, got {percentile!r}"
        raise ValueError(msg)
    if not (np.isfinite(eps) and eps >= 0):
        msg = f"eps must be a non-negative finite number, got {eps!r}"
        raise ValueError(msg)


def _spread_stats(
    values: np.ndarray, reference: float, spread: float, cutoff: float, eps: float
) -> tuple[float, float, np.ndarray, bool]:
    """The common tail: nothing is flagged when the spread is below ``eps``."""
    if spread < eps:
        return reference, reference, np.zeros(values.shape, dtype=bool), True
    k = _guard(values)  # an overflowed distance must not equal an overflowed limit
    return (
        reference,
        reference + cutoff * spread,
        np.abs(values / k - reference / k) >= cutoff * (spread / k),
        False,
    )


def _safe_scale(values: np.ndarray) -> float:
    """1, or the largest magnitude where sums or squares of ``values`` overflow."""
    largest = float(np.abs(values).max())
    return largest if largest > 1e150 else 1.0


def _mean(values: np.ndarray) -> float:
    scale = _safe_scale(values)
    return scale * float((values / scale).mean())


def _std(values: np.ndarray) -> float:
    scale = _safe_scale(values)
    return scale * float((values / scale).std())


def _guard(values: np.ndarray) -> float:
    """A power of two to divide by near the float64 limit, else 1.

    Sums and differences then stay finite, and the division is exact; ordinary
    and subnormal values are computed with directly.
    """
    return 2048.0 if float(np.abs(values).max()) > 1e300 else 1.0


def _without_overflow(
    statistic: Callable[[np.ndarray], np.ndarray], values: np.ndarray
) -> np.ndarray:
    """``statistic(values)``, recomputed on scaled values only where it overflowed.

    For statistics that add or subtract two values (median, percentile), which
    can pass float64 near its limit.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        direct = statistic(values)
    if np.isfinite(direct).all():
        return direct
    return np.where(np.isfinite(direct), direct, 2048.0 * statistic(values / 2048.0))


def _median(values: np.ndarray) -> float:
    return float(_without_overflow(np.median, values))


def _percentile_stats(
    values: np.ndarray, cutoff: float, percentile: tuple[float, float], eps: float
) -> tuple[float, float, np.ndarray, bool]:
    """``(reference, threshold, outlier, degenerate)`` for one region."""
    low, high = _without_overflow(lambda v: np.percentile(v, percentile), values)
    clipped = values[(values >= low) & (values <= high)]
    if clipped.size == 0:  # no value inside the bounds: the spread is undefined
        reference = _mean(values)
        return reference, reference, np.zeros(values.shape, dtype=bool), True
    return _spread_stats(values, _mean(clipped), _std(clipped), cutoff, eps)


def _mad_stats(
    values: np.ndarray, cutoff: float, eps: float
) -> tuple[float, float, np.ndarray, bool]:
    """``(reference, threshold, outlier, degenerate)`` for one region."""
    reference = _median(values)
    k = _guard(values)
    spread = k * _median(np.abs(values / k - reference / k))
    return _spread_stats(values, reference, spread, cutoff, eps)


def _region_stats(
    values: np.ndarray,
    method: str,
    cutoff: float,
    percentile: tuple[float, float],
    eps: float,
) -> tuple[float, float, np.ndarray, bool]:
    # float64 statistics: in float32 the std of a constant tile is not zero.
    # Integers are shifted to a central value first: float64 merges neighbours above
    # 2**53, and every statistic here is shift-invariant.
    offset = 0.0
    if values.dtype.kind in "iu":
        center = np.partition(values, values.size // 2)[values.size // 2]
        raw, middle = values.astype(np.uint64), center.astype(np.uint64)
        # modulo 2**64 each one-sided difference is exact, whatever the sign or span
        above = (raw - middle).astype(np.float64)
        below = (middle - raw).astype(np.float64)
        values = np.where(values >= center, above, -below)
        offset = float(center)
    values = values.astype(np.float64, copy=False)
    if values.min() == values.max():  # exactly constant: no spread to compare with
        reference = float(values[0])
        flags = np.zeros(values.shape, dtype=bool)
        result = reference, reference, flags, True
    elif method == "mad":
        result = _mad_stats(values, cutoff, eps)
    else:
        result = _percentile_stats(values, cutoff, percentile, eps)
    reference, threshold, outlier, degenerate = result
    return reference + offset, threshold + offset, outlier, degenerate


def _report(
    columns: list[tuple[float, float, float, float, float]],
    flagged_rows: list[np.ndarray],
    flagged_cols: list[np.ndarray],
    examined: int,
    degenerate: int,
) -> OutlierReport:
    curve = (
        np.array(columns, dtype=float).T if columns else np.empty((5, 0), dtype=float)
    )
    if flagged_rows:
        zero_loc = np.vstack(
            [np.concatenate(flagged_rows), np.concatenate(flagged_cols)]
        ).astype(np.intp)
    else:
        zero_loc = np.empty((2, 0), dtype=np.intp)
    return OutlierReport(curve, zero_loc, examined, degenerate)


def ring_outliers(
    qlist: np.ndarray,
    labels: np.ndarray,
    image: np.ndarray,
    method: Method,
    cutoff: float,
    percentile: tuple[float, float] = (5, 95),
    eps: float = 1e-16,
) -> OutlierReport:
    """Find outliers inside each q ring.

    Args:
        qlist: q value of ring ``i`` at index ``i - 1``.
        labels: Ring label of every pixel (``0`` = outside every ring).
        image: Detector counts, same shape as ``labels``.
        method: ``"percentile"`` or ``"mad"``.
        cutoff: Multiple of the spread beyond which a pixel is flagged.
        percentile: Clip range of the ``"percentile"`` method.
        eps: Spread below which a ring flags nothing.

    Returns:
        The report. Rings without an eligible pixel (``labels > 0`` and a finite
        value) are not examined. Columns whose reference is ``<= 0`` are left out
        of ``curve``, their flagged pixels are still reported.

    Raises:
        ValueError: invalid parameters, mismatched shapes, or a label with no
            entry in ``qlist``.
    """
    _validate(method, cutoff, percentile, eps)
    labels = np.asarray(labels)
    image = np.asarray(image)
    qlist = np.asarray(qlist, dtype=float)
    if labels.shape != image.shape:
        msg = f"labels shape {labels.shape} does not match image {image.shape}"
        raise ValueError(msg)
    eligible = (labels > 0) & np.isfinite(image)
    flat = np.flatnonzero(eligible)
    ring = labels.ravel()[flat].astype(np.int64)
    if ring.size and ring.max() > qlist.size:
        msg = f"label {int(ring.max())} has no q value (qlist has {qlist.size})"
        raise ValueError(msg)

    order = np.argsort(ring, kind="stable")
    flat, ring = flat[order], ring[order]
    values_all = image.ravel()[flat]
    starts = np.flatnonzero(np.r_[True, ring[1:] != ring[:-1]]) if ring.size else ()
    stops = [*starts[1:], ring.size] if ring.size else ()

    columns: list[tuple[float, float, float, float, float]] = []
    flagged: list[np.ndarray] = []
    degenerate = 0
    for start, stop in zip(starts, stops, strict=True):
        values = values_all[start:stop]
        reference, threshold, outlier, is_degenerate = _region_stats(
            values, method, cutoff, percentile, eps
        )
        degenerate += is_degenerate
        if reference > 0:
            columns.append(
                (
                    float(qlist[ring[start] - 1]),
                    reference,
                    threshold,
                    float(values.max()),
                    _mean(values),
                )
            )
        flagged.append(flat[start:stop][outlier])
    flagged_flat = np.sort(np.concatenate(flagged)) if flagged else flat[:0]
    rows, cols = np.unravel_index(flagged_flat, image.shape)
    return _report(
        columns,
        [rows] if rows.size else [],
        [cols] if cols.size else [],
        len(starts),
        degenerate,
    )


def box_outliers(
    image: np.ndarray,
    mask: np.ndarray,
    box_size: int,
    method: Method,
    cutoff: float,
    percentile: tuple[float, float] = (5, 95),
    eps: float = 1e-16,
    region: np.ndarray | None = None,
) -> OutlierReport:
    """Find outliers inside adjacent ``box_size`` x ``box_size`` boxes.

    The grid covers the whole image, or the bounding box of ``region``, starting
    at its corner; edge boxes are clipped to the covered area.

    Args:
        image: Detector counts.
        mask: Valid pixels (True = valid), same shape as ``image``.
        box_size: Box edge in pixels.
        method: ``"percentile"`` or ``"mad"``.
        cutoff: Multiple of the spread beyond which a pixel is flagged.
        percentile: Clip range of the ``"percentile"`` method.
        eps: Spread below which a box flags nothing.
        region: Optional boolean array; only its bounding box is used.

    Returns:
        The report. A pixel is eligible when ``mask``, finite and ``> 0`` (in this
        order, so ``+inf`` never counts); boxes without one are not examined.

    Raises:
        ValueError: invalid parameters, mismatched shapes, an empty ``region`` or
            more than ``MAX_BOX_TILES`` boxes.
    """
    _validate(method, cutoff, percentile, eps)
    image = np.asarray(image)
    mask = np.asarray(mask, dtype=bool)
    if int(box_size) != box_size or box_size < 1:
        msg = f"box_size must be a positive integer, got {box_size!r}"
        raise ValueError(msg)
    box_size = int(box_size)
    if mask.shape != image.shape:
        msg = f"mask shape {mask.shape} does not match image {image.shape}"
        raise ValueError(msg)
    row0, row1, col0, col1 = 0, image.shape[0], 0, image.shape[1]
    if region is not None:
        region = np.asarray(region, dtype=bool)
        if region.shape != image.shape:
            msg = f"region shape {region.shape} does not match image {image.shape}"
            raise ValueError(msg)
        rows, cols = np.nonzero(region)
        if rows.size == 0:
            msg = "region covers no pixel"
            raise ValueError(msg)
        row0, row1 = int(rows.min()), int(rows.max()) + 1
        col0, col1 = int(cols.min()), int(cols.max()) + 1
    tiles = -(-(row1 - row0) // box_size) * -(-(col1 - col0) // box_size)
    if tiles > MAX_BOX_TILES:
        msg = (
            f"box_size {box_size} gives {tiles} boxes (at most {MAX_BOX_TILES}); "
            "use a larger box or a smaller region"
        )
        raise ValueError(msg)

    eligible = mask & np.isfinite(image)
    eligible &= image > 0

    columns: list[tuple[float, float, float, float, float]] = []
    flagged_rows: list[np.ndarray] = []
    flagged_cols: list[np.ndarray] = []
    examined = degenerate = 0
    for r in range(row0, row1, box_size):
        for c in range(col0, col1, box_size):
            keep = eligible[r : min(r + box_size, row1), c : min(c + box_size, col1)]
            if not keep.any():
                continue
            tile = image[r : r + keep.shape[0], c : c + keep.shape[1]]
            values = tile[keep]
            reference, threshold, outlier, is_degenerate = _region_stats(
                values, method, cutoff, percentile, eps
            )
            degenerate += is_degenerate
            if reference > 0:
                columns.append(
                    (
                        float(examined),
                        reference,
                        threshold,
                        float(values.max()),
                        _mean(values),
                    )
                )
            examined += 1
            tile_rows, tile_cols = np.nonzero(keep)
            flagged_rows.append(tile_rows[outlier] + r)
            flagged_cols.append(tile_cols[outlier] + c)
    report = _report(columns, flagged_rows, flagged_cols, examined, degenerate)
    # Raster order of the boxes is not pixel order: sort for a stable result.
    order = np.lexsort(report.zero_loc[::-1])
    return OutlierReport(
        report.curve, report.zero_loc[:, order], report.examined, report.degenerate
    )
