"""Utility functions for SimpleMask partitioning.

This module provides functions for generating Q-space partitions
and combining partition maps for XPCS analysis.

Uses backend abstraction for GPU acceleration when available.
Ported from pySimpleMask with backend abstraction for JAX support.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import operator
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, cast

import numpy as np

from xpcsviewer.backends import get_backend
from xpcsviewer.backends._conversions import ensure_numpy

logger = logging.getLogger(__name__)

# JIT cache for compiled functions (JAX arrays are not hashable for lru_cache)
_PARTITION_JIT_CACHE: dict[str, Callable] = {}

# map names whose values are angles in degrees: they take phi_offset and symmetry_fold
ANGULAR_AXES: frozenset[str] = frozenset({"phi", "ephi"})


def hash_numpy_dict(input_dictionary: dict[str, Any]) -> str:
    """Compute a stable SHA256 hash for a dictionary containing NumPy arrays.

    Args:
        input_dictionary: Dictionary with NumPy arrays and other values

    Returns:
        SHA256 hash string of the dictionary contents
    """
    hasher = hashlib.sha256()

    for key in sorted(input_dictionary.keys()):
        hasher.update(str(key).encode())
        value = input_dictionary[key]

        if isinstance(value, np.ndarray):
            # Ensure consistent dtype & memory layout
            value = np.ascontiguousarray(value)
            hasher.update(value.astype(value.dtype.newbyteorder("=")).tobytes())
        elif isinstance(value, list):
            hasher.update(json.dumps(value, sort_keys=True).encode())
        else:
            hasher.update(json.dumps(value, sort_keys=True).encode())

    return hasher.hexdigest()


def optimize_integer_array(arr: np.ndarray) -> np.ndarray:
    """Optimize the data type of an integer array to minimize memory.

    Args:
        arr: NumPy array of integers

    Returns:
        Array with optimized integer dtype, or original if not applicable
    """
    if not isinstance(arr, np.ndarray) or arr.size == 0:
        return arr

    if not np.issubdtype(arr.dtype, np.integer):
        return arr

    min_val, max_val = arr.min(), arr.max()

    # Choose smallest dtype based on min/max
    new_dtype: Any = arr.dtype
    if min_val >= 0:
        if max_val <= np.iinfo(np.uint8).max:
            new_dtype = np.uint8
        elif max_val <= np.iinfo(np.uint16).max:
            new_dtype = np.uint16
        elif max_val <= np.iinfo(np.uint32).max:
            new_dtype = np.uint32
        else:
            new_dtype = np.uint64
    elif min_val >= np.iinfo(np.int8).min and max_val <= np.iinfo(np.int8).max:
        new_dtype = np.int8
    elif min_val >= np.iinfo(np.int16).min and max_val <= np.iinfo(np.int16).max:
        new_dtype = np.int16
    elif min_val >= np.iinfo(np.int32).min and max_val <= np.iinfo(np.int32).max:
        new_dtype = np.int32
    else:
        new_dtype = np.int64

    return arr.astype(new_dtype) if new_dtype != arr.dtype else arr


def _get_partition_linear_jit():
    """Get or create JIT-compiled linear partition function.

    Returns a JIT-compiled function if JAX backend is active,
    otherwise returns None.

    Note: num_pts must be passed as a Python int (static argument) because
    JAX's linspace requires a concrete value for the number of points.
    """
    global _PARTITION_JIT_CACHE

    backend = get_backend()
    if backend.name != "jax":
        return None

    cache_key = "partition_linear_jit"
    if cache_key not in _PARTITION_JIT_CACHE:
        import jax
        import jax.numpy as jnp

        @jax.jit
        def _partition_linear_core(
            mask_b: Any, xmap_b: Any, v_max: Any, v_span: Any
        ) -> Any:
            """JIT-compiled linear partition core computation.

            Note: v_span is pre-computed outside JIT since linspace needs
            a concrete value for num_pts. All inputs are already rounded
            (see _round12).
            """
            num_pts = v_span.shape[0] - 1

            # Digitize: find bin indices
            partition = jnp.digitize(xmap_b, v_span) * mask_b
            partition = jnp.where(partition > num_pts, 0, partition)
            partition = jnp.where((xmap_b == v_max) * mask_b, num_pts, partition)

            return partition

        _PARTITION_JIT_CACHE[cache_key] = _partition_linear_core
        logger.debug("Created JIT-compiled linear partition function")

    return _PARTITION_JIT_CACHE[cache_key]


def _round12(values: Any) -> np.ndarray:
    """Round to 12 decimals (avoids IEEE 754 bin-edge misassignment).

    From 2**13 up, neighbouring float64 values are more than 1.8e-12 apart, so
    rounding to the nearest 1e-12 gives the value back. ``np.round`` would instead
    scale by 1e12, which rounds neighbours onto each other and overflows beyond
    about 1e296, so such values are returned as they are.
    """
    out = np.array(values, dtype=np.float64)
    small = np.abs(out) < 2.0**13  # False for NaN and inf
    out[small] = np.round(out[small], 12)
    return out


def _linspace(start: float, stop: float, num: int) -> np.ndarray:
    """``np.linspace``, also for a span near or beyond the float maximum."""
    with np.errstate(over="ignore"):
        span = stop - start
    if abs(span) < 1e300:  # leaves room for step * (num - 1) and the centre sums
        return np.linspace(start, stop, num)
    # a convex combination stays inside [start, stop]; an underflowing term is harmless
    t = np.linspace(0.0, 1.0, num)
    with np.errstate(under="ignore"):
        edges = start * (1.0 - t) + stop * t
    edges[0], edges[-1] = start, stop
    return edges


def _midpoints(edges: np.ndarray) -> np.ndarray:
    """Bin centres, also when two neighbouring edges sum past the float maximum."""
    lo, hi = edges[:-1], edges[1:]
    with np.errstate(over="ignore"):
        total = lo + hi
    mids = total / 2.0
    over = ~np.isfinite(total)  # halve first only there: it can underflow elsewhere
    mids[over] = lo[over] / 2.0 + hi[over] / 2.0
    return mids


def _within_a_turn(angles: np.ndarray) -> np.ndarray:
    """Angles beyond +-180 degrees moved into [-180, 180) by the same number of turns.

    ``fmod`` is exact for any float64, so a huge angle keeps its phase; adding an
    offset or 180 to it first would round the phase away, and scaling it by a fold
    could overflow. Angles inside [-180, 180] are returned untouched.
    """
    with np.errstate(invalid="ignore"):  # NaN and inf at unbinned pixels
        turned = np.fmod(angles, 360.0)
    turned = np.where(
        turned >= 180.0,
        turned - 360.0,
        np.where(turned < -180.0, turned + 360.0, turned),
    )
    return np.where(np.abs(angles) > 180.0, turned, angles)


def _repair_edge_labels(
    partition: np.ndarray,
    values: np.ndarray,
    binned: np.ndarray,
    v_span: np.ndarray,
    num_pts: int,
) -> np.ndarray:
    """Label, in place, binned finite pixels that digitization left at 0."""
    rounded = _round12(values)
    stray = binned & np.isfinite(values) & (partition == 0)
    below = rounded < _round12(v_span[0])
    partition[stray & below] = 1
    partition[stray & ~below] = num_pts
    return partition


class _Folded(NamedTuple):
    """The angles of ``_fold_angles`` in its three frames."""

    source: np.ndarray
    turned: np.ndarray
    folded: np.ndarray


class _Grid(NamedTuple):
    """The digitizer's rounded fine grid, as ``_centres_in_bins`` needs it."""

    v_span_r: np.ndarray
    v_max_r: float
    n_fine: int
    subdivisions: int


def _fold_angles(
    values: np.ndarray,
    binned: np.ndarray,
    phi_offset: float | None,
    symmetry_fold: int,
) -> _Folded:
    """Angles in the coordinate that is binned, as ``(source, turned, folded)``.

    ``phi_offset`` is already taken modulo 360 by the caller, once. ``source`` is
    the input-frame angle: after the turn (``_within_a_turn``, when an offset or a
    fold applies) and, with an offset, after the +180 -> -180 step. ``turned`` adds
    the offset to the binned angles; an unbinned pixel holds 0.0 without an offset
    and the wrapped offset with one, and neither value is ever read. ``folded`` is
    what the digitizer sees; ``folded is turned`` when the fold is 1.
    """
    if phi_offset is not None or symmetry_fold > 1:
        values = _within_a_turn(values)  # the offset and the fold work on one turn
    if phi_offset is not None:
        # one direction, so one number before the offset: the two sums round apart
        values = np.where(values == 180.0, -180.0, values)
    source = values  # the sector pass adds the offset to these
    # a float32 angle just below +180 must not round across the seam (hence float64)
    angle = np.where(binned, values, 0.0)  # no arithmetic on unbinned NaN
    if phi_offset is not None:
        # in degrees: a sin/cos round trip turned -90 into -90.00000000000001
        angle = angle + phi_offset
        # wrap only what left [-180, 180): adding 180 to an in-range angle can round it across the seam
        angle = np.where(
            (angle >= 180.0) | (angle < -180.0),
            np.mod(angle + 180.0, 360.0) - 180.0,
            angle,
        )
        angle = np.where(angle >= 180.0, angle - 360.0, angle)
    turned = angle
    if symmetry_fold > 1:
        # sector units (360 / fold is not representable); noise just below a boundary folds to 0.
        # A tolerance, not np.round: rounding a large exact multiple of 360 changes it.
        part = np.mod((angle + 180.0) * symmetry_fold, 360.0)
        angle = np.where(360.0 - part < 1e-9, 0.0, part) / symmetry_fold
    return _Folded(source, turned, angle)


def _classify_centres(
    x_r: np.ndarray,
    v_span_r: np.ndarray,
    v_max_r: float,
    n_fine: int,
    subdivisions: int,
) -> np.ndarray:
    """Bin labels of rounded in-range coordinates, as the digitizer assigns them.

    ``searchsorted(side="right")`` is ``np.digitize``; equality with the maximum
    goes to the last fine bin. On the nondecreasing grid an in-range value has an
    insertion index in ``1..n_fine``, so no out-of-range repair is needed. Runs on
    the host: the candidate count varies with the data, which would recompile a jitted call.
    """
    fine = np.searchsorted(v_span_r, x_r, side="right")
    fine = np.where(x_r == v_max_r, n_fine, fine)
    return ((fine - 1) // subdivisions + 1).astype(np.uint32)


def _centres_in_bins(
    centres: np.ndarray,
    bin_ids: np.ndarray,
    phi_offset: float | None,
    symmetry_fold: int,
    logarithmic: bool,
    grid: _Grid,
) -> np.ndarray:
    """True where an input-frame centre digitizes into its own bin.

    The centre takes the pixels' own path (offset, fold, log10 after masking
    non-positive values), then the digitizer's closed rounded range and its labels.
    """
    v_span_r, v_max_r, n_fine, subdivisions = grid
    x = _fold_angles(
        centres, np.ones(len(centres), dtype=bool), phi_offset, symmetry_fold
    ).folded
    ok = np.ones(len(x), dtype=bool)
    if logarithmic:
        ok = x > 0  # before log10, as for pixels
        x = np.log10(np.where(ok, x, 1.0))
    x_r = _round12(x)
    # an out-of-range value would be labelled as the first or last bin
    ok &= (v_span_r[0] <= x_r) & (x_r <= v_max_r)
    labels = np.zeros(len(x), dtype=np.uint32)
    labels[ok] = _classify_centres(x_r[ok], v_span_r, v_max_r, n_fine, subdivisions)
    return ok & (labels == bin_ids)


def _select_centres(
    copy_means: Sequence[np.ndarray],
    copy_ok: Sequence[np.ndarray],
    bin_pixel_angles: Sequence[np.ndarray],
) -> np.ndarray:
    """Pick one input-frame centre per bin: first member copy mean, or a pixel.

    One entry per bin whose legacy centre failed the membership test.
    ``copy_means[i]`` are bin ``i``'s unrounded copy-mean candidates in preference
    order and ``copy_ok[i]`` their membership flags. With no member candidate the
    result is the labelled pixel angle (``bin_pixel_angles[i]``, flat-index order)
    nearest the first copy mean by circular distance, ties to the lowest index. Both
    gaps are differences of nearby values (adding 180 first rounds distinct distances
    together); the computed binary64 distance defines "nearest" and "tie", which is
    safe since every labelled pixel is a member.
    """
    out = np.empty(len(copy_means), dtype=np.float64)
    for i in range(len(copy_means)):
        passing = np.flatnonzero(copy_ok[i])
        if passing.size:
            out[i] = copy_means[i][passing[0]]
            continue
        c0 = copy_means[i][0]
        source = np.asarray(bin_pixel_angles[i], dtype=np.float64)
        lo, hi = np.minimum(source, c0), np.maximum(source, c0)
        dist = np.minimum(hi - lo, (180.0 - hi) + (lo + 180.0))
        out[i] = source[np.argmin(dist)]
    return out


def _generate_partition_backend(
    map_name: str,
    mask: np.ndarray,
    xmap: np.ndarray,
    num_pts: int,
    style: str,
    phi_offset: float | None,
    symmetry_fold: int,
    subdivisions: int,
) -> dict[str, str | int | np.ndarray]:
    """Backend-accelerated partition generation.

    Uses the backend abstraction layer for GPU acceleration when available.
    JIT compilation is applied for repeated calls with JAX backend.
    """
    backend = get_backend()

    # float64 NumPy on the host up to the digitizer, so both backends bin the same numbers
    values = np.asarray(xmap, dtype=np.float64)
    # A pixel without a finite value (NaN, inf) takes no label and no part in the range
    binned = (np.asarray(mask) > 0) & np.isfinite(values)
    if not binned.any():
        raise PartitionValidationError(
            "no pixel inside the mask has a finite value to bin"
        )

    if map_name in ANGULAR_AXES:
        if phi_offset is not None:
            # once, here: the pixel path, the centre check and the offset removal
            # must all see the same value (a second `% 360.0` can move a seam)
            phi_offset = phi_offset % 360.0
        offset_input, turned, values = _fold_angles(
            values, binned, phi_offset, symmetry_fold
        )

    logarithmic = style == "logarithmic"
    if logarithmic:  # in NumPy: XLA flushes subnormals to zero
        binned = binned & (values > 0)
        if not binned.any():
            raise PartitionValidationError(
                "Invalid xmap values for logarithmic binning. All values are non-positive."
            )
        x_lo, x_hi = values[binned].min(), values[binned].max()
        values = np.log10(np.where(binned, values, np.nan))

    valid_values = np.where(binned, values, np.nan)
    v_min, v_max = np.nanmin(valid_values), np.nanmax(valid_values)
    n_fine = num_pts * subdivisions
    v_span = _linspace(v_min, v_max, n_fine + 1)

    mask_b: Any = backend.array(binned)
    xmap_r = _round12(values)
    v_span_r = _round12(v_span)
    v_max_r = _round12(v_max)

    # Try JIT-compiled partition
    jit_fn = _get_partition_linear_jit()
    if jit_fn is not None:
        import jax.numpy as jnp

        partition = jit_fn(
            jnp.asarray(mask_b),
            jnp.asarray(xmap_r),
            jnp.asarray(v_max_r),
            jnp.asarray(v_span_r),
        )
    else:
        # Non-JIT path
        xmap_b: Any = backend.array(xmap_r)
        partition = backend.digitize(xmap_b, backend.array(v_span_r)) * mask_b
        partition = backend.where(partition > n_fine, backend.array(0), partition)
        partition = backend.where(
            (xmap_b == backend.array(v_max_r)) * mask_b,
            backend.array(n_fine),
            partition,
        )

    # Convert to NumPy for output (I/O boundary); astype copies, so it is writable
    partition_np = ensure_numpy(partition).astype(np.uint32)
    partition_np = _repair_edge_labels(partition_np, values, binned, v_span, n_fine)
    # collapse `subdivisions` fine bins into one; 0 stays 0
    partition_np = np.where(
        partition_np > 0, (partition_np - 1) // subdivisions + 1, 0
    ).astype(np.uint32)
    edges = v_span[::subdivisions]
    v_list_np = _midpoints(edges)
    if logarithmic:
        with np.errstate(over="ignore"):  # can round to inf at the float maximum
            v_list_np = np.clip(10.0**v_list_np, x_lo, x_hi)

    if map_name in ANGULAR_AXES and symmetry_fold > 1:
        valid = partition_np != 0
        offset = 0.0 if phi_offset is None else phi_offset
        units = ((offset_input[valid] + offset) % 360.0) * symmetry_fold
        units = np.where(
            360.0 - units % 360.0 < 1e-9, np.round(units / 360.0) * 360.0, units
        ) % (360.0 * symmetry_fold)
        sectors = (units // 360.0).astype(np.int64)
        shifted = units / symmetry_fold
        pairs, pair_indices, counts = np.unique(
            np.column_stack((partition_np[valid], sectors)),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        bin_ids, sector_ids = pairs.T
        # Within each bin, prefer sector zero, then larger counts, then lower sectors.
        order = np.lexsort((sector_ids, -counts, sector_ids != 0, bin_ids))
        bins, first = np.unique(bin_ids[order], return_index=True)
        chosen = order[first]
        sums = np.bincount(pair_indices.ravel(), weights=shifted)
        means = sums[chosen] / counts[chosen]
        v_list_np = np.zeros(num_pts, dtype=np.float64)
        v_list_np[bins - 1] = (means - offset + 180.0) % 360.0 - 180.0

        # The sector pass and the digitizer fold from different phases (they agree
        # only for even folds), so a legacy centre can fall outside its own bin.
        grid = _Grid(v_span_r, float(v_max_r), n_fine, subdivisions)
        legacy = v_list_np[bins - 1]
        member = _centres_in_bins(
            legacy, bins, phi_offset, symmetry_fold, logarithmic, grid
        )
        if not member.all():
            bad = bins[~member]
            labels_v, source = partition_np[valid], offset_input[valid]
            pick = np.isin(labels_v, bad)
            # physical copy of each pixel and its position in the offset frame
            total = (turned[valid][pick] + 180.0) * symmetry_fold
            part = np.mod(total, 360.0)
            snapped = 360.0 - part < 1e-9  # the digitizer's own seam snap
            copy = (
                np.rint((total - part) / 360.0).astype(np.int64) + snapped
            ) % symmetry_fold
            pos = (copy * 360.0 + np.where(snapped, 0.0, part)) / symmetry_fold - 180.0
            bin_of, src_of = labels_v[pick], source[pick]
            keys, inverse, n_in = np.unique(
                np.column_stack((bin_of, copy)),
                axis=0,
                return_inverse=True,
                return_counts=True,
            )
            c_bin, c_copy = keys.T
            c_mean = np.bincount(inverse.ravel(), weights=pos) / n_in
            # the legacy preference: copy 0, then larger counts, then lower copies
            prefer = np.lexsort((c_copy, -n_in, c_copy != 0, c_bin))
            cand = ((c_mean[prefer] - offset) + 180.0) % 360.0 - 180.0
            cand_bin = c_bin[prefer]
            cand_ok = _centres_in_bins(
                cand, cand_bin, phi_offset, symmetry_fold, logarithmic, grid
            )
            by_bin = np.argsort(bin_of, kind="stable")  # flat-index order within a bin
            sorted_bin, sorted_src = bin_of[by_bin], src_of[by_bin]
            runs = [
                (
                    np.searchsorted(cand_bin, b),
                    np.searchsorted(cand_bin, b, side="right"),
                    np.searchsorted(sorted_bin, b),
                    np.searchsorted(sorted_bin, b, side="right"),
                )
                for b in bad
            ]
            v_list_np[bad - 1] = _select_centres(
                [cand[a:b] for a, b, _, _ in runs],
                [cand_ok[a:b] for a, b, _, _ in runs],
                [sorted_src[c:d] for _, _, c, d in runs],
            )

    return {
        "map_name": map_name,
        "num_pts": num_pts,
        "partition": partition_np,
        "v_list": v_list_np,
    }


def _count_index(count: object) -> int:
    """``count`` as a Python int; NumPy booleans have no ``__index__``, floats are refused."""
    if isinstance(count, np.bool_):
        return int(count)
    return operator.index(cast(Any, count))


def _bin_count(num_pts: int) -> int:
    """``num_pts`` as a Python int of at least 1 (a NumPy uint8 count would wrap)."""
    num_pts = operator.index(num_pts)
    if num_pts < 1:
        shown = printable(num_pts, "num_pts", conv=plain)
        raise PartitionValidationError(f"num_pts must be at least 1, got {shown}")
    return num_pts


def plain(value: object) -> str:
    """What an f-string prints for ``value`` (``{value}``), as opposed to ``repr``."""
    return format(value, "")


def printable(
    value: object,
    name: str | None = None,
    limit: int | None = None,
    *,
    conv: Callable[[object], str] = repr,
) -> str:
    """``conv(value)`` for an error message, safe for integers beyond the digit limit.

    Python refuses to turn an integer of more than ``sys.get_int_max_str_digits()``
    digits into text, and the ``ValueError`` would replace the validation error being
    built; the digit limit is the case this exists for. Any ``ValueError`` raised by
    ``conv`` is caught and yields ``<name too large to print>`` (the type name when no
    ``name`` is given); other exception types propagate. A ``limit`` shortens a longer
    text to ``limit`` characters ending in ``...``.

    Raises:
        ValueError: ``limit`` is below 3 (the ``...`` alone needs 3 characters).
    """
    if limit is not None and limit < 3:
        raise ValueError("limit must be at least 3")
    try:
        text = conv(value)
    except ValueError:  # the digit limit, or any ValueError raised by conv
        return f"<{name or type(value).__name__} too large to print>"
    # an exact str: an f-string would call a subclass's own __format__ a second time
    text = "".join([text])
    if limit is not None and len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def _brief(value: object) -> str:
    """``repr`` of ``value``, safe for integers beyond the digit limit, and short."""
    return printable(value, limit=80)


def generate_partition(
    map_name: str,
    mask: np.ndarray,
    xmap: np.ndarray,
    num_pts: int,
    style: str = "linear",
    phi_offset: float | None = None,
    symmetry_fold: int = 1,
    subdivisions: int = 1,
) -> dict[str, str | int | np.ndarray]:
    """Generate a partition map for X-ray scattering analysis.

    Args:
        map_name: Name of the map ("q", "phi", "ephi", "x", "y")
        mask: 2D boolean mask array (True = valid)
        xmap: 2D array of values to partition
        num_pts: Number of partition bins
        style: Binning style - "linear" or "logarithmic" (any map; logarithmic
            bins log10(value) and leaves non-positive values unlabelled)
        phi_offset: Angle offset in degrees, taken modulo 360 (angular maps only)
        symmetry_fold: Symmetry fold (angular maps only)
        subdivisions: Label on the grid of num_pts * subdivisions bins and merge
            each run of `subdivisions` bins, so the result nests exactly with a
            call for num_pts * subdivisions bins

    Returns:
        Dictionary with keys:
            - map_name: Name of the partition
            - num_pts: Number of bins
            - partition: 2D array of bin labels (1-indexed, 0=masked)
            - v_list: Array of bin center values. With a symmetry fold above 1, a
              bin with no pixel in any fold holds 0.0 (the 2026-11-22 spec's
              rule). A bin is occupied if and only if some pixel of ``partition``
              carries its label, so a 0.0 for a bin no pixel carries is not a
              centre at 0. At fold 1 the centre is the bin midpoint in the
              offset frame; above 1 an occupied bin reports, in the input frame
              and in this order: (1) the mean of its preferred sector (sector
              zero, then the most populated), when that centre digitizes into
              its own bin, even if the sector's pixels come from more than one
              physical copy of the bin ("sector" is the sector pass's fold
              sector, whose phase follows the offset); (2) otherwise the mean
              position of the pixels of the first physical copy (the
              digitizer's fold copy, whose phase is at -180; copy 0, then the
              larger pixel count, then the lower index) whose mean digitizes
              into the bin; (3) otherwise the angle of the bin's pixel
              nearest the first copy's mean. The sector pass and the digitizer
              fold from different phases (they agree only for even folds), so
              regenerating a partition can change a centre at any fold above 1
              wherever the earlier centre failed that membership test (the
              odd-fold half-sector mismatch and rounding at a huge even fold);
              a centre that was already inside its bin is unchanged.

    Raises:
        PartitionValidationError: num_pts is below 1, subdivisions is not a
            positive integer, num_pts x subdivisions reaches 2**32, or on an angular
            map phi_offset is not a finite number or symmetry_fold is not an
            integer-valued number from 1 to below 2**32, or no pixel inside the
            mask has a finite value.

    A pixel whose value is NaN or infinite takes label 0 and does not enter the
    bin range.
    """
    if map_name in ANGULAR_AXES:
        if phi_offset is not None:
            try:
                # float() drops the imaginary part of a NumPy complex: read the dtype
                if isinstance(phi_offset, complex) or (
                    getattr(getattr(phi_offset, "dtype", None), "kind", "") == "c"
                ):
                    raise TypeError
                offset = float(phi_offset)
            except (TypeError, ValueError, OverflowError):  # as PartitionOptions
                raise PartitionValidationError(
                    f"phi_offset={_brief(phi_offset)} must be a number"
                ) from None
            if not math.isfinite(offset):
                raise PartitionValidationError(
                    f"phi_offset={_brief(phi_offset)} must be finite"
                )
            phi_offset = offset  # the backend must not convert it a second time
        try:
            if isinstance(cast(object, symmetry_fold), (str, bytes, np.ndarray)):
                raise TypeError("not a scalar number")
            # int() is exact and refuses complex, NaN and inf. Comparing with the
            # original catches a fraction, with no float() rounding of a Decimal and
            # no remainder that a Decimal context or np.errstate could turn into an error.
            fold = int(symmetry_fold)
            bad_fold = fold != symmetry_fold or not 1 <= fold < 2**32
        except (TypeError, ValueError, OverflowError):
            bad_fold = True
        if bad_fold:
            raise PartitionValidationError(
                f"symmetry_fold={_brief(symmetry_fold)} must be an integer "
                "of at least 1 and below 2**32"
            )
        # a Python int: a float16 fold of 256 would overflow 360 * fold to infinity
        symmetry_fold = fold
    if (
        isinstance(subdivisions, bool)
        or not isinstance(subdivisions, (int, np.integer))
        or subdivisions < 1
    ):
        raise PartitionValidationError(
            "subdivisions must be a positive integer, got "
            f"{printable(subdivisions, 'subdivisions')}"
        )
    num_pts = _bin_count(num_pts)
    if num_pts * int(subdivisions) >= 2**32:  # the fine labels are 32-bit
        raise PartitionValidationError(
            f"{printable(num_pts, 'num_pts', conv=plain)} bins x "
            f"{printable(subdivisions, 'subdivisions', conv=plain)} subdivisions "
            "do not fit the 32-bit labels"
        )
    return _generate_partition_backend(
        map_name,
        mask,
        xmap,
        num_pts,
        style,
        phi_offset,
        symmetry_fold,
        int(subdivisions),
    )


def generate_group_partitions(
    map_name: str,
    mask: np.ndarray,
    group_labels: np.ndarray,
    group_ids: Sequence[int],
    xmap: np.ndarray,
    num_pts: int,
    style: str = "linear",
    phi_offset: float | None = None,
    symmetry_fold: int = 1,
    subdivisions: int = 1,
) -> dict[str, str | int | np.ndarray]:
    """Partition each group over its own value range, offset by group.

    Args:
        group_labels: 2D array of group ids, 0 = no group
        group_ids: Groups to partition, in output order
        num_pts: Number of bins per group

    The other arguments are those of ``generate_partition``; no pixel of ``xmap``
    outside ``mask`` sets a range or gets a label.

    Returns:
        As ``generate_partition``, with ``num_pts = len(group_ids) * num_pts``:
        group ``i`` (0-based) holds labels offset by ``i * num_pts`` and the
        ``v_list`` entries of the same slice.

    Raises:
        PartitionValidationError: no group id is given, a group id is repeated or
            not positive,
            ``num_pts`` is below 1, ``group_labels`` is not an integer array of
            the mask's shape, the bins over all groups do not fit 32-bit labels,
            a group has no pixel in ``mask``, or subdivisions is not a positive
            integer.
        TypeError: a group id or ``num_pts`` is not an integer.
    """
    valid = np.asarray(mask) > 0
    group_labels = np.asarray(group_labels)
    if group_labels.shape != valid.shape or group_labels.dtype.kind not in "iu":
        raise PartitionValidationError(
            f"group labels must be integers of shape {valid.shape}, "
            f"got {group_labels.dtype} of shape {group_labels.shape}"
        )
    if len(group_ids) == 0:
        raise PartitionValidationError("no groups defined")
    # operator.index refuses floats, which would compare equal to a neighbouring
    # integer label above 2**53
    group_ids = [operator.index(i) for i in group_ids]
    # 0 marks pixels in no group; a repeated id would overwrite its own labels
    if len(set(group_ids)) != len(group_ids) or any(i <= 0 for i in group_ids):
        raise PartitionValidationError(
            "group ids must be positive and distinct, got "
            f"{printable(group_ids, 'group ids')}"
        )
    num_pts = _bin_count(num_pts)
    xmap = np.asarray(xmap)
    if xmap.shape != valid.shape:  # the slicing below would hide a mismatch
        raise PartitionValidationError(
            f"xmap of shape {xmap.shape} does not match the mask's {valid.shape}"
        )
    if len(group_ids) * num_pts >= 2**32:
        raise PartitionValidationError(
            f"{len(group_ids)} groups x {printable(num_pts, 'num_pts', conv=plain)} "
            "bins do not fit the 32-bit labels"
        )
    partition = np.zeros(valid.shape, dtype=np.uint32)
    v_lists = []
    for i, group_id in enumerate(group_ids):
        region = valid & (group_labels == group_id)
        if not region.any():
            shown = printable(group_id, "group id", conv=plain)
            raise PartitionValidationError(f"group {shown} has no pixel in the mask")
        # bin the group's bounding box only: the same pixels in the same order
        box = tuple(slice(ix.min(), ix.max() + 1) for ix in np.nonzero(region))
        pack = generate_partition(
            map_name,
            region[box],
            xmap[box],
            num_pts,
            style,
            phi_offset,
            symmetry_fold,
            subdivisions,
        )
        labels = np.asarray(pack["partition"])
        partition[box][labels > 0] = labels[labels > 0] + i * num_pts
        v_lists.append(pack["v_list"])

    return {
        "map_name": map_name,
        "num_pts": len(group_ids) * num_pts,
        "partition": partition,
        "v_list": np.concatenate(v_lists),
    }


def combine_partitions(
    pack1: dict[str, str | int | np.ndarray],
    pack2: dict[str, str | int | np.ndarray],
    prefix: str = "dynamic",
) -> dict[str, list | np.ndarray]:
    """Combine two partition maps into a single partition space.

    A pixel is 0 when either label is 0.

    Args:
        pack1: First partition dictionary (e.g., Q partition)
        pack2: Second partition dictionary (e.g., phi partition)
        prefix: Prefix for output keys ("dynamic" or "static")

    Returns:
        Dictionary with combined partition:
            - {prefix}_num_pts: [num_pts1, num_pts2]
            - {prefix}_roi_map: Combined 2D partition array
            - {prefix}_v_list_dim0: Bin centers for first dimension
            - {prefix}_v_list_dim1: Bin centers for second dimension
            - {prefix}_index_mapping: Unique partition indices

    Raises:
        PartitionValidationError: the two bin counts multiply beyond int64, the
            partitions differ in shape, are not integers, a bin count is not an
            integer or is below 1,
            a label is negative, or a label exceeds its pack's ``num_pts``.
    """
    try:
        n1, n2 = (_count_index(pack1["num_pts"]), _count_index(pack2["num_pts"]))
    except TypeError:
        raise PartitionValidationError(
            "bin counts must be integers, got "
            f"{printable(pack1['num_pts'], 'pack1 num_pts')} "
            f"and {printable(pack2['num_pts'], 'pack2 num_pts')}"
        ) from None
    if n1 < 1 or n2 < 1:
        raise PartitionValidationError(
            "bin counts must be at least 1, got "
            f"{printable(n1, 'pack1 num_pts', conv=plain)} "
            f"and {printable(n2, 'pack2 num_pts', conv=plain)}"
        )
    if n1 * n2 > np.iinfo(np.int64).max:  # the flattened index would wrap
        raise PartitionValidationError(
            f"{printable(n1, 'pack1 num_pts', conv=plain)} x "
            f"{printable(n2, 'pack2 num_pts', conv=plain)} "
            "bins do not fit the int64 combined index"
        )
    raw1, raw2 = np.asarray(pack1["partition"]), np.asarray(pack2["partition"])
    if raw1.shape != raw2.shape:
        raise PartitionValidationError(
            f"partition shapes differ: {raw1.shape} and {raw2.shape}"
        )
    # Checked before the int64 cast, which would wrap or truncate a bad label
    for raw, count in ((raw1, n1), (raw2, n2)):
        if raw.dtype.kind not in "iu":
            raise PartitionValidationError(
                f"partition labels must be integers, got {raw.dtype}"
            )
        if int(raw.min(initial=0)) < 0:  # the positivity test would read it as 0
            raise PartitionValidationError(
                f"partition has a negative label {int(raw.min())}"
            )
        if int(raw.max(initial=0)) > count:  # it would collide with the next bin
            raise PartitionValidationError(
                f"partition has label {int(raw.max())} above its {count} bins"
            )
    # NumPy int64: exact for large indices, and 0 wherever either axis is unlabelled
    p1, p2 = raw1.astype(np.int64), raw2.astype(np.int64)
    partition_np = np.where((p1 > 0) & (p2 > 0), (p1 - 1) * n2 + p2, 0)

    start_index = np.min(partition_np)
    unique_idx, inverse = np.unique(partition_np, return_inverse=True)
    partition_natural_order = inverse.reshape(partition_np.shape).astype(np.uint32)

    # Shift if needed to preserve masked pixel indicator (0)
    if start_index > 0:
        partition_natural_order += 1

    return {
        f"{prefix}_num_pts": [n1, n2],
        f"{prefix}_roi_map": partition_natural_order,
        f"{prefix}_v_list_dim0": ensure_numpy(pack1["v_list"]),
        f"{prefix}_v_list_dim1": ensure_numpy(pack2["v_list"]),
        f"{prefix}_index_mapping": unique_idx[unique_idx >= 1] - 1,
    }


class PartitionValidationError(ValueError):
    """Raised when a mask / dynamic map / static map triple is not a valid partition."""


def _nesting_violation(
    static: np.ndarray, dynamic: np.ndarray
) -> tuple[Any, list[Any]] | None:
    """Return (static bin, its dynamic bins) for the smallest static bin in >1 dynamic bin.

    Takes the already-selected flat label arrays; sorts without casting labels.
    """
    order = np.lexsort((dynamic, static))
    s, d = static[order], dynamic[order]
    bad = np.flatnonzero((s[1:] == s[:-1]) & (d[1:] != d[:-1]))
    if bad.size == 0:
        return None
    sbin = s[bad[0]]
    # labels returned as-is: no int()/.item() (nan/inf and object dtype are legal in the legacy path)
    return sbin, np.unique(d[s == sbin]).tolist()


def _join_bins(bins: list[int]) -> str:
    return ", ".join(map(str, bins[:-1])) + f" and {bins[-1]}"


def validate_partition_maps(
    mask: np.ndarray, dynamic: np.ndarray, static: np.ndarray
) -> None:
    """Validate that mask, dynamic and static maps form a nested partition.

    Requires equal 2-D shapes, signed or unsigned integer maps (kind ``i``/``u``),
    no negative label, ``(mask>0) == (dynamic>0) == (static>0)``,
    at least one valid pixel, compact labels 1..K in each map, and every static bin
    inside exactly one dynamic bin.

    Raises:
        PartitionValidationError: naming the first violated condition.
    """
    if not (mask.shape == dynamic.shape == static.shape) or mask.ndim != 2:
        raise PartitionValidationError(
            f"mask, dynamic and static maps must share one 2-D shape, got "
            f"{mask.shape}, {dynamic.shape}, {static.shape}"
        )
    for name, arr in (("dynamic", dynamic), ("static", static)):
        # Kind, not issubdtype: NumPy counts timedelta64 as an integer subtype.
        if arr.dtype.kind not in "iu":
            raise PartitionValidationError(
                f"{name} map must have an integer dtype, got {arr.dtype}"
            )
    valid = mask > 0
    if not valid.any():
        raise PartitionValidationError("mask has no valid pixel")
    for name, arr in (("dynamic", dynamic), ("static", static)):
        if not np.array_equal(valid, arr > 0):
            raise PartitionValidationError(
                f"{name} map labels (>0) do not coincide with the valid pixels of the mask"
            )
        if (arr < 0).any():
            raise PartitionValidationError(
                f"{name} map labels must not be negative (0 marks an excluded pixel)"
            )
        labels = np.unique(arr[valid])
        if not np.array_equal(labels, np.arange(1, labels.size + 1)):
            raise PartitionValidationError(
                f"{name} map labels must be compact 1..K, got {labels[:5].tolist()}..."
            )
    bad = _nesting_violation(static[valid], dynamic[valid])
    if bad is not None:
        raise PartitionValidationError(
            f"static bin {int(bad[0])} spans dynamic bins "
            f"{_join_bins([int(v) for v in bad[1]])}"
        )


def check_consistency(dqmap: np.ndarray, sqmap: np.ndarray, mask: np.ndarray) -> bool:
    """Check consistency between dynamic and static Q-maps.

    Ensures each unique value in sqmap corresponds to only one unique value in dqmap.

    Args:
        dqmap: Dynamic Q-map (coarse bins)
        sqmap: Static Q-map (fine bins)
        mask: Boolean mask array

    Returns:
        True if maps are consistent, False otherwise

    Raises:
        ValueError: If array shapes don't match
    """
    if dqmap.shape != sqmap.shape:
        raise ValueError("dqmap and sqmap must have the same shape")
    if dqmap.shape != mask.shape:
        raise ValueError("dqmap and mask must have the same shape")

    valid = mask > 0
    if not (np.array_equal(valid, dqmap > 0) and np.array_equal(valid, sqmap > 0)):
        return False
    return _nesting_violation(sqmap.ravel(), dqmap.ravel()) is None


def create_partition(
    qmap: np.ndarray,
    mask: np.ndarray,
    n_bins: int = 36,
    spacing: str = "linear",
) -> dict[str, str | int | np.ndarray]:
    """Create a Q-space partition from a Q-map.

    Convenience wrapper around generate_partition for simple Q-binning.

    Args:
        qmap: 2D array of Q-values (momentum transfer)
        mask: 2D boolean mask array (True = valid)
        n_bins: Number of partition bins (default 36)
        spacing: Binning style - "linear" or "log" (default "linear")

    Returns:
        Dictionary with keys:
            - map_name: "q"
            - num_pts: Number of bins
            - partition: 2D array of bin labels (1-indexed, 0=masked)
            - v_list: Array of bin center Q-values
    """
    # Map "log" to "logarithmic" for internal function
    style = "logarithmic" if spacing == "log" else spacing

    return generate_partition(
        map_name="q",
        mask=mask,
        xmap=qmap,
        num_pts=n_bins,
        style=style,
    )
