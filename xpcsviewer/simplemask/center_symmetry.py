# Copyright © UChicago Argonne LLC
# Ported from pySimpleMask 56245b4 `src/pysimplemask/core/find_center.py`;
# modified for xpcsviewer.
"""Beam-centre search for point-symmetric scattering patterns (Qt-free).

A transmission pattern satisfies ``I(q) = I(-q)``, so the centre is where the
log image best matches its own 180-degree rotation. Unlike upstream, a search
that cannot run raises instead of returning the guess or the image centre.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation

# Symmetric crops smaller than this half-size (pixels) are too small to refine on.
_MIN_HALF_SIZE = 8


def _refine(
    work: np.ndarray, mask: np.ndarray, center: np.ndarray, max_radius: int | None
) -> np.ndarray:
    """One cross-correlation of the crop around ``center`` with its rotation."""
    row, col = [
        int(np.clip(np.round(c), 0, n - 1))
        for c, n in zip(center, work.shape, strict=True)
    ]
    half = min(row, work.shape[0] - 1 - row, col, work.shape[1] - 1 - col)
    if max_radius is not None:
        half = min(half, int(max_radius))
    if half < _MIN_HALF_SIZE:
        raise ValueError(f"the centre is too close to the edge (half-size {half} px)")

    window = np.s_[row - half : row + half + 1, col - half : col + half + 1]
    crop, valid = work[window], mask[window]
    # A flat or fully masked square would "find" the starting point again.
    if not valid.any() or np.ptp(crop[valid]) == 0:
        raise ValueError("nothing to compare around the centre")
    crop = crop - crop[valid].min()
    masks: dict[str, np.ndarray] = {}
    if valid.mean() < 0.98:
        masks = {"reference_mask": valid, "moving_mask": np.flip(valid)}
    # Phase normalisation, skimage's default, returns a zero shift (the starting
    # guess) on smooth patterns, so it is turned off.
    result = phase_cross_correlation(
        crop,
        np.flip(crop),
        upsample_factor=4,
        overlap_ratio=0.75,
        normalization=None,
        **masks,
    )
    shift = result[0] if isinstance(result, tuple) else result
    return np.array([row, col], float) + np.asarray(shift, float) / 2.0


def find_center_symmetric(
    image: np.ndarray,
    mask: np.ndarray | None,
    center_guess_xy: tuple[float, float] | None,
    *,
    max_radius: int | None = 384,
    tol: float = 0.1,
    max_iter: int = 10,
) -> tuple[float, float]:
    """Find the centre of point symmetry of a detector image.

    Args:
        image: 2D detector counts.
        mask: Keep-mask, True where the pixel is valid, or None.
        center_guess_xy: Starting ``(x, y)``; the centroid if None.
        max_radius: Cap on the half-size of the compared square.
        tol: Stop when one iteration moves less than this, in pixels.
        max_iter: Maximum iterations.

    Returns:
        ``(x, y)`` on the image.

    Raises:
        ValueError: With no positive pixel, a flat image, a guess outside the
            image, a centre too close to the edge, nothing to compare around
            it, or a search that does not converge.
    """
    image = np.asarray(image, float)
    valid = np.isfinite(image)
    if mask is not None:
        valid &= np.asarray(mask, bool)
    positive = valid & (image > 0)
    if not positive.any():
        raise ValueError("no positive unmasked pixel")

    work = np.log10(np.where(positive, image, image[positive].min()))
    span = work.max() - work.min()
    if span <= 0:
        raise ValueError("the image is flat")
    work = (work - work.min()) / span

    if center_guess_xy is None:
        center = np.array(ndimage.center_of_mass(work))
    else:
        x, y = center_guess_xy
        # Searching elsewhere would return a confident centre for another point.
        if not (0 <= y < image.shape[0] and 0 <= x < image.shape[1]):
            raise ValueError("the starting centre is outside the image")
        center = np.array([y, x], float)

    history = [center]
    for _ in range(max_iter):
        center = _refine(work, valid, center, max_radius)
        history.append(center)
        if np.hypot(*(center - history[-2])) < tol:
            break
    else:
        # Half-pixel jitter is settled; a walk or a cycle is not.
        if np.hypot(*np.ptp(history[-4:], axis=0)) >= 1:
            raise ValueError("the symmetry search did not converge")
    return float(center[1]), float(center[0])
