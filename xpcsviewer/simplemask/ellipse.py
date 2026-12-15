"""Ellipse fit and elliptical coordinates for the ``("eq", "ephi")`` partition.

``x`` is the column index and ``y`` the row index of a pixel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xpcsviewer.simplemask.utils import PartitionValidationError


@dataclass(frozen=True)
class EllipseFit:
    """Moment ellipse of a region. ``major``/``minor`` are full axis lengths."""

    x0: float
    y0: float
    angle_deg: float  # major axis, from +x toward +y, in [0, 180)
    major: float
    minor: float
    pixels: int


def fit_ellipse(region: np.ndarray) -> EllipseFit:
    """Fit an ellipse to the second moments of the True pixels of ``region``.

    Raises:
        PartitionValidationError: ``region`` is not 2-D, fewer than 3 pixels,
            all pixels on one line, or an image too large for the int64 sums.
    """
    if region.ndim != 2:
        raise PartitionValidationError(
            f"cannot fit an ellipse: region must be 2-D, got {region.ndim}-D"
        )
    if region.size * max(region.shape) ** 2 >= 2**62:  # the int64 sums would overflow
        raise PartitionValidationError(
            f"cannot fit an ellipse: image {region.shape} is too large"
        )
    rows, cols = np.nonzero(region)
    n = int(rows.size)
    sum_x, sum_y = int(cols.sum()), int(rows.sum())
    # Python integers: exact, so the collinearity test needs no tolerance.
    sxx = n * int((cols * cols).sum()) - sum_x * sum_x
    syy = n * int((rows * rows).sum()) - sum_y * sum_y
    sxy = n * int((cols * rows).sum()) - sum_x * sum_y
    det = sxx * syy - sxy * sxy
    if n < 3:
        raise PartitionValidationError(
            f"cannot fit an ellipse: {n} pixel(s), fewer than 3"
        )
    if det == 0:
        raise PartitionValidationError(
            f"cannot fit an ellipse: the {n} pixels are all on one line"
        )
    # the exact integers can exceed int64
    diff, cross = float(syy - sxx), float(2 * sxy)
    root = float(np.hypot(diff, cross))
    l1 = (sxx + syy + root) / 2 / n**2
    l2 = det / n**4 / l1
    # % 180: arctan2 can round to -pi (angle 180) for a tiny negative Sxy
    angle = (90.0 - 0.5 * float(np.degrees(np.arctan2(cross, diff)))) % 180.0
    return EllipseFit(
        sum_x / n,
        sum_y / n,
        angle,
        4 * float(np.sqrt(l1)),
        4 * float(np.sqrt(l2)),
        n,
    )


def ellipse_coordinates(
    fit: EllipseFit, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(eq, ephi_deg)`` of the points ``(x, y)`` for a fitted ellipse.

    ``eq`` is 1 on the ellipse; ``ephi`` is the angle from the major axis in
    ``[-180, 180)``, and 0 at the centre.
    """
    theta = np.deg2rad(fit.angle_deg)
    dx, dy = x - fit.x0, y - fit.y0
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = -dx * np.sin(theta) + dy * np.cos(theta)
    eq = np.hypot(u / (fit.major / 2), v / (fit.minor / 2))
    ephi = np.degrees(np.arctan2(v, u))  # in [-180, 180]
    # wrap +180 only: adding 180 to a small angle and taking it off loses digits
    ephi = np.where(ephi >= 180.0, ephi - 360.0, ephi)
    return eq, np.where(eq == 0, 0.0, ephi)
