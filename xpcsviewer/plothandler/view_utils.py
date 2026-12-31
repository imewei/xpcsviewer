"""Image display helper with gesture-time zoom and pan limits.

``set_image`` installs, once per ViewBox, an instance-level wrapper around
``ViewBox.scaleBy`` (the only method pyqtgraph routes wheel and right-drag zoom
through) and then calls ``setImage``. Zoom-out is clipped so the view cannot
exceed about ``1 / MIN_ZOOM`` times the fit of ``vb.childrenBounds()`` in the
current viewport. "View All", ``setRange`` callers and the axis menu never reach
a wrapper.

With ``bounded_pan=True`` (SAXS-2D) zoom-in also stops at ``MAX_ZOOM_PIXELS`` image
pixels along the shorter side of the view, and ``ViewBox.translateBy`` is wrapped so
that a drag keeps the image in view (``clip_pan``). Both measure the image item, not
overlays. Zoom about the cursor gets only the zoom-in limit, not the pan rule.

``setLimits`` is deliberately not used: persistent limits interact with
``ImageView``'s aspect lock and crop elongated, overlaid or not-yet-shown
images, and automatic fits must never be clamped.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Final

import numpy as np

MIN_ZOOM: Final[float] = 0.25
MAX_ZOOM_PIXELS: Final[int] = 4

Bounds = tuple[tuple[float, float], tuple[float, float]]


def _finite_positive(*values: Any) -> bool:
    try:
        return all(math.isfinite(v) and v > 0 for v in values)
    except TypeError:
        return False


def clip_pan(bounds: Bounds, view: Bounds, dx: float, dy: float) -> tuple[float, float]:
    """Clip a shift of ``view`` so that it keeps the image ``bounds`` in view.

    Per axis a view wider than the image keeps all of it inside, and a narrower
    view stays inside the image. A view already outside can only move back.
    """

    def clip(image: tuple[float, float], span: tuple[float, float], d: float) -> float:
        a, b = image[0] - span[0], image[1] - span[1]
        return min(max(d, min(a, b, 0)), max(a, b, 0))

    return clip(bounds[0], view[0], dx), clip(bounds[1], view[1], dy)


def _image_geometry(item: Any) -> tuple[Bounds, float] | None:
    """The image's bounds in view units and the size of its smaller pixel side."""
    if item is None or item.image is None:
        return None
    rect = item.mapRectToParent(item.boundingRect())
    bounds = ((rect.left(), rect.right()), (rect.top(), rect.bottom()))
    # mapped edges of one pixel: the image may be turned by 90 degrees
    origin = item.mapToParent(0, 0)
    sides = (item.mapToParent(1, 0) - origin, item.mapToParent(0, 1) - origin)
    pixel = min(math.hypot(side.x(), side.y()) for side in sides)
    if not _finite_positive(rect.width(), rect.height(), pixel):
        return None
    if not all(math.isfinite(edge) for axis in bounds for edge in axis):
        return None
    return bounds, pixel


def _zoom_in_factor(vb: Any, factor: float) -> float | None:
    """``factor`` raised to the zoom-in limit, None at or beyond it."""
    geometry = _image_geometry(vb._xpcs_bounded_image)
    if geometry is None:
        return factor
    (x0, x1), (y0, y1) = vb.viewRange()
    span = min(x1 - x0, y1 - y0)
    if not _finite_positive(span):
        return factor
    floor = MAX_ZOOM_PIXELS * geometry[1] / span
    return max(factor, floor) if floor < 1 else None


def _install_pan_bound(vb: Any) -> None:
    """Wrap ``vb.translateBy`` with ``clip_pan``; no-op if already wrapped."""
    if getattr(vb, "_xpcs_pan_bound", False):
        return
    original = vb.translateBy

    def translate_by(t: Any = None, x: Any = None, y: Any = None) -> Any:
        geometry = _image_geometry(vb._xpcs_bounded_image)
        if vb.state["aspectLocked"] != 1 or geometry is None:
            return original(t, x, y)
        if t is not None:
            x, y = t[0], t[1]
        dx, dy = clip_pan(geometry[0], vb.viewRange(), x or 0.0, y or 0.0)
        return original(
            x=dx if x is not None else None, y=dy if y is not None else None
        )

    vb.translateBy = translate_by
    vb._xpcs_pan_bound = True


def _install_zoom_floor(vb: Any) -> None:
    """Wrap ``vb.scaleBy`` with the zoom limits; no-op if already wrapped."""
    if getattr(vb, "_xpcs_zoom_floor", False):
        return
    original = vb.scaleBy

    def scale_by(
        s: Any = None, center: Any = None, x: Any = None, y: Any = None
    ) -> Any:
        sx, sy = (s[0], s[1]) if s is not None else (x, y)
        # Under a unit aspect lock pyqtgraph applies sy when supplied, else sx.
        factor = sy if sy is not None else sx
        if vb.state["aspectLocked"] != 1 or factor is None:
            return original(s, center, x, y)
        if factor < 1:
            f = _zoom_in_factor(vb, factor)
            if f is None:
                return None  # at or below the limit: never zoom out, never move
            return original(
                x=f if sx is not None else None,
                y=f if sy is not None else None,
                center=center,
            )
        if not factor > 1:
            return original(s, center, x, y)
        bounds, view_range = vb.childrenBounds(), vb.viewRange()
        try:
            (x0, x1), (y0, y1) = bounds
            w, h = x1 - x0, y1 - y0
            (vx0, vx1), (vy0, vy1) = view_range
            span_x, span_y = vx1 - vx0, vy1 - vy0
        except TypeError:  # an unset bound is None: nothing to measure against
            return original(s, center, x, y)
        width, height = vb.width(), vb.height()
        if not _finite_positive(w, h, width, height, span_x, span_y):
            return original(s, center, x, y)
        aspect = width / height
        cap_x = max(w, h * aspect) / MIN_ZOOM
        cap_y = max(h, w / aspect) / MIN_ZOOM
        room = min(cap_x / span_x, cap_y / span_y)
        if room <= 1:
            return None  # at or beyond the cap: never zoom in, never move
        f = min(factor, room)
        return original(
            x=f if sx is not None else None,
            y=f if sy is not None else None,
            center=center,
        )

    vb.scaleBy = scale_by
    vb._xpcs_zoom_floor = True


def set_image(
    view: Any, img: np.ndarray, *, bounded_pan: bool = False, **setimage_kwargs: Any
) -> None:
    """Install the zoom-out floor on ``view``'s ViewBox, then ``setImage``.

    ``bounded_pan`` also limits zoom-in and keeps the image in view on a drag.
    """
    vb = view.getView()
    vb = getattr(vb, "vb", vb)
    _install_zoom_floor(vb)
    vb._xpcs_bounded_image = view.getImageItem() if bounded_pan else None
    if bounded_pan:
        _install_pan_bound(vb)
    view.setImage(img, **setimage_kwargs)


def set_sparse_image(
    view: Any, img: np.ndarray, levels: tuple[float, float], *, auto_range: bool
) -> None:
    """``set_image`` for an image that may be mostly or entirely NaN.

    The caller sets the histogram range.
    """
    # pyqtgraph keeps the old curve if it samples no finite pixel.
    view.ui.histogram.item.plot.setData([], [])
    with warnings.catch_warnings():
        # pyqtgraph takes the min and max of a sample that can be all NaN.
        warnings.filterwarnings("ignore", "All-NaN", RuntimeWarning)
        set_image(
            view,
            img,
            autoLevels=False,
            levels=levels,
            autoRange=auto_range,
            # pyqtgraph's own range is NaN, and raises, for such a sample.
            autoHistogramRange=False,
        )
