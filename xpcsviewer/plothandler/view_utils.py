"""Image display helper with a gesture-time zoom-out floor.

``set_image`` installs, once per ViewBox, an instance-level wrapper around
``ViewBox.scaleBy`` (the only method pyqtgraph routes wheel and right-drag zoom
through) and then calls ``setImage``. Zoom-out is clipped so the view cannot
exceed about ``1 / MIN_ZOOM`` times the fit of ``vb.childrenBounds()`` in the
current viewport. Pan, "View All", ``setRange`` callers and the axis menu never
reach the wrapper.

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


def _finite_positive(*values: Any) -> bool:
    try:
        return all(math.isfinite(v) and v > 0 for v in values)
    except TypeError:
        return False


def _install_zoom_floor(vb: Any) -> None:
    """Wrap ``vb.scaleBy`` with the zoom-out floor; no-op if already wrapped."""
    if getattr(vb, "_xpcs_zoom_floor", False):
        return
    original = vb.scaleBy

    def scale_by(
        s: Any = None, center: Any = None, x: Any = None, y: Any = None
    ) -> Any:
        sx, sy = (s[0], s[1]) if s is not None else (x, y)
        # Under a unit aspect lock pyqtgraph applies sy when supplied, else sx.
        factor = sy if sy is not None else sx
        if vb.state["aspectLocked"] != 1 or factor is None or not factor > 1:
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


def set_image(view: Any, img: np.ndarray, **setimage_kwargs: Any) -> None:
    """Install the zoom-out floor on ``view``'s ViewBox, then ``setImage``."""
    vb = view.getView()
    vb = getattr(vb, "vb", vb)
    _install_zoom_floor(vb)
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
