# Copyright © UChicago Argonne LLC
# See LICENSE-APACHE-2.0 for details (Apache License 2.0).
#
# Ported from pySimpleMask 56245b4 `src/pysimplemask/core/qmap.py`;
# modified for xpcsviewer.
"""Q-map computation for SimpleMask.

This module provides functions to compute momentum transfer (Q) maps
for transmission and reflection geometries based on detector geometry parameters.

Uses backend abstraction for GPU acceleration when available.
Ported from pySimpleMask with backend abstraction for JAX support.
"""

from __future__ import annotations

import logging
import math
import numbers
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np

from xpcsviewer.backends import get_backend
from xpcsviewer.backends._conversions import ensure_numpy
from xpcsviewer.fileIO.qmap_utils import Q_UNIT_DISPLAY

logger = logging.getLogger(__name__)

# Energy to wavevector constant: lambda (Angstrom) = 12.39841984 / E (keV)
E2KCONST = 12.39841984

# JIT cache for compiled functions (JAX arrays are not hashable for lru_cache).
# This is a bounded cache: entries are evicted in FIFO order when the cache
# exceeds _JIT_CACHE_MAXSIZE.  External code should NOT clear this dict
# directly; the eviction logic is handled internally.
_JIT_CACHE: dict[str, Callable] = {}
_JIT_CACHE_MAXSIZE: int = 32


def _validate_geometry_metadata(metadata: dict, required_keys: tuple[str, ...]) -> None:
    """Validate that required geometry parameters are present and valid.

    Args:
        metadata: Dictionary containing geometry parameters
        required_keys: Tuple of required parameter names

    Raises:
        ValueError: If any required parameter is missing (None) or invalid
    """
    missing = []
    for key in required_keys:
        value = metadata.get(key)
        if value is None:
            missing.append(key)

    if missing:
        missing_str = ", ".join(missing)
        raise ValueError(
            f"Cannot compute Q-map: missing required geometry parameter(s): {missing_str}. "
            f"Please ensure HDF file contains detector geometry metadata (for "
            f"transmission, values can also be set in the Mask Editor geometry panel)."
        )


_FINITE_GEOMETRY = ("bcx", "bcy", "swing_angle_horizontal", "swing_angle_vertical")
_POSITIVE_GEOMETRY = ("energy", "pix_dim", "det_dist")
_OPTIONAL_GEOMETRY = ("swing_angle_horizontal", "swing_angle_vertical")


def validate_geometry_values(values: dict) -> None:
    """Refuse a beam centre or swing that is not finite, or an energy or length
    (``energy``, ``pix_dim``, ``det_dist``) that is not finite and positive.

    Only the keys present in ``values`` are checked; booleans and strings are
    not numbers, and ``None`` is accepted only for the optional swing angles.

    Raises:
        ValueError: naming the first invalid key.
    """
    for key in (*_FINITE_GEOMETRY, *_POSITIVE_GEOMETRY):
        if key not in values:
            continue
        value = values[key]
        if value is None and key in _OPTIONAL_GEOMETRY:
            continue  # an unset swing has always meant zero
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"{key} must be a number, got {value!r}")
        try:
            number = float(value)
        except OverflowError:  # an integer beyond float64
            number = np.inf
        if not np.isfinite(number) or (key in _POSITIVE_GEOMETRY and number <= 0):
            need = "finite and positive" if key in _POSITIVE_GEOMETRY else "finite"
            raise ValueError(f"{key} must be {need}, got {value!r}")


def compute_qmap(
    stype: str, metadata: dict
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Compute Q-map based on scattering geometry type.

    Args:
        stype: Scattering type - "Transmission" or "Reflection"
        metadata: Dictionary containing geometry parameters:

            - energy: X-ray energy in keV
            - bcx: Beam center X (column) in pixels
            - bcy: Beam center Y (row) in pixels
            - shape: Detector shape (height, width)
            - pix_dim: Pixel size in mm
            - det_dist: Sample-to-detector distance in mm
            - swing_angle_horizontal, swing_angle_vertical: Optional detector
              swing in degrees (transmission only, default 0.0)
            - alpha_i_deg: Incident angle in degrees (reflection only)
            - specular_x, specular_y: Column and row of the specular spot in
              pixels (reflection only)

    Returns:
        Tuple of (qmap_dict, units_dict) where qmap_dict contains arrays
        for various Q-space coordinates and units_dict contains their units.

    Raises:
        ValueError: If required geometry parameters are missing (None)
    """
    logger.debug(f"compute_qmap: entry stype={stype}, shape={metadata.get('shape')}")
    # Validate required parameters before attempting computation
    required: tuple[str, ...] = ("energy", "bcx", "bcy", "shape", "pix_dim", "det_dist")
    if stype == "Reflection":
        required += ("alpha_i_deg", "specular_x", "specular_y")
    _validate_geometry_metadata(metadata, required)

    if stype == "Transmission":
        result = compute_transmission_qmap(
            metadata["energy"],
            (metadata["bcy"], metadata["bcx"]),
            metadata["shape"],
            metadata["pix_dim"],
            metadata["det_dist"],
            swing_angle_horizontal=metadata.get("swing_angle_horizontal") or 0.0,
            swing_angle_vertical=metadata.get("swing_angle_vertical") or 0.0,
        )
        if logger.isEnabledFor(logging.DEBUG):
            sqmap = result[0].get("sqmap")
            if sqmap is not None:
                logger.debug(f"compute_qmap: exit sqmap shape={sqmap.shape}")
        return result
    if stype == "Reflection":
        result = compute_reflection_qmap(
            metadata["energy"],
            (metadata["bcy"], metadata["bcx"]),
            (metadata["specular_y"], metadata["specular_x"]),
            metadata["shape"],
            metadata["pix_dim"],
            metadata["det_dist"],
            metadata["alpha_i_deg"],
        )
        if logger.isEnabledFor(logging.DEBUG):
            sqmap = result[0].get("sqmap")
            if sqmap is not None:
                logger.debug(f"compute_qmap: exit sqmap shape={sqmap.shape}")
        return result
    raise ValueError(f"Unknown scattering type: {stype}")


def _swing_rotation(
    swing_angle_horizontal: float, swing_angle_vertical: float
) -> np.ndarray | None:
    """Detector rotation ``Ry @ Rx`` for the swing angles (degrees).

    Adapted from pySimpleMask 56245b4 `core/qmap.py`. Returns None for zero
    swing so callers take the identity branch and keep the unswung arrays.
    """
    if swing_angle_horizontal == 0 and swing_angle_vertical == 0:
        return None
    a_h = np.deg2rad(swing_angle_horizontal)
    a_v = np.deg2rad(swing_angle_vertical)
    sh, ch = np.sin(a_h), np.cos(a_h)
    sv, cv = np.sin(a_v), np.cos(a_v)
    rx = np.array([[1, 0, 0], [0, cv, -sv], [0, sv, cv]])
    ry = np.array([[ch, 0, -sh], [0, 1, 0], [sh, 0, ch]])
    return ry @ rx


def _transmission_qmap_core_xp(
    xp: Any, k0: Any, v: Any, h: Any, pix_dim: Any, det_dist: Any, rot: Any
) -> tuple[Any, ...]:
    """Transmission Q-map core for ``xp`` = numpy or jax.numpy.

    ``v``/``h`` are pixel offsets from the beam center; ``rot`` is the swing
    rotation from :func:`_swing_rotation` or None. Returns
    ``(phi_deg, alpha_deg, q, qx, qy)``.
    """
    vg, hg = xp.meshgrid(v, h, indexing="ij")

    if rot is None:
        # Radial distance in real space (mm)
        r = xp.hypot(vg, hg) * pix_dim
        # Azimuthal angle (negated for convention)
        phi = xp.arctan2(vg, hg) * (-1)
        # Scattering angle
        alpha = xp.arctan(r / det_dist)
    else:
        # Adapted from pySimpleMask 56245b4 `core/qmap.py`: rotate the lab-frame
        # detector vectors (h, v, l) in mm by R = Ry @ Rx.
        det_vec = xp.stack(
            [hg * pix_dim, vg * pix_dim, xp.full_like(vg, 1.0) * det_dist], axis=-1
        )
        coor = det_vec @ rot.T
        # arctan2 stays exact near the beam, where arccos(l/|v|) cancels.
        alpha = xp.arctan2(xp.hypot(coor[..., 0], coor[..., 1]), coor[..., 2])
        phi = xp.arctan2(coor[..., 1], coor[..., 0]) * (-1)

    # Q components use the in-plane projection; q is the full |Q|.
    qr = xp.sin(alpha) * k0
    qx = qr * xp.cos(phi)
    qy = qr * xp.sin(phi)
    q = 2.0 * k0 * xp.sin(alpha / 2.0)

    return xp.rad2deg(phi), xp.rad2deg(alpha), q, qx, qy


def _get_transmission_qmap_jit():
    """Get or create JIT-compiled transmission Q-map function.

    Returns a JIT-compiled function if JAX backend is active,
    otherwise returns None.
    """
    global _JIT_CACHE

    backend = get_backend()
    if backend.name != "jax":
        return None

    cache_key = "transmission_qmap_jit"
    if cache_key not in _JIT_CACHE:
        import jax
        import jax.numpy as jnp

        # rot=None is a leafless pytree, so jit traces the identity branch
        # separately; the `if` in the core never sees a traced value.
        @jax.jit
        def _transmission_qmap_core(k0, v, h, pix_dim, det_dist, rot):
            """JIT-compiled core Q-map computation."""
            return _transmission_qmap_core_xp(jnp, k0, v, h, pix_dim, det_dist, rot)

        if len(_JIT_CACHE) >= _JIT_CACHE_MAXSIZE:
            oldest_key = next(iter(_JIT_CACHE))
            del _JIT_CACHE[oldest_key]
            logger.debug("Evicted oldest JIT cache entry: %s", oldest_key)
        _JIT_CACHE[cache_key] = _transmission_qmap_core
        logger.debug("Created JIT-compiled transmission Q-map function")

    return _JIT_CACHE[cache_key]


def compute_q_at_pixel(
    center_x: float,
    center_y: float,
    pixel_x: float,
    pixel_y: float,
    energy: float,
    pix_dim: float,
    det_dist: float,
) -> float | Any:
    """Compute Q value at a single pixel (differentiable).

    This function is differentiable with respect to center_x, center_y,
    and det_dist when using the JAX backend, enabling gradient-based
    calibration optimization.

    Args:
        center_x: Beam center X position (column) in pixels
        center_y: Beam center Y position (row) in pixels
        pixel_x: Pixel X position (column)
        pixel_y: Pixel Y position (row)
        energy: X-ray energy in keV
        pix_dim: Pixel dimension in mm
        det_dist: Sample-to-detector distance in mm

    Returns:
        Q value at the pixel position in Å⁻¹

    Example:
        >>> import jax
        >>> from xpcsviewer.simplemask.qmap import compute_q_at_pixel
        >>> # Compute Q
        >>> q = compute_q_at_pixel(128.0, 128.0, 200.0, 200.0, 10.0, 0.075, 5000.0)
        >>> # Compute gradient with respect to beam center
        >>> grad_fn = jax.grad(compute_q_at_pixel, argnums=(0, 1))
        >>> dq_dcx, dq_dcy = grad_fn(128.0, 128.0, 200.0, 200.0, 10.0, 0.075, 5000.0)
    """
    backend = get_backend()

    # Guard against zero or negative det_dist to prevent division by zero (BUG-051).
    det_dist = backend.clip(det_dist, 1e-12, float("inf"))

    # Wavevector magnitude: k0 = 2*pi/lambda, lambda = 12.39841984/E
    k0 = 2 * backend.pi / (E2KCONST / energy)

    # Distance from beam center
    dx = pixel_x - center_x
    dy = pixel_y - center_y

    # Radial distance in real space (mm)
    r = backend.sqrt(dx**2 + dy**2) * pix_dim

    # Scattering angle
    alpha = backend.arctan(r / det_dist)

    # In-plane projection k0*sin(alpha); the q-map |Q| is 2*k0*sin(alpha/2),
    # larger by ~alpha^2/8
    q = backend.sin(alpha) * k0

    return q


def compute_q_sum_squared(
    center_x: float,
    center_y: float,
    pixel_positions: list[tuple[float, float]],
    energy: float,
    pix_dim: float,
    det_dist: float,
) -> float | Any:
    """Compute sum of squared Q values at given pixels (differentiable).

    This function is useful for gradient-based calibration objectives.
    It is differentiable with respect to center_x, center_y, and det_dist
    when using the JAX backend.

    Args:
        center_x: Beam center X position (column) in pixels
        center_y: Beam center Y position (row) in pixels
        pixel_positions: List of (x, y) pixel positions
        energy: X-ray energy in keV
        pix_dim: Pixel dimension in mm
        det_dist: Sample-to-detector distance in mm

    Returns:
        Sum of Q² values at all pixel positions
    """
    backend = get_backend()

    if backend.name == "jax":
        import jax.numpy as jnp

        # Wavevector magnitude
        k0 = 2 * jnp.pi / (E2KCONST / energy)

        # Vectorized computation instead of Python for-loop so that
        # jax.grad / jax.jit can trace through without unrolling per-element
        # Python loops (BUG-057).
        positions_arr = jnp.array(pixel_positions)  # shape (N, 2)
        dx = positions_arr[:, 0] - center_x
        dy = positions_arr[:, 1] - center_y
        r = jnp.sqrt(dx**2 + dy**2) * pix_dim
        alpha = jnp.arctan(r / det_dist)
        q = jnp.sin(alpha) * k0
        return jnp.sum(q**2)
    # NumPy fallback
    positions_arr = np.array(pixel_positions)  # type: ignore[assignment]  # shape (N, 2)
    q_vals: Any = np.array(
        [
            compute_q_at_pixel(
                center_x, center_y, float(px), float(py), energy, pix_dim, det_dist
            )
            for px, py in positions_arr
        ]
    )
    return float(np.sum(q_vals**2))


def create_q_objective(
    target_q_values: np.ndarray,
    pixel_positions: list[tuple[float, float]],
    energy: float,
    pix_dim: float,
) -> Callable:
    """Create a differentiable objective function for Q-map calibration.

    Creates an objective function that measures the squared difference
    between predicted and target Q values. The objective is differentiable
    with respect to beam center and detector distance.

    Args:
        target_q_values: Array of target Q values at each position
        pixel_positions: List of (x, y) pixel coordinates
        energy: X-ray energy in keV
        pix_dim: Pixel dimension in mm

    Returns:
        Callable objective function: f(center_x, center_y, det_dist) -> loss

    Example:
        >>> import jax
        >>> from xpcsviewer.simplemask.qmap import create_q_objective
        >>> objective = create_q_objective(target_q, positions, 10.0, 0.075)
        >>> # Compute loss
        >>> loss = objective(128.0, 128.0, 5000.0)
        >>> # Compute gradient
        >>> grad_fn = jax.grad(objective, argnums=(0, 1, 2))
        >>> dcx, dcy, ddist = grad_fn(128.0, 128.0, 5000.0)

    Raises:
        RuntimeError: If JAX backend is not available.
    """
    backend = get_backend()
    if backend.name != "jax":
        raise RuntimeError(
            "Q-map calibration objective requires JAX backend. "
            "Set XPCS_USE_JAX=1 to enable."
        )

    import jax.numpy as jnp

    target_q = jnp.array(target_q_values)
    k0 = 2 * jnp.pi / (E2KCONST / energy)
    # Pre-convert pixel positions to a JAX array so the objective is fully
    # vectorised and traceable without a Python for-loop (BUG-057).
    positions_arr = jnp.array(pixel_positions)  # shape (N, 2)

    def objective(center_x, center_y, det_dist):
        """Compute sum of squared Q differences (vectorised, JIT-traceable)."""
        dx = positions_arr[:, 0] - center_x
        dy = positions_arr[:, 1] - center_y
        r = jnp.sqrt(dx**2 + dy**2) * pix_dim
        alpha = jnp.arctan(r / det_dist)
        q_pred = jnp.sin(alpha) * k0
        return jnp.sum((q_pred - target_q) ** 2)

    return objective


def _compute_transmission_qmap_backend(
    energy: float,
    center: tuple[float, float],
    shape: tuple[int, int],
    pix_dim: float,
    det_dist: float,
    swing_angle_horizontal: float = 0.0,
    swing_angle_vertical: float = 0.0,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Backend-accelerated transmission Q-map computation.

    Uses the backend abstraction layer for GPU acceleration when available.
    JIT compilation is applied for repeated calls with JAX backend.
    """
    # Guard against zero or negative det_dist to prevent division by zero (BUG-051).
    det_dist = max(det_dist, 1e-12)

    backend = get_backend()

    # Wavevector magnitude: k0 = 2*pi/lambda
    k0 = 2 * backend.pi / (E2KCONST / energy)

    # Create pixel coordinate arrays
    v = backend.arange(shape[0], dtype=np.float64) - center[0]
    h = backend.arange(shape[1], dtype=np.float64) - center[1]

    # Zero swing is decided here, outside jit, and takes the identity branch.
    rot = _swing_rotation(swing_angle_horizontal, swing_angle_vertical)

    # Try to use JIT-compiled version for JAX backend
    jit_fn = _get_transmission_qmap_jit()
    if jit_fn is not None:
        import jax.numpy as jnp

        phi_deg, alpha, q, qx, qy = jit_fn(
            jnp.asarray(k0),
            jnp.asarray(v),
            jnp.asarray(h),
            jnp.asarray(pix_dim),
            jnp.asarray(det_dist),
            None if rot is None else jnp.asarray(rot),
        )
    else:
        # Non-JIT path for NumPy backend
        phi_deg, alpha, q, qx, qy = _transmission_qmap_core_xp(
            np, k0, v, h, pix_dim, det_dist, rot
        )

    # Create absolute pixel-index meshgrids (0..N-1) for status bar display.
    # These are independent of beam center, unlike hg/vg which are offsets.
    pix_y, pix_x = np.meshgrid(
        np.arange(shape[0], dtype=np.int32),
        np.arange(shape[1], dtype=np.int32),
        indexing="ij",
    )

    # Convert all arrays to NumPy for output (I/O boundary)
    qmap = {
        "phi": ensure_numpy(phi_deg),
        "TTH": ensure_numpy(alpha),
        "q": ensure_numpy(q),
        "qx": ensure_numpy(qx),
        "qy": ensure_numpy(qy),
        "x": pix_x,
        "y": pix_y,
    }

    qmap_unit = {
        "phi": "deg",
        "TTH": "deg",
        "q": Q_UNIT_DISPLAY,
        "qx": Q_UNIT_DISPLAY,
        "qy": Q_UNIT_DISPLAY,
        "x": "pixel",
        "y": "pixel",
    }
    return qmap, qmap_unit


@lru_cache(maxsize=4)  # Reduced from 128 to limit memory usage
def _compute_transmission_qmap_cached(
    energy: float,
    center: tuple[float, float],
    shape: tuple[int, int],
    pix_dim: float,
    det_dist: float,
    swing_angle_horizontal: float = 0.0,
    swing_angle_vertical: float = 0.0,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Cached inner computation for transmission Q-map."""
    return _compute_transmission_qmap_backend(
        energy,
        center,
        shape,
        pix_dim,
        det_dist,
        swing_angle_horizontal,
        swing_angle_vertical,
    )


def compute_transmission_qmap(
    energy: float,
    center: tuple[float, float],
    shape: tuple[int, int],
    pix_dim: float,
    det_dist: float,
    swing_angle_horizontal: float = 0.0,
    swing_angle_vertical: float = 0.0,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Compute Q-map for transmission geometry.

    Args:
        energy: X-ray energy in keV
        center: Beam center as (row, column) in pixels
        shape: Detector shape as (height, width)
        pix_dim: Pixel dimension in mm
        det_dist: Sample-to-detector distance in mm
        swing_angle_horizontal: Detector swing about the vertical axis (deg)
        swing_angle_vertical: Detector swing about the horizontal axis (deg)

    Returns:
        Tuple of (qmap, qmap_unit) dictionaries.

        qmap contains:

        - phi: Azimuthal angle (degrees)
        - TTH: Two-theta angle (degrees)
        - q: Momentum transfer magnitude (Angstrom^-1)
        - qx, qy: Q components (Angstrom^-1)
        - x, y: Pixel coordinates

        qmap_unit contains unit strings for each map.
    """
    # Return the cached dict directly -- no deep copy needed (BUG-055).
    # The arrays inside the dict are NumPy arrays produced once and never mutated
    # in place, so sharing them across callers is safe.  Callers that need their
    # own writable copy must call np.copy() themselves.
    qmap, qmap_unit = _compute_transmission_qmap_cached(
        energy,
        center,
        shape,
        pix_dim,
        det_dist,
        swing_angle_horizontal,
        swing_angle_vertical,
    )
    return qmap, qmap_unit


# Expose lru_cache methods on the public wrapper for tests/callers
compute_transmission_qmap.cache_clear = _compute_transmission_qmap_cached.cache_clear  # type: ignore[attr-defined]
compute_transmission_qmap.cache_info = _compute_transmission_qmap_cached.cache_info  # type: ignore[attr-defined]


def _reflection_qmap_core_xp(
    xp: Any,
    k0: Any,
    v: Any,
    h: Any,
    normal_row: Any,
    normal_col: Any,
    distance: Any,
    alpha_i_deg: Any,
) -> tuple[Any, ...]:
    """Reflection Q-map core for ``xp`` = numpy or jax.numpy.

    Adapted from pySimpleMask 56245b4 `core/qmap.py`. ``v``/``h`` are
    ``center - pixel`` offsets in pixels; ``(normal_row, normal_col)`` is the
    unit vector from the specular spot to the beam center; ``distance`` is the
    sample-to-detector distance in pixels. Returns
    ``(phi_deg, TTH_deg, tth_deg, alpha_f_deg, qx, qy, qz, qr, q)``.
    """
    dv, dh = xp.meshgrid(v, h, indexing="ij")
    # Offsets from the beam center in the sample frame, in pixels: v_off along
    # the surface normal, h_off along the horizon. Every angle depends on length
    # ratios only, so working in pixels cannot overflow where the map exists.
    v_off = dv * normal_row + dh * normal_col
    h_off = dv * normal_col - dh * normal_row

    # phi in [-180, 180), as in the transmission map. On the far horizon v_off
    # is zero up to rounding, and the sign of that residue (it differs between
    # NumPy and XLA) picks +180 or -180.
    phi = xp.rad2deg(xp.arctan2(v_off, h_off))
    phi = xp.where(phi > 180.0 - 1e-9, -180.0, phi)
    tth_full = xp.arctan2(xp.hypot(v_off, h_off), distance)

    # The ray (distance, h_off, v_off) rotated by alpha_i about y into the surface
    # frame: x along the surface, z along its normal. arctan2 and hypot keep the
    # small components and do not underflow, unlike arcsin of z / |ray|. The
    # small-angle form atan(v_off / D) - alpha_i ignores h_off and overestimates
    # |q| at wide angles.
    alpha_i = xp.deg2rad(alpha_i_deg)
    cos_i, sin_i = xp.cos(alpha_i), xp.sin(alpha_i)
    x = distance * cos_i + v_off * sin_i
    z = v_off * cos_i - distance * sin_i
    in_plane = xp.hypot(x, h_off)
    dist = xp.hypot(in_plane, z)
    alpha_f = xp.arctan2(z, in_plane)
    tth = xp.arctan2(h_off, x)
    # the same cut as phi, reached where the ray points backwards along x
    tth = xp.where(tth > xp.pi - 1e-11, -xp.pi, tth)

    qx = k0 * (x / dist - cos_i)
    qy = k0 * (h_off / dist)
    qz = k0 * (sin_i + z / dist)
    qr = xp.hypot(qx, qy)
    q = xp.hypot(qr, qz)

    angles = (xp.rad2deg(a) for a in (tth_full, tth, alpha_f))
    return (phi, *angles, qx, qy, qz, qr, q)


def _get_reflection_qmap_jit():
    """Get or create JIT-compiled reflection Q-map function.

    Returns a JIT-compiled function if JAX backend is active,
    otherwise returns None.
    """
    global _JIT_CACHE

    backend = get_backend()
    if backend.name != "jax":
        return None

    cache_key = "reflection_qmap_jit"
    if cache_key not in _JIT_CACHE:
        import jax
        import jax.numpy as jnp

        @jax.jit
        def _reflection_qmap_core(*args):
            """JIT-compiled core reflection Q-map computation."""
            return _reflection_qmap_core_xp(jnp, *args)

        if len(_JIT_CACHE) >= _JIT_CACHE_MAXSIZE:
            oldest_key = next(iter(_JIT_CACHE))
            del _JIT_CACHE[oldest_key]
            logger.debug("Evicted oldest JIT cache entry: %s", oldest_key)
        _JIT_CACHE[cache_key] = _reflection_qmap_core
        logger.debug("Created JIT-compiled reflection Q-map function")

    return _JIT_CACHE[cache_key]


def _compute_reflection_qmap_backend(
    energy: float,
    center: tuple[float, float],
    specular: tuple[float, float],
    shape: tuple[int, int],
    pix_dim: float,
    det_dist: float,
    alpha_i_deg: float,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Backend-accelerated reflection Q-map computation.

    Uses the backend abstraction layer for GPU acceleration when available.
    JIT compilation is applied for repeated calls with JAX backend.
    """
    backend = get_backend()

    # Wavevector magnitude
    k0 = 2 * backend.pi / (E2KCONST / energy)

    # Offsets from the beam center: up and left positive
    v = center[0] - backend.arange(shape[0], dtype=np.float64)
    h = center[1] - backend.arange(shape[1], dtype=np.float64)

    # Sample normal projected on the detector, (row, col)
    normal = np.subtract(center, specular, dtype=np.float64)
    normal /= np.hypot(*normal)  # norm() squares, and overflows for a far spot

    args = (k0, v, h, normal[0], normal[1], det_dist / pix_dim, alpha_i_deg)
    jit_fn = _get_reflection_qmap_jit()
    if jit_fn is not None:
        result = jit_fn(*args)
    else:
        result = _reflection_qmap_core_xp(np, *args)
    # Backstop: the validated domain cannot produce a non-finite value.
    result = [ensure_numpy(a) for a in result]
    if not all(np.isfinite(a).all() for a in result):
        raise ValueError("reflection geometry overflows float64; check the inputs")
    phi, tth_full, tth, alpha_f, qx, qy, qz, qr, q = result

    # Create absolute pixel-index meshgrids (0..N-1) for status bar display.
    # These are independent of beam center and of the sample-frame offsets.
    pix_y, pix_x = np.meshgrid(
        np.arange(shape[0], dtype=np.int32),
        np.arange(shape[1], dtype=np.int32),
        indexing="ij",
    )

    qmap = {
        "phi": phi,
        "TTH": tth_full,
        "tth": tth,
        "alpha_f": alpha_f,
        "qx": qx,
        "qy": qy,
        "qz": qz,
        "qr": qr,
        "q": q,
        "x": pix_x,
        "y": pix_y,
    }

    qmap_unit = {
        "phi": "deg",
        "TTH": "deg",
        "tth": "deg",
        "alpha_f": "deg",
        "qx": Q_UNIT_DISPLAY,
        "qy": Q_UNIT_DISPLAY,
        "qz": Q_UNIT_DISPLAY,
        "qr": Q_UNIT_DISPLAY,
        "q": Q_UNIT_DISPLAY,
        "x": "pixel",
        "y": "pixel",
    }
    return qmap, qmap_unit


@lru_cache(maxsize=4)  # Reduced from 128 to limit memory usage
def _compute_reflection_qmap_cached(
    energy: float,
    center: tuple[float, float],
    specular: tuple[float, float],
    shape: tuple[int, int],
    pix_dim: float,
    det_dist: float,
    alpha_i_deg: float,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Cached inner computation for reflection Q-map."""
    return _compute_reflection_qmap_backend(
        energy, center, specular, shape, pix_dim, det_dist, alpha_i_deg
    )


# Supported reflection domain, generous physical limits for energy (keV), the
# distance in pixels (det_dist / pix_dim) and pixel coordinates. Inside them one
# pixel stays resolved in float64 and no projection turns subnormal (XLA flushes
# subnormals to zero, NumPy does not).
_REFLECTION_MIN = 1e-6
_REFLECTION_MAX = 1e9


def _in_reflection_range(value: float) -> bool:
    return _REFLECTION_MIN <= value <= _REFLECTION_MAX


def _is_finite_real(value: Any) -> bool:
    """A finite real scalar; booleans, arrays and masked entries are not."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer beyond float64
        return False


def _is_point(value: Any) -> bool:
    """Two finite reals, each checked before NumPy can promote or unmask it."""
    ordered = isinstance(value, (tuple, list)) or (
        isinstance(value, np.ndarray) and value.ndim == 1
    )
    return ordered and len(value) == 2 and all(_is_finite_real(v) for v in value)


def _validate_reflection_geometry(
    energy: float,
    center: tuple[float, float],
    specular: tuple[float, float],
    shape: tuple[int, int],
    pix_dim: float,
    det_dist: float,
    alpha_i_deg: float,
) -> None:
    """Raise ``ValueError`` naming the first invalid reflection argument."""
    validate_geometry_values(
        {"energy": energy, "pix_dim": pix_dim, "det_dist": det_dist}
    )
    try:
        ordered = isinstance(shape, (tuple, list, np.ndarray))  # not a set or dict
        shape_ok = (
            ordered
            and len(shape) == 2
            and all(
                isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n > 0
                for n in shape
            )
        )
    except TypeError:  # not a sequence
        shape_ok = False
    if not shape_ok:
        raise ValueError(f"shape must be two positive integers, got {shape!r}")
    if not _in_reflection_range(float(energy)):
        raise ValueError(f"energy is outside the supported range: {energy!r}")
    for name, point in (("center", center), ("specular", specular)):
        if not _is_point(point):
            raise ValueError(f"{name} must be two finite numbers, got {point!r}")
        if np.abs(np.asarray(point, dtype=np.float64)).max() > _REFLECTION_MAX:
            raise ValueError(f"{name} is outside the supported range: {point!r}")
    if not (_is_finite_real(alpha_i_deg) and 0 < alpha_i_deg < 90):
        raise ValueError(
            f"alpha_i_deg must be between 0 and 90 (exclusive), got {alpha_i_deg!r}"
        )
    length = np.hypot(*np.subtract(center, specular, dtype=np.float64))
    if length < 1e-6:
        raise ValueError(
            f"specular {specular} coincides with the beam center {center}; "
            "the sample normal is undefined"
        )
    if not _in_reflection_range(float(det_dist) / float(pix_dim)):
        raise ValueError(
            "det_dist / pix_dim is outside the supported range: "
            f"{det_dist!r} / {pix_dim!r}"
        )


def compute_reflection_qmap(
    energy: float,
    center: tuple[float, float],
    specular: tuple[float, float],
    shape: tuple[int, int],
    pix_dim: float,
    det_dist: float,
    alpha_i_deg: float,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Compute Q-map for reflection (grazing incidence) geometry.

    The line from the specular spot to the beam center is the sample-surface
    normal projected on the detector, so it fixes the detector rotation about
    the beam: ``alpha_f`` is measured along that line and ``tth`` along the
    horizon perpendicular to it. Only the direction of that line is used.
    ``alpha_i_deg`` and the specular distance are independent inputs that are
    not cross-checked (a true specular spot satisfies
    ``2 * alpha_i = atan(|specular - center| * pix_dim / det_dist)``).

    Args:
        energy: X-ray energy in keV
        center: Direct beam as (row, column) in pixels
        specular: Reflected beam as (row, column) in pixels
        shape: Detector shape as (height, width)
        pix_dim: Pixel dimension in mm
        det_dist: Sample-to-detector distance in mm
        alpha_i_deg: Incident angle in degrees, between 0 and 90

    Returns:
        Tuple of (qmap, qmap_unit) dictionaries.

        qmap contains additional reflection-specific arrays:

        - qz, qr: Vertical and radial Q components
        - alpha_f: Exit angle
        - tth: In-plane two-theta

    Raises:
        ValueError: If an argument is outside its domain, or the specular spot
            coincides with the beam center. Besides being finite, ``energy`` and
            ``det_dist / pix_dim`` must lie in [1e-6, 1e9], and ``center`` and
            ``specular`` within 1e9 px of the origin.
    """
    _validate_reflection_geometry(
        energy, center, specular, shape, pix_dim, det_dist, alpha_i_deg
    )
    # Return the cached dict directly -- no deep copy needed (BUG-055).
    # Arrays are NumPy arrays produced once and never mutated in place.
    # The cache needs hashable arguments; validation accepts any sequence. A
    # narrower scalar would be evaluated in its own precision, so widen first.
    qmap, qmap_unit = _compute_reflection_qmap_cached(
        float(energy),
        tuple(map(float, center)),
        tuple(map(float, specular)),
        tuple(map(int, shape)),
        float(pix_dim),
        float(det_dist),
        float(alpha_i_deg),
    )
    return qmap, qmap_unit


# Expose lru_cache methods on the public wrapper for tests/callers
compute_reflection_qmap.cache_clear = _compute_reflection_qmap_cached.cache_clear  # type: ignore[attr-defined]
compute_reflection_qmap.cache_info = _compute_reflection_qmap_cached.cache_info  # type: ignore[attr-defined]
