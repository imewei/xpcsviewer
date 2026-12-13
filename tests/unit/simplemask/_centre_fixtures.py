"""Kernels for the beam-centre tests."""

import numpy as np

from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

SHAPE = (200, 240)
SWUNG = {
    "bcx": 100.0,
    "bcy": 80.0,
    "det_dist": 5000.0,
    "pix_dim": 0.075,
    "energy": 10.0,
    "swing_angle_horizontal": 0.01,
}  # ~11.6 px shift


def make_kernel(drop=(), image=None, **over):
    # `drop` keys are absent from the metadata, so 01's read_data records them as "assumed"
    meta = {k: v for k, v in (SWUNG | over).items() if k not in drop}
    kernel = SimpleMaskKernel()
    kernel.read_data(np.ones(SHAPE) if image is None else image, meta)
    return kernel


def ring_kernel(drop=()):  # ring centred at display (126, 94); the seed is ~9 px away
    yy, xx = np.indices(SHAPE)
    r = np.hypot(xx - 126.0, yy - 94.0)
    return make_kernel(drop, image=1000.0 * np.exp(-((r - 60) ** 2) / (2 * 1.5**2)))
