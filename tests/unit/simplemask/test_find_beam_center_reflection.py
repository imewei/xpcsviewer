"""Ring fitting assumes a transmission pattern; reflection data must refuse it."""

import numpy as np
import pytest

from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel


def _reflection_kernel(**extra):
    kernel = SimpleMaskKernel()
    kernel.read_data(
        np.ones((100, 120)),
        {
            "stype": "Reflection",
            "bcx": 60.0,
            "bcy": 70.0,
            "det_dist": 200.0,
            "pix_dim": 0.172,
            "energy": 10.0,
            "alpha_i_deg": 0.2,
            "specular_x": 60.0,
            "specular_y": 20.0,
            **extra,
        },
    )
    return kernel


@pytest.mark.parametrize("method", ["find_beam_center", "ring_fit_center"])
def test_kernel_refuses_ring_fit_for_reflection(method):
    kernel = _reflection_kernel()
    with pytest.raises(ValueError, match="transmission"):
        getattr(kernel, method)()
    assert kernel.get_center() == (60.0, 70.0)  # nothing moved


def test_manual_centre_stays_available_in_reflection():
    kernel = _reflection_kernel()
    kernel.set_display_center(61.0, 71.0, source="user")
    assert kernel.display_center() == pytest.approx((61.0, 71.0))


def test_reflection_centre_has_no_swing_shift():
    # the reflection Q-map ignores swing, so the centre must not be moved by it
    kernel = _reflection_kernel(swing_angle_horizontal=0.1, swing_angle_vertical=0.1)
    assert kernel.display_center() == (60.0, 70.0)
    kernel.set_display_center(61.0, 71.0, source="user")
    assert kernel.get_center() == (61.0, 71.0)
