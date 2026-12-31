"""The lower bound of f in the double-exponential fit may be set below 0.501."""

import pytest


def test_f_lower_bound_widget(shared_viewer):
    assert shared_viewer.g2_fmin.minimum() == 0.0
    assert shared_viewer.g2_fmin.value() == pytest.approx(0.501)
    assert shared_viewer.g2_fmin.singleStep() == pytest.approx(0.01)
    assert shared_viewer.g2_fmax.minimum() == pytest.approx(0.501)


def test_a_lowered_bound_reaches_the_fit(shared_viewer):
    shared_viewer.g2_fitting_function.setCurrentIndex(1)
    try:
        shared_viewer.g2_fmin.setValue(0.0)
        bounds, _, _ = shared_viewer.check_g2_fitting_number()
        assert bounds[0][6] == 0.0
    finally:
        shared_viewer.g2_fmin.setValue(0.501)
