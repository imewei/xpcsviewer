"""The window's double-exponential fit bounds, which the f-bound study copies."""

import numpy as np

from tests.scientific.test_double_exp_f_bound import gui_bounds


def test_double_exp_bounds_are_the_pinned_gui_defaults(shared_viewer):
    shared_viewer.g2_fitting_function.setCurrentIndex(1)
    bounds, _, fit_func = shared_viewer.check_g2_fitting_number()
    assert fit_func == "double"
    np.testing.assert_allclose(bounds, gui_bounds(0.501))
    np.testing.assert_allclose(bounds[0], [0.04, 1e-5, 0.5, 0.95, 1e-5, 0.5, 0.501])
    np.testing.assert_allclose(bounds[1], [0.8, 100.0, 2.0, 1.05, 1.0, 2.0, 1.0])
