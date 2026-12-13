"""Beamstop disc: a replacing mask layer at the beam centre."""

import numpy as np
import pytest

from xpcsviewer.simplemask.area_mask import EmptyMaskError, MaskAssemble, beamstop_disc
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

from ._centre_fixtures import SHAPE, make_kernel


def test_disc_is_strict_less_than_radius():
    d = beamstop_disc((5, 5), (2.0, 2.0), 2.0)
    assert d.sum() == 1 and d[2, 2]  # hypot < 1.0 only at the centre


def test_beamstop_is_a_replacing_target():
    assert "mask_beamstop" in MaskAssemble.REPLACING_TARGETS


def test_apply_excludes_the_disc_around_the_centre(kernel):
    out = kernel.apply_beamstop(3.0)
    assert np.array_equal(~out, beamstop_disc((8, 8), (4.0, 4.0), 3.0))
    assert (~out).sum() == 9 and np.array_equal(kernel.mask, out)


def test_reapply_moves_disc(kernel):
    kernel.apply_beamstop(3.0)
    kernel.set_display_center(2.0, 2.0)
    out = kernel.apply_beamstop(3.0)
    assert np.array_equal(
        ~out, beamstop_disc((8, 8), (2.0, 2.0), 3.0)
    )  # replaced, not accumulated
    assert out[5, 5] and not out[2, 2]  # (5, 5) was in the first disc


def test_beamstop_uses_display_centre_with_swing():
    kernel = make_kernel()
    out = kernel.apply_beamstop(10.0)
    assert np.array_equal(~out, beamstop_disc(SHAPE, kernel.display_center(), 10.0))
    assert (
        not out[80, 112] and out[80, 100]
    )  # the unswung (bcx, bcy) = (100, 80) is not the centre


def test_undo_removes_beamstop(kernel):
    kernel.apply_beamstop(3.0)
    kernel.mask_action("undo")
    assert kernel.mask.all()
    kernel.mask_action("redo")
    assert (~kernel.mask).sum() == 9


def test_centre_move_does_not_move_applied_disc(kernel):
    kernel.apply_beamstop(3.0)
    before = kernel.mask.copy()
    kernel.set_display_center(2.0, 2.0)
    assert np.array_equal(kernel.mask, before)


@pytest.mark.parametrize("bad", [0.0, -3.0, np.nan, np.inf])
def test_nonpositive_diameter_rejected(kernel, bad):
    ptr = kernel.mask_kernel.mask_ptr
    with pytest.raises(ValueError, match="diameter"):
        kernel.apply_beamstop(bad)
    assert kernel.mask.all() and kernel.mask_kernel.mask_ptr == ptr


def test_refused_without_data_and_while_pending(kernel):
    with pytest.raises(ValueError):
        SimpleMaskKernel().apply_beamstop(3.0)
    kernel.set_geometry_pending(True)
    with pytest.raises(ValueError):
        kernel.apply_beamstop(3.0)
    assert kernel.mask.all()


def test_disc_covering_every_pixel_refused_and_changes_nothing(kernel):
    ptr = kernel.mask_kernel.mask_ptr
    with pytest.raises(EmptyMaskError):
        kernel.apply_beamstop(100.0)  # radius 50 covers the 8x8 image
    assert kernel.mask.all() and kernel.mask_kernel.mask_ptr == ptr


@pytest.mark.parametrize("assumed", ["bcx", "bcy"])
def test_beamstop_refused_around_an_assumed_centre(assumed):
    kernel = make_kernel(drop=(assumed,))
    before = kernel.mask.copy()
    with pytest.raises(ValueError, match="assumed"):
        kernel.apply_beamstop(10.0)
    assert np.array_equal(kernel.mask, before)


def test_beamstop_refused_when_a_swung_disc_would_use_an_assumed_distance():
    kernel = make_kernel(drop=("det_dist",))
    with pytest.raises(ValueError, match="det_dist"):
        kernel.apply_beamstop(10.0)
