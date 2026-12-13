"""Point-symmetry beam-centre search."""

import numpy as np
import pytest

from xpcsviewer.simplemask.center_symmetry import find_center_symmetric

from ._centre_fixtures import make_kernel


def _symmetric(shape, cx, cy):
    yy, xx = np.indices(shape)
    r = np.hypot(xx - cx, yy - cy)
    return 1e3 * np.exp(-r / 15) + 50 * np.exp(-(((r - 40) / 3) ** 2)) + 1


def test_recovers_integer_centre():
    x, y = find_center_symmetric(_symmetric((200, 220), 101, 97), None, (95, 92))
    assert (x, y) == pytest.approx((101, 97), abs=0.25)


def test_recovers_half_pixel_centre():  # pins the pixel-centre convention
    x, y = find_center_symmetric(_symmetric((200, 220), 101.5, 97.5), None, (95, 92))
    assert (x, y) == pytest.approx((101.5, 97.5), abs=0.25)


def test_masked_beamstop_region_tolerated():
    img = _symmetric((200, 220), 101, 97)
    yy, xx = np.indices(img.shape)
    mask = np.hypot(xx - 101, yy - 97) > 8  # beamstop disc excluded
    x, y = find_center_symmetric(img, mask, (95, 92))
    assert (x, y) == pytest.approx((101, 97), abs=0.5)


def test_flat_image_raises():
    with pytest.raises(ValueError):
        find_center_symmetric(np.ones((100, 100)), None, (50, 50))


def _ring_image(cx, cy):
    yy, xx = np.indices((200, 240))
    return 1000.0 * np.exp(-((np.hypot(xx - cx, yy - cy) - 60) ** 2) / (2 * 1.5**2))


def test_ring_fit_and_symmetry_agree_on_fixture():
    kernel = make_kernel(
        image=_ring_image(126.0, 94.0)
    )  # `from ._centre_fixtures import make_kernel`
    ring_x, ring_y, _ = kernel.ring_fit_center()
    sym_x, sym_y = find_center_symmetric(
        kernel.detector_image, kernel.mask, kernel._display_center()
    )
    assert (ring_x, ring_y) == pytest.approx((126.0, 94.0), abs=0.5)
    assert (sym_x, sym_y) == pytest.approx((126.0, 94.0), abs=0.5)


@pytest.mark.parametrize("guess", [(-40.0, 97.0), (101.0, 500.0)])
def test_a_guess_outside_the_image_raises_instead_of_searching_elsewhere(guess):
    # An off-detector centre used to fall back to the centroid and report it.
    with pytest.raises(ValueError, match="outside"):
        find_center_symmetric(_symmetric((200, 220), 101, 97), None, guess)


def test_without_a_guess_the_search_starts_at_the_centroid():
    x, y = find_center_symmetric(_symmetric((200, 220), 101, 97), None, None)
    assert (x, y) == pytest.approx((101, 97), abs=0.25)
