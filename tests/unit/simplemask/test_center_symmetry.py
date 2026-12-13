"""Point-symmetry beam-centre search."""

import itertools

import numpy as np
import pytest

from xpcsviewer.simplemask import center_symmetry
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
        kernel.detector_image, kernel.mask, kernel.display_center()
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


@pytest.mark.parametrize("masked", [False, True])
def test_nothing_to_compare_raises_instead_of_echoing_the_guess(masked):
    # The square around (30, 30) is flat or fully masked; signal lies elsewhere.
    image = np.full((200, 220), 100.0)
    image[150:160, 150:160] = 500.0
    mask = np.ones(image.shape, dtype=bool)
    if masked:
        image[0:61, 0:61] = np.arange(61 * 61).reshape(61, 61) + 1
        mask[0:61, 0:61] = False
    with pytest.raises(ValueError, match="nothing to compare"):
        find_center_symmetric(image, mask, (30.0, 30.0))


@pytest.mark.parametrize(
    "steps",
    [[(1.0, 0.0)], [(0.5, 0.0)], [(16.0, 0.0), (-16.0, 0.0)]],
    ids=["walk", "slow-walk", "cycle"],
)
def test_a_search_that_does_not_settle_raises(monkeypatch, steps):
    moves = itertools.cycle(steps)
    monkeypatch.setattr(
        center_symmetry, "_refine", lambda w, m, c, r: c + np.array(next(moves))
    )
    with pytest.raises(ValueError, match="did not converge"):
        find_center_symmetric(_symmetric((200, 220), 101, 97), None, (101.0, 97.0))


def test_half_pixel_jitter_counts_as_converged(monkeypatch):
    # The masked search moves in half-pixel steps and may never drop below tol.
    moves = itertools.cycle([(0.5, 0.5), (-0.5, -0.5)])
    monkeypatch.setattr(
        center_symmetry, "_refine", lambda w, m, c, r: c + np.array(next(moves))
    )
    x, y = find_center_symmetric(_symmetric((200, 220), 101, 97), None, (101.0, 97.0))
    assert (x, y) == pytest.approx((101, 97), abs=0.6)


def test_noise_has_no_centre():
    image = np.random.default_rng(0).uniform(1, 100, (200, 220))
    with pytest.raises(ValueError, match="did not converge"):
        find_center_symmetric(image, None, (110.0, 100.0))


def test_a_guess_too_close_to_the_edge_raises():
    with pytest.raises(ValueError, match="too close"):
        find_center_symmetric(_symmetric((200, 220), 101, 97), None, (3.0, 97.0))
