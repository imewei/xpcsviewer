import warnings

import numpy as np
import pytest

from xpcsviewer.module.g2_regroup import pixel_g2_image, pixel_image_levels


def test_zero_denominator_is_nan_and_counted():
    ch = np.ones((3, 2, 2))
    ch[1, 0, 0] = 0.0
    ch[2, 1, 1] = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        img, bad = pixel_g2_image(ch, "g2-per-pixel")
    assert bad == 2 and np.isnan(img[0, 0]) and np.isnan(img[1, 1])
    assert img[0, 1] == 1.0


def test_negative_product_is_nan_and_counted():
    ch = np.ones((3, 2, 2))
    ch[1, 0, 0] = -2.0
    ch[2, 1, 1] = -1.0
    img, bad = pixel_g2_image(ch, "g2-per-pixel")
    assert bad == 2 and np.isnan(img[0, 0]) and np.isnan(img[1, 1])
    assert img[0, 1] == 1.0


@pytest.mark.parametrize(
    ("g2", "intensity"),
    [(np.nan, 1.0), (1e308, 1e-10)],
    ids=["nan_g2", "quotient_overflow"],
)
def test_non_finite_ratio_over_a_valid_product_is_nan_and_counted(g2, intensity):
    ch = np.ones((3, 2, 2))
    ch[:, 0, 0] = g2, intensity, intensity
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        img, bad = pixel_g2_image(ch, "g2-per-pixel")
    assert bad == 1 and np.isnan(img[0, 0])
    assert img[0, 1] == 1.0


def test_raw_channel_is_returned_as_float64():
    ch = np.arange(12, dtype=np.int16).reshape(3, 2, 2)
    img, bad = pixel_g2_image(ch, "IP")
    assert img.dtype == np.float64 and bad == 0
    np.testing.assert_array_equal(img, ch[1])


def test_integer_channels_do_not_overflow_in_the_product():
    ch = np.full((3, 1, 1), 70000, dtype=np.int32)  # 70000**2 overflows int32
    img, bad = pixel_g2_image(ch, "g2-per-pixel")
    assert bad == 0 and img[0, 0] == pytest.approx(1 / 70000)


@pytest.mark.parametrize(
    "channels",
    [
        np.float64(1.0),
        np.ones(3),
        np.ones((2, 2, 2)),
        np.ones((3, 2)),
        np.ones((3, 2, 2), dtype=complex),
        np.full((3, 2, 2), "a"),
    ],
    ids=["scalar", "1d", "two_channels", "2d", "complex", "text"],
)
def test_input_that_is_not_three_real_channels_is_rejected(channels):
    with pytest.raises(ValueError):
        pixel_g2_image(channels, "G2")


def test_unknown_target_is_rejected():
    with pytest.raises(ValueError):
        pixel_g2_image(np.ones((3, 2, 2)), "g2")


@pytest.mark.parametrize(
    ("img", "levels"),
    [
        (np.full((2, 2), np.nan), (0.0, 1.0)),
        (np.full((2, 2), 4.0), (2.0, 6.0)),
        (np.full((2, 2), -4.0), (-6.0, -2.0)),
        (np.zeros((2, 2)), (-0.5, 0.5)),
    ],
    ids=["no_finite", "constant", "negative_constant", "zero"],
)
def test_levels_for_degenerate_images(img, levels):
    assert pixel_image_levels(img) == levels


def test_levels_are_the_1_99_percentiles_of_finite_values():
    img = np.append(np.arange(101.0), [np.nan, np.inf]).reshape(1, 103)
    assert pixel_image_levels(img) == (1.0, 99.0)
