"""Beam-centre actions: one swing-aware commit path."""

import numpy as np
import pytest

from xpcsviewer.simplemask.calibration import max_intensity_pixel
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

from ._centre_fixtures import SHAPE, make_kernel, ring_kernel


def test_display_round_trip_with_swing():
    kernel = make_kernel()
    x, y = kernel.display_center()
    assert x == pytest.approx(100.0 + 11.6, abs=0.1)  # the swing really shifts it
    assert kernel.display_to_metadata(x, y) == pytest.approx((100.0, 80.0), abs=1e-9)


def test_set_display_center_commits_and_invalidates():
    kernel = make_kernel()
    kernel.compute_partition(dq_num=2, sq_num=10, dp_num=2, sp_num=12)
    assert kernel.new_partition is not None
    kernel.set_display_center(150.0, 90.0)
    assert kernel.display_center() == pytest.approx((150.0, 90.0))
    assert kernel.new_partition is None
    row, col = np.unravel_index(np.argmin(kernel.qmap["q"]), SHAPE)
    assert (col, row) == (150, 90)  # the Q-map moved with it


@pytest.mark.parametrize(
    "act", [lambda k: k.set_display_center(1, 1), lambda k: k.swap_center()]
)
def test_centre_actions_refused_while_pending(act):
    kernel = make_kernel()
    kernel.set_geometry_pending(True)
    with pytest.raises(ValueError, match="Q-map"):
        act(kernel)
    assert (kernel.metadata["bcx"], kernel.metadata["bcy"]) == (100.0, 80.0)


def test_centre_action_refused_without_qmap():
    with pytest.raises(ValueError):
        SimpleMaskKernel().set_display_center(1, 1)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_set_display_center_rejects_nonfinite(bad):
    kernel = make_kernel()
    with pytest.raises(ValueError, match="finite"):
        kernel.set_display_center(bad, 5.0)
    assert kernel.metadata["bcx"] == 100.0


def test_swap_center_swaps_metadata_values_and_moves_qmap():
    kernel = make_kernel()
    kernel.swap_center()
    assert (kernel.metadata["bcx"], kernel.metadata["bcy"]) == (80.0, 100.0)
    row, col = np.unravel_index(np.argmin(kernel.qmap["q"]), SHAPE)
    assert (col, row) == pytest.approx(kernel.display_center(), abs=0.5)


def test_set_display_center_records_user_and_clears_centre_only():
    kernel = make_kernel(drop=("bcx", "bcy", "energy"))
    assert {"bcx", "bcy", "energy"} <= kernel.assumed_geometry()
    kernel.set_display_center(150.0, 90.0)
    assert kernel.assumed_geometry() == {"energy"}
    assert kernel.geometry_source() == {
        "bcx": "user",
        "bcy": "user",
        "det_dist": "file",
        "pix_dim": "file",
        "energy": "assumed",
    }


def test_set_display_center_records_fit_source():
    kernel = make_kernel()
    kernel.set_display_center(150.0, 90.0, source="fit")
    assert kernel.geometry_source()["bcx"] == kernel.geometry_source()["bcy"] == "fit"


@pytest.mark.parametrize("source", ["assumed", "file", "bogus"])
def test_set_display_center_refuses_other_sources(source):
    kernel = make_kernel(drop=("bcx", "bcy"))
    before = (dict(kernel.metadata), kernel.geometry_source())
    with pytest.raises(ValueError, match="source"):
        kernel.set_display_center(150.0, 90.0, source=source)
    assert (dict(kernel.metadata), kernel.geometry_source()) == before


def test_swung_centre_refused_while_distance_assumed():
    kernel = make_kernel(drop=("det_dist",))
    before = dict(kernel.metadata)
    with pytest.raises(ValueError, match="det_dist"):
        kernel.set_display_center(150.0, 90.0)
    assert kernel.metadata == before


def test_unswung_centre_accepted_while_distance_assumed():
    kernel = make_kernel(drop=("det_dist",), swing_angle_horizontal=0.0)
    kernel.set_display_center(150.0, 90.0)
    assert kernel.get_center() == (150.0, 90.0)
    assert "det_dist" in kernel.assumed_geometry()


def test_swap_refused_while_centre_assumed():
    kernel = make_kernel(drop=("bcx", "bcy"))
    before = (dict(kernel.metadata), kernel.geometry_source())
    with pytest.raises(ValueError, match="bcx"):
        kernel.swap_center()
    assert (dict(kernel.metadata), kernel.geometry_source()) == before
    assert {"bcx", "bcy"} <= kernel.assumed_geometry()


def test_swap_of_a_file_centre_records_user():
    kernel = make_kernel()
    kernel.swap_center()
    assert kernel.geometry_source() == {
        "bcx": "user",
        "bcy": "user",
        "det_dist": "file",
        "pix_dim": "file",
        "energy": "file",
    }


def test_ring_fit_center_does_not_commit():
    kernel = ring_kernel(drop=("bcx", "bcy"))
    before = dict(kernel.metadata)
    x, y, _ = kernel.ring_fit_center()
    assert (x, y) == pytest.approx((126.0, 94.0), abs=1.0)
    assert kernel.metadata == before and {"bcx", "bcy"} <= kernel.assumed_geometry()
    assert (
        kernel.geometry_source()["bcx"] == kernel.geometry_source()["bcy"] == "assumed"
    )


def test_find_beam_center_records_fit_and_returns_stored_centre():
    kernel = ring_kernel(drop=("bcx", "bcy"))
    cx, cy, _ = kernel.find_beam_center()
    assert (cx, cy) == kernel.get_center()  # baseline contract
    assert kernel.display_center() == pytest.approx((126.0, 94.0), abs=1.0)
    assert not {"bcx", "bcy"} & kernel.assumed_geometry()  # new: the commit clears them
    assert kernel.geometry_source()["bcx"] == kernel.geometry_source()["bcy"] == "fit"


def test_max_ignores_single_hot_pixel():
    img = np.ones((21, 21))
    img[5:8, 12:15] = 50
    img[0, 0] = 1e6  # isolated hot pixel
    assert max_intensity_pixel(img, np.ones_like(img, bool)) == (13, 6)


def test_max_respects_mask():
    img = np.ones((21, 21))
    img[5:8, 12:15] = 50
    img[14:17, 3:6] = 20
    mask = np.ones(img.shape, bool)
    mask[4:9, 11:16] = False  # hides the brighter patch
    assert max_intensity_pixel(img, mask) == (4, 15)


def test_max_nonfinite_ignored():
    img = np.ones((21, 21))
    img[5:8, 12:15] = 50
    img[10, 10] = np.inf
    img[11, 11] = np.nan
    assert max_intensity_pixel(img, np.ones(img.shape, bool)) == (13, 6)


@pytest.mark.parametrize(
    "img, keep",
    [
        (np.ones((9, 9)), False),
        (np.zeros((9, 9)), True),
        (-np.ones((9, 9)), True),
        (np.full((9, 9), np.nan), True),
    ],
)
def test_max_without_eligible_pixel_raises(img, keep):
    with pytest.raises(ValueError, match="no positive unmasked pixel"):
        max_intensity_pixel(img, np.full(img.shape, keep))


def test_max_never_returns_a_masked_hole_in_a_bright_patch():
    # The median filter fills the one-pixel hole, and the smoothed peak of the
    # symmetric patch is the hole: a plain argmax (upstream) returns (8, 8).
    img = np.ones((21, 21))
    img[5:12, 5:12] = 50
    mask = np.ones(img.shape, bool)
    mask[8, 8] = False
    col, row = max_intensity_pixel(img, mask)
    assert mask[row, col] and abs(col - 8) + abs(row - 8) == 1


def test_location_text_includes_phi_and_q():
    text = make_kernel().location_text(100, 80)
    assert all(token in text for token in ("x", "y", "phi", "TTH", "q", "I"))


def test_location_text_none_outside_image():
    assert make_kernel().location_text(-1, 0) is None
    assert make_kernel().location_text(0, SHAPE[0]) is None


def test_location_text_names_the_column_as_x_and_the_row_as_y():
    image = np.arange(np.prod(SHAPE), dtype=float).reshape(SHAPE)
    kernel = make_kernel(image=image)
    text = kernel.location_text(100, 80)
    assert text.startswith("x=100, y=80, ")
    assert f"q={kernel.qmap['q'][80, 100]:.4f} " in text
    assert text.endswith(f"I={image[80, 100]:.1f}")
