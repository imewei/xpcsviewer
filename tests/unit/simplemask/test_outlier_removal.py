"""Outlier removal: hand-computed values for the pySimpleMask 56245b4 formulas."""

import numpy as np
import pytest

from xpcsviewer.simplemask.area_mask import MaskList
from xpcsviewer.simplemask.outlier_removal import (
    OutlierReport,
    box_outliers,
    ring_outliers,
)


def _bg(shape):  # 10, 11, 12 repeating: median 11, MAD 1
    return 10.0 + (np.arange(int(np.prod(shape))) % 3).reshape(shape)


def _ck(shape):  # checkerboard 10/12: every tile has median 11 and MAD 1
    r, c = np.indices(shape)
    return 10.0 + 2.0 * ((r + c) % 2)


ONE = np.array([1.0])


@pytest.fixture
def kernel_hot():  # 8x8, centre between pixels, one hot pixel at (3, 3)
    from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

    img = _bg((8, 8))
    img[3, 3] = 1000.0
    k = SimpleMaskKernel()
    k.read_data(
        img,
        {
            "bcx": 3.5,
            "bcy": 3.5,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        },
    )
    return k


def test_mad_flags_single_hot_pixel_in_ring():
    img = _bg((9, 9))
    img[4, 7] = 100
    rep = ring_outliers(ONE, np.ones((9, 9), int), img, "mad", 3.0)
    assert rep.zero_loc.tolist() == [[4], [7]]
    assert rep.examined == 1
    assert rep.degenerate == 0


def test_constant_region_flags_nothing_and_is_reported():
    rep = ring_outliers(ONE, np.ones((3, 3), int), np.full((3, 3), 5.0), "mad", 3.0)
    assert rep.flagged == 0
    assert rep.examined == 1
    assert rep.degenerate == 1


def test_nonconstant_zero_mad_region_flags_nothing_and_is_reported():
    img = np.array([[1.0, 1.0], [1.0, 100.0]])  # median 1, MAD 0 (upstream's eps rule)
    rep = ring_outliers(ONE, np.ones((2, 2), int), img, "mad", 3.0)
    assert rep.flagged == 0
    assert rep.examined == 1
    assert rep.degenerate == 1
    assert rep.curve[3, 0] == 100.0  # the maximum is still plotted


def test_nonfinite_pixels_are_excluded_not_flagged():
    img = _bg((9, 9))
    img[0, 0] = np.nan
    img[0, 1] = np.inf
    img[4, 7] = 100
    rep = ring_outliers(ONE, np.ones((9, 9), int), img, "mad", 3.0)
    assert rep.zero_loc.tolist() == [[4], [7]]
    assert rep.examined == 1


def test_no_eligible_pixel_gives_an_empty_report():
    rep = ring_outliers(ONE, np.ones((3, 3), int), np.full((3, 3), np.nan), "mad", 3.0)
    assert rep.curve.shape == (5, 0)
    assert rep.zero_loc.shape == (2, 0)
    assert rep.zero_loc.dtype.kind == "i"
    assert rep.examined == 0
    assert rep.degenerate == 0


def test_box_with_nan_and_inf_flags_only_the_hot_pixel():
    img = _ck((4, 4))
    img[0, 0] = np.nan
    img[0, 1] = np.inf
    img[2, 2] = 1000
    rep = box_outliers(img, np.ones((4, 4), bool), 4, "mad", 3.0)
    assert rep.zero_loc.tolist() == [[2], [2]]
    assert rep.examined == 1


def test_edge_remainder_is_examined():
    img = _ck((6, 6))
    img[5, 5] = 1000  # 6 % 4 != 0: the corner tile is 2x2
    rep = box_outliers(img, np.ones((6, 6), bool), 4, "mad", 3.0)
    assert rep.zero_loc.T.tolist() == [[5, 5]]
    assert rep.examined == 4


def test_region_limits_boxes():
    img = _ck((8, 8))
    img[2, 2] = 500
    img[7, 7] = 500
    region = np.zeros((8, 8), bool)
    region[1:5, 1:5] = True
    rep = box_outliers(img, np.ones((8, 8), bool), 4, "mad", 3.0, region=region)
    assert rep.zero_loc.T.tolist() == [[2, 2]]
    assert rep.examined == 1
    whole = box_outliers(img, np.ones((8, 8), bool), 4, "mad", 3.0)
    assert sorted(whole.zero_loc.T.tolist()) == [[2, 2], [7, 7]]


def test_two_sided_flags_dead_pixel_in_ring_and_box():
    img = _bg((9, 9))
    img[4, 4] = 0.0
    rep = ring_outliers(ONE, np.ones((9, 9), int), img, "mad", 3.0)
    assert rep.zero_loc.tolist() == [[4], [4]]
    img = _ck((8, 8))
    img[4, 4] = 0.5  # boxes need > 0, so a dead pixel is a low positive value
    rep = box_outliers(img, np.ones((8, 8), bool), 8, "mad", 3.0)
    assert rep.zero_loc.tolist() == [[4], [4]]


def test_percentile_hand_computed():
    # one ring of [1]*18 + [2]*18 + [3]*18 + [40]: the 5-95% clip keeps 1..3
    # -> mean 2, std sqrt(2/3)
    img = np.array([1.0] * 18 + [2.0] * 18 + [3.0] * 18 + [40.0]).reshape(5, 11)
    rep = ring_outliers(ONE, np.ones((5, 11), int), img, "percentile", 3.0)
    assert rep.zero_loc.tolist() == [[4], [10]]  # only the 40 pixel: |x - 2| >= 2.449
    np.testing.assert_allclose(
        rep.curve[:, 0], [1.0, 2.0, 2 + 3 * np.sqrt(2 / 3), 40.0, 148 / 55]
    )


def test_percentile_clip_without_a_value_is_reported_not_flagged():
    # two values [1, 100]: the 5-95% bounds (1.05, 99.05) keep neither
    rep = ring_outliers(
        ONE, np.ones((1, 2), int), np.array([[1.0, 100.0]]), "percentile", 3.0
    )
    assert rep.flagged == 0
    assert rep.examined == 1
    assert rep.degenerate == 1


def test_reference_at_or_below_zero_drops_the_curve_column_but_flags_the_pixel():
    img = -_bg((9, 9))  # median -11
    img[4, 7] = 100.0
    rep = ring_outliers(ONE, np.ones((9, 9), int), img, "mad", 3.0)
    assert rep.curve.shape == (5, 0)
    assert rep.zero_loc.tolist() == [[4], [7]]
    assert rep.examined == 1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "std"}, "method"),
        ({"cutoff": 0.0}, "cutoff"),
        ({"cutoff": float("nan")}, "cutoff"),
        ({"percentile": (95, 5)}, "percentile"),
    ],
)
def test_invalid_parameters_are_refused(kwargs, match):
    args = {"method": "mad", "cutoff": 3.0, **kwargs}
    with pytest.raises(ValueError, match=match):
        ring_outliers(ONE, np.ones((3, 3), int), _bg((3, 3)), **args)


def test_label_without_a_q_value_is_refused():
    with pytest.raises(ValueError, match="label"):
        ring_outliers(ONE, np.full((3, 3), 2), _bg((3, 3)), "mad", 3.0)


def test_invalid_box_inputs_are_refused():
    ok = np.ones((4, 4), bool)
    with pytest.raises(ValueError, match="box_size"):
        box_outliers(_ck((4, 4)), ok, 0, "mad", 3.0)
    with pytest.raises(ValueError, match="region"):
        box_outliers(_ck((4, 4)), ok, 2, "mad", 3.0, region=np.zeros((4, 4), bool))
    with pytest.raises(ValueError, match="shape"):
        box_outliers(_ck((4, 4)), np.ones((3, 3), bool), 2, "mad", 3.0)


def test_too_many_boxes_are_refused_not_clamped():
    ok = np.ones((600, 600), bool)
    with pytest.raises(ValueError, match="360000 boxes.*at most 250000"):
        box_outliers(np.full((600, 600), 5.0), ok, 1, "mad", 3.0)
    # the limit counts the region's grid, not the image's
    region = np.zeros((600, 600), bool)
    region[:100, :100] = True
    assert box_outliers(np.full((600, 600), 5.0), ok, 1, "mad", 3.0, region=region)


def test_find_outliers_refuses_more_rings_than_the_limit(kernel_hot):
    with pytest.raises(ValueError, match="at most 10000 rings"):
        kernel_hot.find_outliers("rings", num=10_001, method="mad", cutoff=3.0)


def test_find_outliers_rings_through_the_kernel(kernel_hot):
    rep = kernel_hot.find_outliers("rings", num=1, method="mad", cutoff=3.0)
    assert rep.zero_loc.tolist() == [[3], [3]]
    worker = kernel_hot.mask_kernel.workers["mask_outlier"]
    assert worker.zero_loc.tolist() == [[3], [3]]


def test_find_outliers_boxes_through_the_kernel(kernel_hot):
    rep = kernel_hot.find_outliers("boxes", num=8, method="mad", cutoff=3.0)
    assert rep.zero_loc.tolist() == [[3], [3]]


def test_find_outliers_refused_while_geometry_pending(kernel4):
    kernel4.set_geometry_pending(True)
    with pytest.raises(ValueError, match="geometry"):
        kernel4.find_outliers("rings", num=3, method="mad", cutoff=3.0)


def test_find_outliers_without_an_eligible_pixel_is_refused():
    from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

    k = SimpleMaskKernel()
    k.read_data(
        np.full((8, 8), np.nan),
        {
            "bcx": 3.5,
            "bcy": 3.5,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        },
    )
    with pytest.raises(ValueError, match="no eligible pixel"):
        k.find_outliers("rings", num=3, method="mad", cutoff=3.0)
    with pytest.raises(ValueError, match="no eligible pixel"):
        k.find_outliers("boxes", num=4, method="mad", cutoff=3.0)


def test_empty_outlier_result_applies_nothing(kernel4):
    # A flat image flags nothing; the empty (2, 0) result must be a valid layer.
    kernel4.detector_image = np.full((4, 4), 5.0)
    rep = kernel4.find_outliers("rings", num=1, method="mad", cutoff=3.0)
    assert rep.flagged == 0
    worker = kernel4.mask_kernel.workers["mask_outlier"]
    assert worker.zero_loc.shape == (2, 0)
    assert worker.get_mask().all()


def test_masklist_stores_a_validated_integer_copy_for_empty_input():
    worker = MaskList((4, 4))
    empty = np.empty((2, 0), dtype=float)  # slipped through the `loc.size and` check
    worker.evaluate(zero_loc=empty)
    assert worker.zero_loc.shape == (2, 0)
    assert worker.zero_loc.dtype.kind == "i"
    assert worker.zero_loc is not empty
    assert worker.get_mask().all()  # a float index array would raise IndexError here


def test_masklist_stores_a_copy_not_the_callers_array():
    worker = MaskList((4, 4))
    given = np.array([[1], [2]])
    worker.evaluate(zero_loc=given)
    given[0, 0] = 3
    assert worker.zero_loc.tolist() == [[1], [2]]


def test_masklist_still_refuses_float_indices_when_not_empty():
    with pytest.raises(ValueError, match="integer"):
        MaskList((4, 4)).evaluate(zero_loc=np.array([[1.0], [2.0]]))


def _two_float32_tiles():
    image = np.empty((32, 64), np.float32)
    image[:, :32] = np.float32(0.1)
    image[:, 32:] = np.float32(1.0)
    return image


@pytest.mark.parametrize("method", ["percentile", "mad"])
def test_constant_float32_tiles_are_degenerate_and_flag_nothing(method):
    image = _two_float32_tiles()
    labels = np.where(np.arange(64) < 32, 1, 2) * np.ones((32, 1), int)
    rings = ring_outliers(np.array([1.0, 2.0]), labels, image, method, 1.0)
    boxes = box_outliers(image, np.ones(image.shape, bool), 32, method, 1.0)
    for report in (rings, boxes):
        assert (report.examined, report.degenerate, report.flagged) == (2, 2, 0)


def test_float32_and_float64_images_give_the_same_flags():
    image = _bg((9, 9))
    image[4, 7] = 100.0
    labels = np.ones((9, 9), int)
    for method in ("percentile", "mad"):
        wide = ring_outliers(ONE, labels, image, method, 3.0)
        narrow = ring_outliers(ONE, labels, image.astype(np.float32), method, 3.0)
        assert wide.zero_loc.tolist() == narrow.zero_loc.tolist() == [[4], [7]]
        assert wide.degenerate == narrow.degenerate == 0


def test_report_arrays_are_read_only():
    rep = ring_outliers(ONE, np.ones((9, 9), int), _bg((9, 9)), "mad", 3.0)
    for arr in (rep.curve, rep.zero_loc):
        assert not arr.flags.writeable
    rep = box_outliers(_ck((4, 4)), np.ones((4, 4), bool), 2, "mad", 3.0)
    for arr in (rep.curve, rep.zero_loc):
        assert not arr.flags.writeable


@pytest.mark.parametrize(
    ("curve", "zero_loc", "examined", "degenerate"),
    [
        (np.empty((4, 0)), np.empty((2, 0), int), 0, 0),
        (np.empty((5, 0)), np.empty((3, 0), int), 0, 0),
        (np.empty((5, 0)), np.empty((2, 0), int), 1, 2),
    ],
)
def test_report_validates_its_shapes(curve, zero_loc, examined, degenerate):
    with pytest.raises(ValueError):
        OutlierReport(curve, zero_loc, examined, degenerate)


def test_box_masked_pixels_are_not_eligible():
    mask = np.ones((4, 4), bool)
    mask[1, 1] = False
    img = _ck((4, 4))
    img[1, 1] = 1000.0  # hot, but already excluded
    rep = box_outliers(img, mask, 4, "mad", 3.0)
    assert rep.flagged == 0 and rep.examined == 1
    unmasked = img.copy()
    unmasked[1, 1] = np.nan  # not eligible either: same statistics
    same = box_outliers(unmasked, np.ones((4, 4), bool), 4, "mad", 3.0)
    np.testing.assert_array_equal(rep.curve, same.curve)


def test_box_wholly_masked_is_not_examined():
    mask = np.ones((4, 4), bool)
    mask[:2, :2] = False
    rep = box_outliers(_ck((4, 4)), mask, 2, "mad", 3.0)
    assert rep.examined == 3


def test_ring_labels_map_to_q_and_label_zero_is_ignored():
    labels = np.zeros((6, 6), int)
    labels[:2], labels[2:4], labels[4] = 1, 2, 3  # row 5 stays outside every ring
    img = _bg((6, 6))
    img[2, 1] = 1000.0  # in ring 2
    img[5, 2] = 1000.0  # label 0
    rep = ring_outliers(np.array([1.0, 2.0, 3.0]), labels, img, "mad", 3.0)
    assert rep.zero_loc.tolist() == [[2], [1]]
    assert rep.examined == 3
    assert rep.curve[0].tolist() == [1.0, 2.0, 3.0]  # q of rings 1, 2, 3
    assert rep.curve[3].tolist() == [12.0, 1000.0, 12.0]  # no label-0 value


def _exclude(kernel, *pixels):
    zero_loc = np.array(pixels).T
    kernel.preview_layer("mask_list", zero_loc=zero_loc)
    kernel.apply_layer("mask_list")


@pytest.mark.parametrize("kind", ["rings", "boxes"])
def test_find_outliers_skips_applied_exclusions(kernel_hot, kind):
    kernel_hot.detector_image[6, 1] = 1000.0  # a second hot pixel
    _exclude(kernel_hot, (3, 3))
    num = 1 if kind == "rings" else 8
    rep = kernel_hot.find_outliers(kind, num=num, method="mad", cutoff=3.0)
    assert rep.zero_loc.tolist() == [[6], [1]]  # not (3, 3)
    _exclude(kernel_hot, (6, 1))
    rep = kernel_hot.find_outliers(kind, num=num, method="mad", cutoff=3.0)
    assert rep.flagged == 0 and rep.curve[3, 0] < 100  # no excluded value left


def test_find_outliers_region_limits_the_boxes(kernel_hot):
    kernel_hot.detector_image[6, 6] = 1000.0
    region = np.zeros((8, 8), bool)
    region[:4, :4] = True
    inside = kernel_hot.find_outliers(
        "boxes", num=4, method="mad", cutoff=3.0, region=region
    )
    assert inside.zero_loc.tolist() == [[3], [3]]
    region = np.zeros((8, 8), bool)
    region[4:, 4:] = True
    outside = kernel_hot.find_outliers(
        "boxes", num=4, method="mad", cutoff=3.0, region=region
    )
    assert outside.zero_loc.tolist() == [[6], [6]]


@pytest.mark.parametrize(
    ("kind", "num", "message"),
    [("lines", 4, "kind"), ("rings", 0, "positive integer"), ("boxes", 1.5, "integer")],
)
def test_find_outliers_refuses_bad_kind_and_num(kernel_hot, kind, num, message):
    with pytest.raises(ValueError, match=message):
        kernel_hot.find_outliers(kind, num=num, method="mad", cutoff=3.0)
