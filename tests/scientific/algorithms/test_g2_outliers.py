"""Scientific checks for G2 outlier detection (ported from upstream g2_utils)."""

import warnings

import numpy as np
import pytest

from xpcsviewer.module.g2_outliers import (
    OUTLIER_METHODS,
    OUTLIER_TARGETS,
    OutlierSettings,
    average_by_qindex,
    find_g2_pixel_outliers,
    find_g2_smooth_bkg_outliers,
    fit_scattering_scale,
    pixel_bin_bounds,
    scale_from_mean_intensity,
)

pytestmark = pytest.mark.scientific


# --- find_g2_pixel_outliers -------------------------------------------------


def test_find_outliers_skips_gap_in_bin_numbering():
    """Bin ids need not be contiguous; an id with zero pixels must not crash."""
    sqmap_1d = np.array([1, 1, 3, 3], dtype=np.uint16)  # id 2 has no pixels
    g2_pixel = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    bad = find_g2_pixel_outliers(sqmap_1d, g2_pixel, threshold=3.0)
    assert bad.shape == (2, 4)
    assert not bad.any()


def test_find_outliers_all_photon_starved_at_one_delay_not_flagged():
    """A bin that is all-zero at one delay only: the zeros must not be flagged."""
    sqmap_1d = np.array([1, 1, 1, 1], dtype=np.uint16)
    g2_pixel = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],  # delay 0: fully photon-starved in this bin
            [1.0, 1.0, 1.0, 10.0],  # delay 1: pixel 3 is a real outlier
        ]
    )
    bad = find_g2_pixel_outliers(sqmap_1d, g2_pixel, threshold=3.0)
    assert not bad[0].any()
    assert bad[1, 3] and not bad[1, :3].any()


def test_find_outliers_threshold_boundary_is_exclusive():
    """hi = median(1) + 3*MAD(0 -> clamped 1) = 4; exactly hi is not flagged."""
    sqmap_1d = np.array([1] * 7 + [1], dtype=np.uint16)
    g2_pixel = np.array([[1.0] * 7 + [4.0]])
    assert not find_g2_pixel_outliers(sqmap_1d, g2_pixel, threshold=3.0).any()

    g2_pixel_above = np.array([[1.0] * 7 + [4.0 + 1e-9]])
    bad_above = find_g2_pixel_outliers(sqmap_1d, g2_pixel_above, threshold=3.0)
    assert bad_above[0, 7]


def test_find_outliers_standard_deviation_method():
    sqmap_1d = np.array([1, 1, 1, 1, 1], dtype=np.uint16)
    g2_pixel = np.array([[1.0, 1.0, 1.0, 1.0, 10.0]])
    bad = find_g2_pixel_outliers(
        sqmap_1d, g2_pixel, threshold=1.0, method="StandardDeviation"
    )
    assert bad[0, 4]
    assert not bad[0, :4].any()


def _find_g2_pixel_outliers_reference(
    sqmap, g2_pixel, threshold=3.0, method="MeanAbsoluteDeviation", min_tag_count=0
):
    """Per-bin ``sqmap == idx`` loop used as independent ground truth."""
    n_sq = int(np.max(sqmap))
    bad = np.zeros_like(g2_pixel, dtype=bool)

    for idx in range(1, n_sq + 1):
        roi = sqmap == idx
        if not roi.any():
            continue

        g2_roi = g2_pixel[:, roi]
        g2_roi_nan = np.where(g2_roi == 0, np.nan, g2_roi)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            if method == "StandardDeviation":
                center = np.nanmean(g2_roi_nan, axis=1, keepdims=True)
                spread = np.nanstd(g2_roi_nan, axis=1, keepdims=True)
            else:
                center = np.nanmedian(g2_roi_nan, axis=1, keepdims=True)
                spread = np.nanmedian(
                    np.abs(g2_roi_nan - center), axis=1, keepdims=True
                )

        center = np.nan_to_num(center, nan=0.0)
        spread = np.nan_to_num(spread, nan=1.0)
        spread[spread == 0] = 1.0
        hi = center + threshold * spread

        bad[:, roi] = (g2_roi > hi) & (g2_roi != 0)

    if min_tag_count > 0:
        bad[:] = bad.sum(axis=0) >= min_tag_count
    return bad


def test_find_outliers_matches_reference_on_random_data():
    """Presort+slice grouping must match the per-bin loop bit-for-bit."""
    rng = np.random.default_rng(12345)
    n_pixels = 4000
    n_delays = 6
    # gappy bin ids: only odd ids 1..199 are used, others are gaps
    sqmap_1d = rng.choice(np.arange(1, 200, 2, dtype=np.uint16), size=n_pixels)
    g2_pixel = rng.exponential(scale=1.0, size=(n_delays, n_pixels))
    zero_mask = rng.random((n_delays, n_pixels)) < 0.05
    g2_pixel[zero_mask] = 0.0

    for min_tag_count in (0, 1):
        for method in ("MeanAbsoluteDeviation", "StandardDeviation"):
            expected = _find_g2_pixel_outliers_reference(
                sqmap_1d,
                g2_pixel,
                threshold=3.0,
                method=method,
                min_tag_count=min_tag_count,
            )
            actual = find_g2_pixel_outliers(
                sqmap_1d,
                g2_pixel,
                threshold=3.0,
                method=method,
                min_tag_count=min_tag_count,
            )
            np.testing.assert_array_equal(actual, expected)


def test_outlier_rejection_has_no_lower_bound():
    """Only `> center + threshold*spread` rejects; small values never do."""
    sqmap_1d = np.ones(8, dtype=np.uint16)
    values = np.array([[1.0, 1.1, 0.9, 1.0, 1.1, 0.9, 1.0, 1e-6]])
    assert not find_g2_pixel_outliers(sqmap_1d, values, threshold=3.0).any()


def _three_delay_values():
    """One bin, 3 delays, 8 pixels; pixel 6 persistent, pixel 7 transient."""
    base = [1.0, 1.1, 0.9, 1.0, 1.1, 0.9]
    values = np.array([[*base, 100.0, 1.0], [*base, 100.0, 100.0], [*base, 100.0, 1.0]])
    return np.ones(8, dtype=np.uint16), values


def test_min_tag_count_zero_keeps_per_delay_flags():
    sqmap_1d, values = _three_delay_values()
    bad = find_g2_pixel_outliers(sqmap_1d, values, threshold=3.0)
    assert bad[:, 6].tolist() == [True, True, True]
    assert bad[:, 7].tolist() == [False, True, False]


def test_min_tag_count_drops_transient_flags_and_spreads_persistent_ones():
    sqmap_1d, values = _three_delay_values()
    bad = find_g2_pixel_outliers(sqmap_1d, values, threshold=3.0, min_tag_count=2)
    assert bad[:, 6].all()  # 3 tags >= 2 -> rejected at every delay
    assert not bad[:, 7].any()  # 1 tag < 2 -> not rejected at all
    assert not bad[:, :6].any()


@pytest.mark.parametrize("method", ["G2-smooth-bkg", "bogus", "standarddeviation"])
def test_find_pixel_outliers_rejects_a_non_pixel_method(method):
    sqmap_1d, values = _three_delay_values()
    with pytest.raises(ValueError, match="method"):
        find_g2_pixel_outliers(sqmap_1d, values, method=method)


@pytest.mark.parametrize("method", ["G2-smooth-bkg", "standarddeviation"])
def test_non_pixel_method_is_rejected_by_the_bounds_and_with_no_bin(method):
    values = np.ones((1, 4))
    with pytest.raises(ValueError, match="method must be one of"):
        pixel_bin_bounds(values, 3.0, method)
    with pytest.raises(ValueError, match="method must be one of"):
        find_g2_pixel_outliers(np.zeros(4, dtype=int), values, method=method)


def test_min_tag_count_above_delay_count_rejects_nothing():
    sqmap_1d, values = _three_delay_values()
    assert not find_g2_pixel_outliers(
        sqmap_1d, values, threshold=3.0, min_tag_count=4
    ).any()


def test_all_zero_bin_at_a_delay_is_not_flagged_and_emits_no_warning():
    sqmap_1d = np.ones(4, dtype=np.uint16)
    values = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [2.0, 2, 2, 2]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bad = find_g2_pixel_outliers(sqmap_1d, values, threshold=3.0)
    assert not bad[0].any()


def test_zero_never_flagged_in_mixed_sign_bin():
    """hi = -2 + 0 * 1 < 0, so upstream's `values > hi` would flag the zero."""
    sqmap_1d = np.ones(3, dtype=np.uint16)
    values = np.array([[-2.0, -2.0, 0.0]])
    bad = find_g2_pixel_outliers(
        sqmap_1d, values, threshold=0.0, method="MeanAbsoluteDeviation"
    )
    assert not bad[0, 2]


def test_persistence_can_reject_a_zero_valued_observation():
    """Zeros never generate initial tags, but persistence flags the pixel at every delay.

    Delay 0: nonzero values 1, 1 -> median 1, MAD 0 -> spread 1, hi = 4; the zero is
    skipped. Delay 1: 1, 1, 8 -> hi = 4, so only the last pixel is tagged.
    """
    sqmap_1d = np.ones(3, dtype=np.uint16)
    values = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 8.0]])
    initial = find_g2_pixel_outliers(sqmap_1d, values, threshold=3.0)
    np.testing.assert_array_equal(initial[:, 2], [False, True])
    persistent = find_g2_pixel_outliers(
        sqmap_1d, values, threshold=3.0, min_tag_count=1
    )
    np.testing.assert_array_equal(persistent[:, 2], [True, True])
    assert not persistent[:, :2].any()


def test_pure_detector_accepts_huge_sparse_ids():
    sparse = np.array([1, 1, 1, 1, 2**63 + 1, 2**63 + 1, 2**63 + 1, 2**63 + 1])
    sparse = sparse.astype(np.uint64)
    dense = np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.uint16)
    values = np.array([[1.0, 1.0, 1.0, 10.0, 5.0, 5.0, 50.0, 5.0]])
    expected = find_g2_pixel_outliers(dense, values)
    assert expected[0, 3] and expected[0, 6]
    np.testing.assert_array_equal(find_g2_pixel_outliers(sparse, values), expected)


# --- OutlierSettings --------------------------------------------------------


def test_outlier_settings_defaults():
    s = OutlierSettings()
    assert (s.method, s.threshold, s.target, s.min_tag_count) == (
        "MeanAbsoluteDeviation",
        3.0,
        "g2-per-pixel",
        0,
    )
    assert s.method in OUTLIER_METHODS and s.target in OUTLIER_TARGETS


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "bogus"},
        {"target": "x"},
        {"threshold": -1},
        {"threshold": float("nan")},
        {"threshold": True},
        {"min_tag_count": -1},
        {"min_tag_count": 1.5},
        {"min_tag_count": True},
        {"threshold": 10**400},
        {"min_tag_count": int(np.iinfo(np.int32).max) + 1},
        {"min_tag_count": 2**64},
    ],
)
def test_outlier_settings_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        OutlierSettings(**kwargs)


def test_outlier_settings_accepts_int32_max_tag_count():
    assert OutlierSettings(min_tag_count=int(np.iinfo(np.int32).max)).min_tag_count


def test_average_by_qindex_rejects_1d_array():
    with pytest.raises(ValueError, match="2D"):
        average_by_qindex(np.array([1, 1, 2]), np.array([1.0, 2.0, 3.0]))


def test_summary_omits_target_for_smooth_bkg():
    assert (
        OutlierSettings().summary()
        == "MeanAbsoluteDeviation, threshold 3, target g2-per-pixel, min tag 0"
    )
    s = OutlierSettings(method="G2-smooth-bkg", threshold=2.5, min_tag_count=2)
    assert s.summary() == "G2-smooth-bkg, threshold 2.5, min tag 2"


@pytest.mark.parametrize("threshold", [12345.67, 999999.99, 0.01])
def test_summary_threshold_keeps_every_spinbox_digit(threshold):
    assert f"threshold {threshold}," in OutlierSettings(threshold=threshold).summary()


# --- smooth-background scale and detector -----------------------------------


def make_smooth_bkg_data(scale=5.0):
    """(3 delays, 3 ch, 4x4) G2 where IP/IF track scale*scattering_1d per sq bin."""
    n_delays = 3
    sqmap = np.zeros((4, 4), dtype=np.uint16)
    sqmap[:2, :] = 1
    sqmap[2:, :] = 2
    scattering_1d = np.array([10.0, 20.0])
    IP = np.zeros((n_delays, 4, 4))
    IF = np.zeros((n_delays, 4, 4))
    for idx, sq_val in enumerate(scattering_1d, start=1):
        mask = sqmap == idx
        IP[:, mask] = scale * sq_val
        IF[:, mask] = scale * sq_val
    g2 = np.ones((n_delays, 4, 4))
    g2[0, 0, 0] = 100.0
    G2 = np.stack([g2 * IP * IF, IP, IF], axis=1)
    return G2, sqmap, scattering_1d


def test_fit_scattering_scale_recovers_known_scale():
    G2, sqmap, scattering_1d = make_smooth_bkg_data(scale=5.0)
    scale = fit_scattering_scale(G2, sqmap.ravel(), scattering_1d)
    assert scale == pytest.approx(5.0)


def test_fit_scattering_scale_excludes_nan_bins():
    G2, sqmap, scattering_1d = make_smooth_bkg_data(scale=5.0)
    scattering_1d = scattering_1d.copy()
    scattering_1d[1] = np.nan
    assert fit_scattering_scale(G2, sqmap.ravel(), scattering_1d) == pytest.approx(5.0)


def test_fit_scattering_scale_rejects_too_short_scattering_1d():
    G2, sqmap, scattering_1d = make_smooth_bkg_data()
    with pytest.raises(ValueError, match="scattering_1d"):
        fit_scattering_scale(G2, sqmap.ravel(), scattering_1d[:1])


def test_fit_scattering_scale_rejects_all_nan_scattering_1d():
    G2, sqmap, scattering_1d = make_smooth_bkg_data()
    with pytest.raises(ValueError, match="scattering_1d"):
        fit_scattering_scale(G2, sqmap.ravel(), np.full_like(scattering_1d, np.nan))


def test_fit_scattering_scale_accepts_3d_and_4d_cubes():
    G2_4d, sqmap, scattering_1d = make_smooth_bkg_data(scale=5.0)
    G2_3d = G2_4d.reshape(G2_4d.shape[0], 3, -1)
    s4 = fit_scattering_scale(G2_4d, sqmap.ravel(), scattering_1d)
    s3 = fit_scattering_scale(G2_3d, sqmap.ravel(), scattering_1d)
    assert s4 == s3


def test_nonfinite_scale_raises():
    sqmap_1d = np.array([1, 1], dtype=np.uint16)
    G2 = np.zeros((1, 3, 2))
    G2[0, 1] = 1e308
    G2[0, 2] = 1e-308
    with pytest.raises(ValueError, match="finite"):
        fit_scattering_scale(G2, sqmap_1d, np.array([1e10]))


def test_signed_scattering_is_allowed():
    sqmap_1d = np.array([1, 1], dtype=np.uint16)
    G2 = np.array([[[4.0, 1.0], [1.0, 1.0], [1.0, 1.0]]])
    scattering_1d = np.array([-1.0])
    scale = fit_scattering_scale(G2, sqmap_1d, scattering_1d)
    assert scale == -1.0
    assert scale * scattering_1d[0] == 1.0
    bad = find_g2_smooth_bkg_outliers(
        sqmap_1d, G2[:, 0], scattering_1d, scale, threshold=3.0
    )
    assert bad.tolist() == [[True, False]]


def test_no_positive_reference_raises():
    sqmap_1d = np.array([1, 1], dtype=np.uint16)
    G2 = np.zeros((1, 3, 2))  # IP = IF = 0 -> scale 0 -> reference 0
    with pytest.raises(ValueError, match="positive"):
        fit_scattering_scale(G2, sqmap_1d, np.array([1.0]))


def test_scale_from_mean_intensity_known_value():
    mean = np.array([10.0, 10.0, 20.0, 20.0])
    sqmap_1d = np.array([1, 1, 2, 2], dtype=np.uint16)
    assert scale_from_mean_intensity(mean, sqmap_1d, np.array([10.0, 20.0])) == 1.0
    assert scale_from_mean_intensity(mean, sqmap_1d, np.array([5.0, 10.0])) == 2.0
    with pytest.raises(ValueError, match="scattering_1d has 1 entries"):
        scale_from_mean_intensity(mean, sqmap_1d, np.array([5.0]))
    with pytest.raises(ValueError, match="finite scattering_1d"):
        scale_from_mean_intensity(mean, sqmap_1d, np.full(2, np.nan))


def test_scale_from_mean_intensity_ignores_nonfinite_pixel_outside_every_bin():
    # Matches upstream: a masked (label 0) pixel never reaches the fit.
    mean = np.array([10.0, np.nan])
    sqmap_1d = np.array([1, 0], dtype=np.uint16)
    assert scale_from_mean_intensity(mean, sqmap_1d, np.array([10.0])) == 1.0
    with pytest.raises(ValueError, match="finite"):
        scale_from_mean_intensity(
            mean, np.array([1, 1], dtype=np.uint16), np.array([10.0])
        )


def test_find_g2_smooth_bkg_outliers_flags_the_bright_pixel():
    G2, sqmap, scattering_1d = make_smooth_bkg_data(scale=5.0)
    sqmap_1d = sqmap.ravel()
    scale = fit_scattering_scale(G2, sqmap_1d, scattering_1d)
    bad = find_g2_smooth_bkg_outliers(
        sqmap_1d, G2[:, 0].reshape(3, -1), scattering_1d, scale, threshold=3.0
    )
    assert bad[0, 0]
    assert not bad[1:, 0].any()
    assert not bad[:, 1:].any()


def test_find_g2_smooth_bkg_outliers_has_no_lower_bound():
    sqmap_1d = np.ones(4, dtype=np.uint16)
    G2_channel0 = np.array([[1e-6, 1.0, 1.0, 1.0]])
    assert not find_g2_smooth_bkg_outliers(
        sqmap_1d, G2_channel0, np.array([1.0]), scale=1.0, threshold=3.0
    ).any()


def test_find_g2_smooth_bkg_outliers_excludes_missing_bin_pixels():
    sqmap_1d = np.array([1, 2], dtype=np.uint16)
    G2_channel0 = np.array([[1.0, 1e12]])
    bad = find_g2_smooth_bkg_outliers(
        sqmap_1d, G2_channel0, np.array([1.0, np.nan]), scale=1.0, threshold=3.0
    )
    assert not bad.any()


def test_find_g2_smooth_bkg_outliers_warns_about_skipped_bins(caplog):
    # Bins 2 (nan) and 3 (zero) are populated without a positive reference;
    # bin 4 (inf) is empty and the last pixel is in no bin, so neither is counted.
    sqmap_1d = np.array([1, 1, 2, 3, 3, 5, 0], dtype=np.uint16)
    G2_channel0 = np.array([[1.0, 100.0, 1e12, 1e12, 1e12, 1.0, 1e12]])
    scattering_1d = np.array([1.0, np.nan, 0.0, np.inf, 1.0])
    with caplog.at_level("WARNING", logger="xpcsviewer.module.g2_outliers"):
        bad = find_g2_smooth_bkg_outliers(
            sqmap_1d, G2_channel0, scattering_1d, scale=1.0, threshold=3.0
        )
    assert bad.tolist() == [[False, True, False, False, False, False, False]]
    assert "2 populated static bins" in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING", logger="xpcsviewer.module.g2_outliers"):
        find_g2_smooth_bkg_outliers(
            sqmap_1d,
            G2_channel0,
            scattering_1d,
            scale=1.0,
            threshold=3.0,
            warn_skipped=False,
        )
    assert not caplog.records


def test_find_g2_smooth_bkg_outliers_is_silent_when_every_bin_has_a_reference(caplog):
    with caplog.at_level("WARNING", logger="xpcsviewer.module.g2_outliers"):
        find_g2_smooth_bkg_outliers(
            np.ones(2, dtype=np.uint16),
            np.array([[1.0, 1.0]]),
            np.array([1.0]),
            scale=1.0,
        )
    assert not caplog.records


def test_find_g2_smooth_bkg_outliers_persistence_filter():
    sqmap_1d = np.ones(2, dtype=np.uint16)
    scattering_1d = np.array([1.0])
    G2_channel0 = np.array([[100.0, 1.0], [100.0, 1.0], [1.0, 1.0]])
    bad = find_g2_smooth_bkg_outliers(
        sqmap_1d, G2_channel0, scattering_1d, scale=1.0, threshold=3.0, min_tag_count=2
    )
    assert bad[:, 0].all()
    bad_none = find_g2_smooth_bkg_outliers(
        sqmap_1d, G2_channel0, scattering_1d, scale=1.0, threshold=3.0, min_tag_count=3
    )
    assert not bad_none.any()


def test_smooth_bkg_pinned_scale_and_persistence_masks():
    n_delays = 6
    sqmap_1d = np.ones(3, dtype=np.uint16)
    intensity = np.where(np.arange(n_delays) % 2 == 0, 1.0, 3.0)[:, None]
    IP = IF = np.broadcast_to(intensity, (n_delays, 3)).copy()
    numerator = np.ones((n_delays, 3))
    for delay, pixel in ((0, 0), (4, 0), (2, 1)):
        numerator[delay, pixel] = 16.0
    for delay, pixel in ((1, 2), (5, 2)):
        numerator[delay, pixel] = 8.0
    G2 = np.stack([numerator, IP, IF], axis=1)
    scattering_1d = np.array([1.0])

    scale = fit_scattering_scale(G2, sqmap_1d, scattering_1d)
    assert scale == 2.0

    expected = np.zeros((n_delays, 3), dtype=bool)
    for delay, pixel in ((0, 0), (4, 0), (2, 1)):
        expected[delay, pixel] = True
    np.testing.assert_array_equal(
        find_g2_smooth_bkg_outliers(sqmap_1d, numerator, scattering_1d, scale), expected
    )

    persistent = np.zeros((n_delays, 3), dtype=bool)
    persistent[:, 0] = True
    np.testing.assert_array_equal(
        find_g2_smooth_bkg_outliers(
            sqmap_1d, numerator, scattering_1d, scale, min_tag_count=2
        ),
        persistent,
    )

    # A first-delay-only scale (1.0) would also flag pixel 2 (8 / 1 > 3).
    wrong = find_g2_smooth_bkg_outliers(sqmap_1d, numerator, scattering_1d, 1.0)
    assert wrong[1, 2] and wrong[5, 2]


def test_smooth_bkg_known_flag():
    sqmap_1d = np.array([1, 1, 2, 2], dtype=np.uint16)
    G2_channel0 = np.array([[100.0, 100.0, 1600.0, 400.0]])
    bad = find_g2_smooth_bkg_outliers(
        sqmap_1d, G2_channel0, np.array([10.0, 20.0]), scale=1.0, threshold=3.0
    )
    assert bad.tolist() == [[False, False, True, False]]
