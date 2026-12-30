"""Streaming data for the outlier debug dialog agrees with the detector."""

import numpy as np
import pytest

from tests.integration.test_g2_outlier_equivalence import (
    N_DELAYS,
    SCATTERING,
    SMOOTH,
    SMOOTH_THRESHOLD,
    files,
    make_cube,
    quadrant_maps,
    settings_for,
)
from xpcsviewer.fileIO.g2_regroup import (
    HIST_BINS,
    bin_sweep_summaries,
    delay_sweep_summaries,
    outlier_flag_counts,
    smooth_bkg_scale,
    static_bin_labels,
)
from xpcsviewer.module.g2_outliers import (
    find_g2_pixel_outliers,
    find_g2_smooth_bkg_outliers,
    fit_scattering_scale,
)

pytestmark = pytest.mark.integration
PIXEL_METHODS = ["MeanAbsoluteDeviation", "StandardDeviation"]


class _Stop(Exception):
    pass


def _paths(tmp_path, cube, maps, method, scattering=SCATTERING):
    return files(tmp_path, cube, *maps, scattering, smooth=method == SMOOTH)


def _reference_flags(cube, maps, settings):
    """(n_delays, n_pixels) flags from the finders the driver calls."""
    sq = maps[0].ravel()
    if settings.method == SMOOTH:
        scale = fit_scattering_scale(cube, sq, SCATTERING)
        return find_g2_smooth_bkg_outliers(
            sq, cube[:, 0].reshape(N_DELAYS, -1), SCATTERING, scale, settings.threshold
        )
    ratio = cube[:, 0] / (cube[:, 1] * cube[:, 2])
    return find_g2_pixel_outliers(
        sq, ratio.reshape(N_DELAYS, -1), settings.threshold, settings.method
    )


@pytest.mark.parametrize("method", [*PIXEL_METHODS, SMOOTH])
def test_flag_counts_and_n_out_match_the_detector(tmp_path, method):
    cube, maps = make_cube(), quadrant_maps()
    settings = settings_for(method)
    paths = _paths(tmp_path, cube, maps, method)
    flags = _reference_flags(cube, maps, settings)

    counts = outlier_flag_counts(*paths, settings)
    np.testing.assert_array_equal(counts.ravel(), flags.sum(axis=0))
    for label in static_bin_labels(*paths, settings):
        in_bin = maps[0].ravel() == label
        sums = bin_sweep_summaries(*paths, settings, static_label=int(label))
        assert [s.n_out for s in sums] == list(flags[:, in_bin].sum(axis=1))


def test_center_and_upper_are_the_detector_bounds(tmp_path):
    cube, maps = make_cube(), quadrant_maps()
    settings = settings_for("MeanAbsoluteDeviation")
    s = bin_sweep_summaries(
        *_paths(tmp_path, cube, maps, "pixel"), settings, static_label=1
    )[0]
    vals = (cube[0, 0] / (cube[0, 1] * cube[0, 2]))[maps[0] == 1]
    vals = vals[vals != 0]
    center = np.median(vals)
    assert s.center == pytest.approx(center)
    assert s.upper == pytest.approx(center + 3.0 * np.median(np.abs(vals - center)))
    assert s.n == vals.size and s.counts.sum() == s.n


def test_smooth_bkg_has_no_center_and_the_threshold_as_bound(tmp_path):
    cube, maps = make_cube(), quadrant_maps()
    s = bin_sweep_summaries(
        *_paths(tmp_path, cube, maps, SMOOTH), settings_for(SMOOTH), static_label=1
    )[0]
    assert s.center is None and s.upper == SMOOTH_THRESHOLD
    assert s.n_nonfinite == 0 and s.counts.sum() == s.n


def test_tiny_reference_is_flagged_like_the_detector_but_not_histogrammed(tmp_path):
    cube, maps = make_cube(), quadrant_maps()
    cube[:, 0][:, maps[0] == 4] = 1.0  # positive G2 in the tiny-reference bin
    scattering = SCATTERING.copy()
    scattering[3] = 1e-200  # bin 4: ref**2 underflows to 0, so G2 / ref**2 = +inf
    settings = settings_for(SMOOTH)
    paths = _paths(tmp_path, cube, maps, SMOOTH, scattering)
    scale = smooth_bkg_scale(*paths)
    sq = maps[0].ravel()
    with np.errstate(all="ignore"):
        flags = find_g2_smooth_bkg_outliers(
            sq,
            cube[:, 0].reshape(N_DELAYS, -1),
            scattering,
            scale,
            settings.threshold,
        )
    n_bin4 = np.count_nonzero(sq == 4)
    assert flags[:, sq == 4].all()  # the detector flags the +inf ratios

    for label in (1, 4):  # one ordinary reference, one tiny positive reference
        sums = bin_sweep_summaries(*paths, settings, static_label=label, scale=scale)
        assert [s.n_out for s in sums] == list(flags[:, sq == label].sum(axis=1))
        for s in sums:
            assert s.counts.sum() == s.n - s.n_nonfinite
            assert np.isfinite(s.edges).all() and s.counts.dtype == np.int64
            if label == 1:
                assert s.n_nonfinite == 0
            else:  # every pixel flagged, none drawn, the exclusion reported
                assert (s.n, s.n_out, s.n_nonfinite) == (n_bin4, n_bin4, n_bin4)
                assert not s.counts.any() and s.center is None
                assert s.upper == settings.threshold

    # the scale is reusable and the other entry points agree with the detector
    by_label = delay_sweep_summaries(*paths, settings, 2, scale=scale)
    assert by_label[4].n_nonfinite == n_bin4 and by_label[1].n_nonfinite == 0
    np.testing.assert_array_equal(
        outlier_flag_counts(*paths, settings, scale=scale).ravel(),
        flags.sum(axis=0),
    )


def test_empty_and_unchecked_bins_show_no_placeholder(tmp_path):
    cube, maps = make_cube(), quadrant_maps()
    cube[:, 0][:, maps[0] == 2] = 0.0  # bin 2: no nonzero G2
    s = bin_sweep_summaries(
        *_paths(tmp_path, cube, maps, "pixel"),
        settings_for("MeanAbsoluteDeviation", target="G2"),
        static_label=2,
    )[0]
    assert (s.n, s.n_out, s.center) == (0, 0, None) and np.isnan(s.upper)
    assert s.counts.shape == (HIST_BINS,) and not s.counts.any()

    nan_ref = SCATTERING.copy()
    nan_ref[2] = np.nan  # bin 3 has no positive reference: unchecked
    (tmp_path / "s").mkdir()
    u = bin_sweep_summaries(
        *_paths(tmp_path / "s", make_cube(), maps, SMOOTH, nan_ref),
        settings_for(SMOOTH),
        static_label=3,
    )[0]
    assert (u.n, u.n_out, u.center) == (0, 0, None) and np.isnan(u.upper)


def test_smooth_bkg_refuses_a_qmap_from_another_file(tmp_path):
    source, _ = _paths(tmp_path, make_cube(), quadrant_maps(), SMOOTH)
    other = tmp_path / "copy.h5"
    other.write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="Q-map to be the source file"):
        smooth_bkg_scale(source, other)


def test_sparse_static_labels_are_addressed_by_label(tmp_path):
    cube, maps = make_cube(), quadrant_maps(static_ids=(2, 7, 9, 30))
    paths = _paths(tmp_path, cube, maps, "pixel")
    settings = settings_for("MeanAbsoluteDeviation")
    np.testing.assert_array_equal(static_bin_labels(*paths, settings), [2, 7, 9, 30])
    sums = bin_sweep_summaries(*paths, settings, static_label=7)
    assert all(s.n == np.count_nonzero(maps[0] == 7) for s in sums)


def test_large_bin_sweep_returns_bounded_summaries(tmp_path):
    rng = np.random.default_rng(1)
    cube = rng.uniform(0.5, 1.5, (50, 3, 200, 200))
    static = np.ones((200, 200), dtype=np.uint32)
    paths = files(tmp_path, cube, static, static)
    sums = bin_sweep_summaries(
        *paths, settings_for("MeanAbsoluteDeviation"), static_label=1
    )
    assert len(sums) == 50
    assert all(s.counts.size == HIST_BINS and s.counts.sum() == s.n for s in sums)
    assert sum(s.counts.nbytes + s.edges.nbytes for s in sums) < 50 * 1024


@pytest.mark.parametrize(
    ("method", "calls"), [("MeanAbsoluteDeviation", 1), (SMOOTH, 2)]
)
def test_cancellation_is_checked_every_chunk(tmp_path, method, calls):
    cube, maps = make_cube(), quadrant_maps()
    seen = []
    outlier_flag_counts(
        *_paths(tmp_path, cube, maps, method),
        settings_for(method),
        check_cancelled=lambda: seen.append(1),
    )
    assert len(seen) == calls * N_DELAYS  # smooth-bkg: scale pass plus count pass


def test_cancel_during_the_scale_pass_stops_before_any_sweep(tmp_path, delay_slices):
    cube, maps = make_cube(), quadrant_maps()

    def stop():
        raise _Stop

    with pytest.raises(_Stop):
        delay_sweep_summaries(
            *_paths(tmp_path, cube, maps, SMOOTH),
            settings_for(SMOOTH),
            2,
            check_cancelled=stop,
        )
    assert delay_slices == []


def test_delay_sweep_reads_one_frame_once_the_scale_is_known(tmp_path, delay_slices):
    cube, maps = make_cube(), quadrant_maps()
    paths = _paths(tmp_path, cube, maps, SMOOTH)
    scale = smooth_bkg_scale(*paths)
    assert scale == pytest.approx(
        fit_scattering_scale(cube, maps[0].ravel(), SCATTERING)
    )
    delay_slices.clear()
    sums = delay_sweep_summaries(*paths, settings_for(SMOOTH), 2, scale=scale)
    assert delay_slices == [(2, 3)]
    assert sorted(sums) == [1, 2, 3, 4]


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda p, s: bin_sweep_summaries(*p, s, static_label=99), ValueError),
        (lambda p, s: bin_sweep_summaries(*p, s, static_label=0), ValueError),
        (lambda p, s: delay_sweep_summaries(*p, s, N_DELAYS), IndexError),
        (lambda p, s: delay_sweep_summaries(*p, s, -1), IndexError),
        (lambda p, s: bin_sweep_summaries(*p, s, 1, delays_per_chunk=0), ValueError),
        (lambda p, s: outlier_flag_counts(*p, s, delays_per_chunk=0), ValueError),
        (lambda p, s: smooth_bkg_scale(*p, delays_per_chunk=-1), ValueError),
    ],
)
def test_bad_requests_raise_before_any_cube_read(tmp_path, delay_slices, call, error):
    paths = _paths(tmp_path, make_cube(), quadrant_maps(), SMOOTH)
    with pytest.raises(error):
        call(paths, settings_for(SMOOTH))
    assert delay_slices == []


def test_min_tag_count_above_delay_count_is_refused_as_by_the_driver(tmp_path):
    paths = _paths(tmp_path, make_cube(), quadrant_maps(), "pixel")
    settings = settings_for("MeanAbsoluteDeviation", min_tag_count=N_DELAYS + 1)
    with pytest.raises(ValueError, match="min_tag_count"):
        outlier_flag_counts(*paths, settings)


@pytest.mark.parametrize("method", [*PIXEL_METHODS, SMOOTH])
def test_chunking_does_not_change_the_results(tmp_path, method):
    paths = _paths(tmp_path, make_cube(), quadrant_maps(), method)
    settings = settings_for(method)
    one = bin_sweep_summaries(*paths, settings, static_label=4)
    for chunk in (4, N_DELAYS + 5):
        many = bin_sweep_summaries(
            *paths, settings, static_label=4, delays_per_chunk=chunk
        )
        for a, b in zip(one, many, strict=True):
            assert (a.n, a.n_out, a.center, a.upper) == (
                b.n,
                b.n_out,
                b.center,
                b.upper,
            )
            np.testing.assert_array_equal(a.counts, b.counts)
            np.testing.assert_array_equal(a.edges, b.edges)
        np.testing.assert_array_equal(
            outlier_flag_counts(*paths, settings, delays_per_chunk=chunk),
            outlier_flag_counts(*paths, settings),
        )


def test_flag_counts_mark_pixels_outside_the_roi(tmp_path):
    cube = make_cube()
    static, dynamic = quadrant_maps()
    static[0] = dynamic[0] = 0
    counts = outlier_flag_counts(
        *_paths(tmp_path, cube, (static, dynamic), "pixel"),
        settings_for("MeanAbsoluteDeviation"),
    )
    assert counts.dtype == np.int32 and counts.shape == static.shape
    assert (counts[0] == -1).all() and (counts[1:] >= 0).all()


MAX = np.finfo(np.float64).max


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "values",
    [
        [1.0],
        [2.0, 2.0],
        [1e300, 1e300],
        [-MAX, -MAX],
        [MAX, MAX],
        [1.0, np.nextafter(1.0, 2.0)],
        [1e300, np.nextafter(1e300, MAX)],
        [5e-324, 1e-323],
        [-1e308, 1e308],
        [-MAX, MAX],
    ],
)
def test_degenerate_value_ranges_still_give_a_histogram(tmp_path, values):
    static = np.zeros((1, 3), dtype=np.uint32)
    static[0, : len(values)] = 1
    cube = np.ones((1, 3, 1, 3))
    cube[0, 0, 0, : len(values)] = values
    settings = settings_for("MeanAbsoluteDeviation", target="G2")
    [s] = bin_sweep_summaries(*files(tmp_path, cube, static, static), settings, 1)
    assert s.n == len(values) and s.counts.sum() == s.n and s.n_nonfinite == 0
    assert np.isfinite(s.edges).all() and (s.edges[1:] > s.edges[:-1]).all()
    assert s.edges[0] <= min(values) and s.edges[-1] >= max(values)


@pytest.mark.parametrize(
    "call",
    [
        lambda p, s: outlier_flag_counts(*p, s),
        lambda p, s: bin_sweep_summaries(*p, s, static_label=1),
        lambda p, s: delay_sweep_summaries(*p, s, 2),
    ],
)
def test_non_finite_pixel_g2_raises_as_in_the_driver(tmp_path, call):
    cube, maps = make_cube(), quadrant_maps()
    cube[2, :, 0, 0] = 1e308, 1e-200, 1e-100
    paths = _paths(tmp_path, cube, maps, "pixel")
    with pytest.raises(ValueError, match="delay index 2: Normalized pixel G2"):
        call(paths, settings_for("MeanAbsoluteDeviation"))


@pytest.mark.parametrize(("method", "passes"), [(PIXEL_METHODS[0], 1), (SMOOTH, 2)])
def test_sweeps_read_at_most_delays_per_chunk(tmp_path, delay_slices, method, passes):
    paths = _paths(tmp_path, make_cube(), quadrant_maps(), method)
    bin_sweep_summaries(*paths, settings_for(method), 1, delays_per_chunk=4)
    assert delay_slices == [(0, 4), (4, N_DELAYS)] * passes
