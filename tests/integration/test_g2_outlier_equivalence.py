"""Streaming outlier rejection in ``read_g2_regroup`` versus a full-cube reference."""

import gc
import math
import weakref

import h5py
import numpy as np
import pytest

from xpcsviewer.fileIO.g2_regroup import read_g2_regroup
from xpcsviewer.module.g2_outliers import (
    OutlierSettings,
    average_by_qindex,
    find_g2_pixel_outliers,
    find_g2_smooth_bkg_outliers,
    fit_scattering_scale,
)
from xpcsviewer.module.g2_regroup import G2Regrouping

pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings("error::RuntimeWarning"),
]

CUBE_PATH = "/xpcs/multitau/unnormalized_G2"
NATIVE_STATIC = "/xpcs/qmap/static_roi_map"
NATIVE_DYNAMIC = "/xpcs/qmap/dynamic_roi_map"
SCATTERING_PATH = "/xpcs/temporal_mean/scattering_1d"
INDEX_MAPPING_PATH = "/xpcs/qmap/static_index_mapping"
SHAPE = (12, 12)
N_DELAYS = 6
SMOOTH = "G2-smooth-bkg"
SMOOTH_THRESHOLD = 4.0
SCATTERING = np.array([1.0, 1.1, 0.9, 1.0])


def _reference_compute_g2(
    sqmap,
    dqmap,
    G2,
    outlier_method,
    threshold,
    target,
    min_tag_count,
    error_model,
    scattering_1d=None,
):
    """Upstream ``compute_g2`` minus dead pixels and ``combine_outlier``.

    ``outlier_method=None`` disables rejection. Works on float64 and densely
    remapped occupied labels; columns follow the sorted original dynamic ids.
    """
    G2 = np.asarray(G2).astype(np.float64)
    n_delays, n_channels = G2.shape[:2]
    G2 = G2.reshape(n_delays, n_channels, -1)

    def dense(labels):
        labels = np.asarray(labels).ravel()
        ids = np.unique(labels[labels > 0])
        out = np.searchsorted(ids, labels) + 1
        out[labels == 0] = 0
        return out

    sqmap_1d, dqmap_1d = dense(sqmap), dense(dqmap)
    g2_pixel = G2[:, 0] / (G2[:, 1] * G2[:, 2])

    bad = None
    if outlier_method == SMOOTH:
        scale = fit_scattering_scale(G2, sqmap_1d, scattering_1d)
        bad = find_g2_smooth_bkg_outliers(
            sqmap_1d, G2[:, 0], scattering_1d, scale, threshold, min_tag_count
        )
    elif outlier_method is not None:
        values = G2[:, 0] if target == "G2" else g2_pixel
        bad = find_g2_pixel_outliers(
            sqmap_1d, values, threshold, outlier_method, min_tag_count
        )

    n_dq, n_sq = int(dqmap_1d.max()), int(sqmap_1d.max())
    G2_sq = np.empty((n_delays, n_channels, n_sq))
    for d in range(n_delays):
        sqmap_d = sqmap_1d.copy()
        if bad is not None:
            sqmap_d[bad[d]] = 0
        G2_sq[d] = average_by_qindex(sqmap_d, G2[d])
    g2_sq = G2_sq[:, 0] / (G2_sq[:, 1] * G2_sq[:, 2])

    g2 = np.zeros((n_delays, n_dq))
    g2_err = np.zeros_like(g2)
    for idx in range(1, n_dq + 1):
        roi_dq = dqmap_1d == idx
        temp = g2_pixel[:, roi_dq]
        roi_sq = np.unique(sqmap_1d[roi_dq]) - 1
        g2[:, idx - 1] = np.mean(g2_sq[:, roi_sq], axis=1)
        if error_model == "per-pixel":
            g2_err[:, idx - 1] = np.std(temp, axis=1) / np.sqrt(temp.shape[1])
        else:
            g2_err[:, idx - 1] = np.std(g2_sq[:, roi_sq], axis=1) / np.sqrt(len(roi_sq))
    return g2, g2_err


# --- data and files -----------------------------------------------------------


def quadrant_maps(static_ids=(1, 2, 3, 4), dynamic_ids=(1, 1, 2, 2)):
    rows, cols = np.indices(SHAPE)
    quadrant = (rows // 6) * 2 + cols // 6
    return (
        np.asarray(static_ids, dtype=np.uint32)[quadrant],
        np.asarray(dynamic_ids, dtype=np.uint32)[quadrant],
    )


def make_cube(seed=20261204):
    """Seeded ``(6, 3, 12, 12)`` cube with transient, 3-delay and persistent pixels.

    "bright" pixels (IP, IF x3, normal g2) only stand out in raw G2; "hot" pixels
    (IP, IF x0.5, g2 x5) only stand out in per-pixel g2. Bin 4 has a strong and
    a mild persistent g2 outlier.
    """
    rng = np.random.default_rng(seed)
    d = np.arange(N_DELAYS)[:, None, None]
    ip = rng.uniform(0.8, 1.2, (N_DELAYS, *SHAPE)) * (1.0 + 0.3 * d)
    if_ = rng.uniform(0.8, 1.2, (N_DELAYS, *SHAPE)) * (1.5 + 0.2 * d)
    g2 = (1.0 + 0.3 * np.exp(-d / 2.0)) * rng.uniform(0.95, 1.05, (N_DELAYS, *SHAPE))
    every = list(range(N_DELAYS))
    for (row, col), delays in (((3, 4), [0, 1, 2]), ((4, 10), every), ((10, 3), [4])):
        ip[delays, row, col] *= 3.0
        if_[delays, row, col] *= 3.0
    for (row, col), delays in (((1, 1), [2]), ((2, 8), [1, 3, 5]), ((8, 2), every)):
        ip[delays, row, col] *= 0.5
        if_[delays, row, col] *= 0.5
        g2[delays, row, col] *= 5.0
    # A strong outlier inflates the STD spread, so only MAD flags the mild one.
    g2[:, 7, 7] *= 5.0
    g2[:, 9, 9] *= 1.4
    return np.stack([g2 * ip * if_, ip, if_], axis=1)


def write_source(path, cube, static_map=None, dynamic_map=None, scattering=None):
    with h5py.File(path, "w") as source:
        source.create_dataset(
            CUBE_PATH, data=cube, chunks=(1, *cube.shape[1:]), compression="gzip"
        )
        source["/xpcs/multitau/delay_list"] = np.arange(1, cube.shape[0] + 1)
        source["/entry/instrument/detector_1/frame_time"] = 0.1
        if static_map is not None:
            source[NATIVE_STATIC] = static_map
            source[NATIVE_DYNAMIC] = dynamic_map
        if scattering is not None:
            source[SCATTERING_PATH] = scattering
    return path


def write_qmap(path, static_map, dynamic_map):
    with h5py.File(path, "w") as qmap:
        qmap["/qmap/static_roi_map"] = static_map
        qmap["/qmap/dynamic_roi_map"] = dynamic_map
    return path


def files(tmp_path, cube, static_map, dynamic_map, scattering=None, smooth=False):
    """Source plus Q-map paths; smooth-bkg reads the maps from the source itself."""
    source = write_source(
        tmp_path / "source.h5", cube, static_map, dynamic_map, scattering
    )
    if smooth:
        return source, source
    return source, write_qmap(tmp_path / "qmap.h5", static_map, dynamic_map)


def settings_for(method, target="g2-per-pixel", min_tag_count=0, threshold=3.0):
    if method == SMOOTH:
        threshold = SMOOTH_THRESHOLD
    return OutlierSettings(method, threshold, target, min_tag_count)


def reference(cube, static_map, dynamic_map, settings, error_model, scattering=None):
    if settings is None:
        return _reference_compute_g2(
            static_map, dynamic_map, cube, None, 0, None, 0, error_model
        )
    return _reference_compute_g2(
        static_map,
        dynamic_map,
        cube,
        settings.method,
        settings.threshold,
        settings.target,
        settings.min_tag_count,
        error_model,
        scattering,
    )


def assert_matches(result, expected):
    np.testing.assert_allclose(result.normalized_g2, expected[0], rtol=1e-12)
    np.testing.assert_allclose(result.normalized_g2_err, expected[1], rtol=1e-12)


def assert_same(a, b):
    np.testing.assert_array_equal(a.normalized_g2, b.normalized_g2)
    np.testing.assert_array_equal(a.normalized_g2_err, b.normalized_g2_err)


@pytest.fixture
def cube():
    return make_cube()


@pytest.fixture
def maps():
    return quadrant_maps()


# --- equivalence ----------------------------------------------------------------


def test_fixture_makes_every_option_observable(cube, maps):
    def ref(method, target="g2-per-pixel", min_tag_count=0):
        return reference(
            cube, *maps, settings_for(method, target, min_tag_count), "per-pixel"
        )[0]

    off = reference(cube, *maps, None, "per-pixel")[0]
    mad = ref("MeanAbsoluteDeviation")
    assert not np.allclose(mad, off)
    assert not np.allclose(mad, ref("MeanAbsoluteDeviation", target="G2"))
    assert not np.allclose(mad, ref("StandardDeviation"))
    tags = [ref("MeanAbsoluteDeviation", min_tag_count=n) for n in (0, 1, 3)]
    assert not np.allclose(tags[0], tags[1])
    assert not np.allclose(tags[1], tags[2])
    assert not np.allclose(tags[2], off)
    smooth = reference(cube, *maps, settings_for(SMOOTH), "per-pixel", SCATTERING)
    assert not np.allclose(smooth[0], off)


@pytest.mark.parametrize("delays_per_chunk", [1, 4])
@pytest.mark.parametrize("error_model", ["per-pixel", "sq-group"])
@pytest.mark.parametrize("min_tag_count", [0, 1, 3])
@pytest.mark.parametrize("target", ["g2-per-pixel", "G2"])
@pytest.mark.parametrize("method", ["MeanAbsoluteDeviation", "StandardDeviation"])
def test_streaming_matches_reference(
    tmp_path, cube, maps, method, target, min_tag_count, error_model, delays_per_chunk
):
    settings = settings_for(method, target, min_tag_count)
    result = read_g2_regroup(
        *files(tmp_path, cube, *maps),
        delays_per_chunk=delays_per_chunk,
        outliers=settings,
        error_model=error_model,
    )

    assert result.outliers == settings
    assert result.error_model == error_model
    assert_matches(result, reference(cube, *maps, settings, error_model))


@pytest.mark.parametrize("error_model", ["per-pixel", "sq-group"])
def test_rejection_off_matches_reference(tmp_path, cube, maps, error_model):
    result = read_g2_regroup(*files(tmp_path, cube, *maps), error_model=error_model)

    assert result.outliers is None
    assert_matches(result, reference(cube, *maps, None, error_model))


def whole_bin_cube(n_bins, hot_bin):
    """4-pixel bins of unit IP/IF; in ``hot_bin`` pixel k is the only hot one at delay k."""
    cube = np.ones((4, 3, 1, 4 * n_bins))
    for k in range(4):
        cube[k, 0, 0, 4 * hot_bin + k] = 2.0
    return cube


@pytest.mark.parametrize("error_model", ["per-pixel", "sq-group"])
@pytest.mark.parametrize("min_tag_count", [0, 3])
@pytest.mark.parametrize("target", ["g2-per-pixel", "G2"])
@pytest.mark.parametrize("method", ["MeanAbsoluteDeviation", "StandardDeviation"])
def test_sparse_labels_match_reference(
    tmp_path, cube, method, target, min_tag_count, error_model
):
    maps = quadrant_maps((2, 7, 9, 40), (5, 5, 300, 300))
    settings = settings_for(method, target, min_tag_count)
    result = read_g2_regroup(
        *files(tmp_path, cube, *maps), outliers=settings, error_model=error_model
    )

    np.testing.assert_array_equal(result.dynamic_bin_ids, [5, 300])
    assert_matches(result, reference(cube, *maps, settings, error_model))


def test_sparse_labels_whole_bin_rejection_names_original_label(tmp_path):
    labels = np.repeat(np.array([2, 7, 9, 40], dtype=np.uint32), 4)[None]
    dynamic = np.repeat(np.array([5, 5, 300, 300], dtype=np.uint32), 4)[None]
    source, qmap = files(tmp_path, whole_bin_cube(4, hot_bin=3), labels, dynamic)

    with pytest.raises(ValueError, match=r"delay index 0: .*Static bin 40\b"):
        read_g2_regroup(
            source, qmap, outliers=OutlierSettings(threshold=0.0, min_tag_count=1)
        )


def test_float32_cube_matches_float64_reference(tmp_path, cube, maps):
    cube32 = cube.astype(np.float32)
    for method, min_tag_count in (
        ("MeanAbsoluteDeviation", 0),
        ("StandardDeviation", 3),
    ):
        settings = settings_for(method, "G2", min_tag_count)
        result = read_g2_regroup(*files(tmp_path, cube32, *maps), outliers=settings)
        assert_matches(
            result, reference(cube32.astype(np.float64), *maps, settings, "per-pixel")
        )

    boundary = np.ones((1, 3, 1, 3), dtype=np.float32)
    boundary[0, 0, 0] = [0.95, 1.25, 2.15]
    one = np.ones((1, 3), dtype=np.uint8)
    settings = OutlierSettings("MeanAbsoluteDeviation", 3.0, "G2")
    result = read_g2_regroup(*files(tmp_path, boundary, one, one), outliers=settings)
    expected = reference(boundary.astype(np.float64), one, one, settings, "per-pixel")
    assert_matches(result, expected)
    np.testing.assert_allclose(result.normalized_g2, [[1.10]], rtol=1e-6)


@pytest.mark.parametrize(
    ("method", "min_tag_count", "passes"),
    [("MeanAbsoluteDeviation", 3, 2), (SMOOTH, 2, 3)],
)
def test_oversized_chunk_is_one_slice_per_pass_with_rejection_on(
    tmp_path, cube, maps, delay_slices, method, min_tag_count, passes
):
    settings = settings_for(method, min_tag_count=min_tag_count)
    result = read_g2_regroup(
        *files(tmp_path, cube, *maps, SCATTERING, smooth=method == SMOOTH),
        delays_per_chunk=99,
        outliers=settings,
    )

    assert delay_slices == [(0, N_DELAYS)] * passes
    assert_matches(result, reference(cube, *maps, settings, "per-pixel", SCATTERING))


# --- G2-smooth-bkg ----------------------------------------------------------------


@pytest.mark.parametrize("error_model", ["per-pixel", "sq-group"])
@pytest.mark.parametrize("min_tag_count", [0, 2])
def test_smooth_bkg_pinned_regroup_values(tmp_path, min_tag_count, error_model):
    # Bin 1 pins scale 2 and flags pixels 0 and 1 only; bin 2 is never flagged.
    intensity = np.where(np.arange(N_DELAYS) % 2 == 0, 1.0, 3.0)
    numerator = np.ones((N_DELAYS, 6))
    for delay, pixel in ((0, 0), (4, 0), (2, 1)):
        numerator[delay, pixel] = 16.0
    for delay, pixel in ((1, 2), (5, 2)):
        numerator[delay, pixel] = 8.0
    numerator[:, 3:] = [2.0, 4.0, 6.0]
    ip = np.broadcast_to(intensity[:, None], (N_DELAYS, 6))
    cube = np.stack([numerator, ip, ip], axis=1)[:, :, None, :]
    static = np.array([[1, 1, 1, 2, 2, 2]], dtype=np.uint16)
    dynamic = np.ones_like(static)

    rejected = np.zeros((N_DELAYS, 6), dtype=bool)
    if min_tag_count == 0:
        for delay, pixel in ((0, 0), (4, 0), (2, 1)):
            rejected[delay, pixel] = True
    else:
        rejected[:, 0] = True
    expected_g2 = np.empty(N_DELAYS)
    expected_err = np.empty(N_DELAYS)
    for d in range(N_DELAYS):
        norm = numerator[d] / intensity[d] ** 2
        bins = [norm[:3][~rejected[d, :3]].mean(), norm[3:].mean()]
        expected_g2[d] = np.mean(bins)
        expected_err[d] = (
            np.std(norm) / np.sqrt(6)
            if error_model == "per-pixel"
            else np.std(bins) / np.sqrt(2)
        )

    source, qmap = files(tmp_path, cube, static, dynamic, [1.0, 1.0], smooth=True)
    result = read_g2_regroup(
        source,
        qmap,
        outliers=OutlierSettings(SMOOTH, 3.0, min_tag_count=min_tag_count),
        error_model=error_model,
    )

    np.testing.assert_allclose(result.normalized_g2[:, 0], expected_g2, rtol=1e-12)
    np.testing.assert_allclose(result.normalized_g2_err[:, 0], expected_err, rtol=1e-12)


@pytest.mark.parametrize("delays_per_chunk", [1, 4])
@pytest.mark.parametrize("min_tag_count", [0, 2])
@pytest.mark.parametrize("error_model", ["per-pixel", "sq-group"])
def test_smooth_bkg_matches_reference(
    tmp_path, cube, maps, min_tag_count, delays_per_chunk, error_model
):
    # The intensities vary with delay, so a first-delay-only scale flags differently.
    full = fit_scattering_scale(cube, maps[0].ravel(), SCATTERING)
    first = fit_scattering_scale(cube[:1], maps[0].ravel(), SCATTERING)
    numerator = cube[:, 0].reshape(N_DELAYS, -1)
    assert not np.array_equal(
        find_g2_smooth_bkg_outliers(
            maps[0].ravel(), numerator, SCATTERING, full, SMOOTH_THRESHOLD
        ),
        find_g2_smooth_bkg_outliers(
            maps[0].ravel(), numerator, SCATTERING, first, SMOOTH_THRESHOLD
        ),
    )

    settings = settings_for(SMOOTH, min_tag_count=min_tag_count)
    result = read_g2_regroup(
        *files(tmp_path, cube, *maps, SCATTERING, smooth=True),
        delays_per_chunk=delays_per_chunk,
        outliers=settings,
        error_model=error_model,
    )

    assert_matches(result, reference(cube, *maps, settings, error_model, SCATTERING))
    off = reference(cube, *maps, None, error_model)
    assert not np.allclose(result.normalized_g2, off[0])


@pytest.mark.parametrize("delays_per_chunk", [1, 3, 99])
def test_smooth_bkg_scale_survives_catastrophic_cancellation(
    tmp_path, delays_per_chunk
):
    # Plain float64 summation of these intensities gives mean 0.5, np.mean 1.0,
    # exact 1.125. Numerator 3.5 is flagged at scale 1.0 (3.5 / 1.0**2 > 3) but
    # not at 1.125 (3.5 / 1.125**2 < 3). This separates the two historical wrong
    # fits (0.5, 1.0) from the exact one; it does not pin the scale to 1.125
    # (any scale above sqrt(3.5 / 3) ~ 1.08 gives the same mask).
    intensity = np.array([1e16, 1, 1, 1, 1, 1, -1e16, 4])
    numerator = np.ones(8)
    numerator[[1, 3]] = 3.5
    cube = np.stack([numerator, intensity, intensity], axis=1).reshape(8, 3, 1, 1)
    one = np.ones((1, 1), dtype=np.uint16)
    scattering = np.array([1.0])

    def flag(scale):
        return find_g2_smooth_bkg_outliers(
            np.array([1]), cube[:, 0].reshape(8, 1), scattering, scale, 3.0
        )

    scale = math.fsum(intensity) / 8
    assert scale == 1.125
    assert flag(1.0)[[1, 3]].all()
    flags = flag(scale)
    assert not flags.any()
    regrouping = G2Regrouping(one, one)
    expected = np.array(
        [regrouping.compute_delay(cube[d], flags[d], "per-pixel")[0] for d in range(8)]
    )

    result = read_g2_regroup(
        *files(tmp_path, cube, one, one, scattering, smooth=True),
        delays_per_chunk=delays_per_chunk,
        outliers=OutlierSettings(SMOOTH, 3.0),
    )

    np.testing.assert_allclose(result.normalized_g2, expected, rtol=1e-12)


def small_cube(numerator, intensity, n_delays=3):
    pixels = np.array([numerator, intensity, intensity], dtype=np.float64)
    return np.broadcast_to(pixels[None, :, None, :], (n_delays, 3, 1, len(numerator)))


def test_smooth_bkg_uses_native_qmap_group(tmp_path):
    cube = small_cube([100, 100, 500, 400], [10, 10, 20, 20])
    native = np.array([[1, 1, 2, 2]], dtype=np.uint16)
    dynamic = np.ones_like(native)
    scattering = np.array([10.0, 20.0])
    source = write_source(tmp_path / "source.h5", cube, native, dynamic, scattering)
    with h5py.File(source, "r+") as f:
        f["/qmap/static_roi_map"] = np.array([[1, 2, 1, 2]], dtype=np.uint16)
        f["/qmap/dynamic_roi_map"] = dynamic

    settings = OutlierSettings(SMOOTH, 3.0)
    result = read_g2_regroup(source, source, outliers=settings)

    np.testing.assert_array_equal(result.static_roi_map, native)
    expected = reference(cube, native, dynamic, settings, "per-pixel", scattering)
    assert_matches(result, expected)
    off = reference(cube, native, dynamic, None, "per-pixel")
    assert_matches(result, off)  # scale 1, nothing flagged

    bare = write_source(tmp_path / "bare.h5", cube, scattering=scattering)
    with h5py.File(bare, "r+") as f:
        f["/qmap/static_roi_map"] = native
        f["/qmap/dynamic_roi_map"] = dynamic
    with pytest.raises(ValueError, match="/xpcs/qmap"):
        read_g2_regroup(bare, bare, outliers=settings)


def test_smooth_bkg_reads_native_maps_from_the_open_source_handle(
    tmp_path, monkeypatch
):
    # Replace the file between opens: every open after the first sees version 2,
    # whose native labels differ. All data must come from the first handle.
    cube = small_cube([100, 100, 500, 400], [10, 10, 20, 20])
    dynamic = np.ones((1, 4), dtype=np.uint16)
    scattering = np.array([10.0, 20.0])
    v1 = np.array([[1, 1, 2, 2]], dtype=np.uint16)
    v2 = np.array([[1, 2, 1, 2]], dtype=np.uint16)
    source = write_source(tmp_path / "source.h5", cube, v1, dynamic, scattering)
    replacement = write_source(tmp_path / "v2.h5", cube, v2, dynamic, scattering)

    real_file = h5py.File
    opens = []

    def replacing_file(name, *args, **kwargs):
        opens.append(name)
        return real_file(replacement if len(opens) > 1 else name, *args, **kwargs)

    monkeypatch.setattr(h5py, "File", replacing_file)
    settings = OutlierSettings(SMOOTH, 3.0)
    result = read_g2_regroup(source, source, outliers=settings)
    monkeypatch.undo()

    np.testing.assert_array_equal(result.static_roi_map, v1)
    np.testing.assert_allclose(result.normalized_g2, 1.0625, rtol=1e-12)
    assert_matches(
        result, reference(cube, v1, dynamic, settings, "per-pixel", scattering)
    )
    assert len(opens) == 1


def test_smooth_bkg_ignores_gapped_static_index_mapping(tmp_path):
    cube = small_cube([100, 100, 1600, 400], [10, 10, 20, 20])
    static = np.array([[1, 1, 2, 2]], dtype=np.uint16)
    dynamic = np.ones_like(static)
    scattering = np.array([10.0, 20.0])
    source, _ = files(tmp_path, cube, static, dynamic, scattering, smooth=True)
    with h5py.File(source, "r+") as f:
        f[INDEX_MAPPING_PATH] = np.array([247, 251])

    settings = OutlierSettings(SMOOTH, 3.0)
    result = read_g2_regroup(source, source, outliers=settings)

    assert_matches(
        result, reference(cube, static, dynamic, settings, "per-pixel", scattering)
    )
    np.testing.assert_allclose(result.normalized_g2, 1.0, rtol=1e-12)


@pytest.mark.parametrize("min_tag_count", [0, 2])
def test_smooth_bkg_warns_once_about_bins_without_a_reference(
    tmp_path, cube, maps, caplog, min_tag_count
):
    scattering = np.array([1.0, np.nan, 0.9, 1.0])
    paths = files(tmp_path, cube, *maps, scattering, smooth=True)
    settings = OutlierSettings(SMOOTH, SMOOTH_THRESHOLD, min_tag_count=min_tag_count)

    with caplog.at_level("WARNING", logger="xpcsviewer.module.g2_outliers"):
        read_g2_regroup(*paths, outliers=settings)

    warnings = [r for r in caplog.records if "1 populated static bins" in r.message]
    assert len(warnings) == 1


# --- equivalence with rejection off ----------------------------------------------


@pytest.mark.parametrize("error_model", ["per-pixel", "sq-group"])
def test_threshold_that_rejects_nothing_is_bit_identical_to_off(
    tmp_path, cube, maps, error_model
):
    paths = files(tmp_path, cube, *maps)
    on = read_g2_regroup(
        *paths, outliers=OutlierSettings(threshold=1e9), error_model=error_model
    )
    off = read_g2_regroup(*paths, error_model=error_model)

    assert_same(on, off)


def test_min_tag_count_above_delay_count_is_an_error(tmp_path, cube, maps):
    paths = files(tmp_path, cube, *maps)

    with pytest.raises(ValueError, match="min_tag_count 99 exceeds"):
        read_g2_regroup(*paths, outliers=OutlierSettings(min_tag_count=99))


@pytest.mark.parametrize(("hot_bin", "label"), [(0, 1), (1, 2)])
def test_whole_bin_rejection_error_names_bin_and_delay(tmp_path, hot_bin, label):
    static = np.repeat(np.array([1, 2], dtype=np.uint16), 4)[None]
    source, qmap = files(
        tmp_path, whole_bin_cube(2, hot_bin), static, np.ones_like(static)
    )

    with pytest.raises(ValueError, match=rf"delay index 0: .*Static bin {label}\b"):
        read_g2_regroup(
            source, qmap, outliers=OutlierSettings(threshold=0.0, min_tag_count=1)
        )


# --- streaming contract -----------------------------------------------------------


class Cancelled(Exception):
    pass


@pytest.mark.parametrize("pass_index", [0, 1, 2], ids=["scale", "count", "regroup"])
def test_cancel_in_every_pass(tmp_path, cube, maps, delay_slices, pass_index):
    paths = files(tmp_path, cube, *maps, SCATTERING, smooth=True)
    settings = settings_for(SMOOTH, min_tag_count=2)
    read_g2_regroup(*paths, delays_per_chunk=2, outliers=settings)
    trace = list(delay_slices)
    per_pass = len(trace) // 3
    assert trace == [(0, 2), (2, 4), (4, 6)] * 3
    delay_slices.clear()

    cancel_on = pass_index * per_pass + 2  # the second chunk of the pass
    calls = []

    def check_cancelled():
        calls.append(None)
        if len(calls) == cancel_on:
            raise Cancelled

    with pytest.raises(Cancelled):
        read_g2_regroup(
            *paths,
            delays_per_chunk=2,
            check_cancelled=check_cancelled,
            outliers=settings,
        )
    assert delay_slices == trace[: cancel_on - 1]


def test_previous_chunk_is_released_before_next_read(tmp_path, cube, maps, monkeypatch):
    paths = files(tmp_path, cube, *maps, SCATTERING, smooth=True)
    chunks = []
    getitem = h5py.Dataset.__getitem__

    def track(dataset, selection):
        if dataset.name == CUBE_PATH:
            gc.collect()
            assert all(ref() is None for ref in chunks), "previous chunk still alive"
            chunk = getitem(dataset, selection)
            chunks.append(weakref.ref(chunk))
            return chunk
        return getitem(dataset, selection)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", track)
    read_g2_regroup(
        *paths, delays_per_chunk=4, outliers=settings_for(SMOOTH, min_tag_count=2)
    )

    assert len(chunks) == 6  # three passes, two chunks each


@pytest.mark.parametrize(
    ("method", "min_tag_count", "passes"),
    [
        ("MeanAbsoluteDeviation", 0, 1),
        ("MeanAbsoluteDeviation", 2, 2),
        (SMOOTH, 0, 2),
        (SMOOTH, 2, 3),
    ],
)
def test_passes_read_only_bounded_slices(
    tmp_path, cube, maps, delay_slices, method, min_tag_count, passes
):
    read_g2_regroup(
        *files(tmp_path, cube, *maps, SCATTERING, smooth=method == SMOOTH),
        delays_per_chunk=2,
        outliers=settings_for(method, min_tag_count=min_tag_count),
    )

    assert all(stop - start <= 2 for start, stop in delay_slices)
    assert delay_slices == [(0, 2), (2, 4), (4, 6)] * passes


# --- validation -----------------------------------------------------------------


def _bad_smooth_inputs(tmp_path, problem):
    cube = small_cube([1, 1, 1, 1], [1, 1, 1, 1])
    static = np.array([[1, 1, 2, 2]], dtype=np.uint16)
    dynamic = np.ones_like(static)
    scattering = np.array([1.0, 1.0])
    if problem == "gapped":
        static = np.array([[1, 1, 3, 3]], dtype=np.uint16)
    elif problem == "size":
        scattering = np.array([1.0, 1.0, 1.0])
    source = write_source(
        tmp_path / "source.h5",
        cube,
        static,
        dynamic,
        None if problem == "missing" else scattering,
    )
    if problem == "mapping":
        with h5py.File(source, "r+") as f:
            f[INDEX_MAPPING_PATH] = np.array([5, 6, 7])
    elif problem == "mapping-group":
        with h5py.File(source, "r+") as f:
            f.create_group(INDEX_MAPPING_PATH)
    elif problem == "mapping-text":
        with h5py.File(source, "r+") as f:
            f[INDEX_MAPPING_PATH] = np.array([b"a", b"b"])
    if problem == "external":
        return source, write_qmap(tmp_path / "qmap.h5", static, dynamic)
    return source, source


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("external", "Q-map"),
        ("missing", "scattering_1d"),
        ("gapped", "compact"),
        ("size", "scattering_1d"),
        ("mapping", "static_index_mapping"),
        ("mapping-group", "static_index_mapping"),
        ("mapping-text", "static_index_mapping"),
    ],
)
def test_smooth_bkg_rejects_bad_inputs_before_any_read(
    tmp_path, delay_slices, problem, message
):
    source, qmap = _bad_smooth_inputs(tmp_path, problem)

    with pytest.raises(ValueError, match=message):
        read_g2_regroup(source, qmap, outliers=OutlierSettings(SMOOTH))
    assert delay_slices == []


def test_invalid_error_model_raises(tmp_path, cube, maps, delay_slices):
    with pytest.raises(ValueError, match="error_model"):
        read_g2_regroup(*files(tmp_path, cube, *maps), error_model="bogus")
    assert delay_slices == []


@pytest.mark.parametrize(
    "settings",
    [
        None,
        OutlierSettings(min_tag_count=0),
        OutlierSettings(min_tag_count=2),
        OutlierSettings(SMOOTH, SMOOTH_THRESHOLD),
        OutlierSettings(SMOOTH, SMOOTH_THRESHOLD, min_tag_count=2),
    ],
    ids=["off", "per-delay", "persistent", "smooth", "smooth-persistent"],
)
def test_invalid_delay_wraps_error_in_every_pass(tmp_path, cube, maps, settings):
    cube = cube.copy()
    cube[2, 1, 0, 0] = -1.0
    smooth = settings is not None and settings.method == SMOOTH

    with pytest.raises(ValueError, match="delay index 2"):
        read_g2_regroup(
            *files(tmp_path, cube, *maps, SCATTERING, smooth=smooth),
            outliers=settings,
        )
