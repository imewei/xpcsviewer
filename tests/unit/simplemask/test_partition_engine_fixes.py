import warnings

import numpy as np
import pytest

from xpcsviewer.backends import reset_backend, set_backend
from xpcsviewer.simplemask.utils import (
    PartitionValidationError,
    _linspace,
    _midpoints,
    _repair_edge_labels,
    _round12,
    combine_partitions,
    generate_partition,
)

WEDGE = np.array([[-160.0, -140.0, -120.0, -100.0]])


@pytest.fixture
def use_backend():
    def _use(name):
        if name == "jax":
            pytest.importorskip("jax")
        reset_backend()
        set_backend(name)

    yield _use
    reset_backend()


def test_combine_zero_when_axis1_unlabelled():
    p1 = {
        "partition": np.array([[2, 2]], np.uint32),
        "num_pts": 2,
        "v_list": np.zeros(2),
    }
    p2 = {
        "partition": np.array([[1, 0]], np.uint32),
        "num_pts": 3,
        "v_list": np.zeros(3),
    }
    out = combine_partitions(p1, p2)
    assert out["dynamic_roi_map"][0, 1] == 0


def test_log_style_applies_to_named_axis_other_than_q():
    x = np.tile(np.arange(1.0, 9.0), (2, 1))
    pack = generate_partition("x", np.ones_like(x, bool), x, 3, style="logarithmic")
    edges = np.logspace(0, np.log10(8), 4)
    assert np.allclose(pack["v_list"], np.sqrt(edges[1:] * edges[:-1]))


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_ephi_gets_the_same_offset_and_fold_as_phi(use_backend, backend):
    use_backend(backend)
    mask = np.ones_like(WEDGE, bool)
    for offset, fold in ((0.0, 2), (45.0, 2), (45.0, 4)):
        a = generate_partition(
            "phi", mask, WEDGE, 4, phi_offset=offset, symmetry_fold=fold
        )
        b = generate_partition(
            "ephi", mask, WEDGE, 4, phi_offset=offset, symmetry_fold=fold
        )
        assert np.array_equal(a["partition"], b["partition"])
        assert np.allclose(a["v_list"], b["v_list"])
    b = generate_partition("ephi", mask, WEDGE, 4, phi_offset=45.0, symmetry_fold=4)
    assert b["partition"].tolist() == [[3, 4, 1, 2]]  # pinned from the phi path
    assert np.allclose(b["v_list"], [-120.0, -100.0, -160.0, -140.0])
    plain = generate_partition("ephi", mask, WEDGE, 4)  # no offset, no fold
    assert not np.allclose(plain["v_list"], b["v_list"])  # the transform really ran


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_value_within_rounding_of_an_edge_goes_to_the_upper_bin(use_backend, backend):
    use_backend(backend)
    y = np.array([[0.0, 1.9999999999996, 2.0, 2.0000000000004, 4.0]])
    mask = np.ones_like(y, bool)
    dyn = generate_partition("q", mask, y, 2)["partition"]  # edges 0, 2, 4
    sta = generate_partition("q", mask, y, 4)["partition"]  # edges 0, 1, 2, 3, 4
    assert dyn.tolist() == [[1, 2, 2, 2, 2]] and sta.tolist() == [[1, 3, 3, 3, 4]]
    for k in np.unique(sta):  # shared edge: static bins nest in dynamic bins
        assert len(set(dyn[sta == k])) == 1


def test_edge_repair_is_side_aware_and_leaves_other_pixels_alone():
    v_span = np.array([1.0, 2.0, 3.0, 4.0])  # 3 bins
    values = np.array([0.5, 2.5, 4.5, 4.5, 3.5, np.nan])
    binned = np.array([True, True, True, False, True, True])
    partition = np.array([0, 2, 0, 0, 3, 0], np.uint32)
    out = _repair_edge_labels(partition, values, binned, v_span, 3)
    assert out.tolist() == [
        1,
        2,
        3,
        0,
        3,
        0,
    ]  # below first edge -> 1; at/above last -> 3; unbinned and NaN stay 0


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("style", ["linear", "logarithmic"])
def test_no_binned_pixel_is_left_unlabelled(use_backend, backend, style):
    use_backend(backend)
    x = 10.0 ** np.random.default_rng(0).uniform(-4, 5, (20, 50))
    for n in (3, 17, 41):
        p = generate_partition("q", np.ones_like(x, bool), x, n, style=style)[
            "partition"
        ]
        assert p.min() >= 1 and p.max() <= n


NEST_WITNESS = np.array(
    [[298.6961328189226, 458.681309306395, 459.0, 671.9948779563593]]
)


def _nests(dyn, sta):
    return all(len(set(dyn[sta == k].tolist())) == 1 for k in np.unique(sta[sta > 0]))


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_equivalent_angles_fold_to_the_same_bin(use_backend, backend):
    use_backend(backend)
    phi = np.array(
        [[-180.0, -90.0, 0.0, 90.0, 180.0, 45.0]]
    )  # five boundary angles, one interior
    p = generate_partition(
        "phi", np.ones_like(phi, bool), phi, 2, phi_offset=90.0, symmetry_fold=4
    )
    labels = p["partition"][0]
    assert len(set(labels[:5])) == 1 and labels[5] != labels[0]


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_fold_boundaries_with_an_inexact_sector_width(use_backend, backend):
    use_backend(backend)
    phi = np.array(
        [[-180.0, 0.0, -170.0]]
    )  # -180 and 0 are seven sectors of 360/14 apart
    p = generate_partition(
        "phi", np.ones_like(phi, bool), phi, 2, phi_offset=0.0, symmetry_fold=14
    )
    labels = p["partition"][0]
    assert labels[0] == labels[1] != labels[2]


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_noise_around_a_sector_boundary_folds_to_the_first_bin(use_backend, backend):
    use_backend(backend)
    tiny = 2.0**-45  # -tiny and 90 - tiny are a quarter turn apart
    phi = np.array([[-tiny, 90.0 - tiny, 0.0, 45.0]])
    p = generate_partition(
        "phi", np.ones_like(phi, bool), phi, 2, phi_offset=0.0, symmetry_fold=4
    )
    labels = p["partition"][0]
    assert labels[0] == labels[1] == labels[2] != labels[3]


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_log_bins_keep_the_resolution_of_float32_input(use_backend, backend):
    use_backend(backend)
    lo = np.float32(1e30)
    q = np.array([[lo, np.nextafter(lo, np.float32(np.inf))]], dtype=np.float32)
    p = generate_partition("q", np.ones_like(q, bool), q, 2, style="logarithmic")
    assert p["partition"][0].tolist() == [1, 2]


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_fractional_sector_boundary_folds_to_the_first_bin(use_backend, backend):
    use_backend(backend)
    phi = np.array([[-180.0, -180.0 + 360.0 / 7, -170.0]])  # one sector of 360/7 apart
    p = generate_partition(
        "phi", np.ones_like(phi, bool), phi, 2, phi_offset=0.0, symmetry_fold=7
    )
    labels = p["partition"][0]
    assert labels[0] == labels[1] != labels[2]


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_float32_angle_below_the_seam_stays_there(use_backend, backend):
    use_backend(backend)
    phi = np.array([[180.0 - 2.0**-16, -180.0, -90.0]], dtype=np.float32)
    p = generate_partition("phi", np.ones_like(phi, bool), phi, 2, phi_offset=0.0)
    assert p["partition"][0].tolist() == [2, 1, 1]


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_a_huge_fold_keeps_exact_boundaries_together(use_backend, backend):
    use_backend(backend)
    fold = 4294967262
    phi = np.array(
        [[-180.0, 0.0, -180.0 + 180.0 / fold]]
    )  # two boundaries, one mid-sector
    p = generate_partition(
        "phi", np.ones_like(phi, bool), phi, 2, phi_offset=0.0, symmetry_fold=fold
    )
    labels = p["partition"][0]
    assert labels[0] == labels[1] != labels[2]


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_in_range_angle_next_to_the_seam_is_not_wrapped(use_backend, backend):
    use_backend(backend)
    phi = np.array([[np.nextafter(180.0, 0.0), -180.0, 180.0, -90.0]])
    p = generate_partition("phi", np.ones_like(phi, bool), phi, 2, phi_offset=0.0)
    assert p["partition"][0].tolist() == [2, 1, 1, 1]


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("style", ["linear", "logarithmic"])
def test_static_bins_nest_in_dynamic_bins(use_backend, backend, style):
    use_backend(backend)
    mask = np.ones_like(NEST_WITNESS, bool)
    dyn = generate_partition("q", mask, NEST_WITNESS, 7, style=style, subdivisions=3)
    sta = generate_partition("q", mask, NEST_WITNESS, 21, style=style)
    assert _nests(dyn["partition"], sta["partition"])
    assert dyn["num_pts"] == 7 and len(dyn["v_list"]) == 7
    rng = np.random.default_rng(1)
    for _ in range(50):  # values on and next to every edge
        lo, hi = np.sort(rng.uniform(0.001, 0.3, 2))
        n, k = int(rng.integers(2, 12)), int(rng.integers(2, 12))
        spacing = np.geomspace if style == "logarithmic" else np.linspace
        edges = spacing(lo, hi, n * k + 1)
        values = np.sort(np.concatenate([edges, np.round(edges, 12)]))[None, :]
        ones = np.ones_like(values, bool)
        dyn = generate_partition("q", ones, values, n, style=style, subdivisions=k)
        sta = generate_partition("q", ones, values, n * k, style=style)
        assert _nests(dyn["partition"], sta["partition"])


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("exponent", [-15, -200, 200])
def test_log_bins_at_extreme_magnitudes(use_backend, backend, exponent):
    use_backend(backend)
    x = np.array([[float(f"1e{exponent + i}") for i in range(4)]])
    pack = generate_partition("q", np.ones_like(x, bool), x, 3, style="logarithmic")
    assert pack["partition"].tolist() == [[1, 2, 3, 3]]
    np.testing.assert_allclose(
        pack["v_list"], np.sqrt(x[0, :-1]) * np.sqrt(x[0, 1:]), rtol=1e-9
    )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("a,b", [(1e20, 280.0), (180.0, -180.0), (-80.0, 280.0)])
def test_equivalent_offsets_give_identical_labels(use_backend, backend, a, b):
    use_backend(backend)
    ang = np.array([[-90.0, -45.0, 0.0, 45.0, 90.0]])
    mask = np.ones_like(ang, bool)
    for fold in (1, 4):
        pa = generate_partition("phi", mask, ang, 4, phi_offset=a, symmetry_fold=fold)
        pb = generate_partition("phi", mask, ang, 4, phi_offset=b, symmetry_fold=fold)
        assert np.array_equal(pa["partition"], pb["partition"])
        np.testing.assert_allclose(pa["v_list"], pb["v_list"])


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_log_bins_at_the_float_limits(use_backend, backend):
    use_backend(backend)
    big = np.full((1, 3), np.finfo(float).max)
    pack = generate_partition("q", big > 0, big, 2, style="logarithmic")
    assert pack["partition"].min() >= 1 and list(pack["v_list"]) == [big[0, 0]] * 2
    tiny = np.array(
        [[np.nextafter(0.0, 1.0), 1e-308, 1e-300]]
    )  # first value is subnormal
    pack = generate_partition("q", tiny > 0, tiny, 2, style="logarithmic")
    assert pack["partition"].tolist() == [[1, 2, 2]]
    assert np.all((pack["v_list"] >= tiny.min()) & (pack["v_list"] <= tiny.max()))


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_the_angular_seam_has_one_representation(use_backend, backend):
    use_backend(backend)
    ang = np.array([[-180.0, 0.0, 180.0]])
    p = generate_partition("phi", np.ones_like(ang, bool), ang, 3, phi_offset=0.0)[
        "partition"
    ]
    assert p[0, 0] == p[0, 2]


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_excluded_non_finite_angles_do_not_reach_the_trig(use_backend, backend):
    use_backend(backend)
    ang = np.array([[-42.0, 42.0, np.inf]])
    with np.errstate(invalid="raise"):
        out = generate_partition(
            "phi",
            np.array([[True, True, False]]),
            ang,
            2,
            phi_offset=45.0,
            symmetry_fold=2,
        )
    assert out["partition"][0, 2] == 0 and out["partition"][0, :2].min() >= 1


def test_combine_stays_exact_for_large_indices():
    p1 = {
        "partition": np.array([[100000001, 100000001]], np.uint32),
        "num_pts": 100000001,
        "v_list": np.zeros(1),
    }
    p2 = {
        "partition": np.array([[1, 2]], np.uint32),
        "num_pts": 100000000,
        "v_list": np.zeros(1),
    }
    out = combine_partitions(p1, p2)
    assert out["dynamic_index_mapping"].tolist() == [
        10000000000000000,
        10000000000000001,
    ]


@pytest.mark.parametrize("bad", [0, -1, 1.5, 2.0, True, False, None])
def test_subdivisions_must_be_a_positive_integer(bad):
    x = np.arange(8.0).reshape(2, 4)
    with pytest.raises(PartitionValidationError, match="subdivisions"):
        generate_partition("q", np.ones_like(x, bool), x, 2, subdivisions=bad)


def test_numpy_integer_subdivisions_are_accepted():
    x = np.arange(8.0).reshape(2, 4)
    mask = np.ones_like(x, bool)
    pack = generate_partition("q", mask, x, 2, subdivisions=np.int64(2))
    assert pack["num_pts"] == 2 and pack["partition"].tolist() == [
        [1, 1, 1, 1],
        [2, 2, 2, 2],
    ]


def test_logarithmic_q_phi_keeps_the_angle_axis_linear(kernel):
    kernel.mask[4, 4] = False  # q = 0 at the beam centre has no logarithm
    pack = kernel.compute_partition(
        dq_num=2, sq_num=4, dp_num=2, sp_num=4, style="logarithmic"
    )
    assert pack is not None  # negative phi stays labelled, so validation passes


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_float32_linear_map_is_binned_in_float64(use_backend, backend):
    use_backend(backend)
    q = np.array([[0.1, 0.2, 0.3]], np.float32)  # float32 0.2 is below the float64 edge
    pack = generate_partition("q", np.ones_like(q, bool), q, 2)
    assert pack["partition"].tolist() == [[1, 1, 2]]
    assert pack["v_list"].dtype == np.float64


@pytest.mark.parametrize(
    "dtype", ["uint8", "int16", "int32", "int64", "uint64", "float16", "float32"]
)
@pytest.mark.parametrize("style", ["linear", "logarithmic"])
def test_map_dtype_changes_nothing_on_either_backend(use_backend, dtype, style):
    pytest.importorskip("jax")
    x = np.arange(0, 101, dtype=dtype)[None, :]
    use_backend("numpy")
    ref = generate_partition("x", x > 0, x.astype(np.float64), 7, style=style)
    for backend in ("numpy", "jax"):
        use_backend(backend)
        pack = generate_partition("x", x > 0, x, 7, style=style)
        assert pack["v_list"].dtype == np.float64
        np.testing.assert_array_equal(pack["v_list"], ref["v_list"])
        np.testing.assert_array_equal(pack["partition"], ref["partition"])


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_non_boolean_mask_does_not_scale_the_labels(use_backend, backend):
    use_backend(backend)
    x = np.arange(1.0, 9.0)[None, :]
    mask = np.full(x.shape, 2, np.uint8)
    pack = generate_partition("x", mask, x, 2)
    assert pack["partition"].tolist() == [[1, 1, 1, 1, 2, 2, 2, 2]]


@pytest.mark.parametrize(
    "bad",
    [
        {"phi_offset": np.nan},
        {"phi_offset": np.inf},
        {"symmetry_fold": 2.5},
        {"symmetry_fold": np.nan},
        {"symmetry_fold": 2**32},
        {"symmetry_fold": 2**64},  # sector numbers overflow int64
    ],
)
@pytest.mark.parametrize("name", ["phi", "ephi"])
def test_bad_angular_settings_are_refused(name, bad):
    with pytest.raises(PartitionValidationError, match=next(iter(bad))):
        generate_partition(name, np.ones_like(WEDGE, bool), WEDGE, 4, **bad)


def test_a_numpy_integer_fold_is_accepted():
    mask = np.ones_like(WEDGE, bool)
    a = generate_partition("phi", mask, WEDGE, 4, symmetry_fold=np.int64(4))
    b = generate_partition("phi", mask, WEDGE, 4, symmetry_fold=4)
    np.testing.assert_array_equal(a["partition"], b["partition"])


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("name", ["phi", "ephi"])
def test_plus_and_minus_180_fold_alike_with_a_fractional_offset(
    use_backend, backend, name
):
    use_backend(backend)
    x = np.array([[-180.0, 180.0, 179.875, -179.875]])
    mask = np.ones_like(x, bool)
    rng = np.random.default_rng(0)
    cases = [(138.66, 13), *zip(rng.uniform(-360, 360, 200), rng.integers(1, 361, 200))]
    for offset, fold in cases:
        out = generate_partition(
            name, mask, x, 2, phi_offset=float(offset), symmetry_fold=int(fold)
        )
        assert out["partition"][0, 0] == out["partition"][0, 1], (offset, fold)


@pytest.mark.parametrize("fold", [0, -1, False])
def test_a_fold_below_one_is_refused_on_an_angular_axis(fold):
    with pytest.raises(PartitionValidationError, match="symmetry_fold"):
        generate_partition(
            "phi", np.ones_like(WEDGE, bool), WEDGE, 4, symmetry_fold=fold
        )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    ("axis", "style", "xmap", "labels", "centres"),
    [
        (
            "x",
            "linear",
            [1.0, 3.0, np.inf, -np.inf, np.nan],
            [1, 2, 0, 0, 0],
            [1.5, 2.5],
        ),
        ("x", "logarithmic", [1.0, 100.0, np.inf], [1, 2, 0], [10**0.5, 10**1.5]),
        ("phi", "linear", [10.0, 20.0, np.inf], [1, 2, 0], [12.5, 17.5]),
    ],
)
def test_non_finite_pixels_are_unlabelled_and_leave_the_range_alone(
    use_backend, backend, axis, style, xmap, labels, centres
):
    use_backend(backend)
    xmap = np.array([xmap])
    out = generate_partition(axis, np.ones(xmap.shape, bool), xmap, 2, style=style)
    assert out["partition"].tolist() == [labels]
    np.testing.assert_allclose(out["v_list"], centres, rtol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_a_mask_with_no_finite_value_is_a_validation_error(use_backend, backend):
    use_backend(backend)
    xmap = np.array([[np.inf, np.nan]])
    with pytest.raises(PartitionValidationError, match="finite"):
        generate_partition("x", np.ones(xmap.shape, bool), xmap, 2)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    ("xmap", "labels", "centres"),
    [
        ([1e300, 2e300], [1, 2], [1.25e300, 1.75e300]),
        ([-2e300, -1e300], [1, 2], [-1.75e300, -1.25e300]),
        (
            [-1.7e308, 0.0, 1.7e308],
            [1, 2, 2],
            [-0.85e308, 0.85e308],
        ),  # span > float max
        ([1.5e308, 1.7e308], [1, 2], [1.55e308, 1.65e308]),  # centre sum > float max
    ],
)
def test_values_near_the_float_limits_keep_their_bins(
    use_backend, backend, xmap, labels, centres
):
    use_backend(backend)
    xmap = np.array([xmap])
    # tests/conftest.py silences NumPy errors; an overflow is a wrong intermediate
    with np.errstate(all="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        out = generate_partition("x", np.ones(xmap.shape, bool), xmap, 2)
    assert out["partition"].tolist() == [labels]
    np.testing.assert_allclose(out["v_list"], centres, rtol=1e-12)


def test_round12_only_rounds_where_a_float64_has_a_twelfth_decimal():
    x, u = 1.5 * 2.0**960, 2.0**908  # u is the spacing of floats at x
    near = 10000.0  # floats here are 2**-39 apart; 1e12 times them is a rounding tie
    large = np.array(
        [x + 5 * u, x + 6 * u, near + 5 * 2.0**-39, near + 6 * 2.0**-39, 2.0**13, 1e300]
    )
    np.testing.assert_array_equal(_round12(large), large)  # neighbours stay apart
    assert _round12(np.array([0.1 + 4e-14]))[0] == 0.1  # below, it still rounds


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    ("offset", "fold"), [(None, 2), (0.0, 1), (0.0, 2), (25.0, 1), (25.0, 2)]
)
@pytest.mark.parametrize(
    ("huge", "bins"),
    [
        ([-150.0, 1.5e308, -1.5e308, 100.0], 4),
        ([-170.0, 2.0**60, -10.0], 2),  # 2**60 has the phase 136
    ],
)
def test_a_huge_finite_angle_folds_like_its_phase(
    use_backend, backend, offset, fold, huge, bins
):
    use_backend(backend)
    huge = np.array([huge])
    phase = np.fmod(huge, 360.0)  # exact, and the same angle modulo a turn
    phase = np.where(
        phase >= 180.0, phase - 360.0, np.where(phase < -180.0, phase + 360.0, phase)
    )
    mask = np.ones(huge.shape, bool)
    kw = {"symmetry_fold": fold, "phi_offset": offset}
    with np.errstate(all="raise"):
        got = generate_partition("phi", mask, huge, bins, **kw)
    want = generate_partition("phi", mask, phase, bins, **kw)
    assert got["partition"].tolist() == want["partition"].tolist()
    np.testing.assert_allclose(got["v_list"], want["v_list"], rtol=0, atol=1e-9)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_a_narrow_numpy_fold_does_not_overflow_the_sector_period(use_backend, backend):
    use_backend(backend)
    # the first two sit in one bin, 360/256 degrees apart: sector 0 and sector 1
    x = np.array([[-1e-15, 1.40625, 0.5]])
    mask = np.ones(x.shape, bool)
    got = generate_partition("phi", mask, x, 2, symmetry_fold=np.float16(256))
    want = generate_partition("phi", mask, x, 2, symmetry_fold=256)
    assert got["partition"].tolist() == want["partition"].tolist()
    np.testing.assert_array_equal(got["v_list"], want["v_list"])


def test_a_single_element_array_fold_is_a_validation_error():
    x = np.array([[10.0, 20.0]])
    with pytest.raises(PartitionValidationError, match="symmetry_fold"):
        generate_partition(
            "phi", np.ones(x.shape, bool), x, 2, symmetry_fold=np.array([[2]])
        )


def test_linspace_to_the_float_maximum_never_overflows():
    top = np.finfo(np.float64).max
    with np.errstate(all="raise"):
        edges = _linspace(
            0.0, top, 4
        )  # a finite span, but step * 3 would pass the maximum
    assert np.isfinite(edges).all() and edges[0] == 0.0 and edges[-1] == top


def test_midpoints_only_use_the_overflow_fallback_where_needed():
    tiny = 5e-324  # the smallest subnormal: halving it would underflow
    with np.errstate(all="raise"):
        mids = _midpoints(np.array([tiny, tiny]))
    assert mids.tolist() == [tiny]


def test_linspace_across_a_wide_span_keeps_a_subnormal_endpoint():
    tiny = 5e-324  # halving it would underflow
    with np.errstate(all="raise", under="ignore"):
        edges = _linspace(tiny, 1e300, 3)
    assert edges[0] == tiny and edges[-1] == 1e300 and np.isfinite(edges).all()
    with np.errstate(all="raise"):  # the endpoints themselves need no arithmetic
        assert _linspace(tiny, 1e300, 2).tolist() == [tiny, 1e300]
