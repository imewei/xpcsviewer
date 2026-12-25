"""Specular-spot reflection geometry (ported from pySimpleMask 56245b4)."""

import inspect
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xpcsviewer.backends import get_backend, set_backend
from xpcsviewer.simplemask.qmap import (
    E2KCONST,
    _reflection_qmap_core_xp,
    compute_qmap,
    compute_reflection_qmap,
)
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

ENERGY, PIX, DIST = 10.0, 1.0, 200.0  # keV, mm, mm
SHAPE, CENTER, SPEC = (201, 211), (100.0, 105.0), 50
ALPHA_I = 0.5 * np.rad2deg(np.arctan(SPEC * PIX / DIST))
K0 = 2 * np.pi / (E2KCONST / ENERGY)


def reflection_args(**override):
    args = dict(
        energy=ENERGY,
        center=CENTER,
        specular=(50.0, 105.0),
        shape=SHAPE,
        pix_dim=PIX,
        det_dist=DIST,
        alpha_i_deg=ALPHA_I,
    )
    return args | override


def reflection_metadata():
    return {
        "energy": ENERGY,
        "bcx": CENTER[1],
        "bcy": CENTER[0],
        "shape": SHAPE,
        "pix_dim": PIX,
        "det_dist": DIST,
        "alpha_i_deg": ALPHA_I,
        "specular_x": 105.0,
        "specular_y": 50.0,
    }


def test_q_magnitude_is_exact():
    q, _ = compute_reflection_qmap(**reflection_args(specular=(70.0, 145.0)))
    np.testing.assert_allclose(
        q["q"],
        2 * K0 * np.sin(np.deg2rad(q["TTH"]) / 2),
        rtol=1e-12,
        atol=1e-12,
    )


def test_q_components_match_ray_vector_construction():
    specular = (70.0, 145.0)
    q, _ = compute_reflection_qmap(**reflection_args(specular=specular))
    up = np.subtract(specular, CENTER) / np.linalg.norm(np.subtract(specular, CENTER))
    right = np.array([up[1], -up[0]])  # (row, col)
    offset = np.moveaxis(np.indices(SHAPE), 0, -1) - np.array(CENTER)
    # lab frame: x along the beam, y along the horizon, z along the projected normal
    ray = np.stack(
        [np.full(SHAPE, DIST), offset @ right * PIX, offset @ up * PIX], axis=-1
    )
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    a = np.deg2rad(ALPHA_I)
    sample = np.array(
        [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    )
    expected = K0 * (ray - np.array([1.0, 0.0, 0.0])) @ sample.T
    for i, key in enumerate(("qx", "qy", "qz")):
        np.testing.assert_allclose(q[key], expected[..., i], rtol=1e-12, atol=1e-12)


def test_specular_spot_reflects_at_alpha_i():
    sp = (50, 105)
    q, _ = compute_reflection_qmap(**reflection_args(specular=sp))
    assert q["alpha_f"][sp] == pytest.approx(ALPHA_I)
    assert q["alpha_f"][100, 105] == pytest.approx(-ALPHA_I)
    assert q["qr"][sp] == pytest.approx(0.0, abs=1e-12)


def test_specular_below_center_flips_normal():
    above, _ = compute_reflection_qmap(**reflection_args(specular=(50.0, 105.0)))
    below, _ = compute_reflection_qmap(**reflection_args(specular=(150.0, 105.0)))
    # mirroring the specular spot about the centre row mirrors the map about that row
    np.testing.assert_allclose(
        below["alpha_f"], above["alpha_f"][::-1], rtol=1e-9, atol=1e-12
    )


def test_tilted_specular_rotates_qmap():
    r, c = int(CENTER[0]), int(CENTER[1])
    upright, _ = compute_reflection_qmap(**reflection_args(specular=(r - 50.0, c)))
    tilted, _ = compute_reflection_qmap(
        **reflection_args(specular=(r - 30.0, c + 40.0))
    )
    # "up" along (-3, 4)/5 in (row, col): the upright offset (a, b) lands at
    # (0.6a + 0.8b, -0.8a + 0.6b)
    offsets = [(-50, 0), (-25, 0), (0, 25), (0, -25), (-10, 15), (20, -5), (35, 40)]
    for a, b in offsets:
        ta, tb = round(0.6 * a + 0.8 * b), round(-0.8 * a + 0.6 * b)
        for key in upright:
            if key in ("x", "y"):
                continue
            assert tilted[key][r + ta, c + tb] == pytest.approx(
                upright[key][r + a, c + b], abs=1e-9
            ), (key, a, b)
    assert tilted["alpha_f"][r - 30, c + 40] == pytest.approx(ALPHA_I)


def test_tilted_qmap_numpy_jax_equivalence():
    previous = get_backend().name
    maps = []
    try:
        for backend in ("numpy", "jax"):
            set_backend(backend)
            compute_reflection_qmap.cache_clear()  # the cache ignores the backend
            maps.append(
                compute_reflection_qmap(**reflection_args(specular=(70.0, 145.0)))[0]
            )
    finally:
        set_backend(previous)
        compute_reflection_qmap.cache_clear()
    numpy_map, jax_map = maps
    for key in numpy_map:
        np.testing.assert_allclose(
            jax_map[key], numpy_map[key], rtol=1e-10, atol=1e-10, err_msg=key
        )


def _core(mode, v, h, *rest):
    """The kernel on NumPy, on eager JAX, or compiled as the engine runs it."""
    if mode == "numpy":
        return _reflection_qmap_core_xp(np, K0, v, h, *rest)
    core = partial(_reflection_qmap_core_xp, jnp, K0)
    return (jax.jit(core) if mode == "jit" else core)(
        jnp.asarray(v), jnp.asarray(h), *rest
    )


@pytest.mark.parametrize("residual", [3e-17, -3e-17, -0.0])
@pytest.mark.parametrize("mode", ["numpy", "jax", "jit"])
def test_phi_on_the_branch_cut_is_minus_180(mode, residual):
    # one pixel left of the beam center, with a rounding residue in v_off
    v, h = np.array([-0.0]), np.array([25.0])
    phi = _core(mode, v, h, 1.0, residual, DIST / PIX, ALPHA_I)[0]
    assert float(phi[0, 0]) == -180.0


@pytest.mark.parametrize("residual", [3e-17, -3e-17, -0.0])
@pytest.mark.parametrize("mode", ["numpy", "jax", "jit"])
def test_tth_on_the_branch_cut_is_minus_180(mode, residual):
    # a ray pointing backwards along x, with a rounding residue in h_off
    v, h = np.array([-100.0]), np.array([0.0])
    tth = _core(mode, v, h, 1.0, residual, 1.0, 45.0)[2]
    assert float(tth[0, 0]) == -180.0


def test_phi_is_positive_up_and_right():
    q, _ = compute_reflection_qmap(**reflection_args())
    assert q["phi"][90, 115] == pytest.approx(45.0)


def test_x_y_are_pixel_indices():
    q, _ = compute_reflection_qmap(**reflection_args())
    assert np.array_equal(q["x"][0], np.arange(SHAPE[1]))
    assert np.array_equal(q["y"][:, 0], np.arange(SHAPE[0]))


@pytest.mark.parametrize("missing", ["alpha_i_deg", "specular_x", "specular_y"])
def test_compute_qmap_reflection_requires(missing):
    md = reflection_metadata()
    del md[missing]
    with pytest.raises(ValueError, match=missing):
        compute_qmap("Reflection", md)


@pytest.mark.parametrize("alpha", [0.0, -0.1, 90.0, float("nan")])
def test_bad_incident_angle_rejected(alpha):
    with pytest.raises(ValueError, match="^alpha_i_deg must"):
        compute_reflection_qmap(**reflection_args(alpha_i_deg=alpha))


def test_specular_on_center_rejected():
    with pytest.raises(ValueError, match="undefined"):
        compute_reflection_qmap(**reflection_args(specular=CENTER))


@pytest.mark.parametrize(
    "bad",
    [
        {"energy": 0.0},
        {"energy": -1.0},
        {"energy": float("nan")},
        {"pix_dim": 0.0},
        {"pix_dim": -1.0},
        {"det_dist": 0.0},
        {"det_dist": -5.0},
        {"det_dist": float("inf")},
        {"shape": (0, 10)},
        {"shape": (10.5, 10)},
        {"shape": (True, 10)},
        {"shape": (10,)},
        {"shape": ((1, 2), 3)},
        {"shape": 5},
        {"shape": {2: 99, 3: 99}},
        {"shape": {2, 3}},
        {"energy": 10**400},
        {"pix_dim": 10**400},
        {"det_dist": 10**400},
        {"center": (float("nan"), 1.0)},
        {"center": (1.0,)},
        {"center": (100.0, True)},
        {"specular": (np.False_, 105.0)},
        {"center": (100.0, np.array(True))},
        {"center": np.ma.array([100.0, 105.0], mask=[False, True])},
        {"center": ((1.0, 2.0), 3.0)},
        {"specular": (float("inf"), 1.0)},
        {"specular": (1.0, 2.0, 3.0)},
    ],
)
def test_invalid_geometry_rejected(bad):
    with pytest.raises(ValueError, match=f"^{next(iter(bad))} must"):
        compute_reflection_qmap(**reflection_args(**bad))


def test_signature_has_no_defaults():
    sig = inspect.signature(inspect.unwrap(compute_reflection_qmap))
    assert all(p.default is inspect.Parameter.empty for p in sig.parameters.values())


def test_failed_reflection_read_data_keeps_previous_dataset():
    kernel = SimpleMaskKernel()
    md = reflection_metadata() | {"stype": "Reflection"}
    assert kernel.read_data(np.ones(SHAPE), md)
    before = (kernel.detector_image, kernel.metadata, kernel.qmap, kernel.mask)

    del md["specular_x"]
    with pytest.raises(ValueError, match="specular_x"):
        kernel.read_data(np.zeros(SHAPE), md)

    after = (kernel.detector_image, kernel.metadata, kernel.qmap, kernel.mask)
    assert all(a is b for a, b in zip(after, before, strict=True))


def test_compute_qmap_passes_reflection_keys_through():
    # an off-axis spot, so a swapped row/column or a fixed alpha_i changes values
    md = reflection_metadata() | {"specular_x": 145.0, "specular_y": 70.0}
    got, _ = compute_qmap("Reflection", md)
    want, _ = compute_reflection_qmap(**reflection_args(specular=(70.0, 145.0)))
    assert got.keys() == want.keys()
    for key in want:
        np.testing.assert_array_equal(got[key], want[key], err_msg=key)


def test_sequence_inputs_equal_tuple_inputs():
    got, _ = compute_reflection_qmap(
        **reflection_args(
            center=list(CENTER), specular=[50.0, 105.0], shape=list(SHAPE)
        )
    )
    want, _ = compute_reflection_qmap(**reflection_args())
    np.testing.assert_array_equal(got["q"], want["q"])


@pytest.mark.parametrize("key", ["energy", "bcx", "bcy", "det_dist", "pix_dim"])
def test_reflection_read_data_takes_no_geometry_default(key):
    kernel = SimpleMaskKernel()
    md = reflection_metadata() | {"stype": "Reflection"}
    del md[key]
    with pytest.raises(ValueError, match=key):
        kernel.read_data(np.ones(SHAPE), md)
    assert kernel.qmap is None


@pytest.mark.parametrize("key", ["energy", "det_dist", "alpha_i_deg"])
def test_float32_scalar_is_evaluated_in_float64(key):
    value = np.float32(reflection_args()[key] + 0.1)
    # float32 and float hash alike, so the cache would hide a difference
    compute_reflection_qmap.cache_clear()
    want, _ = compute_reflection_qmap(**reflection_args(**{key: float(value)}))
    compute_reflection_qmap.cache_clear()
    got, _ = compute_reflection_qmap(**reflection_args(**{key: value}))
    for name in want:
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)


LOW, HIGH = 1e-6, 1e9  # the supported domain


@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_common_length_scale_does_not_change_the_map(scale):
    args = reflection_args(center=(0.0, 0.0), specular=(-1.0, 0.0), shape=(3, 2))
    want, _ = compute_reflection_qmap(**args | {"pix_dim": 1.0, "det_dist": 1.0})
    got, _ = compute_reflection_qmap(**args | {"pix_dim": scale, "det_dist": scale})
    for name in want:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-12, atol=1e-12)


def test_only_the_direction_to_a_far_specular_spot_matters():
    args = reflection_args(center=(0.0, 0.0), specular=(-1.0, 0.0), shape=(3, 2))
    want, _ = compute_reflection_qmap(**args)
    got, _ = compute_reflection_qmap(**args | {"specular": (-1e8, 0.0)})
    for name in want:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-12, atol=1e-12)


def _maps_on_both_backends(args):
    previous = get_backend().name
    maps = []
    try:
        for backend in ("numpy", "jax"):
            set_backend(backend)
            compute_reflection_qmap.cache_clear()
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                maps.append(compute_reflection_qmap(**args)[0])
    finally:
        set_backend(previous)
        compute_reflection_qmap.cache_clear()
    return maps


@pytest.mark.parametrize("alpha_i_deg", [1e-3, 89.999])
@pytest.mark.parametrize(
    "center, specular",
    [
        ((0.0, 0.0), (-1e-6, 0.0)),
        ((0.0, 0.0), (-0.2 * HIGH, 0.0)),
        ((0.5 * HIGH, 0.5 * HIGH), (-0.2 * HIGH, 0.0)),
    ],
    ids=["near", "far-spot", "far-center"],
)
@pytest.mark.parametrize(
    "pix_dim, det_dist",
    [(1.0, LOW), (1.0, HIGH), (LOW, LOW), (HIGH, HIGH)],
    ids=["short", "long", "tiny-units", "huge-units"],
)
@pytest.mark.parametrize("energy", [LOW, HIGH], ids=["low-energy", "high-energy"])
def test_corners_of_the_domain_are_finite_and_agree(
    energy, pix_dim, det_dist, center, specular, alpha_i_deg
):
    args = reflection_args(
        energy=energy,
        pix_dim=pix_dim,
        det_dist=det_dist,
        center=center,
        specular=specular,
        shape=(3, 2),
        alpha_i_deg=alpha_i_deg,
    )
    numpy_map, jax_map = _maps_on_both_backends(args)
    k0 = 2 * np.pi / (E2KCONST / energy)
    for name, want in numpy_map.items():
        assert np.isfinite(want).all(), name
        # q has an absolute rounding floor of about k0 * eps; angles are in deg
        atol = 1e-10 * k0 if name.startswith("q") else 1e-10
        np.testing.assert_allclose(
            jax_map[name], want, rtol=1e-10, atol=atol, err_msg=name
        )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    "override, name",
    [
        ({"energy": LOW / 2}, "energy"),
        ({"energy": HIGH * 2}, "energy"),
        ({"pix_dim": 1.0, "det_dist": LOW / 2}, "det_dist"),
        ({"pix_dim": 1.0, "det_dist": HIGH * 2}, "det_dist"),
        ({"pix_dim": 1e-308, "det_dist": 1e308}, "det_dist"),
        ({"pix_dim": 1e308, "det_dist": 1e-308}, "det_dist"),
        ({"center": (HIGH * 2, 0.0)}, "center"),
        ({"specular": (-HIGH * 2, 0.0)}, "specular"),
    ],
)
def test_outside_the_domain_is_refused_by_both_backends(backend, override, name):
    previous = get_backend().name
    set_backend(backend)
    try:
        with pytest.raises(ValueError, match=f"^{name}"):
            compute_reflection_qmap(**reflection_args(**override))
    finally:
        set_backend(previous)


def test_one_pixel_is_resolved_at_the_longest_distance():
    q, _ = compute_reflection_qmap(
        **reflection_args(
            center=(0.0, 0.0),
            specular=(-1.0, 0.0),
            shape=(2, 1),
            pix_dim=1.0,
            det_dist=HIGH,
        )
    )
    assert q["q"][0, 0] == pytest.approx(0.0, abs=1e-12 * K0)
    assert q["q"][1, 0] == pytest.approx(K0 / HIGH, rel=1e-6)


def test_direct_beam_has_no_momentum_transfer_near_normal_incidence():
    q, _ = compute_reflection_qmap(**reflection_args(alpha_i_deg=89.9999999))
    direct = (100, 105)
    for name in ("qx", "qy", "qz", "qr", "q"):
        assert q[name][direct] == pytest.approx(0.0, abs=1e-12), name
    assert q["alpha_f"][direct] == pytest.approx(-89.9999999, abs=1e-9)
