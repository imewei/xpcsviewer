# tests/unit/simplemask/test_ellipse_partition.py
import dataclasses

import numpy as np
import pytest

from xpcsviewer.simplemask.ellipse import EllipseFit, ellipse_coordinates, fit_ellipse
from xpcsviewer.simplemask.partition_options import PartitionOptions
from xpcsviewer.simplemask.utils import (
    PartitionValidationError,
    check_consistency,
    generate_partition,
)


def _filled_ellipse(shape, x0, y0, a, b, angle_deg):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    c, s = np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))
    u = (xx - x0) * c + (yy - y0) * s
    v = -(xx - x0) * s + (yy - y0) * c
    return (u / a) ** 2 + (v / b) ** 2 <= 1.0  # a, b are semi-axes


def test_fit_recovers_rotated_ellipse():
    fit = fit_ellipse(_filled_ellipse((200, 240), 120.0, 90.0, 60.0, 25.0, 30.0))
    assert (fit.x0, fit.y0) == pytest.approx((120.0, 90.0), abs=0.5)
    assert fit.major == pytest.approx(120.0, rel=0.03) and fit.minor == pytest.approx(
        50.0, rel=0.03
    )
    assert fit.angle_deg % 180 == pytest.approx(30.0, abs=1.0)


def test_eq_is_one_on_rotated_boundary_points():
    fit = EllipseFit(x0=50.0, y0=40.0, angle_deg=30.0, major=40.0, minor=20.0, pixels=0)
    t = np.deg2rad(np.array([0.0, 90.0, 200.0]))
    c, s = np.cos(np.deg2rad(30.0)), np.sin(np.deg2rad(30.0))
    u, v = 20.0 * np.cos(t), 10.0 * np.sin(t)  # semi-axes 20, 10
    x, y = 50.0 + u * c - v * s, 40.0 + u * s + v * c
    eq, ephi = ellipse_coordinates(fit, x, y)
    np.testing.assert_allclose(eq, 1.0, rtol=1e-12)
    np.testing.assert_allclose(
        ephi, np.degrees(np.arctan2(v, u)), atol=1e-9
    )  # 0, 90, about -169.69


def test_ephi_range_is_degrees():
    fit = EllipseFit(x0=50.0, y0=40.0, angle_deg=30.0, major=40.0, minor=20.0, pixels=0)
    yy, xx = np.mgrid[:80, :100].astype(float)
    _, ephi = ellipse_coordinates(fit, xx, yy)
    assert (
        ephi.min() >= -180 and ephi.max() < 180 and np.abs(ephi).max() > np.pi
    )  # radians would stop at pi


def _points(*xy):
    region = np.zeros((16, 8), bool)
    for x, y in xy:
        region[y, x] = True
    return region


@pytest.mark.parametrize(
    "region",
    [
        np.eye(5, dtype=bool)[:1],  # 1 pixel
        np.ones((1, 5), bool),  # horizontal line
        _points(
            (0, 0), (1, 2), (2, 4)
        ),  # sloped lines: a float eigenvalue is not exactly 0
        _points(*[(k, 3 * k) for k in range(5)]),
    ],
)
def test_degenerate_region_is_rejected(region):
    with pytest.raises(PartitionValidationError):
        fit_ellipse(region)


@pytest.mark.parametrize("angle", [30.0, 90.0, 150.0])
def test_fit_angle_has_a_direction(angle):
    fit = fit_ellipse(_filled_ellipse((200, 240), 120.0, 90.0, 60.0, 25.0, angle))
    assert fit.angle_deg == pytest.approx(angle, abs=1.0)


def test_isotropic_region_and_centre_pixel():
    region = np.zeros((5, 5), bool)
    region[1:4, 1:4] = True
    fit = fit_ellipse(region)
    assert (fit.x0, fit.y0, fit.angle_deg) == (2.0, 2.0, 90.0)
    assert fit.major == pytest.approx(fit.minor)
    yy, xx = np.mgrid[:5, :5]
    eq, ephi = ellipse_coordinates(fit, xx, yy)
    assert eq[2, 2] == 0.0 and ephi[2, 2] == 0.0


def test_kernel_ellipse_partition_records_fit(kernel9):
    p = kernel9.compute_partition(
        options=PartitionOptions(
            axes=("eq", "ephi"), dq_num=2, sq_num=4, dp_num=2, sp_num=4
        )
    )
    assert p["map_names"] == ["eq", "ephi"] and p["map_units"] == ["1", "deg"]
    assert set(kernel9.partition_options["ellipse"]) == {
        "x0",
        "y0",
        "angle_deg",
        "major",
        "minor",
        "pixels",
    }


def test_ellipse_refuses_an_image_whose_moments_would_overflow():
    with pytest.raises(PartitionValidationError, match="too large"):
        fit_ellipse(np.broadcast_to(np.True_, (2, 3_000_000)))  # no allocation


def test_ellipse_with_offset_and_fold_follows_the_phi_rules(kernel9):
    opts = PartitionOptions(
        axes=("eq", "ephi"),
        dq_num=2,
        sq_num=4,
        dp_num=4,
        sp_num=8,
        phi_offset=45.0,
        symmetry_fold=4,
    )
    p = kernel9.compute_partition(options=opts)
    assert check_consistency(
        p["dynamic_roi_map"], p["static_roi_map"], p["mask"]
    )  # static nests in dynamic
    fit = EllipseFit(**kernel9.partition_options["ellipse"])
    _, ephi = ellipse_coordinates(fit, kernel9.qmap["x"], kernel9.qmap["y"])
    expected = generate_partition(
        "phi", p["mask"], ephi, 4, phi_offset=45.0, symmetry_fold=4, subdivisions=2
    )
    assert np.allclose(
        p["dynamic_v_list_dim1"], expected["v_list"]
    )  # stored folded centres
    plain = kernel9.compute_partition(
        options=dataclasses.replace(opts, phi_offset=0.0, symmetry_fold=1)
    )
    assert not np.array_equal(
        p["dynamic_roi_map"], plain["dynamic_roi_map"]
    )  # offset and fold took effect


def test_fit_ellipse_of_a_detector_sized_region():  # the second moments exceed 2**63
    fit = fit_ellipse(np.ones((2048, 4096), bool))
    assert (fit.x0, fit.y0, fit.angle_deg) == (2047.5, 1023.5, 0.0)
    assert fit.major == pytest.approx(4 * np.sqrt((4096**2 - 1) / 12))
    assert fit.minor == pytest.approx(4 * np.sqrt((2048**2 - 1) / 12))


def test_fit_angle_stays_below_180():  # Sxy < 0 far below Sxx - Syy: arctan2 rounds to -pi
    width = 1_000_001
    region = np.zeros((3, width), bool)
    region[:2] = True
    region[2, (width - 1) // 2 - 1] = True
    assert fit_ellipse(region).angle_deg == 0.0


@pytest.mark.parametrize("region", [np.True_, np.ones(5, bool), np.ones((2, 2, 2))])
def test_ellipse_refuses_a_region_that_is_not_2d(region):
    with pytest.raises(PartitionValidationError, match="2-D"):
        fit_ellipse(np.asarray(region))


@pytest.mark.parametrize(
    "region,message",
    [
        (np.eye(2, dtype=bool), r"2 pixel\(s\), fewer than 3$"),
        (np.eye(4, dtype=bool), "the 4 pixels are all on one line$"),
    ],
)
def test_degenerate_fit_names_its_cause(region, message):
    with pytest.raises(PartitionValidationError, match=message):
        fit_ellipse(region)


def test_ephi_keeps_a_tiny_angle_and_wraps_only_plus_180():
    fit = EllipseFit(x0=0.0, y0=0.0, angle_deg=0.0, major=2.0, minor=2.0, pixels=9)
    x = np.array([1.0, -1.0, -1.0, 0.0])
    y = np.array([1e-16, 0.0, -0.0, 0.0])
    _, ephi = ellipse_coordinates(fit, x, y)
    assert ephi.tolist() == [np.degrees(np.arctan2(1e-16, 1.0)), -180.0, -180.0, 0.0]


def test_ellipse_with_no_pixel_left_says_what_was_excluded(kernel9):
    kernel9.mask = np.zeros((9, 9), bool)
    with pytest.raises(PartitionValidationError, match="no pixel left"):
        kernel9.compute_partition("ellipse", 2, 4, 1, 1)
