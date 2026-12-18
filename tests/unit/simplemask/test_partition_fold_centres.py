"""With a symmetry fold above 1 a reported bin centre lies inside its own bin.

Membership is the digitizer's verdict on the folded coordinate (closed range, then
the rounded edges). The oracle is built only from the original pixels. One
definition is shared with production on purpose: ``fold_coord`` repeats
``_fold_angles`` line for line, because the folded coordinate IS the digitizer's
float arithmetic, so the reference for the labels is that pipeline. The
independence is in the bin edges (``np.linspace`` on the rounded range), the rounded
grid classification (``np.digitize``, closed range) and the membership procedure
(label of the folded centre against the bin id).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from xpcsviewer.backends import reset_backend, set_backend
from xpcsviewer.simplemask import utils
from xpcsviewer.simplemask.utils import PartitionValidationError, generate_partition

K = 2**31  # a huge even fold: folded coordinates have the granularity of ulp(180)
L = 360.0 / K
T = 2.0**-46
EPS45 = 2.0**-45


@pytest.fixture(autouse=True, params=["numpy", "jax"])
def backend(request: pytest.FixtureRequest) -> Iterator[str]:
    if request.param == "jax":
        pytest.importorskip("jax")
    reset_backend()
    set_backend(request.param)
    yield request.param
    reset_backend()


def run(
    angles: list[float],
    fold: int,
    bins: int,
    offset: float | None = None,
    subdivisions: int = 1,
    style: str = "linear",
    mask: list[bool] | None = None,
) -> dict[str, Any]:
    phi = np.array([angles], dtype=np.float64)
    keep = np.ones(phi.shape, bool) if mask is None else np.array([mask], bool)
    return generate_partition(
        "phi",
        keep,
        phi,
        bins,
        style=style,
        phi_offset=offset,
        symmetry_fold=fold,
        subdivisions=subdivisions,
    )


# --- the independent oracle -------------------------------------------------


def _rnd(x: Any) -> np.ndarray:
    """12 decimals below 2**13, the value itself above (the digitizer's contract)."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(np.abs(x) < 2.0**13, np.round(x, 12), x)


def fold_coord(angle: Any, fold: int, offset: float | None) -> np.ndarray:
    """Folded coordinate of angles within one turn (the test inputs are)."""
    a = np.asarray(angle, dtype=np.float64)
    if offset is not None:
        off = offset % 360.0
        a = np.where(a == 180.0, -180.0, a) + off
        a = np.where((a >= 180.0) | (a < -180.0), np.mod(a + 180.0, 360.0) - 180.0, a)
        a = np.where(a >= 180.0, a - 360.0, a)
    if fold > 1:
        part = np.mod((a + 180.0) * fold, 360.0)
        a = np.where(360.0 - part < 1e-9, 0.0, part) / fold
    return a


class Grid:
    """The fixed rounded grid of one input, built from its original pixels only."""

    def __init__(self, angles, mask, fold, offset, num_pts, subdivisions, style):
        self.fold, self.offset, self.num_pts = fold, offset, num_pts
        self.sub, self.log = subdivisions, style == "logarithmic"
        f = fold_coord(angles, fold, offset)
        self.eligible = np.asarray(mask, bool) & np.isfinite(f)
        if self.log:
            self.eligible &= f > 0
            f = np.log10(np.where(self.eligible, f, 1.0))
        self.x = f
        fmin, fmax = f[self.eligible].min(), f[self.eligible].max()
        self.n_fine = num_pts * subdivisions
        self.fine_r = _rnd(np.linspace(fmin, fmax, self.n_fine + 1))
        self.lo, self.hi = float(_rnd(fmin)), float(_rnd(fmax))

    def label_of_coordinate(self, x: float) -> int:
        xr = float(_rnd(x))
        if not self.lo <= xr <= self.hi:
            return 0
        if xr == self.hi:
            return self.num_pts
        return int(np.digitize(xr, self.fine_r[:: self.sub]))

    def label_of_centre(self, centre: float) -> int:
        x = float(fold_coord(centre, self.fold, self.offset))
        if self.log:
            if x <= 0:
                return 0
            x = float(np.log10(x))
        return self.label_of_coordinate(x)

    def pixel_labels(self) -> np.ndarray:
        return np.array(
            [
                self.label_of_coordinate(x) if ok else 0
                for x, ok in zip(self.x, self.eligible, strict=True)
            ]
        )


def _assert_centres(result, angles, mask, fold, offset, subdivisions, style):
    num_pts = result["num_pts"]
    grid = Grid(
        np.asarray(angles, float), mask, fold, offset, num_pts, subdivisions, style
    )
    labels = result["partition"].ravel()
    np.testing.assert_array_equal(labels, grid.pixel_labels())  # the oracle itself
    for b in range(1, num_pts + 1):
        centre = result["v_list"][b - 1]
        if (labels == b).any():
            assert grid.label_of_centre(centre) == b, (b, centre)
        else:
            assert centre == 0.0 and not np.signbit(centre), (b, centre)


# --- witnesses --------------------------------------------------------------


def test_witness_a_centre_comes_from_one_physical_copy() -> None:
    angles = [-180.0, 1.0, 119.0, 59.0]
    result = run(angles, 3, 5)

    np.testing.assert_array_equal(result["partition"], [[1, 3, 3, 5]])
    np.testing.assert_allclose(
        result["v_list"], [-180.0, 0.0, 1.0, 0.0, 59.0], rtol=0, atol=1e-10
    )
    _assert_centres(result, angles, [True] * 4, 3, None, 1, "linear")


def test_witness_b_prefers_the_more_populated_copy() -> None:
    angles = [-180.0, 1.0, 119.0, 40.0]
    result = run(angles, 3, 2)

    np.testing.assert_array_equal(result["partition"], [[1, 2, 2, 2]])
    np.testing.assert_allclose(result["v_list"], [-180.0, 20.5], rtol=0, atol=1e-10)


def test_valid_split_bin_keeps_its_legacy_centre_byte_for_byte() -> None:
    result = run([-180.0, 1.0, 1.0, 119.0, 59.0], 3, 1)

    np.testing.assert_array_equal(result["partition"], [[1, 1, 1, 1, 1]])
    assert result["v_list"].tobytes() == np.array([45.0]).tobytes()


def test_copy_zero_is_preferred_before_the_larger_count() -> None:
    # bin 2: one pixel in copy 0 (-119) and two in copy 1 (-1, -1); the legacy centre
    # -40.33 folds to 19.67, below the folded pixels 59 and 61
    angles = [-180.0, -119.0, -1.0, -1.0]
    result = run(angles, 3, 2)

    np.testing.assert_array_equal(result["partition"], [[1, 2, 2, 2]])
    np.testing.assert_allclose(result["v_list"], [-180.0, -119.0], rtol=0, atol=1e-9)


def test_single_pixel_at_huge_even_fold_reports_its_own_coordinate() -> None:
    angle = -EPS45
    result = run([angle], K, 1)

    centre = result["v_list"][0]
    # the bin is one point, 1.67638035e-07 = L - 2**-45; the legacy centre folds to 0
    assert abs(fold_coord(centre, K, None) - fold_coord(angle, K, None)) <= (
        4 * np.spacing(180.0)
    )
    _assert_centres(result, [angle], [True], K, None, 1, "linear")


@pytest.mark.parametrize("style", ["linear", "logarithmic"])
def test_deterministic_fallback_witness_reports_the_pixel_angle(style: str) -> None:
    # every copy mean reconstructs -1.0, which folds to 0 (outside the range)
    angle = -1.0 - T
    with np.errstate(divide="raise", invalid="raise", over="raise", under="ignore"):
        result = run([angle], K, 1, offset=1.0 - T, style=style)

    assert result["v_list"][0] == angle


def test_two_pixel_fallback_measures_distance_in_the_input_frame() -> None:
    a = -1.0 - T
    b = a - L
    result = run([a, b], K, 1, offset=1.0 - T)

    assert result["v_list"][0] == b  # an offset-frame distance would pick a
    _assert_centres(result, [a, b], [True, True], K, 1.0 - T, 1, "linear")


@pytest.mark.parametrize(
    "order",
    [(0, 3, 1, 2), (3, 0, 2, 1), (2, 3, 0, 1), (1, 2, 3, 0)],
    ids=["unrelated-first", "unrelated-second", "unrelated-third", "unrelated-last"],
)
def test_fallback_pixels_reach_the_selector_in_flat_index_order(
    order: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    # No exact tie can be built end to end (see the report: the fallback fires only
    # when the centre folds to 0, and a pixel above it then lands in another bin), so
    # the tie rule is pinned by the direct selector tests; this pins the wiring that
    # rule depends on: bin 2's pixels arrive in flat-index order, whatever the values
    # and whatever unrelated bin-1 pixel lies between them, and the nearest one wins.
    u = 2.0**-52
    flat = [-1.0 + 2.0**-30 + T, -1.0 - 3 * u, -1.0 - u, -1.0 - T]  # [0] is in bin 1
    angles = [flat[i] for i in order]
    seen: list[list[np.ndarray]] = []
    real = utils._select_centres

    def spy(copy_means, copy_ok, bin_pixel_angles):
        seen.append([np.array(p) for p in bin_pixel_angles])
        return real(copy_means, copy_ok, bin_pixel_angles)

    monkeypatch.setattr(utils, "_select_centres", spy)
    result = run(angles, K, 2, offset=1.0 - T)

    np.testing.assert_array_equal(
        result["partition"], [[1 if x == flat[0] else 2 for x in angles]]
    )
    assert len(seen) == 1  # only bin 2 fails membership; its centre -1.0 folds to 0
    assert len(seen[0]) == 1
    np.testing.assert_array_equal(seen[0][0], [x for x in angles if x != flat[0]])
    assert result["v_list"][1] == -1.0 - u
    _assert_centres(result, angles, [True] * 4, K, 1.0 - T, 1, "linear")


def test_even_fold_float_case_keeps_both_centres_in_their_bins() -> None:
    angles = [0.0, -EPS45, -EPS45, L - 2.0**-43]
    result = run(angles, K, 2)

    np.testing.assert_array_equal(result["partition"], [[1, 2, 2, 2]])
    _assert_centres(result, angles, [True] * 4, K, None, 1, "linear")


def test_logarithmic_bin_keeps_a_centre_inside_its_log_bin() -> None:
    angles = [-179.0, -170.0, -100.0]  # folded 1, 10, 80
    result = run(angles, 2, 3, style="logarithmic")

    np.testing.assert_array_equal(result["partition"], [[1, 2, 3]])
    np.testing.assert_allclose(result["v_list"], angles, rtol=0, atol=1e-10)
    _assert_centres(result, angles, [True] * 3, 2, None, 1, "logarithmic")


def test_huge_fold_cluster_keeps_its_centres_in_their_bins() -> None:
    angles = [-20 * EPS45, -19 * EPS45]
    result = run(angles, K, 6)

    _assert_centres(result, angles, [True] * 2, K, None, 1, "linear")


@pytest.mark.parametrize(
    ("angles", "fold", "offset", "bins", "subdivisions"),
    [
        ([-90 + EPS45 * x for x in (-68, -52, -115)], 3, 17.0, 7, 1),
        ([179 + EPS45 * x for x in (-36, 43, 145)], K, 315.0, 8, 2),
    ],
    ids=["fold3-offset17", "huge-fold-offset315-subdivided"],
)
def test_rounding_boundary_witnesses_classify_into_their_bins(
    angles: list[float], fold: int, offset: float, bins: int, subdivisions: int
) -> None:
    result = run(angles, fold, bins, offset=offset, subdivisions=subdivisions)

    _assert_centres(
        result, angles, [True] * len(angles), fold, offset, subdivisions, "linear"
    )


# --- the offset is normalised once ------------------------------------------


def test_offset_is_normalised_once_for_every_fold_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[float | None] = []
    real = utils._fold_angles

    def spy(values, binned, phi_offset, symmetry_fold):
        seen.append(phi_offset)
        return real(values, binned, phi_offset, symmetry_fold)

    monkeypatch.setattr(utils, "_fold_angles", spy)
    result = run([0.0, -EPS45], K, 2, offset=-(2.0**-50))

    assert len(seen) >= 2  # the pixels and the centre check
    assert set(seen) == {360.0}  # (-2**-50) % 360.0; a second % gives 0.0
    np.testing.assert_array_equal(result["partition"], [[2, 2]])  # recorded on base


# --- the pure helpers -------------------------------------------------------


def test_select_centres_takes_the_pixel_when_nothing_else_is_a_member() -> None:
    out = utils._select_centres(
        [np.array([10.0, 20.0])],
        [np.array([False, False])],
        [np.array([30.0, 11.0, 50.0])],
    )

    np.testing.assert_array_equal(out, [11.0])  # nearest the first copy mean (10.0)


def test_select_centres_takes_the_first_member_copy_mean() -> None:
    out = utils._select_centres(
        [np.array([10.0, 20.0, 30.0])],
        [np.array([False, True, True])],
        [np.array([9.0])],
    )

    np.testing.assert_array_equal(out, [20.0])


def test_select_centres_first_pixel_is_not_always_the_nearest() -> None:
    out = utils._select_centres(
        [np.array([100.0])],
        [np.array([False])],
        [np.array([0.0, 40.0, 99.0, 60.0])],
    )

    np.testing.assert_array_equal(out, [99.0])


def test_select_centres_ties_go_to_the_lowest_flat_index() -> None:
    out = utils._select_centres(
        [np.array([100.0])],
        [np.array([False])],
        [np.array([90.0, 110.0, 90.0])],
    )

    np.testing.assert_array_equal(out, [90.0])
    first = utils._select_centres(
        [np.array([100.0])],
        [np.array([False])],
        [np.array([110.0, 90.0])],
    )
    np.testing.assert_array_equal(first, [110.0])


def test_select_centres_rounded_tie_pair_picks_the_first() -> None:
    # 2 + 2**-52 and 2 are the same binary64 distance: documented as a tie
    pair = np.array([1.0 + 2.0**-52, 1.0])
    out = utils._select_centres(
        [np.array([-1.0])],
        [np.array([False])],
        [pair],
    )

    assert out[0] == pair[0]


def test_select_centres_seam_pair_picks_the_strictly_nearer_across_the_seam() -> None:
    pair = np.array([179.0, 179.0 + EPS45])
    out = utils._select_centres(
        [np.array([-179.0])],
        [np.array([False])],
        [pair],
    )

    assert out[0] == pair[1]


def test_select_centres_prefers_the_strictly_nearer_of_two_close_pixels() -> None:
    pair = np.array([-1.0 - T, -1.0 - T + 2.0**-52])  # one grid cell, same coordinate
    out = utils._select_centres(
        [np.array([-1.0])],
        [np.array([False])],
        [pair],
    )

    assert out[0] == pair[1]


# --- the host classifier agrees with the production labels ------------------


def test_classify_centres_pins_fractional_edges() -> None:
    angles = [-179.75, -179.25]
    result = run(angles, 3, 2)
    np.testing.assert_array_equal(result["partition"], [[1, 2]])

    grid = Grid(np.array(angles), [True, True], 3, None, 2, 1, "linear")
    np.testing.assert_array_equal(grid.fine_r, [0.25, 0.5, 0.75])
    labels = utils._classify_centres(
        grid.x[grid.eligible], grid.fine_r, grid.hi, grid.n_fine, 1
    )
    assert labels.dtype == np.uint32
    np.testing.assert_array_equal(labels, [1, 2])


def test_masked_pixel_keeps_label_zero_and_never_a_candidate() -> None:
    result = run([-180.0, 10.0], 2, 1, mask=[True, False])

    np.testing.assert_array_equal(result["partition"], [[1, 0]])


def test_unlabelled_pixels_keep_label_zero_in_every_style() -> None:
    angles = [-180.0, -170.0, float("nan"), -100.0, 180.0]
    # folded values 0, 10, nan, 80, 0: the log path leaves the two zeros unlabelled
    result = run(angles, 2, 2, style="logarithmic")

    np.testing.assert_array_equal(result["partition"], [[0, 1, 0, 2, 0]])
    assert (result["v_list"] != 0).all()


def _cases(count: int, seed: int = 20261218) -> Iterator[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    folds = [2, 3, 4, 5, 6, 7, 8, 9, K]
    offsets: list[float | None] = [None, 0.0, 17.0, 90.0, -45.0, 359.5]
    n = 12
    for _ in range(count):
        fold = folds[int(rng.integers(len(folds)))]
        offset = offsets[int(rng.integers(len(offsets)))]
        num_pts = int(rng.integers(1, 10))
        sub = int(rng.integers(1, 4))
        style = "logarithmic" if rng.random() < 0.2 else "linear"
        kind = int(rng.integers(3))
        if kind == 0:
            ang = rng.uniform(-180.0, 180.0, n)
        elif kind == 1:  # one clustered group
            width = 360.0 / fold * float(rng.choice([1.0, 0.05, 1e-6]))
            if fold == K:
                width = 200 * EPS45
            ang = rng.uniform(-180.0, 180.0) + rng.uniform(-1.0, 1.0, n) * width
            if fold == K:
                ang = np.round(ang / EPS45) * EPS45
        else:  # on the shared bin edges of the folded coordinate, in some copy
            edge = rng.integers(0, num_pts + 1, n) * 360.0 / (fold * num_pts)
            copy = rng.integers(0, min(fold, 5), n) * 360.0 / fold
            ang = -180.0 + edge + copy - (0.0 if offset is None else offset)
            ang = (ang + 180.0) % 360.0 - 180.0
        ang = np.clip(ang, -180.0, 180.0)
        if rng.random() < 0.5:
            ang[:3] = [-180.0, 180.0, 180.0 - 1e-12]
        keep = rng.random(n) > 0.15
        keep[n - 1] = True
        yield {
            "angles": [float(x) for x in ang],
            "mask": [bool(x) for x in keep],
            "fold": fold,
            "offset": offset,
            "num_pts": num_pts,
            "subdivisions": sub,
            "style": style,
        }


def _run_case(case: dict[str, Any]) -> dict[str, Any] | None:
    """Run a case; only a logarithmic input with no eligible pixel may raise."""

    def call() -> dict[str, Any]:
        return run(
            case["angles"],
            case["fold"],
            case["num_pts"],
            case["offset"],
            case["subdivisions"],
            case["style"],
            case["mask"],
        )

    # eligibility from the test's own fold: unmasked and a folded value above 0
    folded = fold_coord(np.array(case["angles"]), case["fold"], case["offset"])
    eligible = np.array(case["mask"]) & (folded > 0)
    if case["style"] == "logarithmic" and not eligible.any():
        with pytest.raises(PartitionValidationError) as caught:
            call()
        assert str(caught.value) == (
            "Invalid xmap values for logarithmic binning. All values are non-positive."
        )
        return None
    return call()  # any exception fails the test


def test_property_every_occupied_bin_reports_a_member_centre() -> None:
    done = 0
    for case in _cases(300):
        result = _run_case(case)
        if result is None:
            continue
        done += 1
        _assert_centres(
            result,
            case["angles"],
            case["mask"],
            case["fold"],
            case["offset"],
            case["subdivisions"],
            case["style"],
        )
    assert done > 240


def test_classify_centres_matches_the_production_labels_on_eligible_pixels() -> None:
    done = 0
    for case in _cases(150, seed=7):
        result = _run_case(case)
        if result is None:
            continue
        grid = Grid(
            np.array(case["angles"]),
            case["mask"],
            case["fold"],
            case["offset"],
            case["num_pts"],
            case["subdivisions"],
            case["style"],
        )
        labels = utils._classify_centres(
            _rnd(grid.x[grid.eligible]),
            grid.fine_r,
            grid.hi,
            grid.n_fine,
            grid.sub,
        )
        np.testing.assert_array_equal(
            labels, result["partition"].ravel()[grid.eligible]
        )
        assert (result["partition"].ravel()[~grid.eligible] == 0).all()
        done += 1
    assert done > 100
