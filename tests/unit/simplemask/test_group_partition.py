"""Per-group partition: each group gets its own bins, offset by group."""

import decimal
import json
from decimal import Decimal

import numpy as np
import pytest

from xpcsviewer.simplemask import utils
from xpcsviewer.simplemask.ellipse import EllipseFit, ellipse_coordinates
from xpcsviewer.simplemask.partition_file import read_partition_file
from xpcsviewer.simplemask.partition_options import PartitionOptions
from xpcsviewer.simplemask.utils import (
    PartitionValidationError,
    generate_group_partitions,
    generate_partition,
)

OPTS = dict(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
ROW = np.array([[1.0, 2.0, 3.0, 4.0, 100.0]])


@pytest.fixture
def kernel_with_groups(kernel9, monkeypatch):
    labels = np.zeros((9, 9), np.int32)
    labels[:, :4] = 1  # group 1: left four columns
    labels[:, 5:] = (
        2  # group 2: right four columns; column 4 stays 0 (9 unlabelled pixels)
    )
    monkeypatch.setattr(
        kernel9, "group_labels", lambda: labels
    )  # replaces 02's accessor on this instance only; no 02 UI needed
    return kernel9


def test_helper_ignores_masked_extreme_values():
    mask = np.array([[True, True, True, True, False]])  # the 100 is masked out
    out = generate_group_partitions("q", mask, np.ones((1, 5), np.int32), [1], ROW, 2)
    assert out["partition"].tolist() == [[1, 1, 2, 2, 0]]
    assert np.allclose(
        out["v_list"], [1.75, 3.25]
    )  # edges 1, 2.5, 4: range excludes 100


def test_helper_groups_have_independent_ranges_and_label_offsets():
    labels = np.array([[1, 1, 1, 2, 2]], np.int32)
    out = generate_group_partitions("q", np.ones((1, 5), bool), labels, [1, 2], ROW, 2)
    assert out["num_pts"] == 4 and out["partition"].tolist() == [[1, 2, 2, 3, 4]]
    assert np.allclose(
        out["v_list"], [1.5, 2.5, 28.0, 76.0]
    )  # group 1: edges 1, 2, 3; group 2: edges 4, 52, 100


def test_helper_empty_group_is_named():
    with pytest.raises(PartitionValidationError, match="group 2"):
        generate_group_partitions(
            "q",
            np.array([[True, True, True, True, False]]),
            np.array([[1, 1, 1, 1, 2]], np.int32),
            [1, 2],
            ROW,
            2,
        )


def test_helper_edge_value_near_shared_boundary():
    x = np.array([[0.0, 1.9999999999996, 2.0, 4.0]])  # one group, edges 0, 2, 4
    out = generate_group_partitions(
        "q", np.ones((1, 4), bool), np.ones((1, 4), np.int32), [1], x, 2
    )
    assert out["partition"].tolist() == [
        [1, 2, 2, 2]
    ]  # same rule as generate_partition


def test_two_groups_get_their_own_bins(
    kernel_with_groups,
):  # labels 1 left half, 2 right half
    p = kernel_with_groups.compute_partition(
        options=PartitionOptions(per_group=True, dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    )
    assert (
        list(p["dynamic_num_pts"]) == [4, 2]
        and kernel_with_groups.partition_options["group_count"] == 2
    )
    left, right = p["dynamic_roi_map"][:, :4], p["dynamic_roi_map"][:, 5:]
    assert set(np.unique(left[left > 0])).isdisjoint(np.unique(right[right > 0]))


def test_pixels_outside_groups_are_excluded_and_counted(kernel_with_groups):
    p = kernel_with_groups.compute_partition(
        options=PartitionOptions(per_group=True, **OPTS)
    )
    assert (
        kernel_with_groups.partition_options["excluded_pixels"]["outside_groups"] == 9
    )  # the unlabelled middle column
    assert np.all(p["dynamic_roi_map"][:, 4] == 0) and not p["mask"][:, 4].any()


def test_masked_extreme_pixels_do_not_set_a_group_range(kernel_with_groups):
    k = kernel_with_groups
    m = k.mask.copy()
    m[0, 0] = m[8, 0] = False  # the two farthest-from-centre pixels of group 1
    k.mask = m
    p = k.compute_partition(options=PartitionOptions(per_group=True, **OPTS))
    q, g1 = k.qmap["q"], (p["mask"] & (k.group_labels() == 1))
    lo, hi = q[g1].min(), q[g1].max()
    assert hi < q[0, 0] and p["dynamic_roi_map"][0, 0] == 0
    assert np.allclose(
        p["dynamic_v_list_dim0"][:2], [lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo)]
    )  # range ends at the unmasked max


def test_nan_pixel_inside_a_group_is_excluded(kernel_with_groups):
    k = kernel_with_groups
    k.qmap = {
        **k.qmap,
        "q": np.where(np.arange(81).reshape(9, 9) == 0, np.nan, k.qmap["q"]),
    }
    p = k.compute_partition(options=PartitionOptions(per_group=True, **OPTS))
    assert (
        k.partition_options["excluded_pixels"]["nonfinite"] == 1
        and np.isfinite(p["dynamic_v_list_dim0"]).all()
    )


def test_empty_highest_group_is_named(kernel_with_groups):
    k = kernel_with_groups  # group 2 is the highest label and fully masked out
    m = k.mask.copy()
    m[:, 5:] = False
    k.mask = m
    with pytest.raises(PartitionValidationError, match="group 2"):
        k.compute_partition(options=PartitionOptions(per_group=True, **OPTS))


def test_group_removed_by_log_eligibility_is_named(
    kernel9, monkeypatch
):  # x = 0 only in column 0
    labels = np.full((9, 9), 2, np.int32)
    labels[:, 0] = 1  # group 1 has no x > 0 pixel
    monkeypatch.setattr(kernel9, "group_labels", lambda: labels)
    opts = PartitionOptions(
        axes=("x", "y"),
        style="logarithmic",
        per_group=True,
        dq_num=1,
        sq_num=1,
        dp_num=1,
        sp_num=1,
    )
    with pytest.raises(PartitionValidationError, match="group 1 "):
        kernel9.compute_partition(options=opts)


def test_ellipse_per_group_bins_each_group_on_its_own_fit(kernel9, monkeypatch):
    labels = np.zeros((9, 9), np.int32)
    labels[:, :3] = 1  # tall group
    labels[:4, 4:] = 2  # wide group: another centre and axis
    monkeypatch.setattr(kernel9, "group_labels", lambda: labels)
    opts = PartitionOptions(
        axes=("eq", "ephi"), dq_num=2, sq_num=4, dp_num=2, sp_num=4, per_group=True
    )
    p = kernel9.compute_partition(options=opts)
    fits = kernel9.partition_options["ellipse"]
    for i, gid in enumerate((1, 2)):
        region = p["mask"] & (labels == gid)
        eq, ephi = ellipse_coordinates(
            EllipseFit(**fits[i]), kernel9.qmap["x"], kernel9.qmap["y"]
        )
        for dim, (name, values, offset) in enumerate(
            (("eq", eq, None), ("ephi", ephi, 0.0))
        ):
            expected = generate_partition(
                name, region, values, 2, subdivisions=2, phi_offset=offset
            )
            np.testing.assert_allclose(
                p[f"dynamic_v_list_dim{dim}"][2 * i : 2 * i + 2], expected["v_list"]
            )


def test_degenerate_group_fit_names_the_group(kernel9, monkeypatch):
    labels = np.zeros((9, 9), np.int32)
    labels[:5, :] = 1
    labels[7, :] = 2  # one row: no ellipse
    monkeypatch.setattr(kernel9, "group_labels", lambda: labels)
    opts = PartitionOptions(
        axes=("eq", "ephi"), dq_num=1, sq_num=1, dp_num=1, sp_num=1, per_group=True
    )
    with pytest.raises(
        PartitionValidationError, match="group 2: cannot fit an ellipse"
    ):
        kernel9.compute_partition(options=opts)


def test_no_groups_defined_is_an_error(kernel9):  # group_labels() is None
    assert kernel9.group_labels() is None
    with pytest.raises(PartitionValidationError, match="no groups defined"):
        kernel9.compute_partition(options=PartitionOptions(per_group=True, **OPTS))


def test_all_zero_group_labels_is_an_error(kernel9, monkeypatch):
    monkeypatch.setattr(kernel9, "group_labels", lambda: np.zeros((9, 9), np.int32))
    with pytest.raises(PartitionValidationError, match="no groups defined"):
        kernel9.compute_partition(options=PartitionOptions(per_group=True, **OPTS))


def test_ellipse_per_group_fits_each_group(kernel_with_groups):
    p = kernel_with_groups.compute_partition(
        options=PartitionOptions(per_group=True, axes=("eq", "ephi"), **OPTS)
    )
    fits = kernel_with_groups.partition_options["ellipse"]
    assert (
        len(fits) == 2 and fits[0]["x0"] < 4 < fits[1]["x0"]
    )  # left and right group centroids differ


def test_group_file_round_trips(kernel_with_groups, tmp_path):
    kernel_with_groups.compute_partition(
        options=PartitionOptions(per_group=True, **OPTS)
    )
    kernel_with_groups.save_partition(str(tmp_path / "g.h5"))
    rec = read_partition_file(tmp_path / "g.h5")  # runs 01's validator
    assert json.loads(rec.attrs["partition_options"])["group_count"] == 2

    # every saved flat index must decode into its own group's bin block on both axes
    labels = kernel_with_groups.group_labels()
    for prefix, per_group in (("dynamic", (2, 1)), ("static", (4, 1))):
        roi = getattr(rec, f"{prefix}_roi_map")
        num_pts = getattr(rec, f"{prefix}_num_pts")
        assert tuple(num_pts) == (2 * per_group[0], 2 * per_group[1])
        seen = set()
        for label, flat in enumerate(getattr(rec, f"{prefix}_index_mapping"), start=1):
            (group,) = np.unique(
                labels[roi == label]
            )  # one index never spans two groups
            for index, n in zip(divmod(int(flat), num_pts[1]), per_group, strict=True):
                assert divmod(int(index), n)[0] == group - 1
            seen.add(int(group))
        assert seen == {1, 2}


def test_group_count_counts_against_the_label_limit(kernel_with_groups):
    opts = PartitionOptions(
        dq_num=1, sq_num=2**16, dp_num=1, sp_num=2**15, per_group=True
    )  # 2**31 per group
    with pytest.raises(PartitionValidationError, match="32-bit"):
        kernel_with_groups.compute_partition(options=opts)


@pytest.mark.parametrize(
    "labels", [np.ones((1, 4), np.int32), np.ones((1, 5), np.float64)]
)
def test_helper_refuses_labels_of_the_wrong_shape_or_type(labels):
    with pytest.raises(PartitionValidationError, match="group labels"):
        generate_group_partitions("q", np.ones((1, 5), bool), labels, [1], ROW, 2)


def test_helper_refuses_bins_that_do_not_fit_32_bit_labels(monkeypatch):
    monkeypatch.setattr(  # binning 2**31 bins would exhaust memory
        utils, "generate_partition", lambda *a, **k: pytest.fail("binned first")
    )
    labels = np.array([[1, 1, 2, 2, 2]])
    with pytest.raises(PartitionValidationError, match="32-bit"):
        generate_group_partitions(
            "q", np.ones((1, 5), bool), labels, [1, 2], ROW, 2**31
        )


def test_an_empty_group_in_the_finite_mask_is_named_as_such(kernel_with_groups):
    k = kernel_with_groups
    m = k.mask.copy()
    m[:, 5:] = False
    k.mask = m
    with pytest.raises(
        PartitionValidationError, match="group 2 has no pixel in the mask with finite"
    ):
        k.compute_partition(options=PartitionOptions(per_group=True, **OPTS))


def test_has_group_labels_follows_the_stored_labels(kernel9, monkeypatch):
    assert not kernel9.has_group_labels()
    monkeypatch.setattr(
        kernel9.mask_kernel,
        "current_group_labels",
        lambda: np.ones((9, 9), np.int32),
    )
    assert kernel9.has_group_labels()
    kernel9.mask_kernel = None
    assert not kernel9.has_group_labels()


def test_each_group_is_binned_on_its_bounding_box_only(monkeypatch):
    shapes = []
    real = utils.generate_partition

    def spy(name, mask, *args, **kwargs):
        shapes.append(mask.shape)
        return real(name, mask, *args, **kwargs)

    monkeypatch.setattr(utils, "generate_partition", spy)
    labels = np.zeros((6, 8), np.int32)
    labels[1:3, 0:2] = 1
    labels[4, 3:8] = 2
    x = np.arange(48.0).reshape(6, 8)
    utils.generate_group_partitions("q", labels > 0, labels, [1, 2], x, 2)
    assert shapes == [(2, 2), (1, 5)]


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("q", {"style": "logarithmic", "subdivisions": 3}),
        ("phi", {"phi_offset": 30.0, "symmetry_fold": 2}),
    ],
)
def test_cropping_to_a_group_does_not_change_labels_or_centres(name, kwargs):
    yy, xx = np.mgrid[0:40, 0:50].astype(float)
    dx, dy = xx - 21.3, yy - 17.7
    x = np.hypot(dx, dy) if name == "q" else np.degrees(np.arctan2(dy, dx))
    labels = np.zeros((40, 50), np.int32)
    labels[2:20, 3:30] = 1
    labels[15:38, 25:48] = 2  # the two boxes overlap
    mask = (labels > 0) & ((xx + yy) % 7 != 0)
    out = generate_group_partitions(name, mask, labels, [1, 2], x, 4, **kwargs)
    expected = np.zeros((40, 50), np.uint32)
    centres = []
    for i, group in enumerate([1, 2]):
        whole = generate_partition(name, mask & (labels == group), x, 4, **kwargs)
        member = whole["partition"] > 0
        expected[member] = whole["partition"][member] + 4 * i
        centres.append(whole["v_list"])
    assert np.array_equal(out["partition"], expected)
    assert np.array_equal(out["v_list"], np.concatenate(centres))


def test_helper_refuses_an_xmap_of_another_shape():
    labels = np.ones((1, 5), np.int32)
    with pytest.raises(PartitionValidationError, match="xmap of shape"):
        generate_group_partitions("q", labels > 0, labels, [1], np.ones((2, 9)), 2)


@pytest.mark.parametrize("group_ids", [[0], [1, -1]])
def test_helper_refuses_an_id_that_means_no_group(group_ids):
    labels = np.zeros((1, 5), np.int32)
    with pytest.raises(PartitionValidationError, match="group ids must be positive"):
        generate_group_partitions("q", np.ones((1, 5), bool), labels, group_ids, ROW, 2)


def test_numpy_integer_counts_do_not_wrap():
    x = np.arange(512.0).reshape(1, 512)
    mask = np.ones_like(x, bool)
    pack = generate_partition("q", mask, x, np.uint8(128), subdivisions=2)
    assert len(pack["v_list"]) == 128 and pack["partition"].min() > 0
    labels = np.ones((1, 512), np.int32)
    labels[0, 256:] = 2
    out = generate_group_partitions("q", mask, labels, [1, 2], x, np.uint8(200))
    assert out["num_pts"] == 400 == len(out["v_list"])
    assert out["partition"].max() == 400


def test_helper_refuses_duplicate_group_ids():
    labels = np.ones((1, 5), np.int32)
    with pytest.raises(PartitionValidationError, match="positive and distinct"):
        generate_group_partitions("q", labels > 0, labels, [1, 1], ROW, 2)


def test_helper_refuses_float_ids_and_empty_bin_counts():
    x = np.array([[1.0, 2.0]])
    mask = np.ones((1, 2), bool)
    big = np.array([[2**53, 2**53 + 1]], np.uint64)
    with pytest.raises(TypeError):  # float(2**53) would match both labels
        generate_group_partitions("q", mask, big, [float(2**53)], x, 1)
    out = generate_group_partitions("q", mask, big, [2**53], x, 1)
    assert out["partition"].tolist() == [[1, 0]]
    with pytest.raises(PartitionValidationError, match="at least 1"):
        generate_group_partitions("q", mask, np.ones((1, 2), np.int32), [1], x, 0)


def test_empty_group_list_and_zero_bins_have_clear_errors():
    x = np.array([[1.0, 2.0]])
    mask = np.ones((1, 2), bool)
    with pytest.raises(PartitionValidationError, match="no groups"):
        generate_group_partitions("q", mask, np.ones((1, 2), np.int32), [], x, 2)
    with pytest.raises(PartitionValidationError, match="at least 1"):
        generate_partition("q", mask, x, 0)


def test_fine_grid_that_overflows_uint32_is_refused_before_binning(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the binning engine was called")

    monkeypatch.setattr(utils, "_generate_partition_backend", fail)
    x = np.array([[1.0, 2.0]])
    with pytest.raises(PartitionValidationError, match="32-bit"):
        generate_partition("q", np.ones((1, 2), bool), x, 2, subdivisions=2**31)


def test_combine_refuses_indices_beyond_int64():
    top = 2**32 - 1
    pack = {
        "num_pts": top,
        "partition": np.array([[top]], np.uint32),
        "v_list": np.zeros(1),
    }
    with pytest.raises(PartitionValidationError, match="int64"):
        utils.combine_partitions(pack, pack)


def test_offset_on_a_non_angular_axis_is_ignored_even_when_huge():
    x = np.array([[1.0, 2.0]])
    mask = np.ones((1, 2), bool)
    out = generate_partition("q", mask, x, 2, phi_offset=10**400)
    assert (
        out["partition"].tolist()
        == generate_partition("q", mask, x, 2)["partition"].tolist()
    )


@pytest.mark.parametrize("axis", ["phi", "ephi"])
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"phi_offset": 10**400}, "must be a number"),
        ({"phi_offset": "north"}, "must be a number"),
        ({"symmetry_fold": "a"}, "symmetry_fold"),
        ({"symmetry_fold": "2"}, "symmetry_fold"),  # float("2") would accept it
        ({"symmetry_fold": b"2"}, "symmetry_fold"),
        ({"symmetry_fold": 10**400}, "symmetry_fold"),  # float() overflows
        ({"symmetry_fold": Decimal("2.00000000000000000001")}, "symmetry_fold"),
        ({"symmetry_fold": np.complex128(2 + 1j)}, "symmetry_fold"),
        ({"symmetry_fold": np.array([[2]])}, "symmetry_fold"),
        ({"symmetry_fold": np.array(2)}, "symmetry_fold"),  # even a 0-d array
        ({"symmetry_fold": np.float64("inf")}, "symmetry_fold"),
        ({"symmetry_fold": None}, "symmetry_fold"),
    ],
)
def test_angular_settings_that_are_not_numbers_are_validation_errors(
    axis, kwargs, match
):
    x = np.array([[-90.0, 0.0, 90.0]])
    mask = np.ones((1, 3), bool)
    with pytest.raises(PartitionValidationError, match=match):
        generate_partition(axis, mask, x, 2, **kwargs)
    labels = np.ones((1, 3), np.int32)
    with pytest.raises(PartitionValidationError, match=match):
        generate_group_partitions(axis, mask, labels, [1], x, 2, **kwargs)


@pytest.mark.parametrize("axis", ["phi", "ephi"])
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"phi_offset": np.complex128(30 + 5j)}, "must be a number"),
        ({"phi_offset": 10**5000}, "must be a number"),  # beyond the digit limit
        ({"symmetry_fold": np.array([1, 2])}, "symmetry_fold"),
    ],
)
def test_angular_settings_edge_types_are_validation_errors(axis, kwargs, match):
    x = np.array([[-90.0, 0.0, 90.0]])
    mask = np.ones((1, 3), bool)
    with pytest.raises(PartitionValidationError, match=match):
        generate_partition(axis, mask, x, 2, **kwargs)


def test_offset_is_converted_once():
    class Once(float):
        calls = 0

        def __float__(self):
            Once.calls += 1
            if Once.calls > 1:
                raise OverflowError("converted twice")
            return 10.0

    x = np.array([[-90.0, 0.0, 90.0]])
    mask = np.ones((1, 3), bool)
    got = generate_partition("phi", mask, x, 2, phi_offset=Once(10.0))["partition"]
    want = generate_partition("phi", mask, x, 2, phi_offset=10.0)["partition"]
    assert got.tolist() == want.tolist()


@pytest.mark.parametrize(
    ("p1", "p2", "match", "dtype"),
    [
        ([[3]], [[1]], "label 3", np.uint32),  # a label above its bin count
        ([[1, 1]], [[1]], "shape", np.uint32),
        ([[2**63]], [[1]], "label", np.uint64),  # int64 would wrap it to 0
        ([[1.5]], [[1]], "integer", np.float64),  # int64 would truncate it to bin 1
        ([[-1]], [[1]], "negative", np.int8),  # it would read as an unlabelled pixel
    ],
)
def test_combine_refuses_packs_that_do_not_fit_together(p1, p2, match, dtype):
    def pack(labels, dtype):
        return {
            "num_pts": 2,
            "partition": np.array(labels, dtype),
            "v_list": np.zeros(2),
        }

    with pytest.raises(PartitionValidationError, match=match):
        utils.combine_partitions(pack(p1, dtype), pack(p2, np.uint32))


@pytest.mark.parametrize(
    ("n1", "n2", "label1"), [(2**63, 0, 2**63), (0, 3, 0), (-1, 2, 0)]
)
def test_combine_refuses_a_bin_count_below_one(n1, n2, label1):
    def pack(count, label):
        return {
            "num_pts": count,
            "partition": np.array([[label]], np.uint64),
            "v_list": np.zeros(1),
        }

    with pytest.raises(PartitionValidationError, match="at least 1"):
        utils.combine_partitions(pack(n1, label1), pack(n2, 0))


@pytest.mark.parametrize("count", [2.5, 2.0, "2", None])
def test_combine_refuses_a_bin_count_that_is_not_an_integer(count):
    def pack(num_pts):
        return {
            "num_pts": num_pts,
            "partition": np.array([[1]], np.uint32),
            "v_list": np.zeros(2),
        }

    with pytest.raises(PartitionValidationError, match="integer"):
        utils.combine_partitions(pack(2), pack(count))


def test_fold_check_does_not_depend_on_the_decimal_context_or_numpy_errors():
    x = np.array([[-90.0, 0.0, 90.0]])
    mask = np.ones((1, 3), bool)
    want = generate_partition("phi", mask, x, 2, symmetry_fold=256)["partition"]
    with decimal.localcontext() as ctx:
        ctx.prec = 1  # Decimal(256) % 1 would raise InvalidOperation here
        got = generate_partition("phi", mask, x, 2, symmetry_fold=Decimal(256))
    assert got["partition"].tolist() == want.tolist()
    with np.errstate(all="raise"), pytest.raises(PartitionValidationError):
        generate_partition("phi", mask, x, 2, symmetry_fold=np.float64("inf"))


@pytest.mark.parametrize("count", [True, np.bool_(True), np.int64(2), np.array(2)])
def test_combine_takes_the_integer_forms_partition_options_takes(count):
    def pack(num_pts):
        return {
            "num_pts": num_pts,
            "partition": np.array([[1]], np.uint32),
            "v_list": np.zeros(2),
        }

    counts = utils.combine_partitions(pack(2), pack(count))["dynamic_num_pts"]
    assert counts == [2, int(count)]
    assert all(type(n) is int for n in counts)


@pytest.mark.parametrize("style_axis", ["q", "x"])
def test_log_style_without_a_positive_value_is_a_validation_error(style_axis):
    x = -np.ones((3, 3))
    with pytest.raises(PartitionValidationError, match="logarithmic"):
        generate_partition(style_axis, np.ones((3, 3), bool), x, 2, style="logarithmic")


def test_excluded_notes_wording():
    from xpcsviewer.simplemask.partition_options import excluded_notes

    counts = {"nonfinite": 1, "outside_groups": 2, "nonpositive": 0}
    assert excluded_notes(counts, "q") == [
        "1 pixel with non-finite axis values excluded",
        "2 pixels outside groups excluded",
    ]
    only = {"nonfinite": 0, "outside_groups": 0, "nonpositive": 3}
    assert excluded_notes(only, "phi") == ["3 pixels with phi <= 0 excluded"]
