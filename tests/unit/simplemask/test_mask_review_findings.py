"""Edge cases from the second-reviewer pass on the mask editor."""

import os

import h5py
import numpy as np
import pytest

from xpcsviewer.simplemask import simplemask_kernel
from xpcsviewer.simplemask.area_mask import MaskThreshold
from xpcsviewer.simplemask.mask_io import list_mask_datasets, read_mask
from xpcsviewer.simplemask.outlier_removal import box_outliers, ring_outliers
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel
from xpcsviewer.utils.atomic_publish import file_identity

GEOMETRY = {
    "bcx": 1.5,
    "bcy": 1.5,
    "det_dist": 5000.0,
    "pix_dim": 0.075,
    "energy": 10.0,
}


def _kernel(image, **metadata):
    kernel = SimpleMaskKernel()
    kernel.read_data(image, {**GEOMETRY, **metadata})
    return kernel


def test_seed_mask_is_valid_only_where_finite_and_positive():
    seed = np.array([[-1.0, 0.0], [2.0, np.nan]])
    kernel = _kernel(np.ones((2, 2)), mask=seed)
    assert kernel.mask.tolist() == [[False, False], [True, False]]


def test_in_place_save_rechecks_the_confirmed_file(tmp_path, monkeypatch):
    destination = tmp_path / "m.h5"
    destination.write_bytes(b"confirmed")
    confirmed = file_identity(destination)
    other = tmp_path / "other"
    other.write_bytes(b"someone else's file")
    access = os.access

    def swap_then_deny_directory(path, mode):
        if str(path) == str(tmp_path):  # the in-place branch: swap in the gap
            os.replace(other, destination)
            return False
        return access(path, mode)

    monkeypatch.setattr(simplemask_kernel.os, "access", swap_then_deny_directory)
    with pytest.raises(FileExistsError, match="changed after you confirmed"):
        _kernel(np.ones((4, 4))).save_mask(
            str(destination), confirmed_identity=confirmed
        )
    assert destination.read_bytes() == b"someone else's file"


@pytest.mark.parametrize("method", ["mad", "percentile"])
def test_large_integers_keep_their_differences(method):
    values = np.array([0, 1, 2, 3, 4, 100], np.uint64) + np.uint64(2**63)
    report = box_outliers(values.reshape(1, 6), np.ones((1, 6), bool), 6, method, 3)
    assert (report.degenerate, report.flagged) == (0, 1)
    assert report.curve[1, 0] >= 2.0**63  # the reference stays in image counts


def test_percentile_spread_of_huge_floats_does_not_overflow():
    values = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 9.0]]) * 1e200
    report = box_outliers(values, np.ones((1, 6), bool), 6, "percentile", 3)
    assert (report.degenerate, report.flagged) == (0, 1)


def test_high_bound_at_the_largest_float_keeps_that_value():
    top = np.finfo(np.float64).max
    worker = MaskThreshold((1, 4))
    worker.evaluate(
        saxs_lin=np.array([[1.0, top, np.inf, np.nan]]),
        low=0,
        high=top,
        low_enable=False,
        high_enable=True,
    )
    assert worker.zero_loc[1].tolist() == [2, 3]


def test_linked_mask_datasets_are_listed_once(tmp_path):
    keep = np.ones((2, 3), np.uint8)
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f["data"] = keep
    path = str(tmp_path / "m.h5")
    with h5py.File(path, "w") as f:
        f["custom_mask"] = h5py.ExternalLink("other.h5", "/data")
        f["broken"] = h5py.SoftLink("/nowhere")
        f["loop"] = h5py.SoftLink("/loop")
        f["junk"] = h5py.ExternalLink("junk.bin", "/data")
    (tmp_path / "junk.bin").write_bytes(b"not HDF5")
    assert list_mask_datasets(path, (2, 3)) == ["/custom_mask"]
    assert read_mask(path, (2, 3), "/custom_mask").keep.all()

    with h5py.File(path, "w") as f:
        f["real"] = keep
        f["alias"] = h5py.SoftLink("/real")  # the same dataset: no second choice
    assert list_mask_datasets(path, (2, 3)) == ["/real"]


def test_box_search_of_a_region_without_eligible_pixels_is_refused():
    image = np.zeros((4, 4))
    image[0, 0] = 5.0  # eligible, but outside the rectangle
    region = np.zeros((4, 4), bool)
    region[1:3, 1:3] = True
    kernel = _kernel(image)
    with pytest.raises(ValueError, match="no eligible pixel"):
        kernel.find_outliers("boxes", num=2, method="mad", cutoff=3, region=region)


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot replace an open file")
def test_in_place_save_never_writes_a_file_swapped_in_late(tmp_path, monkeypatch):
    destination = tmp_path / "m.h5"
    destination.write_bytes(b"confirmed")
    confirmed = file_identity(destination)
    other = tmp_path / "other"
    other.write_bytes(b"someone else's file")
    access = os.access
    write_mask = simplemask_kernel.mask_io.write_mask

    def swap_then_write(target, *args):  # after every check, before the write
        os.replace(other, destination)
        write_mask(target, *args)

    monkeypatch.setattr(
        simplemask_kernel.os,
        "access",
        lambda path, mode: str(path) != str(tmp_path) and access(path, mode),
    )
    monkeypatch.setattr(simplemask_kernel.mask_io, "write_mask", swap_then_write)
    with pytest.raises(FileExistsError, match="changed"):
        _kernel(np.ones((4, 4))).save_mask(
            str(destination), confirmed_identity=confirmed
        )
    assert destination.read_bytes() == b"someone else's file"


def test_signed_integers_spanning_the_whole_range_keep_their_spread():
    values = np.array([[np.iinfo(np.int64).min, -1, 0, 1, 2]], np.int64)
    # rings, because boxes examine only values above 0
    report = ring_outliers(np.array([0.1]), np.ones((1, 5), int), values, "mad", 3)
    assert (report.degenerate, report.flagged) == (0, 1)


def test_statistics_near_the_largest_float_do_not_overflow():
    values = np.array([[1.0, 1.01, 1.02, 1.03, 1.04, 1.7]]) * 1e308
    report = box_outliers(values, np.ones((1, 6), bool), 6, "percentile", 3)
    assert (report.degenerate, report.flagged) == (0, 1)
    assert np.isfinite(report.curve).all()


def test_high_bound_at_the_largest_float_still_excludes_float32_infinity():
    top = np.finfo(np.float32).max
    worker = MaskThreshold((1, 3))
    worker.evaluate(
        saxs_lin=np.array([[1.0, top, np.inf]], np.float32),
        high=float(np.finfo(np.float64).max),  # as the spin box returns it
        low_enable=False,
    )
    assert worker.zero_loc[1].tolist() == [2]


def test_a_link_loop_at_a_preferred_path_does_not_hide_other_masks(tmp_path):
    path = str(tmp_path / "m.h5")
    with h5py.File(path, "w") as f:
        f["mask"] = h5py.SoftLink("/mask")
        f["valid"] = np.ones((2, 3), np.uint8)
    assert list_mask_datasets(path, (2, 3)) == ["/valid"]


def test_masks_under_linked_groups_are_listed(tmp_path):
    keep = np.ones((2, 3), np.uint8)
    with h5py.File(tmp_path / "inner.h5", "w") as f:
        f["deep"] = keep
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f["group/nested"] = keep
        f["group/further"] = h5py.ExternalLink("inner.h5", "/deep")
        f["group/back"] = h5py.SoftLink("/group")  # a group loop
    path = str(tmp_path / "m.h5")
    with h5py.File(path, "w") as f:
        f["external"] = h5py.ExternalLink("other.h5", "/group")
    assert list_mask_datasets(path, (2, 3)) == [
        "/external/further",
        "/external/nested",
    ]


def test_in_place_save_refuses_a_mask_file_a_reader_has_open(tmp_path, monkeypatch):
    destination = tmp_path / "m.h5"
    with h5py.File(destination, "w") as f:
        f["original"] = np.arange(4)
    before = destination.read_bytes()
    access = os.access
    monkeypatch.setattr(
        simplemask_kernel.os,
        "access",
        lambda path, mode: str(path) != str(tmp_path) and access(path, mode),
    )
    with h5py.File(destination), pytest.raises(OSError):
        _kernel(np.ones((4, 4))).save_mask(
            str(destination), confirmed_identity=file_identity(destination)
        )
    assert destination.read_bytes() == before


@pytest.mark.parametrize("method", ["mad", "percentile"])
def test_one_enormous_value_does_not_flag_its_whole_region(method):
    values = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 1e308]])
    report = box_outliers(values, np.ones((1, 6), bool), 6, method, 3)
    assert (report.degenerate, report.flagged) == (0, 1)


def test_median_of_two_near_maximum_values_does_not_overflow():
    values = np.array([[1.0, 1.01, 1.02, 1.03, 1.04, 1.7]]) * 1e308
    report = box_outliers(values, np.ones((1, 6), bool), 6, "mad", 3)
    assert (report.degenerate, report.flagged) == (0, 1)
    assert np.isfinite(report.curve).all()


def test_a_deep_alias_does_not_hide_a_shallow_one(tmp_path):
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f["group/sub/mask_data"] = np.ones((2, 3), np.uint8)
    path = str(tmp_path / "m.h5")
    with h5py.File(path, "w") as f:
        f["a/b/c/link"] = h5py.ExternalLink("other.h5", "/group")  # too deep
        f["z"] = h5py.ExternalLink("other.h5", "/group")
    assert list_mask_datasets(path, (2, 3)) == ["/z/sub/mask_data"]


def test_a_short_hard_link_to_a_deep_group_is_listed(tmp_path):
    path = str(tmp_path / "m.h5")
    with h5py.File(path, "w") as f:
        f["a/b/c/d/e/data"] = np.ones((2, 3), np.uint8)  # beyond the depth limit
        f["short"] = f["a/b/c/d/e"]  # the same group at depth one
    assert list_mask_datasets(path, (2, 3)) == ["/short/data"]


def test_percentiles_across_both_float_extremes_do_not_overflow():
    top = np.finfo(np.float64).max
    values = top * np.array([[-1, 0.6, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68]])
    report = ring_outliers(
        np.array([0.1]), np.ones((1, 10), int), values, "percentile", 3
    )
    assert (report.degenerate, report.flagged) == (0, 1)


def _ring(values, method, cutoff):
    values = np.atleast_2d(values)
    labels = np.ones(values.shape, int)
    return ring_outliers(np.array([0.1]), labels, values, method, cutoff)


@pytest.mark.parametrize("method", ["mad", "percentile"])
@pytest.mark.parametrize("cutoff", [0.5, 3, 80, 100, 1000])
@pytest.mark.parametrize(
    "shape_of_ring",
    [
        [-1, 0.6, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68],
        [-1, -0.99, -0.98, 0.97, 0.98, 0.99],
        [0.01, 0.0101, 0.0102, 0.0103, 0.0104, 1],
    ],
)
def test_flags_do_not_change_near_the_float_limits(method, cutoff, shape_of_ring):
    values = np.array(shape_of_ring, float)
    plain = _ring(values, method, cutoff)
    scaled = _ring(values * np.finfo(np.float64).max, method, cutoff)
    assert scaled.zero_loc.tolist() == plain.zero_loc.tolist()
    assert scaled.degenerate == plain.degenerate


@pytest.mark.parametrize("top", [30, np.finfo(np.float64).max])
def test_a_subnormal_percentile_bound_is_not_rounded_to_zero(top):
    values = [0, np.nextafter(0.0, 1.0), 1, 2, 3, 4, 5, 6, 7, 8, 9, top]
    report = _ring(np.array(values, float), "percentile", 1.6)
    assert report.zero_loc[1].tolist() == [11]
