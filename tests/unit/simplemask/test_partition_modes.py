import json

import numpy as np
import pytest

from xpcsviewer.simplemask.partition_file import read_partition_file
from xpcsviewer.simplemask.partition_options import PartitionOptions
from xpcsviewer.simplemask.utils import (
    PartitionValidationError,
    check_consistency,
    generate_partition,
)

OPTS = dict(dq_num=2, sq_num=4, dp_num=1, sp_num=1)


def test_log_excludes_beam_centre_pixel(kernel9):
    p = kernel9.compute_partition(options=PartitionOptions(style="logarithmic", **OPTS))
    assert kernel9.partition_options["excluded_pixels"] == {
        "nonfinite": 0,
        "outside_groups": 0,
        "nonpositive": 1,
    }
    assert not p["mask"][4, 4]


def test_log_style_leaves_phi_linear(kernel9):
    p = kernel9.compute_partition(
        options=PartitionOptions(
            style="logarithmic", dq_num=2, sq_num=4, dp_num=4, sp_num=8
        )
    )
    v = p["dynamic_v_list_dim1"]
    assert np.allclose(np.diff(v), np.diff(v)[0])  # equal steps: axis 1 stays linear


def test_nan_axis_pixel_is_excluded_and_counted(kernel9):
    q = kernel9.qmap["q"].copy()  # never write into the (possibly cached) array
    q[0, 0] = np.nan
    kernel9.qmap = {**kernel9.qmap, "q": q}
    p = kernel9.compute_partition(options=PartitionOptions(**OPTS))
    assert (
        kernel9.partition_options["excluded_pixels"]["nonfinite"] == 1
        and not p["mask"][0, 0]
    )


def test_x_y_mode_records_pixel_units(kernel9):
    p = kernel9.compute_partition(
        options=PartitionOptions(
            axes=("x", "y"), dq_num=3, sq_num=9, dp_num=3, sp_num=9
        )
    )
    assert p["map_names"] == ["x", "y"] and p["map_units"] == ["pixel", "pixel"]


def test_general_mode_q_tth(kernel9):
    p = kernel9.compute_partition(options=PartitionOptions(axes=("TTH", "q"), **OPTS))
    assert p["map_names"] == ["TTH", "q"]
    assert np.nanmax(kernel9.qmap["TTH"]) < 90  # unit really is degrees


def test_fold_and_offset_nest_and_centres_follow_the_rule(kernel9):
    opts = PartitionOptions(
        dq_num=2, sq_num=4, dp_num=4, sp_num=8, phi_offset=45.0, symmetry_fold=4
    )
    p = kernel9.compute_partition(options=opts)
    assert check_consistency(
        p["dynamic_roi_map"], p["static_roi_map"], p["mask"]
    )  # static nests in dynamic
    expected = generate_partition(
        "phi",
        p["mask"],
        kernel9.qmap["phi"],
        4,
        phi_offset=45.0,
        symmetry_fold=4,
        subdivisions=2,
    )
    assert np.allclose(p["dynamic_v_list_dim1"], expected["v_list"])  # folded centres
    flat = kernel9.compute_partition(
        options=PartitionOptions(dq_num=2, sq_num=4, dp_num=4, sp_num=8)
    )
    assert not np.allclose(
        p["dynamic_v_list_dim1"], flat["dynamic_v_list_dim1"]
    )  # the fold really ran


def test_angular_axis_zero_receives_offset_and_fold(kernel9):
    opts = PartitionOptions(
        axes=("phi", "q"),
        dq_num=4,
        sq_num=8,
        dp_num=2,
        sp_num=4,
        phi_offset=45.0,
        symmetry_fold=4,
    )
    p = kernel9.compute_partition(options=opts)
    expected = generate_partition(
        "phi",
        p["mask"],
        kernel9.qmap["phi"],
        4,
        phi_offset=45.0,
        symmetry_fold=4,
        subdivisions=2,
    )
    assert np.allclose(p["dynamic_v_list_dim0"], expected["v_list"])


def test_kernel_does_not_round(kernel9):
    with pytest.raises(PartitionValidationError, match="next valid value is 20"):
        kernel9.compute_partition(options=PartitionOptions(sq_num=15))


def test_options_reach_the_file(kernel9, tmp_path):
    kernel9.compute_partition(options=PartitionOptions(style="logarithmic", **OPTS))
    kernel9.save_partition(str(tmp_path / "p.h5"))
    opts = read_partition_file(tmp_path / "p.h5").attrs["partition_options"]
    assert json.loads(opts)["style"] == "logarithmic"


def test_log_round_trip_disk_mask_matches_labels(kernel9, tmp_path):
    applied = kernel9.mask.copy()
    kernel9.compute_partition(options=PartitionOptions(style="logarithmic", **OPTS))
    kernel9.save_partition(str(tmp_path / "p.h5"))
    rec = read_partition_file(tmp_path / "p.h5")
    assert np.array_equal(rec.mask > 0, rec.dynamic_roi_map > 0)
    assert not rec.mask[4, 4] and np.array_equal(
        kernel9.mask, applied
    )  # editor mask untouched


def test_all_pixels_removed_is_an_error(kernel9):
    kernel9.qmap = {
        **kernel9.qmap,
        "q": np.zeros_like(kernel9.qmap["q"]),
    }  # log on an all-zero axis
    with pytest.raises(PartitionValidationError, match="no pixel"):
        kernel9.compute_partition(options=PartitionOptions(style="logarithmic", **OPTS))
    assert kernel9.new_partition is None


def test_positional_legacy_call_still_works(kernel9):
    a = kernel9.compute_partition("q-phi", 2, 4, 1, 1)  # the public positional order
    b = kernel9.compute_partition(options=PartitionOptions(**OPTS))
    assert a["map_names"] == ["q", "phi"]
    assert np.array_equal(a["dynamic_roi_map"], b["dynamic_roi_map"])
    assert np.array_equal(a["static_roi_map"], b["static_roi_map"])


def test_legacy_keywords_and_mode_names(kernel9):
    assert kernel9.compute_partition(dq_num=5, dp_num=1) is not None
    assert kernel9.compute_partition("x-y", 3, 9, 3, 9)["map_names"] == ["x", "y"]


def test_legacy_and_options_are_exclusive(kernel9):
    with pytest.raises(TypeError):
        kernel9.compute_partition("q-phi", options=PartitionOptions())
    with pytest.raises(TypeError):
        kernel9.compute_partition(dq_num=2, options=PartitionOptions())


def test_explicit_none_beside_options_is_allowed(kernel9):
    assert (
        kernel9.compute_partition(mode=None, dq_num=None, options=PartitionOptions())
        is not None
    )


class _Index:  # __index__ is its integer value
    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value

    def __int__(self):
        return 0  # must not be consulted


def test_counts_that_only_have_index_are_usable(kernel9):
    opts = PartitionOptions(
        dq_num=_Index(2), sq_num=_Index(4), dp_num=_Index(1), sp_num=_Index(1)
    )
    assert kernel9.compute_partition(options=opts) is not None
    saved = kernel9.partition_options
    assert saved["dq_num"] == 2 and type(saved["dq_num"]) is int


def test_legacy_callers_are_validated(kernel9):
    with pytest.raises(PartitionValidationError, match="next valid value"):
        kernel9.compute_partition("q-phi", 3, 5, 1, 1)


def _saved_options(kernel, tmp_path):
    kernel.save_partition(str(tmp_path / "p.h5"))
    return json.loads(read_partition_file(tmp_path / "p.h5").attrs["partition_options"])


def test_legacy_record_holds_the_converted_counts_and_offset(kernel9, tmp_path):
    kernel9.compute_partition("q-phi", _Index(2), _Index(4), 1, 1, phi_offset="30")
    saved = _saved_options(kernel9, tmp_path)
    used = {"dq_num": 2, "sq_num": 4, "dp_num": 1, "sp_num": 1, "phi_offset": 30.0}
    for key, value in used.items():
        assert saved[key] == value and type(saved[key]) is type(value), key


def test_legacy_record_keeps_a_supplied_number(kernel9, tmp_path):
    # float() cannot hold 2**53 + 1: the record keeps what was passed
    kernel9.compute_partition("q-phi", 2, 4, 1, 1, phi_offset=2**53 + 1)
    saved = _saved_options(kernel9, tmp_path)["phi_offset"]
    assert saved == 2**53 + 1 and type(saved) is int


def test_legacy_record_keeps_booleans(kernel9, tmp_path):
    kernel9.compute_partition("q-phi", np.bool_(True), 4, True, True, phi_offset=True)
    saved = _saved_options(kernel9, tmp_path)
    for key in ("dq_num", "dp_num", "sp_num", "phi_offset"):
        assert saved[key] is True, key


def test_legacy_record_ignores_later_mutation(kernel9, tmp_path):
    count, fold, offset = np.array(2), np.array(1), np.array(30.0)
    kernel9.compute_partition(
        "q-phi", count, 4, 1, 1, phi_offset=offset, symmetry_fold=fold
    )
    count[...], fold[...], offset[...] = 4, 3, 90.0
    saved = _saved_options(kernel9, tmp_path)
    assert (saved["dq_num"], saved["symmetry_fold"], saved["phi_offset"]) == (2, 1, 30)


def test_legacy_record_counts_excluded_pixels(kernel9, tmp_path):
    q = kernel9.qmap["q"].copy()
    q[0, 0] = np.nan
    kernel9.qmap = {**kernel9.qmap, "q": q}
    kernel9.compute_partition("q-phi", 2, 4, 1, 1, style="logarithmic")
    assert _saved_options(kernel9, tmp_path)["excluded_pixels"] == {
        "nonfinite": 1,
        "outside_groups": 0,
        "nonpositive": 1,
    }


def test_a_map_key_without_a_unit_computes(kernel9):
    kernel9.qmap["zeta"] = kernel9.qmap["q"]  # no entry in qmap_unit
    assert kernel9.compute_partition("zeta-phi", 2, 4, 1, 1) is not None


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy", "options"])
@pytest.mark.parametrize("represent", [int, np.int64, np.array, str, float])
@pytest.mark.parametrize("value", [33, -327, 2**53 + 1])
def test_a_saved_offset_replays_the_same_partition(
    kernel9, tmp_path, value, represent, legacy
):
    counts = {"dq_num": 2, "sq_num": 4, "dp_num": 4, "sp_num": 8}

    def compute(offset):
        if legacy:
            part = kernel9.compute_partition("q-phi", 2, 4, 4, 8, phi_offset=offset)
        else:
            opts = PartitionOptions(**counts, phi_offset=offset)
            part = kernel9.compute_partition(options=opts)
        return {k: v.tolist() for k, v in part.items() if isinstance(v, np.ndarray)}

    first = compute(represent(value))
    saved = _saved_options(kernel9, tmp_path)["phi_offset"]
    assert compute(saved) == first


class _DisagreeingInt(int):
    def __int__(self):
        return 3


def test_legacy_record_holds_the_count_that_was_binned(kernel9, tmp_path):
    kernel9.compute_partition("q-phi", _DisagreeingInt(2), 4, 1, 1)
    assert _saved_options(kernel9, tmp_path)["dq_num"] == 2
