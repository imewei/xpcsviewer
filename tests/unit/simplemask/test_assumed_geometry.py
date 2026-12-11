from unittest.mock import Mock

import numpy as np
import pytest

from xpcsviewer.simplemask import simplemask_kernel
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

from .conftest import FULL

GEOMETRY = {"bcx", "bcy", "det_dist", "pix_dim", "energy"}
IMG = np.full((8, 8), 10.0)


def _refuse(monkeypatch):
    monkeypatch.setattr(
        simplemask_kernel, "compute_qmap", Mock(side_effect=ValueError("bad"))
    )


def test_missing_keys_are_assumed():
    k = SimpleMaskKernel()
    k.read_data(IMG, {"bcx": 4.0, "bcy": 4.0})
    assert k.assumed_geometry() == {"det_dist", "pix_dim", "energy"}
    assert k.geometry_source() == {
        "bcx": "file",
        "bcy": "file",
        "det_dist": "assumed",
        "pix_dim": "assumed",
        "energy": "assumed",
    }


def test_placeholder_flag_marks_all_five(kernel):
    kernel.read_data(IMG, {**FULL, "geometry_is_placeholder": True})
    assert (
        kernel.assumed_geometry() == GEOMETRY
        and "geometry_is_placeholder" not in kernel.metadata
    )


def test_confirm_with_unchanged_default_clears_key():
    k = SimpleMaskKernel()
    k.read_data(IMG, {"bcx": 4.0, "bcy": 4.0})
    k.confirm_geometry({"energy": 10.0, "det_dist": 5000.0, "pix_dim": 0.075})
    assert k.assumed_geometry() == frozenset()
    assert k.geometry_source()["energy"] == "user"


def test_overriding_a_file_value_records_user(kernel):
    kernel.update_parameters({"det_dist": 4000.0})
    assert kernel.geometry_source() == {
        "bcx": "file",
        "bcy": "file",
        "det_dist": "user",
        "pix_dim": "file",
        "energy": "file",
    }


def test_resending_an_unchanged_file_value_keeps_file(kernel):
    kernel.update_parameters({"det_dist": 5000.0})
    assert kernel.geometry_source()["det_dist"] == "file"


def test_failed_update_changes_nothing(kernel, monkeypatch):
    before = (kernel.geometry_source(), dict(kernel.metadata))
    _refuse(monkeypatch)
    with pytest.raises(ValueError):
        kernel.update_parameters({"det_dist": 4000.0})
    assert (kernel.geometry_source(), dict(kernel.metadata)) == before


def test_refused_calibration_keeps_valid_partition(partitioned, monkeypatch):
    partition, qmap = partitioned.new_partition, partitioned.qmap
    before = (dict(partitioned.metadata), partitioned._geometry_pending)
    _refuse(monkeypatch)
    with pytest.raises(ValueError):
        partitioned.update_parameters({"det_dist": 4000.0})
    assert partitioned.new_partition is partition and partitioned.qmap is qmap
    assert (dict(partitioned.metadata), partitioned._geometry_pending) == before


def test_refused_calibration_keeps_provenance(partitioned, monkeypatch):
    before = partitioned.geometry_source()
    _refuse(monkeypatch)
    with pytest.raises(ValueError):
        partitioned.update_parameters({"det_dist": 4000.0})
    assert partitioned.geometry_source() == before


def test_refused_calibration_keeps_pending_flag(kernel, monkeypatch):
    kernel.set_geometry_pending(True)  # edits typed in the window, not yet applied
    _refuse(monkeypatch)
    with pytest.raises(ValueError):
        kernel.update_parameters({"det_dist": 4000.0})
    assert kernel._geometry_pending is True and kernel.new_partition is None


def test_accepted_calibration_invalidates_partition(partitioned):
    partitioned.update_parameters({"det_dist": 4000.0})
    assert partitioned.new_partition is None and partitioned._geometry_pending is False


def test_unchanged_calibration_keeps_partition(partitioned):
    partition = partitioned.new_partition
    partitioned.update_parameters({"det_dist": 5000.0})
    assert partitioned.new_partition is partition


def test_failed_confirmation_keeps_key(monkeypatch):
    k = SimpleMaskKernel()
    k.read_data(IMG, {"bcx": 4.0, "bcy": 4.0})
    _refuse(monkeypatch)
    with pytest.raises(ValueError):
        k.confirm_geometry({"energy": -1.0})
    assert "energy" in k.assumed_geometry()


def test_beam_centre_fit_records_fit(kernel, monkeypatch):
    monkeypatch.setattr(
        simplemask_kernel,
        "compute_center_from_ring",
        Mock(return_value=(4.2, 3.9, {})),
    )
    kernel.find_beam_center()
    assert kernel.geometry_source()["bcx"] == kernel.geometry_source()["bcy"] == "fit"


def test_clear_data_resets(kernel):
    kernel.clear_data()
    assert kernel.geometry_source() == {} and kernel.assumed_geometry() == frozenset()


def test_resending_the_same_nan_object_keeps_file():
    n = float("nan")
    k = SimpleMaskKernel()
    k.read_data(IMG, {**FULL, "energy": n})
    k.update_parameters({"energy": n})
    assert k.geometry_source()["energy"] == "file"


INVALID = [
    ("energy", -1.0),
    ("energy", 0.0),
    ("energy", float("nan")),
    ("det_dist", float("inf")),
    ("det_dist", 0.0),
    ("pix_dim", -0.075),
    ("bcx", float("nan")),
    ("bcy", float("-inf")),
    ("swing_angle_horizontal", float("nan")),
]


@pytest.mark.parametrize(("key", "value"), INVALID)
def test_invalid_geometry_is_refused_before_anything_changes(partitioned, key, value):
    partition, qmap = partitioned.new_partition, partitioned.qmap
    before = (
        dict(partitioned.metadata),
        partitioned.geometry_source(),
        partitioned._geometry_pending,
    )
    for call in (partitioned.update_parameters, partitioned.confirm_geometry):
        with pytest.raises(ValueError, match=key):
            call({key: value})
    assert partitioned.new_partition is partition and partitioned.qmap is qmap
    assert (
        dict(partitioned.metadata),
        partitioned.geometry_source(),
        partitioned._geometry_pending,
    ) == before


def test_invalid_confirmation_keeps_an_assumed_key_assumed():
    k = SimpleMaskKernel()
    k.read_data(IMG, {"bcx": 4.0, "bcy": 4.0})
    with pytest.raises(ValueError, match="energy"):
        k.confirm_geometry({"energy": float("nan")})
    assert "energy" in k.assumed_geometry()


@pytest.mark.parametrize("key", ["bcx", "bcy", "energy", "det_dist", "pix_dim"])
def test_a_non_numeric_value_is_refused(kernel, key):
    with pytest.raises(ValueError, match=key):
        kernel.update_parameters({key: "ten"})
    with pytest.raises(ValueError, match=key):
        kernel.update_parameters({key: None})


@pytest.mark.parametrize("key", ["bcx", "bcy", "energy", "det_dist", "pix_dim"])
@pytest.mark.parametrize("value", [True, False, np.True_])
def test_booleans_are_not_calibration_values(partitioned, key, value):
    partition, before = partitioned.new_partition, dict(partitioned.metadata)
    with pytest.raises(ValueError, match=key):
        partitioned.update_parameters({key: value})
    assert partitioned.new_partition is partition and partitioned.metadata == before


def test_numeric_strings_are_not_calibration_values(kernel):
    with pytest.raises(ValueError, match="energy"):
        kernel.update_parameters({"energy": "12"})


@pytest.mark.parametrize("key", ["swing_angle_horizontal", "swing_angle_vertical"])
def test_an_optional_swing_can_still_be_cleared_with_none(kernel, key):
    kernel.update_parameters({key: 2.0})
    swung = kernel.qmap["q"].copy()
    kernel.update_parameters({key: None})  # None has always meant zero swing
    assert kernel.metadata[key] is None
    cleared = kernel.qmap["q"].copy()
    kernel.update_parameters({key: 0.0})
    np.testing.assert_array_equal(kernel.qmap["q"], cleared)
    assert not np.array_equal(swung, cleared)


@pytest.mark.parametrize("key", ["bcx", "energy"])
def test_none_is_still_refused_for_required_values(kernel, key):
    with pytest.raises(ValueError, match=key):
        kernel.update_parameters({key: None})


def test_numpy_scalars_are_calibration_values(kernel):
    kernel.update_parameters({"energy": np.float32(12.0), "bcx": np.int64(3)})
    assert kernel.geometry_source()["energy"] == "user"


@pytest.mark.parametrize(
    ("key", "committed", "flag"),
    [
        ("energy", 1.0, True),
        ("energy", 1.0, np.True_),
        ("bcx", 0.0, False),
        ("bcx", 0.0, np.False_),
        ("bcx", 1, True),
    ],
)
def test_a_boolean_equal_to_the_committed_number_is_still_refused(
    kernel, key, committed, flag
):
    kernel.update_parameters({key: committed})
    before, partition = dict(kernel.metadata), kernel.new_partition
    with pytest.raises(ValueError, match=key):
        kernel.update_parameters({key: flag})
    assert kernel.metadata == before
    assert type(kernel.metadata[key]) is type(before[key])
    assert kernel.new_partition is partition


@pytest.mark.parametrize("same", [1.0, 1, np.float32(1.0), np.int64(1)])
def test_resending_the_committed_number_is_still_accepted(kernel, same):
    kernel.update_parameters({"energy": 1.0})
    kernel.update_parameters({"energy": same})
    assert kernel.geometry_source()["energy"] == "user"


def test_a_numpy_scalar_that_rounds_to_the_committed_value_is_a_change(kernel):
    kernel.update_parameters({"energy": 10.003})
    kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    kernel.update_parameters({"energy": np.float16(10.0)})
    assert kernel.metadata["energy"] == 10.0  # a plain float, not the float16
    assert type(kernel.metadata["energy"]) is float
    assert kernel.new_partition is None  # the old partition is not current
    assert kernel.geometry_source()["energy"] == "user"


@pytest.mark.parametrize(
    "value",
    [np.array([1.0, 2.0]), np.array(5.0), np.array([5.0]), [5.0], "5"],
)
def test_a_non_scalar_calibration_value_is_a_named_error(kernel, value):
    before = dict(kernel.metadata)
    with pytest.raises(ValueError, match="bcx"):
        kernel.update_parameters({"bcx": value})
    assert kernel.metadata == before


@pytest.mark.parametrize("key", ["bcx", "energy"])
def test_resending_a_numpy_scalar_of_the_committed_value_is_not_a_change(kernel, key):
    kernel.update_parameters({key: 8.0})
    kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    kernel.update_parameters({key: np.float64(8.0)})
    assert kernel.new_partition is not None


def test_a_python_float_that_differs_from_a_committed_numpy_scalar_is_a_change():
    from tests.unit.simplemask.conftest import FULL
    from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

    kernel = SimpleMaskKernel()
    kernel.read_data(np.full((8, 8), 10.0), dict(FULL, energy=np.float16(10.0)))
    kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    kernel.update_parameters({"energy": 10.003})
    assert kernel.metadata["energy"] == 10.003
    assert kernel.new_partition is None
    assert kernel.geometry_source()["energy"] == "user"


@pytest.mark.parametrize("committed", [np.float32("nan"), np.True_])
def test_resending_the_very_same_committed_object_changes_nothing(kernel, committed):
    kernel.metadata["bcx"] = committed  # as a file may have supplied it
    kernel.update_parameters({"bcx": committed})
    assert kernel.metadata["bcx"] is committed
    assert kernel.geometry_source()["bcx"] == "file"
