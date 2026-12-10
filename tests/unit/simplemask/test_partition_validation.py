import numpy as np
import pytest

from xpcsviewer.simplemask.utils import (
    PartitionValidationError,
    check_consistency,
    validate_partition_maps,
)

MASK = np.ones((4, 4), bool)
D = np.repeat([1, 2], 8).reshape(4, 4)
S = np.repeat([1, 2, 3, 4], 4).reshape(4, 4)


def test_nested_maps_pass():
    validate_partition_maps(MASK, D, S)


def test_static_bin_spanning_two_dynamic_bins_names_the_bin():
    s = S.copy()
    s[1, 3] = 3  # static 3 now also covers dynamic 1
    with pytest.raises(
        PartitionValidationError, match="static bin 3 spans dynamic bins 1 and 2"
    ):
        validate_partition_maps(MASK, D, s)


def test_valid_pixel_without_label():
    d = D.copy()
    d[0, 0] = 0
    with pytest.raises(PartitionValidationError, match="mask"):
        validate_partition_maps(MASK, d, S)


def test_labels_must_be_compact():
    with pytest.raises(PartitionValidationError, match="compact"):
        validate_partition_maps(MASK, D, np.where(S == 2, 5, S))


def test_empty_mask_is_rejected():
    z = np.zeros((4, 4), int)
    with pytest.raises(PartitionValidationError, match="no valid pixel"):
        validate_partition_maps(z.astype(bool), z, z)


def test_mismatched_shapes():
    with pytest.raises(PartitionValidationError, match="shape"):
        validate_partition_maps(MASK, D, S[:2])


def test_non_integer_map_is_rejected():
    with pytest.raises(PartitionValidationError, match="integer"):
        validate_partition_maps(MASK, D.astype(float), S)


def test_negative_label_at_an_excluded_pixel_is_rejected():
    mask = np.array([[1, 0]])
    ok = np.array([[1, 0]])
    bad = np.array([[1, -7]])
    with pytest.raises(PartitionValidationError, match="negative"):
        validate_partition_maps(mask, bad, ok)
    with pytest.raises(PartitionValidationError, match="static map.*negative"):
        validate_partition_maps(mask, ok, bad)


@pytest.mark.parametrize(
    "dtype", ["m8[ns]", "M8[s]", bool, complex, object, "S1"], ids=str
)
def test_only_integer_kinds_are_label_dtypes(dtype):
    one = np.ones((1, 1), dtype=dtype)
    with pytest.raises(PartitionValidationError, match="integer dtype"):
        validate_partition_maps(np.ones((1, 1), np.uint8), one, np.ones((1, 1), int))
    with pytest.raises(PartitionValidationError, match="integer dtype"):
        validate_partition_maps(np.ones((1, 1), np.uint8), np.ones((1, 1), int), one)


@pytest.mark.parametrize("dtype", [np.int8, np.int64, np.uint8, np.uint64])
def test_every_integer_width_is_accepted(dtype):
    validate_partition_maps(MASK, D.astype(dtype), S.astype(dtype))


def test_large_map_validates():
    d = np.repeat(np.arange(1, 11), 400_000).reshape(2000, 2000)
    validate_partition_maps(np.ones_like(d, bool), d, d)


def test_check_consistency_legacy_semantics():
    assert check_consistency(D, S, MASK) is True
    assert (
        check_consistency(D, np.where(S == 2, 1, S), MASK) is True
    )  # static 2 merges into static 1, both in dynamic bin 1
    assert check_consistency(D, np.where(S == 3, 2, S), MASK) is False
    with pytest.raises(ValueError, match="same shape"):
        check_consistency(D, S[:2], MASK)


def test_check_consistency_large_static_label():
    d = np.array([[1, 3]])
    s = np.array([[1, 1 + 2**62]])
    assert check_consistency(d, s, np.ones((1, 2), bool)) is True


def test_check_consistency_fractional_labels_not_truncated():
    d = np.array([[1.1, 1.2]])
    s = np.array([[1, 1]])
    assert check_consistency(d, s, np.ones((1, 2), bool)) is False


def test_check_consistency_checks_masked_out_pixels_too():
    mask = np.array([[True, False, False]])
    dq = np.array([[1, 0, -1]])
    sq = np.array([[1, 0, 0]])  # static 0 maps to dynamic 0 and -1
    assert check_consistency(dq, sq, mask) is False


def test_check_consistency_all_zero_maps_with_empty_mask():
    z = np.zeros((2, 2), int)
    assert check_consistency(z, z, z.astype(bool)) is True


def test_check_consistency_masked_out_nan_label_returns_false():
    mask = np.array([[True, False, False]])
    dq = np.array([[1, 0, np.nan]])
    sq = np.array([[1, 0, 0]])
    assert check_consistency(dq, sq, mask) is False


def test_check_consistency_masked_out_neg_inf_label_returns_false():
    mask = np.array([[True, False, False]])
    dq = np.array([[1, 0, -1]])
    sq = np.array([[1, -np.inf, -np.inf]])
    assert check_consistency(dq, sq, mask) is False


def test_check_consistency_object_dtype_maps():
    dq = np.array([[1, 2]], dtype=object)
    sq = np.array([[1, 1]], dtype=object)
    assert check_consistency(dq, sq, np.ones((1, 2), bool)) is False
