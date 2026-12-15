# tests/unit/simplemask/test_partition_options.py
from fractions import Fraction

import numpy as np
import pytest

from xpcsviewer.simplemask import partition_options
from xpcsviewer.simplemask.partition_options import PartitionOptions, least_multiple
from xpcsviewer.simplemask.utils import PartitionValidationError

KEYS = {"q", "phi", "x", "y", "qx", "qy", "TTH"}


def test_defaults_are_valid():
    PartitionOptions().validate(KEYS)


@pytest.mark.parametrize(
    "kw,msg",
    [
        (
            {"sq_num": 15},
            "sq_num=15 must be a multiple of dq_num=10; next valid value is 20",
        ),
        (
            {"sp_num": 40},
            "sp_num=40 must be a multiple of dp_num=36; next valid value is 72",
        ),
        ({"axes": ("q", "q")}, "axes must differ"),
        ({"axes": ("q", "qz")}, "unknown axis 'qz'"),
        ({"style": "logarithmic", "axes": ("phi", "q")}, "logarithmic.*angular"),
        ({"symmetry_fold": 0}, "symmetry_fold"),
        (
            {"symmetry_fold": 2**32},
            r"symmetry_fold=4294967296 must be less than 2\*\*32",
        ),
        ({"phi_offset": float("nan")}, "phi_offset"),
        ({"axes": ("x", "y"), "symmetry_fold": 2}, "no angular axis"),
        ({"dq_num": 0}, "dq_num"),
        ({"axes": ("eq", "phi")}, "only as the ellipse pair"),
        ({"axes": ("q", "ephi")}, "only as the ellipse pair"),
        ({"axes": ("ephi", "eq")}, "only as the ellipse pair"),
        ({"dq_num": 10.5}, "dq_num=10.5 must be an integer"),
        ({"style": "log"}, "style='log' must be"),
        ({"axes": ("q",)}, "two axis names"),
        ({"axes": ("q", "")}, "two axis names"),
        ({"symmetry_fold": 2.5}, "symmetry_fold=2.5 must be an integer"),
        ({"phi_offset": "north"}, "phi_offset='north' must be a number"),
        ({"phi_offset": 10**400}, "must be a number"),
        ({"per_group": 1}, "per_group"),
        (
            {"dq_num": 65536, "sq_num": 65536, "dp_num": 65536, "sp_num": 65536},
            "32-bit labels",
        ),
    ],
)
def test_invalid_options(kw, msg):
    with pytest.raises(PartitionValidationError, match=msg):
        PartitionOptions(**kw).validate(KEYS)


def test_ellipse_axes_are_always_known():
    PartitionOptions(axes=("eq", "ephi")).validate({"x", "y"})


def test_ellipse_pair_still_gets_the_generic_checks():
    with pytest.raises(PartitionValidationError, match="next valid value is 20"):
        PartitionOptions(axes=("eq", "ephi"), sq_num=15).validate({"x", "y"})
    PartitionOptions(axes=("eq", "ephi"), phi_offset=30.0, symmetry_fold=2).validate(
        {"x", "y"}
    )  # ephi is angular


def test_ellipse_needs_x_and_y():
    with pytest.raises(PartitionValidationError, match="requires 'x' and 'y'"):
        PartitionOptions(axes=("eq", "ephi")).validate({"q", "phi"})


def test_derived_name_check_precedes_key_check():
    # 'eq' is not in KEYS; the message must be the ellipse-pair one, not "unknown axis 'eq'"
    with pytest.raises(PartitionValidationError, match="only as the ellipse pair"):
        PartitionOptions(axes=("eq", "phi")).validate(KEYS)


def test_offset_and_fold_defaults_are_not_a_setting():
    PartitionOptions(axes=("x", "y")).validate(KEYS)  # phi_offset=0.0, symmetry_fold=1
    with pytest.raises(PartitionValidationError, match="no angular axis"):
        PartitionOptions(axes=("x", "y"), phi_offset=30.0).validate(KEYS)


def test_angular_axis_zero_is_allowed_with_offset():
    PartitionOptions(axes=("phi", "q"), phi_offset=30.0, symmetry_fold=2).validate(KEYS)


@pytest.mark.parametrize(
    "mode,axes",
    [
        ("q-phi", ("q", "phi")),
        ("x-y", ("x", "y")),
        ("eq-ephi", ("eq", "ephi")),
        ("ellipse", ("eq", "ephi")),
        ("TTH-q", ("TTH", "q")),
    ],
)
def test_from_legacy_modes(mode, axes):
    assert (
        PartitionOptions.from_legacy(
            mode, None, None, None, None, None, None, None
        ).axes
        == axes
    )


@pytest.mark.parametrize("mode", ["general", "q", "q-phi-x", "q-", 7])
def test_from_legacy_rejects_bad_mode(mode):
    with pytest.raises(PartitionValidationError, match="mode"):
        PartitionOptions.from_legacy(mode, None, None, None, None, None, None, None)


def test_from_legacy_none_means_default():
    assert (
        PartitionOptions.from_legacy(None, None, None, None, None, None, None, None)
        == PartitionOptions()
    )


def test_least_multiple():
    assert least_multiple(10, 15) == 20 and least_multiple(36, 360) == 360


def test_largest_fold_is_accepted():
    PartitionOptions(symmetry_fold=2**32 - 1).validate(KEYS)


def test_integer_like_values_are_accepted():
    PartitionOptions(
        dq_num=np.int64(10), phi_offset=Fraction(1, 2), symmetry_fold=True
    ).validate(KEYS)


@pytest.mark.parametrize(
    "style", [np.array(["linear", "logarithmic"]), np.array(["linear"])]
)
def test_non_str_style_is_rejected(style):
    with pytest.raises(PartitionValidationError, match="style=.*must be"):
        PartitionOptions(style=style).validate(KEYS)


@pytest.mark.parametrize(
    "offset",
    [30 + 5j, np.complex128(30 + 5j), np.complex64(30), np.array(30 + 5j)],
)
def test_complex_offset_is_rejected(offset):
    with pytest.raises(PartitionValidationError, match="must be a number"):
        PartitionOptions(phi_offset=offset).validate(KEYS)


def test_as_integer_is_exported():
    assert "as_integer" in partition_options.__all__


def test_is_ellipse_only_for_the_ellipse_pair():
    assert PartitionOptions(axes=("eq", "ephi")).is_ellipse
    assert not PartitionOptions(axes=("ephi", "eq")).is_ellipse
    assert not PartitionOptions().is_ellipse


def test_to_json_dict_converts_numpy_values_to_plain_ones():
    record = PartitionOptions(
        axes=("phi", "q"),
        dq_num=np.int64(2),
        sq_num=np.uint8(4),
        phi_offset=np.float32(1.5),
        symmetry_fold=np.int32(3),
    ).to_json_dict()
    assert record == {
        "mode": "general",
        "axes": ["phi", "q"],
        "dq_num": 2,
        "sq_num": 4,
        "dp_num": 36,
        "sp_num": 360,
        "style": "linear",
        "phi_offset": 1.5,
        "symmetry_fold": 3,
        "per_group": False,
    }
    assert [type(record[k]) for k in ("dq_num", "phi_offset", "symmetry_fold")] == [
        int,
        float,
        int,
    ]


def test_from_legacy_passes_values_through_unconverted():
    offset = np.float32(1.5)
    options = PartitionOptions.from_legacy(
        "x-y", 2.5, "7", None, 0, "cubic", offset, True
    )
    assert options.dq_num == 2.5 and options.sq_num == "7" and options.sp_num == 0
    assert options.style == "cubic" and options.phi_offset is offset
    assert options.symmetry_fold is True
    assert options.dp_num == PartitionOptions().dp_num  # None means the default


class _RaisingArray:
    def __array__(self, *args, **kwargs):
        raise RuntimeError("no array")


def test_an_offset_whose_array_conversion_raises_is_refused():
    with pytest.raises(PartitionValidationError, match="phi_offset"):
        PartitionOptions(phi_offset=_RaisingArray()).validate(KEYS)
