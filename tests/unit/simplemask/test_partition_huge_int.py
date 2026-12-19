"""Integers beyond Python's digit limit never escape validation as a bare ValueError.

``sys.get_int_max_str_digits()`` makes ``repr(int)`` and ``f"{int}"`` raise
``ValueError`` for a long integer. A message built from such a value must still
come out as ``PartitionValidationError`` naming the setting, and every message
that prints today must keep its exact text.
"""

import sys

import numpy as np
import pytest

from xpcsviewer.simplemask.partition_options import PartitionOptions
from xpcsviewer.simplemask.utils import (
    PartitionValidationError,
    combine_partitions,
    generate_group_partitions,
    generate_partition,
    plain,
    printable,
)

BIG = 10**5000
QMAP = ("q", "phi", "x", "y")
MASK = np.ones((2, 2), bool)
XMAP = np.arange(1.0, 5.0).reshape(2, 2)


@pytest.fixture(autouse=True)
def digit_limit():
    """Pin the digit limit: a run with PYTHONINTMAXSTRDIGITS=0 must not hide a bug."""
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    yield
    sys.set_int_max_str_digits(previous)


class HugeRepr(str):
    """A valid, non-empty axis name whose repr cannot be printed."""

    def __repr__(self) -> str:
        return repr(BIG)


class Spoken(int):
    """An int that an f-string prints as "two"."""

    def __format__(self, spec: str) -> str:
        return "two" if spec == "" else super().__format__(spec)


class Changed(str):
    """A text that an f-string would print as "changed" if it formatted it again."""

    def __format__(self, spec: str) -> str:
        return "changed"


class Reformatted(int):
    """An int whose own format result is a str subclass with its own ``__format__``."""

    def __format__(self, spec: str) -> str:
        return Changed("two")


def validate(**kwargs):
    PartitionOptions(**kwargs).validate(QMAP)


def legacy(mode):
    PartitionOptions.from_legacy(
        mode, None, None, None, None, None, None, None
    ).validate(QMAP)


def partition(num_pts, **kwargs):
    return generate_partition("q", MASK, XMAP, num_pts, **kwargs)


def pack(num_pts):
    return {"num_pts": num_pts, "partition": np.ones((1, 1), int), "v_list": [0.0]}


def grouped(group_ids, num_pts=2):
    return generate_group_partitions(
        "q", MASK, np.ones((2, 2), int), group_ids, XMAP, num_pts
    )


HUGE_CASES = [
    # (id, call, setting that the message must name)
    ("phi_offset+", lambda: validate(phi_offset=BIG), "phi_offset"),
    ("phi_offset-", lambda: validate(phi_offset=-BIG), "phi_offset"),
    ("fold+", lambda: validate(symmetry_fold=BIG), "symmetry_fold"),
    ("fold-", lambda: validate(symmetry_fold=-BIG), "symmetry_fold"),
    ("dq_num-", lambda: validate(dq_num=-BIG), "dq_num"),
    ("sq_num-multiple", lambda: validate(sq_num=BIG + 1), "sq_num"),
    ("sq_num-capacity", lambda: validate(sq_num=BIG, dq_num=1), "sq_num"),
    ("axes", lambda: validate(axes=(BIG, 1)), "axes"),
    ("style", lambda: validate(style=BIG), "style"),
    ("per_group", lambda: validate(per_group=BIG), "per_group"),
    ("dq_num-list", lambda: validate(dq_num=[BIG]), "dq_num"),
    ("mode", lambda: legacy(BIG), "mode"),
    (
        "next-multiple",
        lambda: validate(dq_num=6 * 10**4299, sq_num=9 * 10**4299),
        "sq_num",
    ),
    ("num_pts-", lambda: partition(-BIG), "num_pts"),
    ("num_pts+", lambda: partition(BIG), "num_pts"),
    ("subdivisions-", lambda: partition(2, subdivisions=-BIG), "subdivisions"),
    ("subdivisions+", lambda: partition(2, subdivisions=BIG), "subdivisions"),
    ("group-ids-duplicate", lambda: grouped([BIG, BIG]), "group ids"),
    ("group-missing", lambda: grouped([BIG]), "group"),
    ("group-capacity", lambda: grouped([1], num_pts=BIG), "num_pts"),
    (
        "combine-negative",
        lambda: combine_partitions(pack(-BIG), pack(1)),
        "num_pts",
    ),
    (
        "combine-float",
        lambda: combine_partitions(pack(BIG), pack(2.5)),
        "num_pts",
    ),
    (
        "combine-overflow",
        lambda: combine_partitions(pack(BIG), pack(2)),
        "num_pts",
    ),
    (
        "axes-duplicate",
        lambda: validate(axes=(HugeRepr("q"), HugeRepr("q"))),
        "axes",
    ),
    ("axes-unknown", lambda: validate(axes=("q", HugeRepr("unknown"))), "axis"),
    ("axes-ellipse", lambda: validate(axes=(HugeRepr("eq"), "q")), "axes"),
    (
        "axes-log-angular",
        lambda: validate(axes=(HugeRepr("phi"), "q"), style="logarithmic"),
        "axis",
    ),
    (
        "axes-no-angular",
        lambda: validate(axes=(HugeRepr("q"), "x"), phi_offset=1.0),
        "axes",
    ),
]


@pytest.mark.parametrize(
    ("call", "name"),
    [pytest.param(c, n, id=i) for i, c, n in HUGE_CASES],
)
def test_huge_integer_is_a_validation_error_naming_the_setting(call, name):
    with pytest.raises(PartitionValidationError) as caught:
        call()
    assert type(caught.value) is PartitionValidationError
    assert name in str(caught.value)


def test_missing_group_message_keeps_the_group_wording():
    with pytest.raises(PartitionValidationError, match="has no pixel in the mask"):
        grouped([BIG])


def test_next_valid_value_is_replaced_by_a_placeholder():
    with pytest.raises(PartitionValidationError) as caught:
        validate(dq_num=6 * 10**4299, sq_num=9 * 10**4299)
    assert str(caught.value).endswith(
        "; next valid value is <next valid value too large to print>"
    )


def test_static_capacity_fallback_names_the_counts():
    with pytest.raises(PartitionValidationError) as caught:
        validate(sq_num=BIG, dq_num=1)
    assert str(caught.value) == (
        "<sq_num too large to print> x 360 static bins do not fit the 32-bit labels"
    )


# every message that prints today keeps its exact text
EXACT = [
    (
        lambda: validate(symmetry_fold=0),
        "symmetry_fold=0 must be at least 1",
    ),
    (lambda: validate(dq_num=0), "dq_num=0 must be at least 1"),
    (
        lambda: validate(sq_num=25, dq_num=10),
        "sq_num=25 must be a multiple of dq_num=10; next valid value is 30",
    ),
    (lambda: validate(phi_offset="x"), "phi_offset='x' must be a number"),
    (lambda: validate(axes=("q", "q")), "axes must differ, got ('q', 'q')"),
    (lambda: validate(axes=("q", "zz")), "unknown axis 'zz'"),
    (
        lambda: validate(axes=("eq", "q")),
        "axes=('eq', 'q'): eq/ephi are valid only as the ellipse pair",
    ),
    (lambda: validate(dq_num=2.5), "dq_num=2.5 must be an integer"),
    (
        lambda: validate(style="x"),
        "style='x' must be 'linear' or 'logarithmic'",
    ),
    (lambda: validate(per_group=1), "per_group=1 must be a bool"),
    (
        lambda: validate(axes=("phi", "q"), style="logarithmic"),
        "logarithmic style is not valid on the angular axis 'phi'",
    ),
    (
        lambda: validate(sq_num=10**6, sp_num=10**6, dq_num=1, dp_num=1),
        "1000000 x 1000000 static bins do not fit the 32-bit labels",
    ),
    (
        lambda: legacy("a"),
        "mode='a' must be 'q-phi', 'x-y', 'ellipse' or 'A-B'",
    ),
    (
        lambda: validate(symmetry_fold=10**400),
        f"symmetry_fold={10**400} must be less than 2**32",
    ),
    (
        lambda: partition(10**100),
        f"{10**100} bins x 1 subdivisions do not fit the 32-bit labels",
    ),
    (
        lambda: partition(2**31, subdivisions=np.int64(2)),
        "2147483648 bins x 2 subdivisions do not fit the 32-bit labels",
    ),
    (
        lambda: partition(2**31, subdivisions=Spoken(2)),
        "2147483648 bins x two subdivisions do not fit the 32-bit labels",
    ),
    (
        lambda: partition(2**31, subdivisions=Reformatted(2)),
        "2147483648 bins x two subdivisions do not fit the 32-bit labels",
    ),
    (lambda: partition(0), "num_pts must be at least 1, got 0"),
    (
        lambda: partition(2, subdivisions=-3),
        "subdivisions must be a positive integer, got -3",
    ),
    (
        lambda: combine_partitions(pack(2.5), pack(1)),
        "bin counts must be integers, got 2.5 and 1",
    ),
    (
        lambda: combine_partitions(pack(-5), pack(1)),
        "bin counts must be at least 1, got -5 and 1",
    ),
    (
        lambda: combine_partitions(pack(2**40), pack(2**40)),
        "1099511627776 x 1099511627776 bins do not fit the int64 combined index",
    ),
    (
        lambda: grouped([1, 1]),
        "group ids must be positive and distinct, got [1, 1]",
    ),
    (lambda: grouped([7]), "group 7 has no pixel in the mask"),
    (
        lambda: grouped([1, 2], num_pts=2**32),
        "2 groups x 4294967296 bins do not fit the 32-bit labels",
    ),
]


@pytest.mark.parametrize(
    ("call", "text"), EXACT, ids=[f"exact-{i}" for i in range(len(EXACT))]
)
def test_printable_messages_are_unchanged(call, text):
    with pytest.raises(PartitionValidationError) as caught:
        call()
    assert str(caught.value) == text


def test_printable_axes_keep_their_text_for_str_subclass():
    class Plain(str):
        pass

    with pytest.raises(PartitionValidationError) as caught:
        validate(axes=(Plain("q"), Plain("q")))
    assert str(caught.value) == "axes must differ, got ('q', 'q')"


class TestPrintable:
    def test_short_value(self):
        assert printable([1, "a"]) == "[1, 'a']"

    def test_limit_truncates_to_the_limit(self):
        text = printable("x" * 200, limit=80)
        assert len(text) == 80
        assert text.endswith("...")

    @pytest.mark.parametrize("limit", [3, 4, 5, 10, 80])
    def test_result_never_exceeds_the_limit(self, limit):
        assert len(printable("x" * 200, limit=limit)) <= limit
        assert len(printable("x" * limit, limit=limit)) <= limit

    @pytest.mark.parametrize("limit", [0, 1, 2, -1])
    def test_limit_below_three_is_refused(self, limit):
        with pytest.raises(ValueError, match="limit must be at least 3"):
            printable("x" * 200, limit=limit)

    def test_value_at_the_limit_is_kept(self):
        assert printable("x" * 78, limit=80) == repr("x" * 78)

    def test_huge_int_placeholder_without_name(self):
        assert printable(BIG) == "<int too large to print>"

    def test_huge_int_placeholder_with_name(self):
        assert printable(BIG, "sq_num") == "<sq_num too large to print>"

    def test_result_is_an_exact_str(self):
        text = printable(Reformatted(2), conv=plain)
        assert type(text) is str
        assert text == "two"
        assert type(printable(Reformatted(2), conv=plain, limit=3)) is str

    def test_conv_plain_versus_repr_on_numpy_integer(self):
        value = np.int64(2)
        assert printable(value, conv=plain) == "2"
        assert printable(value) == repr(value)

    def test_int_subclass_format_is_kept_by_plain(self):
        assert printable(Spoken(2), conv=plain) == "two"

    def test_plain_huge_int_placeholder(self):
        assert printable(BIG, "n", conv=plain) == "<n too large to print>"

    def test_other_exceptions_propagate(self):
        class Broken:
            def __repr__(self) -> str:
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            printable(Broken(), "x")
