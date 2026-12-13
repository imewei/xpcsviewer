import json
import re

import numpy as np
import pytest

from xpcsviewer.simplemask.area_mask import MaskList
from xpcsviewer.simplemask.mask_io import (
    PixelListError,
    load_pixel_file,
    parse_pixel_text,
)

SHAPE = (4, 5)  # 4 rows, 5 columns


def test_default_order_is_x_then_y():
    assert parse_pixel_text("(3, 1)", SHAPE).tolist() == [[1], [3]]


def test_row_col_and_one_based():
    assert parse_pixel_text("2,4", SHAPE, row_col=True, one_based=True).tolist() == [
        [1],
        [3],
    ]


def test_comma_without_space_separates():
    assert parse_pixel_text("[1,2],[3,0]", SHAPE).tolist() == [[0, 2], [3, 1]]


def test_trailing_separators_and_blank_lines_accepted():
    assert parse_pixel_text("\n3,1,\n\n  \n(0 2),\n", SHAPE).tolist() == [
        [1, 2],
        [3, 0],
    ]


def test_integral_float_and_exponent_forms_accepted():
    assert parse_pixel_text("3.0 1e0, +0 2", SHAPE).tolist() == [[1, 2], [3, 0]]


def test_result_is_int64_rows_then_cols():
    out = parse_pixel_text("3 1", SHAPE)
    assert out.dtype == np.int64 and out.shape == (2, 1)


def test_empty_text_gives_no_pixels():
    out = parse_pixel_text(" \n ", SHAPE)
    assert out.dtype == np.int64 and out.shape == (2, 0)


def test_odd_count_rejected():
    with pytest.raises(PixelListError, match="odd number of values \\(3\\)"):
        parse_pixel_text("1 2 3", SHAPE)


def test_non_integer_rejected():
    with pytest.raises(PixelListError, match="not an integer: '1.5'"):
        parse_pixel_text("1.5 2", SHAPE)


@pytest.mark.parametrize("text", ["nan 1", "1 inf", "-inf 2", "1e999 2"])
def test_nonfinite_rejected(text):
    with pytest.raises(PixelListError, match="finite"):
        parse_pixel_text(text, SHAPE)


def test_nonfinite_message_names_the_token():
    with pytest.raises(PixelListError, match="not finite: 'nan'"):
        parse_pixel_text("1 2 nan 1", SHAPE)


def test_non_numeric_token_rejected():
    with pytest.raises(PixelListError, match="not a number: 'abc'"):
        parse_pixel_text("abc 1", SHAPE)


def test_numeric_errors_come_before_the_odd_count():
    with pytest.raises(PixelListError, match="not a number: 'x'"):
        parse_pixel_text("1 2 x", SHAPE)


def test_zero_with_one_based_is_out_of_bounds():
    with pytest.raises(PixelListError, match="outside"):
        parse_pixel_text("0 1", SHAPE, one_based=True)


@pytest.mark.parametrize("text", ["-1 0", "0 -1", "5 0", "0 4"])
def test_negative_and_past_the_edge_rejected_not_wrapped(text):
    with pytest.raises(PixelListError, match="outside"):
        parse_pixel_text(text, SHAPE)


def test_outside_message_shows_typed_values_and_axes():
    with pytest.raises(
        PixelListError, match=r"pixel \(x=9, y=1\) is outside the 4x5 detector"
    ):
        parse_pixel_text("3 1  9 1", SHAPE)
    with pytest.raises(
        PixelListError, match=r"pixel \(row=4, col=1\) is outside the 4x5 detector"
    ):
        parse_pixel_text("4 1", SHAPE, row_col=True)
    with pytest.raises(PixelListError, match=r"pixel \(x=6, y=1\) is outside"):
        parse_pixel_text("6 1", SHAPE, one_based=True)


def test_row_col_order_is_not_silently_swapped():
    # (row=4, col=0) is valid x,y-wise only if read as x=4, y=0.
    assert parse_pixel_text("4 0", SHAPE).tolist() == [[0], [4]]
    with pytest.raises(PixelListError, match="outside"):
        parse_pixel_text("4 0", SHAPE, row_col=True)


@pytest.mark.parametrize("text", ["1e300 0", "0 -1e300", "1" + "0" * 30 + " 0"])
def test_huge_integers_are_outside_not_an_overflow(text):
    with pytest.raises(PixelListError, match="outside"):
        parse_pixel_text(text, SHAPE)


def test_json_huge_integers_are_outside_not_an_overflow(tmp_path):
    p = tmp_path / "p.json"
    for big in (10**400, -(10**400)):
        p.write_text(json.dumps({"Bad pixels": [{"Pixel": [big, 1]}]}))
        with pytest.raises(PixelListError, match="outside"):
            load_pixel_file(str(p), SHAPE)


def test_json_bad_pixels_format(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"Bad pixels": [{"Pixel": [3, 1]}, {"Pixel": [0, 2.0]}]}))
    assert load_pixel_file(str(p), SHAPE).tolist() == [[1, 2], [3, 0]]


def test_json_honours_row_col_and_one_based(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"Bad pixels": [{"Pixel": [2, 4]}]}))
    out = load_pixel_file(str(p), SHAPE, row_col=True, one_based=True)
    assert out.tolist() == [[1], [3]]


def test_json_wrong_shape_or_values_rejected(tmp_path):
    p = tmp_path / "p.json"
    layout = 'JSON must be {"Bad pixels"'
    pair = '"Pixel" must be a list of two numbers'
    bodies = (
        ({"x": []}, layout),
        ([], layout),
        ({"Bad pixels": {}}, layout),
        ({"Bad pixels": [[1, 2]]}, pair),
        ({"Bad pixels": [{"Pixel": [1]}]}, pair),
        ({"Bad pixels": [{"Pixel": [1, 2, 3]}]}, pair),
        ({"Bad pixels": [{"Pixel": "12"}]}, pair),
        ({"Bad pixels": [{"Pixel": [1.5, 2]}]}, "not an integer: '1.5'"),
        ({"Bad pixels": [{"Pixel": [None, 2]}]}, "not a number: None"),  # json null
        ({"Bad pixels": [{"Pixel": [1, True]}]}, "not a number: True"),  # not a bool
        ({"Bad pixels": [{"Pixel": [[1], 2]}]}, "not a number: [1]"),
        ({"Bad pixels": [{"Pixel": [{"a": 1}, 2]}]}, "not a number: {'a': 1}"),
        ({"Bad pixels": [{"Pixel": ["1", 2]}]}, "not a number: '1'"),  # not a number
    )
    for body, message in bodies:
        p.write_text(json.dumps(body))
        with pytest.raises(PixelListError, match=re.escape(message)):
            load_pixel_file(str(p), SHAPE)


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_json_nonfinite_literal_rejected(tmp_path, literal):
    p = tmp_path / "p.json"
    p.write_text('{"Bad pixels": [{"Pixel": [%s, 2]}]}' % literal)
    with pytest.raises(PixelListError, match="not finite"):
        load_pixel_file(str(p), SHAPE)


def test_malformed_json_and_missing_file_rejected(tmp_path):
    p = tmp_path / "p.json"
    p.write_text("{not json")
    with pytest.raises(PixelListError):
        load_pixel_file(str(p), SHAPE)
    with pytest.raises(PixelListError):
        load_pixel_file(str(tmp_path / "absent.txt"), SHAPE)


def test_csv_and_whitespace_files(tmp_path):
    (tmp_path / "a.csv").write_text("3,1\n0,2\n")
    (tmp_path / "a.txt").write_text("3 1\n0 2\n")
    expected = [[1, 2], [3, 0]]
    assert load_pixel_file(str(tmp_path / "a.csv"), SHAPE).tolist() == expected
    assert load_pixel_file(str(tmp_path / "a.txt"), SHAPE).tolist() == expected


def test_unknown_extension_rejected(tmp_path):
    (tmp_path / "a.dat").write_text("1 1")
    with pytest.raises(PixelListError, match="extension"):
        load_pixel_file(str(tmp_path / "a.dat"), SHAPE)


def test_duplicates_collapsed():
    assert parse_pixel_text("1 1 1 1, (1 1)", SHAPE).tolist() == [[1], [1]]


def test_result_is_the_masklist_layout():
    zero_loc = parse_pixel_text("3 1", SHAPE)
    worker = MaskList(SHAPE)
    worker.evaluate(zero_loc=zero_loc)
    assert not worker.get_mask()[1, 3] and worker.get_mask().sum() == 19


@pytest.mark.parametrize("token", ["2.9999999999999999", "1_0", "\u0661", "1e-1"])
def test_non_integral_or_non_ascii_tokens_are_refused_not_rounded(token):
    # float("2.9999999999999999") == 3.0 and float("1_0") == 10.0: the check must
    # look at the typed token, not at the float it converts to.
    with pytest.raises(PixelListError, match="not an? (integer|number)"):
        parse_pixel_text(f"{token} 1", SHAPE)


def test_exact_integer_decimal_forms_still_accepted():
    assert parse_pixel_text("3.0 1", SHAPE).tolist() == [[1], [3]]
    assert parse_pixel_text("0 1e2", (200, 5)).tolist() == [[100], [0]]


def test_outside_message_names_the_typed_token():
    with pytest.raises(PixelListError, match=r"\(x=9\.0, y=1e0\) is outside"):
        parse_pixel_text("9.0 1e0", SHAPE)


def test_deep_json_is_a_pixel_list_error(tmp_path):
    p = tmp_path / "p.json"
    p.write_text("[" * 100000)
    with pytest.raises(PixelListError, match="invalid JSON"):
        load_pixel_file(str(p), SHAPE)


def test_utf8_bom_file_is_read(tmp_path):
    p = tmp_path / "p.csv"
    p.write_bytes(b"\xef\xbb\xbf3,1\n0,2\n")
    assert load_pixel_file(str(p), SHAPE).tolist() == [[1, 2], [3, 0]]


def _json_pixel(tmp_path, token):
    p = tmp_path / "p.json"
    p.write_text('{"Bad pixels": [{"Pixel": [%s, 1]}]}' % token)
    return load_pixel_file(str(p), SHAPE)


def test_json_float_tokens_are_checked_as_typed_not_as_floats(tmp_path):
    with pytest.raises(PixelListError, match="not an integer: '2.9999999999999999'"):
        _json_pixel(tmp_path, "2.9999999999999999")
    assert _json_pixel(tmp_path, "3.0").tolist() == [[1], [3]]
    assert _json_pixel(tmp_path, "1e0").tolist() == [[1], [1]]
    assert _json_pixel(tmp_path, "3").tolist() == [[1], [3]]


def test_json_outside_message_echoes_the_typed_token(tmp_path):
    with pytest.raises(PixelListError, match=r"\(x=9\.0, y=1\) is outside"):
        _json_pixel(tmp_path, "9.0")


def test_json_underscore_number_is_invalid_json(tmp_path):
    with pytest.raises(PixelListError, match="invalid JSON"):
        _json_pixel(tmp_path, "1_0")


@pytest.mark.parametrize("token", ["0e99999999999999999999", "1e-99999999999999999999"])
def test_unevaluable_exponents_are_refused_not_raised(tmp_path, token):
    with pytest.raises(PixelListError, match="exponent out of range"):
        parse_pixel_text(f"{token} 1", SHAPE)
    with pytest.raises(PixelListError, match="exponent out of range"):
        _json_pixel(tmp_path, token)


def test_zero_with_a_large_but_evaluable_exponent_still_works(tmp_path):
    assert parse_pixel_text("0e-99999999999 1", SHAPE).tolist() == [[1], [0]]
    assert _json_pixel(tmp_path, "0e-99999999999").tolist() == [[1], [0]]
