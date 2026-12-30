"""Rigaku event-stream loader: 500k ``.bin`` and ``.bix``."""

import io
import os
import types
from pathlib import Path

import numpy as np
import pytest

from tests.unit.simplemask.conftest import symlink_or_skip
from xpcsviewer.simplemask.raw_file_worker import load_raw_average
from xpcsviewer.simplemask.reader.formats import get_format_loader, rigaku
from xpcsviewer.simplemask.reader.formats.rigaku import (
    LAYOUT_500K,
    LAYOUT_BIX,
    Rigaku3MDataset,
    RigakuDataset,
)
from xpcsviewer.simplemask.reader.io_utils import file_revision

from .conftest import rigaku_words


def count_calls(monkeypatch, module, name):
    """Wrap ``module.name(f, lo, n)``; counts calls and records each ``n``."""
    real = getattr(module, name)
    spy = types.SimpleNamespace(calls=0, sizes=[])

    def wrapper(f, lo, n):
        spy.calls += 1
        spy.sizes.append(n)
        return real(f, lo, n)

    monkeypatch.setattr(module, name, wrapper)
    return spy


@pytest.fixture(autouse=True)
def _clear_index_cache():
    rigaku._INDEX_CACHE.clear()


def test_event_word_bytes(make_rigaku):
    assert Path(make_rigaku([(3, 5, 7)])).read_bytes() == bytes.fromhex(
        "0700050000030000"
    )
    assert Path(
        make_rigaku([(3, 5, 7)], LAYOUT_BIX, name="a.bix")
    ).read_bytes() == bytes.fromhex("0750000003000000")
    with pytest.raises(ValueError, match="does not fit"):
        make_rigaku([(0, 2**20, 1)], LAYOUT_BIX)  # index is 20 bits wide in .bix


@pytest.mark.parametrize("layout", [LAYOUT_500K, LAYOUT_BIX])
def test_mean_over_frames(make_rigaku, layout):
    path = make_rigaku([(0, 5, 3), (0, 5, 1), (2, 7, 4095)], layout)
    ds = RigakuDataset(path, layout)
    img = ds.get_scattering(num_frames=0)
    assert img.dtype == np.float64 and img.shape == layout.module_shape
    assert ds.default_frame_average == 100
    flat = img.ravel()
    assert flat[5] == 4 / 3 and flat[7] == 4095 / 3  # frames 0, 1 (empty), 2


def test_count_keeps_12_bits(make_rigaku):
    ds = RigakuDataset(make_rigaku([(0, 3, 4095)]))
    assert ds.get_scattering(num_frames=0).ravel()[3] == 4095


def test_frame_subset_uses_offsets(make_rigaku):
    path = make_rigaku([(0, 1, 7), (1, 2, 5), (2, 3, 9)])
    ds = RigakuDataset(path)
    flat = ds.get_scattering(num_frames=1, begin_idx=1).ravel()
    assert flat[2] == 5 and flat[1] == 0 and flat[3] == 0
    assert ds.read_range == (1, 2, 3)


def test_internal_gap_and_tail_frames_are_empty(make_rigaku):
    path = make_rigaku([(0, 5, 3), (3, 7, 4)])  # frames 1, 2 absent
    ds = RigakuDataset(path, total_frames=6)  # frames 4, 5 past the last event
    assert ds.frame_count == 6
    assert ds.get_frames_mean(1, 3).sum() == 0  # the gap
    assert ds.get_frames_mean(4, 6).sum() == 0  # the tail
    assert ds.get_frames_mean(3, 4).ravel()[7] == 4
    flat = ds.get_scattering(num_frames=0).ravel()
    assert flat[5] == 3 / 6 and flat[7] == 4 / 6  # denominator is all 6 frames


def test_frame_index_offsets_match_bisection(make_rigaku):
    path = make_rigaku([(1, 0, 1), (1, 1, 1), (4, 0, 1), (4, 1, 1), (4, 2, 1)])
    idx = rigaku._frame_index(path, LAYOUT_500K, file_revision(path), None)
    assert [idx.offset(f) for f in range(7)] == [0, 0, 2, 2, 2, 5, 5]


def test_module_index_offset_folds(make_rigaku):
    ds = RigakuDataset(make_rigaku([(0, 1024**2 + 3, 2)]))
    assert ds.index_offset == 1024**2
    assert ds.get_scattering(num_frames=0).ravel()[3] == 2


@pytest.mark.parametrize("index", [512 * 1024, 2**21 - 1])
def test_event_outside_detector_raises(make_rigaku, index):
    ds = RigakuDataset(make_rigaku([(0, 5, 1), (0, index, 1)]))
    with pytest.raises(ValueError, match="outside"):
        ds.get_scattering(num_frames=0)


def test_event_below_the_module_offset_raises(make_rigaku):
    ds = RigakuDataset(make_rigaku([(0, 1024**2 + 3, 1), (0, 5, 1)]))
    with pytest.raises(ValueError, match="outside"):
        ds.get_scattering(num_frames=0)


@pytest.mark.parametrize("layout", [LAYOUT_500K, LAYOUT_BIX])
def test_last_pixel_of_the_module(make_rigaku, layout):
    rows, cols = layout.module_shape
    path = make_rigaku([(0, rows * cols - 1, 3)], layout)
    img = RigakuDataset(path, layout).get_scattering(num_frames=0)
    assert img[-1, -1] == 3 and img.sum() == 3


def test_rewritten_with_events_outside_the_module_raises_changed(make_rigaku):
    path = make_rigaku([(0, 0, 1), (1, 0, 1)])
    ds = RigakuDataset(path)
    ds.get_frames_mean(0, 1)  # index cached
    make_rigaku([(0, 2**21 - 1, 1), (1, 0, 1)])  # same name and size
    with pytest.raises(OSError, match="changed while being read"):
        ds.get_frames_mean(0, 1)


def test_rewritten_out_of_order_before_the_scan_raises_changed(make_rigaku):
    path = make_rigaku([(0, 0, 1), (1, 0, 1)])
    ds = RigakuDataset(path)
    make_rigaku([(1, 0, 1), (0, 0, 1)])
    with pytest.raises(OSError, match="changed while being read"):
        ds.get_frames_mean(0, 1)


@pytest.mark.parametrize("indexed", [False, True])
def test_a_replaced_file_is_refused_before_reading(make_rigaku, monkeypatch, indexed):
    path = make_rigaku([(0, 0, 1), (1, 0, 1)])
    ds = RigakuDataset(path)
    if indexed:
        ds.get_frames_mean(0, 1)
    os.replace(make_rigaku([(0, 1, 1), (1, 1, 1)], name="b.bin"), path)
    spy = count_calls(monkeypatch, rigaku, "_read_chunk")
    with pytest.raises(OSError, match="changed while being read"):
        ds.get_frames_mean(0, 1)
    assert spy.calls == 0


def test_index_lock_is_free_during_the_scan(make_rigaku):
    path = make_rigaku([(0, 0, 1)])
    held = []
    rigaku._frame_index(
        path,
        LAYOUT_500K,
        file_revision(path),
        lambda: held.append(rigaku._INDEX_LOCK.locked()),
    )
    assert held == [False]


def test_sum_frames_takes_the_callback_by_name(make_rigaku):
    ds = RigakuDataset(make_rigaku([(0, 0, 1)]))
    with pytest.raises(TypeError):
        ds.sum_frames(0, 1, None)


def test_out_of_order_frames_raise(make_rigaku):
    with pytest.raises(ValueError, match="frame order"):
        RigakuDataset(make_rigaku([(1, 0, 1), (0, 0, 1)])).get_scattering(num_frames=0)


def test_order_drop_across_chunk_boundary(make_rigaku, monkeypatch):
    monkeypatch.setattr(rigaku, "_CHUNK_EVENTS", 2)  # chunks [0, 3] [2, 4]
    path = make_rigaku([(0, 0, 1), (3, 0, 1), (2, 0, 1), (4, 0, 1)])
    with pytest.raises(ValueError, match="frame order decreases at event 2"):
        RigakuDataset(path).get_frames_mean(0, 1)


def test_order_drop_outside_requested_range(make_rigaku):
    path = make_rigaku([(0, 0, 1), (1, 0, 1), (2, 0, 1), (5, 0, 1), (4, 0, 1)])
    with pytest.raises(ValueError, match="frame order decreases at event 4"):
        RigakuDataset(path).get_scattering(begin_idx=0, num_frames=1)


def test_large_decrease_not_hidden_by_unsigned_wrap(make_rigaku):
    with pytest.raises(ValueError, match="frame order"):
        RigakuDataset(make_rigaku([(2**23, 0, 1), (0, 0, 1)])).get_frames_mean(0, 1)


def test_index_cached_per_file_revision(make_rigaku, monkeypatch):
    path = make_rigaku([(0, 0, 1), (1, 0, 1)])
    spy = count_calls(monkeypatch, rigaku, "_read_chunk")
    RigakuDataset(path).get_frames_mean(0, 1)
    scans = spy.calls
    RigakuDataset(path).get_frames_mean(0, 1)  # unchanged: data read, no rescan
    assert spy.calls - scans == 1
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))  # new revision
    before = spy.calls
    RigakuDataset(path).get_frames_mean(0, 1)
    assert spy.calls - before > 1


def test_index_cache_keeps_eight_entries(make_rigaku):
    for n in range(10):
        RigakuDataset(make_rigaku([(0, 0, 1)], name=f"{n}.bin")).get_frames_mean(0, 1)
    assert [Path(key[0]).name for key in rigaku._INDEX_CACHE] == [
        f"{n}.bin" for n in range(2, 10)
    ]


def test_index_cache_misses_on_replaced_file(make_rigaku):
    a = make_rigaku([(0, 5, 1), (1, 5, 1)], name="a.bin")
    RigakuDataset(a).get_frames_mean(0, 1)  # caches a's index
    st = os.stat(a)
    b = make_rigaku([(0, 5, 1), (2, 5, 1)], name="b.bin")  # same size, other content
    os.utime(b, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(b, a)
    ds = RigakuDataset(a)
    assert ds.frame_count == 3 and ds.get_frames_mean(2, 3).ravel()[5] == 1


def test_file_truncated_after_index_raises(make_rigaku):
    path = make_rigaku([(0, 0, 1), (1, 0, 1), (2, 0, 1)])
    ds = RigakuDataset(path)
    ds.get_frames_mean(0, 1)  # index built
    os.truncate(path, 16)
    with pytest.raises(OSError, match="changed"):
        ds.get_frames_mean(0, 1)  # the read itself is still inside the file
    with pytest.raises(OSError, match="changed"):
        ds.get_frames_mean(2, 3)  # short read


def test_a_file_truncated_before_the_scan_raises(make_rigaku):
    path = make_rigaku([(0, 0, 1), (1, 0, 1), (2, 0, 1)])
    ds = RigakuDataset(path)
    os.truncate(path, 16)
    with pytest.raises(OSError, match="changed"):
        ds.get_frames_mean(0, 1)
    assert not rigaku._INDEX_CACHE


def test_a_file_overwritten_during_the_scan_is_not_cached(make_rigaku):
    path = make_rigaku([(0, 0, 1), (1, 0, 1)])
    ds = RigakuDataset(path)

    def overwrite():
        Path(path).write_bytes(rigaku_words([(0, 1, 1), (1, 0, 1)]).tobytes())

    with pytest.raises(OSError, match="changed"):
        ds.get_frames_mean(0, 1, check_cancelled=overwrite)
    assert not rigaku._INDEX_CACHE


def test_a_file_that_grew_is_read_as_indexed(make_rigaku):
    path = make_rigaku([(0, 5, 3), (1, 6, 4)])
    ds = RigakuDataset(path)
    with open(path, "ab") as f:  # before the scan: more counts and more frames
        f.write(rigaku_words([(1, 6, 100), (7, 5, 100)]).tobytes())
    img = ds.get_scattering(num_frames=0).ravel()
    assert img[5] == 1.5 and img[6] == 2 and img.sum() == 3.5
    assert ds.frame_count == 2 and ds.num_events == 2


def test_total_frames_is_raised_never_lowered(make_rigaku):
    ds = RigakuDataset(make_rigaku([(0, 1, 1), (3, 1, 1)]))
    assert ds.last_frame_count == 4 and ds.frame_count == 4
    ds.set_total_frames(9)
    assert ds.frame_count == 9 and ds.last_frame_count == 4
    ds.set_total_frames(2)
    assert ds.frame_count == 4


def test_assert_unchanged_after_replacement_raises(make_rigaku):
    path = make_rigaku([(0, 1, 1)], name="a.bin")
    ds = RigakuDataset(path)
    ds.assert_unchanged()
    os.replace(make_rigaku([(0, 1, 1)], name="b.bin"), path)  # new inode
    with pytest.raises(OSError, match="changed"):
        ds.assert_unchanged()


def test_trailing_partial_word_noted(make_rigaku):
    path = make_rigaku([(0, 5, 3)])
    with open(path, "ab") as f:
        f.write(b"\0\0\0")
    ds = RigakuDataset(path)
    assert ds.get_scattering(num_frames=0).ravel()[5] == 3
    assert ds.notes == ["ignored 3 trailing bytes after the last complete 8-byte event"]


def test_too_small_file_raises(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"\0" * 4)
    with pytest.raises(ValueError, match="smaller than one"):
        RigakuDataset(str(p))


def test_bix_is_read_in_chunks(make_rigaku, monkeypatch):
    monkeypatch.setattr(rigaku, "_CHUNK_EVENTS", 2)
    ds = RigakuDataset(
        make_rigaku([(f, f, 1) for f in range(7)], LAYOUT_BIX), LAYOUT_BIX
    )
    spy = count_calls(monkeypatch, rigaku, "_read_chunk")
    rigaku._frame_index(ds.fname, LAYOUT_BIX, ds.revision, None)
    assert spy.calls == 4 and max(spy.sizes) <= 2  # never the whole file
    spy.calls, spy.sizes = 0, []
    img = ds.get_scattering(num_frames=0)  # data reads only: index cached
    assert spy.calls == 4 and max(spy.sizes) <= 2
    np.testing.assert_array_equal(img.ravel()[:8], [1 / 7] * 7 + [0])


def test_cancel_between_chunks(make_rigaku, monkeypatch):
    monkeypatch.setattr(rigaku, "_CHUNK_EVENTS", 2)
    calls = []

    def check():
        calls.append(1)
        if len(calls) == 2:
            raise InterruptedError

    ds = RigakuDataset(make_rigaku([(f, 0, 1) for f in range(7)]))
    with pytest.raises(InterruptedError):
        ds.get_scattering(num_frames=0, check_cancelled=check)
    assert ds.read_range is None and not rigaku._INDEX_CACHE


def test_cancel_during_the_sum(make_rigaku, monkeypatch):
    monkeypatch.setattr(rigaku, "_CHUNK_EVENTS", 2)
    ds = RigakuDataset(make_rigaku([(f, 0, 1) for f in range(7)]))
    ds.get_scattering(num_frames=0)  # index cached, read_range set

    def check():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        ds.get_scattering(num_frames=0, check_cancelled=check)
    assert ds.read_range is None
    with pytest.raises(InterruptedError):
        ds.get_frames_mean(0, 1, check_cancelled=check)


def test_cancel_between_chunks_of_the_sum(make_rigaku, monkeypatch):
    monkeypatch.setattr(rigaku, "_CHUNK_EVENTS", 1)
    ds = RigakuDataset(make_rigaku([(f, 0, 1) for f in range(7)]))
    ds.get_frames_mean(0, 7)  # index cached
    spy = count_calls(monkeypatch, rigaku, "_read_chunk")

    def check():
        if spy.calls == 2:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        ds.get_frames_mean(0, 7, check_cancelled=check)
    assert spy.calls == 2


def test_cancel_in_a_range_without_events(make_rigaku):
    ds = RigakuDataset(make_rigaku([(0, 0, 1), (2, 0, 1)]))
    ds.get_frames_mean(0, 1)  # index cached

    def check():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        ds.get_frames_mean(1, 2, check_cancelled=check)


@pytest.mark.parametrize("begin,end", [(0, 1), (0, 3), (1, 2)])
def test_frames_mean_matches_scattering(make_rigaku, begin, end):
    ds = RigakuDataset(make_rigaku([(0, 1, 3), (1, 2, 5), (2, 3, 7)]))
    np.testing.assert_array_equal(
        ds.get_frames_mean(begin, end),
        ds.get_scattering(num_frames=end - begin, begin_idx=begin),
    )
    np.testing.assert_array_equal(
        ds.get_frames_mean(1, 99), ds.get_scattering(num_frames=0, begin_idx=1)
    )


@pytest.mark.parametrize(
    "name,layout",
    [
        ("a.bin", LAYOUT_500K),
        ("A.BIN", LAYOUT_500K),
        ("a.bix", LAYOUT_BIX),
        ("A.Bix", LAYOUT_BIX),
    ],
)
def test_dispatch_rigaku(make_rigaku, name, layout):
    loader = get_format_loader(make_rigaku([(0, 0, 1)], layout, name=name))
    assert isinstance(loader, RigakuDataset)
    assert loader.det_size == layout.module_shape


def test_load_raw_average_records_the_frame_range(make_rigaku):
    path = make_rigaku([(0, 1, 8), (1, 2, 4), (2, 3, 6)])
    result = load_raw_average(path, "APS_8IDI", begin_idx=1, num_frames=0)
    image = result["scattering"]
    assert image.shape == (512, 1024) and image.dtype == np.float64
    np.testing.assert_array_equal(image.ravel()[:4], [0, 0, 2, 3])
    assert result["frame_range"] == (1, 3)
    assert result["frame_count"] == 3
    assert result["frame_note"] == ""
    [note] = result["notes"]  # none from the loader
    assert note.startswith("no metadata read: no *_metadata.hdf found")


@pytest.mark.parametrize("name", ["a.bin", "a.bix", "a.imm"])
def test_dispatch_ignores_options_of_other_formats(make_rigaku, make_imm, name):
    if name == "a.imm":
        path = make_imm(np.ones((1, 2, 2)), name=name)
    else:
        path = make_rigaku([(0, 0, 1)], name=name)
    assert get_format_loader(path, data_path="/entry/data").frame_count == 1


# Rigaku 3M: six module files, file number n at slot SLOT[n] of a 3x2 canvas.
SLOT = {n: slot for slot, n in enumerate((5, 0, 4, 1, 3, 2))}


def corner(image, n):
    """The first pixel of the module of file number ``n`` in the stitched image."""
    row, col = divmod(SLOT[n], 2)
    return image[row * (512 + 70), col * (1024 + 52)]


@pytest.mark.parametrize("picked", ["000", "003", "005"])
def test_any_member_opens_the_set(make_rigaku_3m, picked):
    stem = make_rigaku_3m()
    ds = get_format_loader(f"{stem}.{picked}")
    assert isinstance(ds, Rigaku3MDataset) and ds.det_size == (1676, 2100)
    assert ds.backing_files == tuple(f"{stem}.00{n}" for n in range(6))
    assert ds.default_frame_average == 100


def test_upper_case_names_open_the_set(tmp_path, make_rigaku_3m):
    make_rigaku_3m()
    for n in range(6):
        os.rename(tmp_path / f"scan.bin.00{n}", tmp_path / f"SCAN.BIN.00{n}")
    ds = get_format_loader(str(tmp_path / "SCAN.BIN.002"))
    assert isinstance(ds, Rigaku3MDataset)
    assert ds.backing_files[5] == str(tmp_path / "SCAN.BIN.005")


def test_module_order_and_gaps(make_rigaku_3m):
    ds = Rigaku3MDataset(make_rigaku_3m() + ".000")
    image = ds.get_scattering(num_frames=0)
    assert image.dtype == np.float64 and image.shape == (1676, 2100)
    assert [corner(image, n) for n in range(6)] == [1, 2, 3, 4, 5, 6]
    assert not image[~ds.valid_pixels].any()


def test_3m_index_offset_and_last_pixel(make_rigaku_3m):
    last = 512 * 1024 - 1
    events = {n: [(0, 1024**2, 1), (0, 1024**2 + last, n + 10)] for n in range(6)}
    image = Rigaku3MDataset(make_rigaku_3m(events) + ".000").get_scattering(
        num_frames=0
    )
    # file .001 is the module at row 1, column 1; .005 the one at the top left
    assert image[582 + 511, 1076 + 1023] == 11 and image[511, 1023] == 15
    assert image.sum() == 6 + sum(range(10, 16))


def test_gap_pixels_are_invalid(make_rigaku_3m):
    valid = Rigaku3MDataset(make_rigaku_3m() + ".000").valid_pixels
    assert valid.dtype == bool and valid.sum() == 6 * 512 * 1024
    assert not valid[512:582].any() and not valid[1094:1164].any()
    assert not valid[:, 1024:1076].any()


@pytest.mark.parametrize("n", range(6))
def test_missing_module_is_named(make_rigaku_3m, n):
    stem = make_rigaku_3m()
    os.remove(f"{stem}.00{n}")
    with pytest.raises(FileNotFoundError, match=rf"scan\.bin\.00{n}"):
        Rigaku3MDataset(f"{stem}.00{(n + 1) % 6}")


def test_all_missing_modules_are_named(make_rigaku_3m):
    stem = make_rigaku_3m()
    os.remove(f"{stem}.001")
    os.remove(f"{stem}.004")
    with pytest.raises(FileNotFoundError, match=r"bin\.001.*bin\.004"):
        Rigaku3MDataset(f"{stem}.000")


def test_module_below_one_event_is_named(make_rigaku_3m):
    stem = make_rigaku_3m()
    Path(f"{stem}.004").write_bytes(b"1234567")
    with pytest.raises(ValueError, match=r"scan\.bin\.004.*smaller than one"):
        Rigaku3MDataset(f"{stem}.000")


def test_common_frame_denominator(make_rigaku_3m):
    events = {n: [(0, 0, 4)] for n in range(6)} | {0: [(0, 0, 4), (3, 0, 8)]}
    ds = Rigaku3MDataset(make_rigaku_3m(events) + ".000")
    assert ds.frame_count == 4
    image = ds.get_scattering(num_frames=0)
    assert ds.read_range == (0, 4, 4)
    assert corner(image, 1) == 4 / 4  # a short module is divided by 4, not by 1
    assert corner(image, 0) == (4 + 8) / 4
    np.testing.assert_array_equal(ds.get_frames_mean(0, 9), image)  # end clamped
    assert corner(ds.get_scattering(num_frames=2, begin_idx=2), 0) == 8 / 2
    assert ds.read_range == (2, 4, 4)


@pytest.mark.parametrize(
    "n,events",
    [
        (2, [(0, 0, 3), (5, 0, 3)]),  # longer: it would raise the common count
        (0, [(0, 0, 3)]),  # the longest is now shorter: the divisor would be wrong
    ],
)
def test_module_replaced_after_opening_is_refused(
    make_rigaku_3m, make_rigaku, n, events
):
    by_module = {k: [(0, 0, 1)] for k in range(6)} | {0: [(0, 0, 1), (3, 0, 1)]}
    stem = make_rigaku_3m(by_module)
    ds = Rigaku3MDataset(f"{stem}.000")
    assert ds.frame_count == 4
    os.replace(make_rigaku(events, name="new.bin"), f"{stem}.00{n}")
    match = rf"scan\.bin\.00{n} changed"
    with pytest.raises(OSError, match=match):
        ds.get_scattering(num_frames=0)
    assert ds.read_range is None
    with pytest.raises(OSError, match=match):
        ds.get_frames_mean(0, 1)


def test_module_replaced_after_it_was_read_blocks_the_result(
    make_rigaku_3m, make_rigaku, monkeypatch
):
    stem = make_rigaku_3m()
    ds = Rigaku3MDataset(f"{stem}.000")
    last = ds._modules[-1]  # .005, read after .000
    real = last.sum_frames

    def sum_then_replace_first(*args, **kwargs):
        out = real(*args, **kwargs)
        os.replace(make_rigaku([(0, 0, 9)], name="new.bin"), f"{stem}.000")
        return out

    monkeypatch.setattr(last, "sum_frames", sum_then_replace_first)
    with pytest.raises(OSError, match=r"scan\.bin\.000 changed"):
        ds.get_scattering(num_frames=0)
    assert ds.read_range is None


def test_module_removed_after_opening_is_named(make_rigaku_3m):
    stem = make_rigaku_3m()
    ds = Rigaku3MDataset(f"{stem}.000")
    os.remove(f"{stem}.003")
    with pytest.raises(OSError, match=r"scan\.bin\.003"):
        ds.get_scattering(num_frames=0)


def test_module_notes_are_prefixed_and_in_file_order(make_rigaku_3m):
    events = {n: [(0, 0, 1)] for n in range(6)} | {0: [(0, 0, 1), (3, 0, 1)]}
    stem = make_rigaku_3m(events)
    with open(f"{stem}.001", "ab") as f:
        f.write(b"xyz")
    notes = Rigaku3MDataset(f"{stem}.000").notes
    assert notes[:2] == [
        "scan.bin.001: ignored 3 trailing bytes after the last complete 8-byte event",
        "scan.bin.001 ends at frame 0 of 4; frames 1-3 are counted as empty",
    ]
    assert [note.split()[0] for note in notes[2:]] == [
        f"scan.bin.00{n}" for n in range(2, 6)
    ]


def test_equal_modules_have_no_notes(make_rigaku_3m):
    assert Rigaku3MDataset(make_rigaku_3m() + ".000").notes == []


@pytest.mark.parametrize(
    "events,match",
    [
        ([(1, 0, 1), (0, 0, 1)], "frame order"),
        ([(0, 2**19, 1)], "outside the 512x1024 module"),
    ],
)
def test_invalid_module_names_its_file(make_rigaku_3m, events, match):
    stem = make_rigaku_3m({2: events})
    with pytest.raises(ValueError, match=rf"scan\.bin\.002.*{match}"):
        Rigaku3MDataset(f"{stem}.000").get_scattering(num_frames=0)


def test_cancel_during_the_set_leaves_no_range(make_rigaku_3m):
    ds = Rigaku3MDataset(make_rigaku_3m() + ".000")
    ds.get_scattering(num_frames=0)

    def check():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        ds.get_scattering(num_frames=0, check_cancelled=check)
    assert ds.read_range is None
    with pytest.raises(InterruptedError):
        ds.get_frames_mean(0, 1, check_cancelled=check)


def test_short_read_in_a_chunk_returns_no_image(make_rigaku, monkeypatch):
    ds = RigakuDataset(make_rigaku([(f, 0, 1) for f in range(3)]))
    ds.get_scattering(num_frames=0)  # index cached

    class Short(io.FileIO):
        def readinto(self, buffer):
            return super().readinto(memoryview(buffer).cast("B")[:-8])

    # the file itself is unchanged, so only the length check of the read can raise
    monkeypatch.setattr(rigaku, "open", lambda name, mode: Short(name), raising=False)
    with pytest.raises(OSError, match="changed while being read"):
        ds.get_scattering(num_frames=0)
    assert ds.read_range is None


def test_3m_cancel_with_nothing_to_read(make_rigaku_3m):
    events = [(0, 0, 1), (2, 0, 1)]  # nothing in frame 1
    ds = Rigaku3MDataset(make_rigaku_3m(dict.fromkeys(range(6), events)) + ".000")
    ds.get_frames_mean(0, 1)  # every index is cached

    def cancel():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        ds.get_frames_mean(1, 2, check_cancelled=cancel)


def test_3m_cancel_at_the_second_module_with_nothing_to_read(make_rigaku_3m):
    events = [(0, 0, 1), (2, 0, 1)]  # nothing in frame 1
    ds = Rigaku3MDataset(make_rigaku_3m(dict.fromkeys(range(6), events)) + ".000")
    ds.get_scattering(num_frames=1, begin_idx=1)  # every index is cached
    assert ds.read_range == (1, 2, 3)
    calls = []

    def cancel():
        calls.append(1)
        if len(calls) == 2:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        ds.get_scattering(num_frames=1, begin_idx=1, check_cancelled=cancel)
    assert len(calls) == 2 and ds.read_range is None


def test_3m_relative_name_gives_absolute_module_paths(make_rigaku_3m, monkeypatch):
    stem = Path(make_rigaku_3m())
    monkeypatch.chdir(stem.parent)
    ds = Rigaku3MDataset(f"{stem.name}.003")
    assert ds.backing_files == tuple(f"{stem}.00{n}" for n in range(6))


def test_3m_path_through_a_symlinked_folder(make_rigaku_3m, tmp_path):
    (tmp_path / "data" / "run").mkdir(parents=True)
    (tmp_path / "home").mkdir()
    symlink_or_skip(tmp_path / "home" / "link", tmp_path / "data" / "run")
    make_rigaku_3m(dict.fromkeys(range(6), [(0, 0, 5)]), name="data/s")
    make_rigaku_3m(dict.fromkeys(range(6), [(0, 0, 9)]), name="home/s")
    picked = str(tmp_path / "home/link/../s.bin.000")
    # data/s where ".." follows the link; Windows drops "link/.." first: home/s
    in_data = os.path.samefile(picked, tmp_path / "data/s.bin.000")
    assert in_data or os.name == "nt"
    image = Rigaku3MDataset(picked).get_scattering(num_frames=0)
    assert np.unique(image[image > 0]).tolist() == [5 if in_data else 9]


def test_3m_note_for_a_single_missing_frame(make_rigaku_3m):
    events = {n: [(1, 0, 1)] for n in range(6)} | {4: [(0, 0, 1)]}
    assert Rigaku3MDataset(make_rigaku_3m(events) + ".000").notes == [
        "scan.bin.004 ends at frame 0 of 2; frame 1 is counted as empty"
    ]
