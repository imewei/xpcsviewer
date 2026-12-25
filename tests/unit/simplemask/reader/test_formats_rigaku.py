"""Rigaku event-stream loader: 500k ``.bin`` and ``.bix``."""

import os
import types
from pathlib import Path

import numpy as np
import pytest

from xpcsviewer.simplemask.raw_file_worker import load_raw_average
from xpcsviewer.simplemask.reader.formats import get_format_loader, rigaku
from xpcsviewer.simplemask.reader.formats.rigaku import (
    LAYOUT_500K,
    LAYOUT_BIX,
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
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1))  # new revision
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
    assert result["notes"] == []


@pytest.mark.parametrize("name", ["a.bin", "a.bix", "a.imm"])
def test_dispatch_ignores_options_of_other_formats(make_rigaku, make_imm, name):
    if name == "a.imm":
        path = make_imm(np.ones((1, 2, 2)), name=name)
    else:
        path = make_rigaku([(0, 0, 1)], name=name)
    assert get_format_loader(path, data_path="/entry/data").frame_count == 1
