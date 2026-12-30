"""IMM loader: dense and sparse frames."""

import os
from pathlib import Path

import numpy as np
import pytest

from xpcsviewer.simplemask.raw_file_worker import load_raw_average
from xpcsviewer.simplemask.reader.formats import get_format_loader
from xpcsviewer.simplemask.reader.formats.imm import (
    _IMM_FIELDNAMES,
    IMM_HEADER,
    ImmDataset,
)

from .conftest import raw_frame


def _file(tmp_path, *frames):
    path = tmp_path / "a.imm"
    path.write_bytes(b"".join(frames))
    return str(path)


def _dense(pixels, rows=1, cols=4, compression=0):
    payload = np.asarray(pixels, "<u2").tobytes()
    return raw_frame(rows, cols, compression, len(pixels), payload)


def test_header_layout_matches_fixture():
    assert IMM_HEADER.size == 1024
    header = dict(
        zip(_IMM_FIELDNAMES, IMM_HEADER.unpack(raw_frame(3, 5, 6, 7)), strict=True)
    )
    fields = ("rows", "cols", "compression", "dlen")
    assert tuple(header[k] for k in fields) == (3, 5, 6, 7)
    assert header["mode"] == 0 and header["FFFF"] == b"\0" * 12


def test_dense_mean(make_imm):
    frames = np.arange(2 * 3 * 4, dtype=np.uint16).reshape(2, 3, 4)
    ds = ImmDataset(make_imm(frames))
    image = ds.get_scattering(num_frames=0)
    np.testing.assert_array_equal(image, frames.mean(0))
    assert image.dtype == np.float64
    assert (ds.det_size, ds.frame_count, ds.is_sparse) == ((3, 4), 2, False)
    assert ds.notes == []


def test_sparse_mean(make_imm):
    frames = np.arange(2 * 3 * 4, dtype=np.uint16).reshape(2, 3, 4)
    dense = ImmDataset(make_imm(frames)).get_scattering(num_frames=0)
    ds = ImmDataset(make_imm(frames, sparse=True))
    assert ds.is_sparse
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), dense)


def test_sparse_duplicate_index_adds(make_imm_raw):
    path = make_imm_raw(rows=1, cols=4, frames=[([1, 1], [2, 3])])
    assert ImmDataset(path).get_scattering(num_frames=0)[0, 1] == 5.0


def test_zero_event_sparse_frame_counts_in_the_mean(make_imm_raw):
    frames = [([1], [6]), ([], []), ([1], [3])]
    ds = ImmDataset(make_imm_raw(rows=1, cols=4, frames=frames))
    assert ds.frame_count == 3
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), [[0, 3, 0, 0]])
    np.testing.assert_array_equal(ds.get_frames_mean(1, 2), np.zeros((1, 4)))
    np.testing.assert_array_equal(ds.get_frames_mean(0, 2), [[0, 3, 0, 0]])


def test_all_zero_event_file_is_a_zero_image(make_imm_raw):
    path = make_imm_raw(rows=2, cols=2, frames=[([], []), ([], [])])
    image = ImmDataset(path).get_scattering(num_frames=0)
    np.testing.assert_array_equal(image, np.zeros((2, 2)))


@pytest.mark.parametrize("index", [4, -1])
def test_sparse_index_out_of_range_raises(make_imm_raw, index):
    path = make_imm_raw(rows=1, cols=4, frames=[([0], [1]), ([index], [1])])
    ds = ImmDataset(path)
    ds.get_scattering(num_frames=1)  # a good read, whose range must not survive
    with pytest.raises(OSError, match="outside"):
        ds.get_scattering(num_frames=0)
    assert ds.read_range is None


def test_negative_sparse_counts_are_summed_and_noted_once(make_imm_raw):
    frames = [([1, 2], [-1, 4]), ([1], [-3])]
    ds = ImmDataset(make_imm_raw(rows=1, cols=4, frames=frames))
    assert ds.notes == []
    for _ in range(2):
        np.testing.assert_array_equal(ds.get_scattering(num_frames=0), [[0, -2, 2, 0]])
    np.testing.assert_array_equal(ds.get_frames_mean(1, 2), [[0, -3, 0, 0]])
    assert len(ds.notes) == 1
    assert "negative" in ds.notes[0]


@pytest.mark.parametrize("compression", [1, 3])
def test_other_compression_is_dense(tmp_path, compression):
    path = _file(tmp_path, _dense([1, 2, 3, 65535], compression=compression))
    ds = ImmDataset(path)
    assert not ds.is_sparse
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), [[1, 2, 3, 65535]])


def test_different_dense_compressions_mix(tmp_path):
    path = _file(tmp_path, _dense([1, 2, 3, 4]), _dense([3, 4, 5, 6], compression=3))
    image = ImmDataset(path).get_scattering(num_frames=0)
    np.testing.assert_array_equal(image, [[2, 3, 4, 5]])


def test_dense_dlen_mismatch_raises(tmp_path):
    with pytest.raises(OSError, match="dlen"):
        ImmDataset(_file(tmp_path, _dense([0, 0, 0])))  # dlen 3 on 1x4


def test_huge_dlen_is_a_truncated_payload(tmp_path):
    path = _file(tmp_path, raw_frame(1, 4, 6, 2**32 - 1, b"\0" * 64))
    with pytest.raises(OSError, match="truncated payload"):
        ImmDataset(path)


@pytest.mark.parametrize("rows,cols", [(0, 4), (4, 0), (-1, 4), (2**14, 2**14)])
def test_bad_dimensions_raise(tmp_path, rows, cols):
    with pytest.raises(OSError, match="dimensions"):
        ImmDataset(_file(tmp_path, raw_frame(rows, cols, 0, 0)))


def test_mixed_shape_raises(tmp_path):
    second = _dense([0, 0, 0, 0], rows=2, cols=2)  # same dlen, other shape
    with pytest.raises(OSError, match="frame 1"):
        ImmDataset(_file(tmp_path, _dense([0, 0, 0, 0]), second))


def test_mixed_sparse_and_dense_raises(tmp_path):
    with pytest.raises(OSError, match="frame 1"):
        ImmDataset(_file(tmp_path, _dense([0, 0, 0, 0]), raw_frame(1, 4, 6, 0)))


def test_truncated_payload_raises(make_imm):
    path = make_imm(np.ones((2, 2, 2), np.uint16))
    os.truncate(path, os.path.getsize(path) - 2)
    with pytest.raises(OSError, match="truncated payload"):
        ImmDataset(path)


@pytest.mark.parametrize("sparse", [False, True])
def test_file_truncated_after_table_raises(make_imm, sparse):
    path = make_imm(np.ones((2, 2, 2), np.uint16), sparse=sparse)
    ds = ImmDataset(path)
    os.truncate(path, os.path.getsize(path) - 2)
    with pytest.raises(OSError, match="truncated"):
        ds.get_scattering(num_frames=0)


@pytest.mark.parametrize("tail", [2, 500])
def test_truncated_header_raises(make_imm, tail):
    path = make_imm(np.ones((1, 2, 2), np.uint16))
    with open(path, "ab") as f:
        f.write(b"\0" * tail)
    with pytest.raises(OSError, match="frame 1 has a truncated header"):
        ImmDataset(path)


def test_empty_file_raises(tmp_path):
    with pytest.raises(OSError, match="no frames"):
        ImmDataset(_file(tmp_path))


def test_read_range_follows_the_request(make_imm):
    frames = np.arange(3 * 2 * 2, dtype=np.uint16).reshape(3, 2, 2)
    ds = ImmDataset(make_imm(frames))
    assert ds.read_range is None
    image = ds.get_scattering(num_frames=1, begin_idx=1)
    np.testing.assert_array_equal(image, frames[1])
    assert ds.read_range == (1, 2, 3)
    ds.get_scattering()  # -1: the representative subset, clamped to the stack
    assert ds.read_range == (0, 3, 3)


@pytest.mark.parametrize("begin,end", [(0, 1), (1, 3)])
def test_frames_mean_matches_scattering(make_imm, begin, end):
    frames = np.arange(3 * 2 * 2, dtype=np.uint16).reshape(3, 2, 2)
    ds = ImmDataset(make_imm(frames))
    mean = ds.get_frames_mean(begin, end)
    np.testing.assert_array_equal(mean, frames[begin:end].mean(0))
    assert mean.dtype == np.float64
    np.testing.assert_array_equal(ds.get_frames_mean(1, 99), frames[1:].mean(0))
    with pytest.raises(ValueError, match="outside"):
        ds.get_frames_mean(3, 4)


@pytest.mark.parametrize("method", ["get_scattering", "get_frames_mean"])
def test_cancel_between_frames(make_imm, method):
    calls = []

    def check():
        calls.append(1)
        if len(calls) == 2:
            raise InterruptedError

    ds = ImmDataset(make_imm(np.ones((3, 2, 2), np.uint16)))
    args = (0, 3) if method == "get_frames_mean" else (0,)
    with pytest.raises(InterruptedError):
        getattr(ds, method)(*args, check_cancelled=check)


def test_a_cancelled_average_clears_the_previous_range(make_imm):
    def cancel():
        raise InterruptedError

    ds = ImmDataset(make_imm(np.ones((3, 2, 2), np.uint16)))
    ds.get_scattering(num_frames=0)
    with pytest.raises(InterruptedError):
        ds.get_scattering(num_frames=0, check_cancelled=cancel)
    assert ds.read_range is None


def test_a_file_overwritten_by_a_longer_one_raises(make_imm):
    path = make_imm(np.ones((1, 1, 4), np.uint16))
    ds = ImmDataset(path)
    make_imm(np.ones((2, 2, 2), np.uint16))  # same path and inode, larger
    with pytest.raises(OSError, match="changed while being read"):
        ds.get_scattering(num_frames=0)


@pytest.mark.parametrize("change", ["cut", "replace"])
def test_a_file_changed_after_indexing_raises(make_imm, change):
    path = make_imm(np.ones((2, 1, 4), np.uint16))
    ds = ImmDataset(path)
    if change == "cut":  # inside frame 1, while only frame 0 is read
        os.truncate(path, os.path.getsize(path) - 4)
    else:  # same length and offsets, other detector shape
        os.replace(make_imm(np.ones((2, 2, 2), np.uint16), name="b.imm"), path)
    with pytest.raises(OSError, match="changed while being read"):
        ds.get_scattering(num_frames=1)


def test_a_file_still_being_written_is_read_as_indexed(make_imm):
    path = make_imm(np.full((2, 1, 4), 3, np.uint16))
    ds = ImmDataset(path)
    with open(path, "ab") as f:
        f.write(b"\1" * 700)  # part of the next frame
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), np.full((1, 4), 3.0))
    assert ds.read_range == (0, 2, 2)


def test_a_file_cut_off_between_two_frame_reads_raises(make_imm):
    path = make_imm(np.ones((2, 2, 2), np.uint16))
    size, calls = os.path.getsize(path), []

    def cut_before_frame_1():
        calls.append(1)
        if len(calls) == 2:  # frame 1 is already in the read buffer
            os.truncate(path, size - 2)

    ds = ImmDataset(path)
    with pytest.raises(OSError, match="changed while being read"):
        ds.get_scattering(num_frames=0, check_cancelled=cut_before_frame_1)


def test_an_empty_frame_cut_off_after_indexing_raises(make_imm_raw):
    path = make_imm_raw(rows=1, cols=4, frames=[([1], [6]), ([], [])])
    ds = ImmDataset(path)
    os.truncate(path, os.path.getsize(path) - 500)  # inside the empty frame's header
    with pytest.raises(OSError, match="changed while being read"):
        ds.get_scattering(num_frames=0)


@pytest.mark.parametrize("name", ["data.imm", "DATA.IMM"])
def test_dispatch_imm(make_imm, name):
    path = make_imm(np.ones((1, 2, 2)), name=name)
    assert isinstance(get_format_loader(path), ImmDataset)


def test_load_raw_average_records_the_frame_range(make_imm):
    frames = np.arange(3 * 8 * 8, dtype=np.uint16).reshape(3, 8, 8)
    path = make_imm(frames)
    result = load_raw_average(path, "APS_8IDI", begin_idx=1, num_frames=0)
    np.testing.assert_array_equal(result["scattering"], frames[1:].mean(0))
    assert result["frame_range"] == (1, 3)
    assert result["frame_count"] == 3
    assert result["frame_note"] == ""
    [note] = result["notes"]  # none from the loader
    assert note.startswith("no metadata read: no *_metadata.hdf found")
    assert str(Path(path).resolve()) in result["input_paths"]
