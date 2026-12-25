"""TIFF images and stacks through the NativeFiles reader."""

import json
import logging
import os
import shutil
import struct
import uuid
import warnings
import weakref
from pathlib import Path

import numpy as np
import pytest
import tifffile

from tests.unit.simplemask.reader.conftest import write_gray
from xpcsviewer.simplemask.raw_file_worker import load_raw_average
from xpcsviewer.simplemask.reader import get_reader
from xpcsviewer.simplemask.reader.beamlines.native_files import NativeFilesReader
from xpcsviewer.simplemask.reader.formats import get_format_loader
from xpcsviewer.simplemask.reader.formats import tiff as tiff_module
from xpcsviewer.simplemask.reader.formats.tiff import TiffDataset


def frames(n=5, shape=(4, 3), dtype=np.uint16):
    size = n * shape[0] * shape[1]
    return (np.arange(size) + 1).reshape(n, *shape).astype(dtype)


def write_pages(path, stack, **kw):
    """One write per page and no description, as acquisition software appends."""
    with tifffile.TiffWriter(path) as writer:
        for page in stack:
            writer.write(page, photometric="minisblack", metadata=None, **kw)


def test_fixture_is_a_page_stack(tmp_path):
    p = tmp_path / "s.tif"
    write_gray(p, np.zeros((5, 4, 3), np.uint16))
    with tifffile.TiffFile(p) as t:
        assert len(t.series) == 1 and len(t.series[0].pages) == 5


def test_single_image(tmp_path):
    p = tmp_path / "a.tif"
    img = frames(1)[0]
    write_gray(p, img)
    ds = TiffDataset(str(p))
    out = ds.get_scattering(num_frames=0)
    assert out.dtype == np.float64 and ds.det_size == (4, 3)
    assert ds.frame_count is None and ds.read_range is None and ds.notes == []
    np.testing.assert_array_equal(out, img)
    np.testing.assert_array_equal(ds.get_scattering(), img)  # the -1 default
    with pytest.raises(ValueError, match="start_frame"):
        ds.get_scattering(begin_idx=1)
    with pytest.raises(ValueError, match="cannot browse frames"):
        ds.get_frames_mean(0, 1)
    assert NativeFilesReader(str(p)).input_paths == (str(p),)


@pytest.mark.parametrize("name", ["a.tif", "b.TIF", "c.tiff", "d.TiFf"])
def test_dispatches_tiff_in_any_case(tmp_path, name):
    p = tmp_path / name
    write_gray(p, np.zeros((4, 3), np.uint16))
    assert isinstance(get_format_loader(str(p)), TiffDataset)


def test_registered_reader(tmp_path):
    p = tmp_path / "a.tif"
    write_gray(p, np.zeros((4, 3), np.uint16))
    r = get_reader("NativeFiles", str(p), data_path="/ignored")
    assert isinstance(r, NativeFilesReader)
    assert r.ftype == "NativeFiles" and r.stype == "Transmission"


def test_stack_mean_and_placeholder_geometry(tmp_path):
    stack = np.random.default_rng(0).integers(0, 1000, (5, 4, 3)).astype(np.int32)
    p = tmp_path / "s.tif"
    write_gray(p, stack)
    r = NativeFilesReader(str(p))
    r.prepare_data(num_frames=0)
    np.testing.assert_array_equal(r.scat, stack.mean(0, dtype=np.float64))
    assert r.metadata_is_placeholder is True and r.averaged_frames == (0, 5, 5)


@pytest.mark.parametrize("n", [1, 5])
def test_load_raw_average(tmp_path, n):
    p = tmp_path / "s.tif"
    write_gray(p, frames(n) if n > 1 else frames(1)[0])
    load = load_raw_average(str(p), "NativeFiles")
    assert load["metadata_is_placeholder"] is True
    assert load["frame_count"] == (None if n == 1 else n)
    assert load["frame_range"] == (None if n == 1 else (0, n))
    assert load["frame_note"] == "" and load["notes"] == []


def test_frame_range_honoured(tmp_path):
    stack = frames()
    p = tmp_path / "s.tif"
    write_gray(p, stack)
    ds = TiffDataset(str(p))
    out = ds.get_scattering(num_frames=2, begin_idx=1)
    np.testing.assert_array_equal(out, stack[1:3].mean(0))
    assert ds.read_range == (1, 3, 5)
    out = ds.get_scattering(num_frames=None, begin_idx=3)
    np.testing.assert_array_equal(out, stack[3:].mean(0))
    np.testing.assert_array_equal(ds.get_frames_mean(3, 99), stack[3:].mean(0))


def test_no_sentinel_decoding(tmp_path):
    p = tmp_path / "a.tif"
    write_gray(p, np.full((2, 2), 65535, np.uint16))
    assert TiffDataset(str(p)).get_scattering(num_frames=0)[0, 0] == 65535.0


def test_non_finite_floats_pass_through(tmp_path):
    stack = np.ones((2, 4, 3), np.float32)
    stack[0, 0, 0], stack[1, 0, 1] = np.nan, np.inf
    p = tmp_path / "s.tif"
    write_gray(p, stack)
    out = TiffDataset(str(p)).get_scattering(num_frames=0)
    assert np.isnan(out[0, 0]) and out[0, 1] == np.inf and out[1, 1] == 1


def test_bilevel_image_loads(tmp_path):
    p = tmp_path / "b.tif"
    img = np.eye(4, dtype=bool)
    write_gray(p, img)
    np.testing.assert_array_equal(TiffDataset(str(p)).get_scattering(), img)


def test_complex_pixels_refused(tmp_path):
    p = tmp_path / "c.tif"
    write_gray(p, np.zeros((4, 3), np.complex64))
    with pytest.raises(ValueError, match="pixel type complex64"):
        TiffDataset(str(p))


@pytest.mark.parametrize(("photometric", "planes"), [("rgb", 3), ("separated", 4)])
def test_colour_labelled_as_frames_is_refused(tmp_path, photometric, planes):
    p = tmp_path / "c.tif"
    tifffile.imwrite(
        p,
        np.zeros((planes, 4, 3), np.uint8),
        photometric=photometric,
        planarconfig="separate",
        metadata={"axes": "CYX"},
    )
    with pytest.raises(ValueError, match=f"TIFF layout: .*{photometric.upper()}"):
        TiffDataset(str(p))


def test_gray_with_alpha_labelled_as_frames_is_refused(tmp_path):
    p = tmp_path / "a.tif"
    write_gray(
        p,
        np.ones((2, 4, 3), np.uint8),
        planarconfig="separate",
        extrasamples=("unassalpha",),
        metadata={"axes": "CYX"},
    )
    with pytest.raises(ValueError, match="TIFF layout: .*2 samples"):
        TiffDataset(str(p))


def ome_xml(width, height, count):
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        '<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" '
        f'Type="uint16" SizeX="{width}" SizeY="{height}" SizeZ="1" SizeC="1" '
        f'SizeT="{count}"><Channel ID="Channel:0" SamplesPerPixel="1"/>'
        "<TiffData/></Pixels></Image></OME>"
    )


def write_strips(path, offsets, counts, **kwargs):
    """A 4x3 image of ones whose strip table is edited; None keeps a column."""
    write_gray(path, np.ones((4, 3), np.uint16), **kwargs)
    with tifffile.TiffFile(path, mode="r+") as tif:
        tags = tif.pages[0].tags
        for name, edit in (("StripOffsets", offsets), ("StripByteCounts", counts)):
            if edit is not None:
                old = tags[name].value
                tags[name].overwrite(
                    tuple(int(v * k) for v, k in zip(old, edit, strict=False))
                )


@pytest.mark.parametrize("compression", [None, "lzw"])
@pytest.mark.parametrize(
    ("rows", "offsets", "counts"),
    [
        (4, (0,), (0,)),  # as left by a writer that crashed
        (4, (0,), None),
        (2, (0, 0), (0, 0)),
        (2, None, (0, 1)),
        (2, (0, 1), None),
        (2, (1,), None),
        (2, None, (1,)),
        (2, (1,), (1,)),
    ],
)
def test_damaged_strip_table_is_refused(tmp_path, rows, offsets, counts, compression):
    p = tmp_path / "z.tif"
    write_strips(p, offsets, counts, rowsperstrip=rows, compression=compression)
    with pytest.raises(ValueError, match="z.tif.*strip"):
        TiffDataset(str(p))


@pytest.mark.parametrize(
    ("rows", "offsets", "bigtiff"),
    [(2, (0, 12), False), (4, 4, False), (2, (4, 16), False), (4, 8, True)],
)
def test_strips_that_start_in_the_header_are_refused(tmp_path, rows, offsets, bigtiff):
    p = tmp_path / "z.tif"
    write_gray(p, np.ones((4, 3), np.uint16), rowsperstrip=rows, bigtiff=bigtiff)
    with tifffile.TiffFile(p, mode="r+") as tif:
        tif.pages[0].tags["StripOffsets"].overwrite(offsets)
    with pytest.raises(ValueError, match="z.tif.*strip"):
        TiffDataset(str(p))


def test_missing_byte_count_of_one_strip(tmp_path):
    p = tmp_path / "z.tif"
    write_strips(p, None, (0,))  # uncompressed: the size follows from the shape
    assert TiffDataset(str(p)).get_scattering()[0, 0] == 1
    write_strips(p, None, (0,), compression="lzw")
    with pytest.raises(ValueError, match="z.tif.*strip"):
        TiffDataset(str(p))


@pytest.mark.parametrize("compression", [None, "lzw", "zlib"])
def test_short_strip_is_not_padded(tmp_path, compression):
    p = tmp_path / "z.tif"
    write_gray(p, frames(1, (8, 16))[0], rowsperstrip=4, compression=compression)
    with tifffile.TiffFile(p, mode="r+") as tif:
        tag = tif.pages[0].tags["StripByteCounts"]
        tag.overwrite((tag.value[0] // 2, tag.value[1]))
    ds = TiffDataset(str(p))
    with pytest.raises(ValueError, match="z.tif"):
        ds.get_scattering()
    assert logging.getLogger("tifffile").handlers == []


def test_short_strip_is_not_padded_when_the_log_is_quiet(tmp_path, monkeypatch):
    p = tmp_path / "z.tif"
    write_strips(p, None, (0.5, 1), rowsperstrip=2)
    # as PYXPCS_LOG_LEVEL=CRITICAL sets it
    monkeypatch.setattr(logging.getLogger("tifffile"), "level", logging.NOTSET)
    root = logging.getLogger()
    before = root.level
    root.setLevel(logging.CRITICAL)
    try:
        with pytest.raises(ValueError, match="z.tif.*padded"):
            TiffDataset(str(p)).get_scattering()
    finally:
        root.setLevel(before)


def test_bilevel_strip_without_a_byte_count(tmp_path):
    p = tmp_path / "b.tif"
    write_gray(p, np.ones((4, 16), bool))
    assert TiffDataset(str(p)).get_scattering().min() == 1
    with tifffile.TiffFile(p, mode="r+") as tif:
        tif.pages[0].tags["StripByteCounts"].overwrite(0)
    with pytest.raises(ValueError, match="b.tif.*strip"):
        TiffDataset(str(p))


def test_strip_without_a_byte_count_past_the_end(tmp_path):
    p = tmp_path / "z.tif"
    write_strips(p, None, (0,))
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError, match="z.tif.*cut off"):
        TiffDataset(str(p))


def test_ome_pages_with_mixed_compression(tmp_path):
    stack = frames(3, (8, 16))
    p = tmp_path / "m.tif"
    with tifffile.TiffWriter(p) as writer:
        for k, page in enumerate(stack):
            writer.write(
                page,
                photometric="minisblack",
                metadata=None,
                compression="zlib" if k == 1 else None,
                description=ome_xml(16, 8, 3) if k == 0 else None,
                contiguous=False,
            )
    ds = TiffDataset(str(p))
    assert ds.frame_count == 3
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), stack.mean(0))


def test_ome_stack_with_a_small_compressed_last_page(tmp_path):
    p = tmp_path / "m.tif"
    stack = np.zeros((2, 64, 64), np.uint16)
    stack[0] = 7
    with tifffile.TiffWriter(p) as writer:
        for k, page in enumerate(stack):
            writer.write(
                page,
                photometric="minisblack",
                metadata=None,
                compression="zlib" if k else None,
                description=ome_xml(64, 64, 2) if k == 0 else None,
                contiguous=False,
            )
    ds = TiffDataset(str(p))
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), 3.5)


def write_ndtiff(folder, order=(0, 1, 2)):
    """A Micro-Manager NDTiff v2 set: two files, and an index that maps the frames."""
    stack = frames(3, (4, 5)).astype("<u2")
    summary = b'{"a":1}\0'
    entries = []
    for name, part in (
        ("s_NDTiffStack.tif", stack[:2]),
        ("s_NDTiffStack_1.tif", stack[2:]),
    ):
        data = struct.pack("<2sHI", b"II", 42, 32)
        data += struct.pack("<4I", 483729, 2, 2355492, len(summary)) + summary
        data = data.ljust(32, b"\0")
        for k, page in enumerate(part):
            pixels = len(data) + 2 + 10 * 12 + 4
            tags = [(256, 5), (257, 4), (258, 16), (259, 1), (262, 1), (273, pixels)]
            tags += [(277, 1), (278, 4), (279, page.nbytes), (51123, 24)]  # the summary
            following = 0 if k == len(part) - 1 else pixels + page.nbytes
            data += struct.pack("<H", 10)
            for code, value in tags:
                kind, count = (2, len(summary)) if code == 51123 else (4, 1)
                data += struct.pack("<HHII", code, kind, count, value)
            data += struct.pack("<I", following) + page.tobytes()
            entries.append((name, pixels))
        (folder / name).write_bytes(data)
    index = b""
    for time, k in enumerate(order):
        name, offset = entries[k]
        axes = json.dumps({"time": time}).encode()
        index += struct.pack("<I", len(axes)) + axes
        index += struct.pack("<I", len(name)) + name.encode()
        index += struct.pack("<IiiiiIii", offset, 5, 4, 1, 0, 0, 0, 0)
    (folder / "NDTiff.index").write_bytes(index)
    return folder / "s_NDTiffStack.tif", stack


def test_ndtiff_set(tmp_path):
    p, stack = write_ndtiff(tmp_path)
    with tifffile.TiffFile(p) as tif:
        assert tif.series[0].kind == "ndtiff"
    ds = TiffDataset(str(p))
    assert ds.frame_count == 3
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), stack.mean(0))
    np.testing.assert_array_equal(ds.get_frames_mean(1, 3), stack[1:].mean(0))
    assert {Path(f).name for f in ds.backing_files} == {
        "s_NDTiffStack_1.tif",
        "NDTiff.index",
    }


def test_ndtiff_index_that_changes_is_noticed(tmp_path):
    p, _ = write_ndtiff(tmp_path)
    ds = TiffDataset(str(p))
    write_ndtiff(tmp_path, order=(2, 1, 0))
    with pytest.raises(OSError, match="changed.*reopen"):
        ds.get_frames_mean(0, 1)


def test_ndtiff_index_that_arrives_later_is_noticed(tmp_path):
    p, stack = write_ndtiff(tmp_path, order=(2, 0, 1))
    index = tmp_path / "NDTiff.index"
    data = index.read_bytes()
    index.unlink()
    ds = TiffDataset(str(p))
    np.testing.assert_array_equal(ds.get_frames_mean(0, 1), stack[0])
    index.write_bytes(data)
    with pytest.raises(OSError, match="changed; reopen"):
        ds.get_frames_mean(0, 1)


def test_vendor_file_with_a_missing_page_is_refused(tmp_path):
    p, _ = write_ndtiff(tmp_path)
    index = tmp_path / "NDTiff.index"
    # tifffile skips the entry with an error and goes on
    index.write_bytes(
        index.read_bytes().replace(b"s_NDTiffStack_1.tif", b"s/NDTiffStack_1.tif")
    )
    with pytest.raises(ValueError, match="s_NDTiffStack.tif.*NDTiff.index"):
        TiffDataset(str(p))


def test_ndtiff_frame_in_the_file_header_is_refused(tmp_path):
    p, _ = write_ndtiff(tmp_path)
    index = tmp_path / "NDTiff.index"
    data = bytearray(index.read_bytes())
    second = data.index(b"s_NDTiffStack.tif", len(data) // 3) + len("s_NDTiffStack.tif")
    data[second : second + 4] = bytes(4)
    index.write_bytes(data)
    with pytest.raises(ValueError, match="s_NDTiffStack.tif.*header"):
        TiffDataset(str(p))


def test_cut_ndtiff_index_is_refused(tmp_path):
    p, _ = write_ndtiff(tmp_path)
    index = tmp_path / "NDTiff.index"
    data = index.read_bytes()
    record = len(data) - data.rindex(b"{") + 4  # the last one
    for size in range(len(data) - record + 1, len(data)):
        index.write_bytes(data[:size])
        with pytest.raises(ValueError, match="NDTiff.index is cut off"):
            TiffDataset(str(p))


def test_vendor_formats_are_decoded_as_tifffile_does(tmp_path, monkeypatch):
    # tifffile repairs their page tables itself, so the checks do not apply
    def forbidden(*args, **kwargs):
        raise AssertionError("checked as a plain TIFF")

    p, stack = write_ndtiff(tmp_path)
    monkeypatch.setattr(tiff_module, "_check_chain", forbidden)
    monkeypatch.setattr(tiff_module, "_check_stored", forbidden)
    ds = TiffDataset(str(p))
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), stack.mean(0))


def test_gel_scan_gives_the_stored_values(tmp_path):
    p = tmp_path / "g.tif"
    stored = np.array([[1, 3], [40000, 65535]], np.uint16)
    extra = [(33445, "I", 1, 2, True), (33446, "2I", 1, (1, 3), True)]
    write_gray(p, stored, extratags=extra, metadata=None)
    np.testing.assert_array_equal(TiffDataset(str(p)).get_scattering(), stored)
    np.testing.assert_array_equal(tifffile.imread(p), stored)  # what upstream reads


def test_later_page_with_strips_in_another_order(tmp_path):
    p = tmp_path / "o.tif"
    stack = frames(3, (8, 16))
    stored = stack.copy()
    stored[1] = np.roll(stack[1], 4, axis=0)  # the lower strip comes first
    write_gray(p, stored, ome=True, rowsperstrip=4)
    with tifffile.TiffFile(p, mode="r+") as tif:
        tag = tif.pages[1].aspage().tags["StripOffsets"]
        tag.overwrite(tag.value[::-1])
    ds = TiffDataset(str(p))
    np.testing.assert_array_equal(ds.get_frames_mean(1, 2), stack[1])


def test_empty_strip_reads_as_zeros(tmp_path):
    p = tmp_path / "z.tif"
    write_strips(p, (0, 1), (0, 1), rowsperstrip=2)
    np.testing.assert_array_equal(
        TiffDataset(str(p)).get_scattering()[:, 0], [0, 0, 1, 1]
    )


def test_reads_only_requested_pages_one_at_a_time(tmp_path, monkeypatch):
    p = tmp_path / "s.tif"
    write_gray(p, np.ones((6, 4, 3), np.uint16))
    decoded, asked, frames_out = [], [], []
    for cls in (tifffile.TiffPage, tifffile.TiffFrame):

        def spy(self, *a, _real=cls.asarray, **k):
            assert all(ref() is None for ref in frames_out)  # one frame in memory
            decoded.append(self.index)
            frame = _real(self, *a, **k)
            frames_out.append(weakref.ref(frame))
            return frame

        monkeypatch.setattr(cls, "asarray", spy)

    def forbidden(*a, **k):
        raise AssertionError("whole-stack read")

    monkeypatch.setattr(tifffile, "imread", forbidden)
    monkeypatch.setattr(tifffile.TiffFile, "asarray", forbidden)
    monkeypatch.setattr(tifffile.TiffPageSeries, "asarray", forbidden)
    ds = TiffDataset(str(p))
    ds.get_frames_mean(1, 3, check_cancelled=lambda: asked.append(len(decoded)))
    assert decoded == [1, 2] and asked == [0, 1]  # asked before each page
    decoded.clear()
    ds.get_scattering(num_frames=0)
    assert decoded == list(range(6))


@pytest.mark.parametrize("volumetric", [False, True])
def test_cancel_leaves_no_range(tmp_path, volumetric):
    p = tmp_path / "s.tif"
    write_gray(p, frames(), volumetric=volumetric)
    ds = TiffDataset(str(p))
    ds.get_scattering(num_frames=0)

    def cancel():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        ds.get_scattering(num_frames=0, check_cancelled=cancel)
    assert ds.read_range is None


STACKS = {
    "shaped": ({}, "QYX"),
    "plain": ({"metadata": None}, "IYX"),
    "time": ({"metadata": {"axes": "TYX"}}, "TYX"),
    "channel": ({"metadata": {"axes": "CYX"}}, "CYX"),
    "depth": ({"metadata": {"axes": "ZYX"}}, "ZYX"),
    "imagej": ({"imagej": True}, "CYX"),
    "ome": ({"ome": True}, "CYX"),
    "lzw": ({"compression": "lzw"}, "QYX"),
    # fewer pages than frames: decoded whole
    "volume": ({"volumetric": True}, "ZYX"),
    "one-ifd": ({"truncate": True}, "QYX"),
    "imagej-one-ifd": ({"imagej": True, "truncate": True}, "CYX"),
}


@pytest.mark.parametrize("kind", STACKS)
def test_accepted_stack_layouts(tmp_path, kind):
    kw, axes = STACKS[kind]
    stack = frames(3)
    p = tmp_path / "s.tif"
    write_gray(p, stack, **kw)
    with tifffile.TiffFile(p) as t:
        assert t.series[0].axes == axes  # guards the fixture
        pages = 1 if kind in ("volume", "one-ifd", "imagej-one-ifd") else 3
        assert len(t.series[0].pages) == pages
    ds = TiffDataset(str(p))
    assert ds.frame_count == 3 and ds.det_size == (4, 3) and ds.notes == []
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), stack.mean(0))
    for k in range(3):
        np.testing.assert_array_equal(ds.get_frames_mean(k, k + 1), stack[k])


def test_single_frame_stack(tmp_path):
    # tifffile writes a one-frame volume as the same ordinary page
    p = tmp_path / "s.tif"
    write_gray(p, frames(1), volumetric=True)
    ds = TiffDataset(str(p))
    assert ds.frame_count == 1 and ds.det_size == (4, 3)
    np.testing.assert_array_equal(ds.get_scattering(), frames(1)[0])
    assert ds.read_range == (0, 1, 1)


def test_first_of_several_series(tmp_path):
    p = tmp_path / "x.tif"
    with tifffile.TiffWriter(p) as writer:
        for value in (1, 2, 3):
            writer.write(np.full((4, 3), value, np.uint16), photometric="minisblack")
    ds = TiffDataset(str(p))
    assert ds.notes == ["TIFF file has 2 further image series; they were ignored."]
    assert ds.frame_count is None and ds.get_scattering()[0, 0] == 1
    assert load_raw_average(str(p), "NativeFiles")["notes"] == ds.notes


@pytest.mark.parametrize(
    "kind,axes",
    [("rgb", "YXS"), ("planar", "SYX"), ("rgb_stack", "QYXS"), ("4d", "QQYX")],
)
def test_unsupported_layouts_rejected(tmp_path, kind, axes):
    p = tmp_path / "x.tif"
    if kind == "rgb":
        tifffile.imwrite(p, np.zeros((4, 3, 3), np.uint8), photometric="rgb")
    elif kind == "planar":
        tifffile.imwrite(
            p,
            np.zeros((3, 4, 3), np.uint8),
            photometric="rgb",
            planarconfig="separate",
        )
    elif kind == "rgb_stack":
        tifffile.imwrite(p, np.zeros((2, 4, 3, 3), np.uint8), photometric="rgb")
    else:
        write_gray(p, np.zeros((2, 3, 4, 3), np.uint16))
    with pytest.raises(ValueError, match=rf"unsupported TIFF layout: axes '{axes}'"):
        TiffDataset(str(p))


@pytest.mark.parametrize(
    "content", [b"", b"not a tiff at all", b"II*\x00\x00\x00\x00\x00"]
)
def test_not_a_tiff_names_the_file(tmp_path, content):
    p = tmp_path / "junk.tif"
    p.write_bytes(content)
    with pytest.raises(ValueError, match="junk.tif"):
        TiffDataset(str(p))


def test_missing_file_names_the_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="gone.tif"):
        TiffDataset(str(tmp_path / "gone.tif"))


def write_imagej(path, stack, *lines):
    """A page per frame, under an ImageJ description that may miscount them."""
    description = "\n".join(["ImageJ=1.11a", *lines])
    with tifffile.TiffWriter(path) as writer:
        for k, page in enumerate(stack):
            writer.write(
                page,
                photometric="minisblack",
                metadata=None,
                description=description if k == 0 else None,
                contiguous=False,
            )


@pytest.mark.parametrize(
    "pages,lines",
    [
        (5, ("images=2", "slices=2")),
        (5, ("images=2", "frames=2")),
        (3, ("images=10", "slices=10")),
        (3, ("images=0",)),
    ],
)
def test_imagej_frames_are_counted_by_their_pages(tmp_path, pages, lines):
    stack = frames(pages)
    p = tmp_path / "i.tif"
    write_imagej(p, stack, *lines)
    ds = TiffDataset(str(p))
    assert ds.frame_count == pages and ds.notes == []
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), stack.mean(0))
    assert ds.read_range == (0, pages, pages)


@pytest.mark.parametrize("line", ["images=0", "images=1", "unit=micron"])
def test_complete_one_page_imagej_file_opens(tmp_path, line):
    p = tmp_path / "i.tif"
    page = frames(1)[0]
    write_imagej(p, page[None], line)
    ds = TiffDataset(str(p))
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), page)
    assert ds.notes == []


@pytest.mark.parametrize("compression", [None, "lzw"])
def test_sparse_geotiff(tmp_path, compression):
    p = tmp_path / "g.tif"
    page = np.zeros((32, 32), np.uint16)
    page[:, 16:] = 7
    keys = (1, 1, 0, 1, 1024, 0, 1, 1)  # GeoKeyDirectory: a projected model
    write_gray(
        p,
        page,
        tile=(16, 16),
        compression=compression,
        metadata=None,
        extratags=[
            (33550, "d", 3, (1.0, 1.0, 0.0), True),
            (33922, "d", 6, (0.0,) * 6, True),
            (34735, "H", len(keys), keys, True),
        ],
    )
    with tifffile.TiffFile(p, mode="r+") as tif:
        tags = tif.pages[0].tags
        for name in ("TileOffsets", "TileByteCounts"):  # as SPARSE_OK=YES writes it
            value = tags[name].value
            tags[name].overwrite((0, value[1], 0, value[3]))
    with tifffile.TiffFile(p) as tif:
        assert tif.series[0].kind == "geotiff"
    np.testing.assert_array_equal(TiffDataset(str(p)).get_scattering(), page)


def test_one_page_imagej_stack_that_reads_as_one_frame_is_noted(tmp_path):
    p = tmp_path / "i.tif"
    data = frames(3).astype(">u2")
    description = "ImageJ=1.53t\nimages=3\n"  # no slices, channels or frames
    write_gray(
        p,
        data[0],
        byteorder=">",
        metadata=None,
        description=description,
        software=False,
    )
    p.write_bytes(p.read_bytes() + data[1:].tobytes())
    ds = TiffDataset(str(p))
    np.testing.assert_array_equal(ds.get_scattering(), data[0])  # as upstream
    assert ds.notes == ["The ImageJ description declares 3 images; 1 was read."]


def test_longer_whole_volume_is_refused(tmp_path, monkeypatch):
    p = tmp_path / "v.tif"
    write_gray(p, frames(3), volumetric=True)
    ds = TiffDataset(str(p))
    monkeypatch.setattr(tifffile.TiffFile, "asarray", lambda self, **k: frames(4))
    with pytest.raises(ValueError, match="4 frames are stored"):
        ds.get_scattering(num_frames=0)


def append_directory(path, *tags):
    """Chain one more directory of inline LONG ``(code, value)`` tags to a TIFF."""
    with tifffile.TiffFile(path) as tif:
        last = tif.pages[len(tif.pages) - 1].offset
    data = bytearray(path.read_bytes())
    pointer = last + 2 + 12 * int.from_bytes(data[last : last + 2], "little")
    data += bytes(len(data) % 2)
    data[pointer : pointer + 4] = len(data).to_bytes(4, "little")
    data += len(tags).to_bytes(2, "little")
    for code, value in tags:
        data += struct.pack("<HHII", code, 4, 1, value)
    data += bytes(4)
    path.write_bytes(data)


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("further", [1, 2])
def test_images_after_a_one_block_imagej_stack_are_not_frames(tmp_path, n, further):
    p = tmp_path / "i.tif"
    stack = frames(n, (4, 5)).astype("<u2")
    write_gray(p, stack, imagej=True, truncate=True, byteorder="<")
    for value in range(101, 101 + further):
        start = p.stat().st_size
        p.write_bytes(p.read_bytes() + np.full((4, 5), value, "<u2").tobytes())
        size = [(256, 5), (257, 4), (258, 16), (259, 1), (262, 1)]
        append_directory(p, *size, (273, start), (277, 1), (278, 4), (279, 40))
    ds = TiffDataset(str(p))
    assert ds.frame_count == n
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), stack.mean(0))
    np.testing.assert_array_equal(ds.get_frames_mean(1, 2), stack[1])
    np.testing.assert_array_equal(tifffile.imread(p), stack)  # what upstream reads
    assert ds.notes == [
        f"TIFF pages not in the file's description were not read: {further}."
    ]


@pytest.mark.parametrize("further", [0, 1, 2])
def test_one_block_imagej_stack_with_some_frame_pages(tmp_path, further):
    p = tmp_path / "i.tif"
    stack = frames(3, (4, 5)).astype("<u2")
    write_gray(p, stack, imagej=True, truncate=True, byteorder="<")
    with tifffile.TiffFile(p) as tif:
        second = tif.pages[0].dataoffsets[0] + 40
    size = [(256, 5), (257, 4), (258, 16), (259, 1), (262, 1)]
    append_directory(p, *size, (273, second), (277, 1), (278, 4), (279, 40))
    for value in range(101, 101 + further):
        start = p.stat().st_size
        p.write_bytes(p.read_bytes() + np.full((4, 5), value, "<u2").tobytes())
        append_directory(p, *size, (273, start), (277, 1), (278, 4), (279, 40))
    ds = TiffDataset(str(p))
    assert ds.frame_count == 3
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), stack.mean(0))
    np.testing.assert_array_equal(ds.get_frames_mean(2, 3), stack[2])
    np.testing.assert_array_equal(tifffile.imread(p), stack)  # what upstream reads


def test_image_after_a_one_block_tifffile_stack_is_not_a_frame(tmp_path):
    p = tmp_path / "s.tif"
    stack = frames(2, (4, 5)).astype("<u2")
    shape = '{"shape": [2, 4, 5]}'
    write_gray(p, stack[0], byteorder="<", metadata=None, description=shape)
    p.write_bytes(p.read_bytes() + stack[1].tobytes())
    start = p.stat().st_size
    p.write_bytes(p.read_bytes() + np.full((4, 5), 101, "<u2").tobytes())
    size = [(256, 5), (257, 4), (258, 16), (259, 1), (262, 1)]
    append_directory(p, *size, (273, start), (277, 1), (278, 4), (279, 40))
    with tifffile.TiffFile(p) as tif:
        assert tif.series[0].kind == "shaped"
    ds = TiffDataset(str(p))
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), stack.mean(0))
    np.testing.assert_array_equal(tifffile.imread(p), stack)  # what upstream reads
    assert ds.notes == ["TIFF pages not in the file's description were not read: 1."]


@pytest.mark.parametrize("tag", ["ImageWidth", "ImageLength"])
def test_page_that_the_library_leaves_out_is_noted(tmp_path, tag):
    p = tmp_path / "m.tif"
    stack = frames(3)
    with tifffile.TiffWriter(p) as writer:
        for page in stack:
            writer.write(
                page, photometric="minisblack", metadata=None, contiguous=False
            )
    with tifffile.TiffFile(p, mode="r+") as tif:
        tif.pages[1].tags[tag].overwrite(0)
    ds = TiffDataset(str(p))
    expected = stack[[0, 2]].astype(np.float64).mean(0)  # as upstream
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), expected)
    assert ds.notes == ["TIFF pages without a usable image were not read: 1."]


def test_trailing_directory_without_image_data(tmp_path):
    stack = frames(3)
    p = tmp_path / "t.tif"
    write_gray(p, stack)
    append_directory(p, (254, 0))
    ds = TiffDataset(str(p))
    assert ds.frame_count == 3 and ds.notes == []
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), stack.mean(0))
    # one whose data would lie past the end of the file is still a cut file
    write_gray(p, stack)
    append_directory(p, (273, 10**6), (279, 24))  # StripOffsets, StripByteCounts
    with pytest.raises(ValueError, match="t.tif: image data is cut off"):
        TiffDataset(str(p))


def test_ome_pages_left_out_are_noted(tmp_path):
    stack = frames(5)
    p = tmp_path / "o.tif"
    with tifffile.TiffWriter(p) as writer:
        for k, page in enumerate(stack):
            writer.write(
                page,
                photometric="minisblack",
                metadata=None,
                description=ome_xml(3, 4, 2) if k == 0 else None,
                contiguous=False,
            )
    ds = TiffDataset(str(p))
    assert ds.frame_count == 2
    assert ds.notes == ["TIFF pages not in the file's description were not read: 3."]
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), stack[:2].mean(0))
    # the reduced images of a pyramid are not pages left out
    for kw in ({"ome": True}, {}):
        with tifffile.TiffWriter(p, **kw) as writer:
            writer.write(stack, photometric="minisblack", subifds=1)
            writer.write(stack[:, ::2, ::2], photometric="minisblack", subfiletype=1)
        ds = TiffDataset(str(p))
        assert ds.frame_count == 5 and ds.notes == []


def test_imagej_pages_left_out_are_noted(tmp_path):
    p = tmp_path / "i.tif"
    write_gray(p, frames(5), imagej=True)
    data = p.read_bytes()
    data = data.replace(b"images=5", b"images=2").replace(b"channels=5", b"channels=2")
    p.write_bytes(data)
    ds = TiffDataset(str(p))
    assert ds.frame_count == 2  # as upstream
    assert ds.notes == ["TIFF pages not in the file's description were not read: 3."]


# A cut file must be refused: tifffile reads many cuts zero-filled or with frames gone.
CUT = {
    "default": lambda p, x: write_gray(p, x),
    "appended": write_pages,
    "plain": lambda p, x: write_gray(p, x, metadata=None),
    "lzw": lambda p, x: write_gray(p, x, compression="lzw"),
    "imagej": lambda p, x: write_gray(p, x, imagej=True),
    "ome": lambda p, x: write_gray(p, x, ome=True),
    "volume": lambda p, x: write_gray(p, x, volumetric=True),
    "bigtiff": lambda p, x: write_gray(p, x, bigtiff=True),
    "one-ifd": lambda p, x: write_gray(p, x, truncate=True),
    "imagej-one-ifd": lambda p, x: write_gray(p, x, imagej=True, truncate=True),
}


@pytest.mark.parametrize("kind", CUT)
def test_cut_file_never_gives_another_image(tmp_path, kind):
    stack = frames(5, (40, 30))
    p = tmp_path / "cut.tif"
    CUT[kind](p, stack)
    data = p.read_bytes()
    for size in [len(data) * k // 8 for k in range(1, 8)] + [len(data) - 1]:
        p.write_bytes(data[:size])
        try:
            ds = TiffDataset(str(p))
            image = ds.get_scattering(num_frames=0)
        except ValueError as exc:
            assert "cut.tif" in str(exc)
            continue
        assert ds.frame_count == 5, size
        np.testing.assert_array_equal(image, stack.mean(0), err_msg=str(size))


def test_cut_that_leads_to_a_stray_directory_is_refused(tmp_path):
    # Some cuts of an LZW stack chain a half-written directory to garbage that
    # reads as one without data, so every length is tried.
    stack = frames(5, (8, 6))
    p = tmp_path / "cut.tif"
    write_gray(p, stack, compression="lzw")
    data = p.read_bytes()
    wrong = []
    for size in range(8, len(data)):
        p.write_bytes(data[:size])
        try:
            ds = TiffDataset(str(p))
            image = ds.get_scattering(num_frames=0)
        except ValueError:
            continue
        if ds.frame_count != 5 or not np.array_equal(image, stack.mean(0)):
            wrong.append(size)
    assert wrong == []


def write_ome_pair(folder):
    """A two-frame OME stack whose second frame is in a second file."""
    ids = [uuid.uuid4().urn for _ in range(2)]
    data = "".join(
        f'<TiffData FirstT="{i}" IFD="0" PlaneCount="1">'
        f'<UUID FileName="m{i}.ome.tif">{ids[i]}</UUID></TiffData>'
        for i in range(2)
    )
    for i in range(2):
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" '
            f'UUID="{ids[i]}"><Image ID="Image:0"><Pixels ID="Pixels:0" '
            'DimensionOrder="XYZCT" Type="uint16" SizeX="3" SizeY="4" SizeZ="1" '
            'SizeC="1" SizeT="2"><Channel ID="Channel:0" SamplesPerPixel="1"/>'
            f"{data}</Pixels></Image></OME>"
        )
        write_gray(
            folder / f"m{i}.ome.tif",
            np.full((4, 3), i + 1, np.uint16),
            description=xml,
            metadata=None,
        )
    return folder / "m0.ome.tif", folder / "m1.ome.tif"


def test_multi_file_ome(tmp_path):
    first, second = write_ome_pair(tmp_path)
    ds = TiffDataset(str(first))
    assert ds.backing_files == (str(second),)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # tifffile warns on reading a closed file
        assert ds.get_scattering(num_frames=0)[0, 0] == 1.5
    assert str(second) in NativeFilesReader(str(first)).input_paths
    write_gray(second, np.full((4, 3), 9, np.uint16))
    with pytest.raises(OSError, match="m1.ome.tif changed while being read"):
        ds.get_scattering(num_frames=0)


def test_ome_file_whose_frames_are_all_elsewhere_is_refused(tmp_path):
    first, second = write_ome_pair(tmp_path)
    with tifffile.TiffFile(first) as tif:
        own_id = tif.ome_metadata.split('UUID="')[1][:45]
    data = first.read_bytes()
    first.unlink()
    second.unlink()
    p = tmp_path / "meta.ome.tif"
    # same length: a file of the set that no frame refers to
    p.write_bytes(data.replace(own_id.encode(), uuid.uuid4().urn.encode(), 1))
    with pytest.raises(ValueError, match="meta.ome.tif.*failed to read"):
        TiffDataset(str(p))


def write_ome_images(path, *references, ifds=(0, 0)):
    """One local page and one OME image for each reference."""
    images = "".join(
        f'<Image ID="Image:{k}"><Pixels ID="Pixels:{k}" DimensionOrder="XYZCT" '
        'Type="uint16" SizeX="3" SizeY="4" SizeZ="1" SizeC="1" SizeT="1">'
        f'<Channel ID="Channel:{k}" SamplesPerPixel="1"/>'
        f'<TiffData IFD="{ifds[k]}" PlaneCount="1">{reference}</TiffData></Pixels></Image>'
        for k, reference in enumerate(references)
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" '
        f'UUID="{uuid.uuid4().urn}">{images}</OME>'
    )
    write_gray(path, np.ones((4, 3), np.uint16), description=xml, metadata=None)


@pytest.mark.parametrize("local", [0, 1])
def test_ome_images_in_missing_files_are_noted(tmp_path, local):
    p = tmp_path / "position.ome.tif"
    references = [f'<UUID FileName="absent.ome.tif">{uuid.uuid4().urn}</UUID>'] * 2
    references[local] = ""
    write_ome_images(p, *references)
    ds = TiffDataset(str(p))  # as upstream
    assert ds.get_scattering()[0, 0] == 1
    (note,) = ds.notes
    assert "OME set could not be read" in note


def test_ome_file_that_arrives_later_is_not_mixed_in(tmp_path):
    p = tmp_path / "position.ome.tif"
    late_id = uuid.uuid4().urn
    write_ome_images(p, f'<UUID FileName="late.ome.tif">{late_id}</UUID>', "")
    ds = TiffDataset(str(p))
    assert ds.get_scattering()[0, 0] == 1
    write_gray(
        tmp_path / "late.ome.tif",
        np.full((4, 3), 9, np.uint16),
        metadata=None,
        description=ome_xml(3, 4, 1).replace(" xmlns", f' UUID="{late_id}" xmlns'),
    )
    with pytest.raises(OSError, match="files of position.ome.tif changed; reopen"):
        ds.get_scattering()
    assert TiffDataset(str(p)).get_scattering()[0, 0] == 9


def test_ome_file_that_grows_does_not_switch_the_image(tmp_path):
    p, other = tmp_path / "a.ome.tif", tmp_path / "b.ome.tif"
    other_id = uuid.uuid4().urn
    description = ome_xml(3, 4, 1).replace(" xmlns", f' UUID="{other_id}" xmlns')
    with tifffile.TiffWriter(other) as writer:  # the last link lies past the first KiB
        for _ in range(8):
            writer.write(
                np.ones((4, 3), np.uint16),
                photometric="minisblack",
                metadata=None,
                contiguous=False,
                description=description,
            )
    reference = f'<UUID FileName="b.ome.tif">{other_id}</UUID>'
    write_ome_images(p, reference, reference, ifds=(8, 0))
    ds = TiffDataset(str(p))
    assert ds.get_scattering()[0, 0] == 1
    with tifffile.TiffWriter(other, append="force") as writer:
        writer.write(
            np.full((4, 3), 9, np.uint16), photometric="minisblack", metadata=None
        )
    with pytest.raises(OSError, match="files of a.ome.tif changed; reopen"):
        ds.get_scattering()


def test_page_left_out_of_repeated_ome_references_is_noted(tmp_path):
    p = tmp_path / "a.ome.tif"
    write_ome_images(p, "", "")  # both refer to the first page
    with tifffile.TiffWriter(p, append="force") as writer:
        writer.write(
            np.ones((4, 3), np.uint16), photometric="minisblack", metadata=None
        )
    assert "TIFF pages not in the file's description were not read: 1." in (
        TiffDataset(str(p)).notes
    )


def test_file_of_an_ignored_ome_image_is_listed(tmp_path):
    p, other = tmp_path / "a.ome.tif", tmp_path / "b.ome.tif"
    other_id = uuid.uuid4().urn
    write_gray(
        other,
        np.ones((4, 3), np.uint16),
        metadata=None,
        description=ome_xml(3, 4, 1).replace(" xmlns", f' UUID="{other_id}" xmlns'),
    )
    write_ome_images(p, "", f'<UUID FileName="b.ome.tif">{other_id}</UUID>')
    ds = TiffDataset(str(p))
    assert ds.backing_files == (str(other),)
    assert ds.notes == ["TIFF file has 1 further image series; they were ignored."]


def test_multi_file_ome_with_a_missing_file_is_refused(tmp_path):
    first, second = write_ome_pair(tmp_path)
    second.unlink()
    with pytest.raises(ValueError, match="m0.ome.tif"):
        TiffDataset(str(first))


@pytest.mark.parametrize("change", ["shrunk", "junk", "replaced", "rewritten"])
def test_changed_file_is_refused(tmp_path, change):
    p = tmp_path / "s.tif"
    write_gray(p, frames(5, (40, 30)))
    ds = TiffDataset(str(p))
    if change == "shrunk":
        os.truncate(p, p.stat().st_size // 2)
    elif change == "junk":
        p.write_bytes(b"x" * p.stat().st_size)
    elif change == "replaced":
        shutil.copy(p, tmp_path / "other.tif")
        os.replace(tmp_path / "other.tif", p)
    else:
        with open(p, "r+b") as f:
            f.seek(-8, os.SEEK_END)
            f.write(b"\xff" * 8)
        os.utime(p, ns=(0, 0))
    with pytest.raises(OSError, match="s.tif changed while being read"):
        ds.get_scattering(num_frames=0)
    assert ds.read_range is None


def test_change_during_the_read_is_refused(tmp_path):
    p = tmp_path / "s.tif"
    write_gray(p, frames(5, (40, 30)))
    ds = TiffDataset(str(p))
    with pytest.raises(OSError, match="changed while being read"):
        ds.get_scattering(num_frames=0, check_cancelled=lambda: os.utime(p, ns=(0, 0)))


def test_file_that_only_grew_is_read_as_inspected(tmp_path):
    stack = frames(5, (40, 30))
    p = tmp_path / "s.tif"
    write_pages(p, stack[:3])
    ds = TiffDataset(str(p))
    write_gray(p, stack[3], metadata=None, append=True)
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), stack[:3].mean(0))
    assert ds.read_range == (0, 3, 3)
