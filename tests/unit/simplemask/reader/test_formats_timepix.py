"""The Timepix adapter, against a stand-in for the ``timepix_dataset`` package."""

import os
import sys
import types

import numpy as np
import pytest

from tests.unit.cli.test_build_qmap import run
from tests.unit.simplemask.conftest import _write_raw_scan
from xpcsviewer.simplemask.partition_file import read_partition_file
from xpcsviewer.simplemask.raw_file_worker import (
    RawFramePreviewWorker,
    load_raw_average,
)
from xpcsviewer.simplemask.reader import RAW_SOURCES
from xpcsviewer.simplemask.reader.exceptions import RawDataReadError
from xpcsviewer.simplemask.reader.formats import get_format_loader, timepix
from xpcsviewer.simplemask.reader.formats.timepix import TimepixDataset
from xpcsviewer.simplemask.reader.io_utils import assert_unchanged

IMAGE = np.arange(6, dtype=np.float64).reshape(2, 3) + 0.1  # not a float32 value


def _image(self, *args, **kwargs):
    return IMAGE


def _touch(tmp_path, name="a.tpx"):
    path = tmp_path / name
    path.write_bytes(b"data")
    return str(path)


@pytest.mark.parametrize("name", ["a.tpx", "a.tpx.000"])
def test_missing_package_message(monkeypatch, name):
    monkeypatch.setitem(sys.modules, "timepix_dataset", None)
    with pytest.raises(ImportError, match="'timepix_dataset' package to be installed"):
        get_format_loader(name)


def test_build_qmap_without_the_package(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "timepix_dataset", None)
    out = tmp_path / "qmap.h5"
    assert run([_touch(tmp_path), "-o", str(out)]) == 1
    (line,) = capsys.readouterr().err.splitlines()  # one line, so no traceback
    assert "'timepix_dataset' package to be installed" in line
    assert not out.exists()


def test_timepix_suffixes_match_upstream():
    src = next(s for s in RAW_SOURCES if "Timepix" in s.label)
    assert set(src.suffixes) == {".tpx", ".tpx.000"}


def test_later_set_member_is_unsupported(fake_timepix, tmp_path):
    fake_timepix(det_size=(2, 3), get_scattering=_image)
    with pytest.raises(ValueError, match=r"unsupported dataset file.*\.tpx\.000"):
        get_format_loader(_touch(tmp_path, "a.tpx.001"))


@pytest.mark.parametrize("name", ["a.tpx", "a.tpx.000", "A.TPX"])
def test_adapter_exposes_the_loader_contract(fake_timepix, tmp_path, name):
    fake_timepix(det_size=[2, 3], get_scattering=_image)
    ds = get_format_loader(_touch(tmp_path, name))
    assert isinstance(ds, TimepixDataset) and ds.det_size == (2, 3)
    assert ds.frame_count is None and ds.valid_pixels is None
    assert ds.default_frame_average == 1 and ds.notes == []
    assert ds.frame_note == "averaged frame range unknown"
    image = ds.get_scattering(num_frames=0)
    assert image.dtype == np.float64
    np.testing.assert_array_equal(image, IMAGE)


def test_read_arguments_and_cancel_reach_the_package(fake_timepix, tmp_path):
    seen = []
    fake_timepix(
        det_size=(2, 3),
        get_scattering=lambda self, *a, **k: seen.append((a, k)) or IMAGE,
    )
    ds = get_format_loader(_touch(tmp_path))
    ds.get_scattering(5, 2, 1, check_cancelled=lambda: seen.append("checked"))
    # by name and without num_processes, the only call upstream makes
    assert seen == ["checked", ((), {"begin_idx": 2, "num_frames": 5})]


@pytest.mark.parametrize(
    "returned",
    [
        np.ones((1, 2, 3)),
        np.ones(6),
        np.ones((0, 3)),
        np.ones((2, 3), np.complex128),
        None,
    ],
)
def test_wrong_image_is_refused(fake_timepix, tmp_path, returned):
    fake_timepix(det_size=(2, 3), get_scattering=lambda self, **k: returned)
    ds = get_format_loader(_touch(tmp_path))
    shape = str(np.shape(returned)).replace("(", r"\(").replace(")", r"\)")
    with pytest.raises(RawDataReadError, match=rf"a\.tpx.*{shape}"):
        ds.get_scattering(num_frames=0)


def test_load_names_the_file_once(fake_timepix, tmp_path):
    fake_timepix(det_size=(2, 3), get_scattering=lambda self, **k: np.ones(6))
    with pytest.raises(RawDataReadError) as exc:
        load_raw_average(_touch(tmp_path), "APS_8IDI", num_frames=0)
    assert str(exc.value).count("failed to read raw data file") == 1


def test_image_size_comes_from_the_image(fake_timepix, tmp_path):
    fake_timepix(det_size=(2, 3), get_scattering=lambda self, **k: np.ones((3, 2)))
    path = _touch(tmp_path)
    out = load_raw_average(path, "APS_8IDI", num_frames=0)  # as upstream
    assert out["scattering"].shape == (3, 2)
    assert out["metadata"]["shape"] == (3, 2)
    ds = get_format_loader(path)
    ds.get_scattering()
    assert ds.det_size == (3, 2)


def test_broken_package_says_why(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "timepix_dataset", types.ModuleType("x"))
    with pytest.raises(ImportError, match="to be installed .*timepix_dataset.dataset"):
        get_format_loader(_touch(tmp_path))


def test_loader_keywords_are_ignored(fake_timepix, tmp_path):
    fake_timepix(det_size=(2, 3), get_scattering=_image)
    ds = get_format_loader(_touch(tmp_path), data_path="/entry/data")
    assert isinstance(ds, TimepixDataset)


def test_image_must_be_two_dimensional(fake_timepix, tmp_path):
    fake_timepix(det_size=(6,), get_scattering=lambda self, **k: np.ones(6))
    ds = get_format_loader(_touch(tmp_path))
    with pytest.raises(RawDataReadError, match=r"shape \(6,\)"):
        ds.get_scattering(num_frames=0)


@pytest.mark.parametrize("missing", ["det_size", "get_scattering"])
def test_loader_contract_checked(fake_timepix, tmp_path, missing):
    members = {"det_size": (2, 3), "get_scattering": _image}
    del members[missing]
    fake_timepix(**members)
    with pytest.raises(RawDataReadError, match=missing):
        get_format_loader(_touch(tmp_path))


def test_numbered_set_is_protected(fake_timepix, tmp_path):
    fake_timepix(det_size=(2, 3), get_scattering=_image)
    folder = tmp_path / "run[1]"  # a glob pattern would miss this folder
    folder.mkdir()
    members = [_touch(folder, f"a.tpx.00{i}") for i in range(3)]
    for other in ("a.tpx.0001", "a.tpx.01", "b.tpx.001", "a.tpx"):
        _touch(folder, other)
    (folder / "a.tpx.003").mkdir()  # not a file: not a member
    ds = get_format_loader(members[0])
    assert sorted(ds.backing_files) == members
    out = load_raw_average(members[0], "APS_8IDI", num_frames=0)
    paths = out["input_paths"]
    assert set(members) <= set(paths) and len(paths) == len(set(paths))
    assert str(folder / "a.tpx.0001") not in paths
    assert len(out["input_ids"]) == 3


def test_single_file_has_no_backing_files(fake_timepix, tmp_path):
    fake_timepix(det_size=(2, 3), get_scattering=_image)
    _touch(tmp_path, "a.tpx.000")
    assert get_format_loader(_touch(tmp_path)).backing_files == ()


@pytest.mark.parametrize("changed", ["a.tpx.000", "a.tpx.001"])
@pytest.mark.parametrize("when", ["__init__", "get_scattering"])
def test_file_changed_during_the_read(fake_timepix, tmp_path, changed, when):
    first = _touch(tmp_path, "a.tpx.000")
    _touch(tmp_path, "a.tpx.001")

    def rewrite(self, *args, **kwargs):
        (tmp_path / changed).write_bytes(b"new")
        return IMAGE if when == "get_scattering" else None  # __init__ returns None

    members = {"det_size": (2, 3), "get_scattering": _image}
    fake_timepix(**(members | {when: rewrite}))
    with pytest.raises(OSError, match=f"{changed} changed while being read"):
        get_format_loader(first).get_scattering(num_frames=0)


def test_mapped_image_is_copied_before_the_check(fake_timepix, tmp_path, monkeypatch):
    path = tmp_path / "a.tpx"
    path.write_bytes(IMAGE.tobytes())

    def mapped(self, **kwargs):
        return np.memmap(path, np.float64, "r", shape=IMAGE.shape)

    def check_then_rewrite(*args):
        assert_unchanged(*args)
        with open(path, "r+b") as f:
            f.write(bytes(IMAGE.nbytes))

    fake_timepix(det_size=(2, 3), get_scattering=mapped)
    ds = get_format_loader(str(path))
    monkeypatch.setattr(timepix, "assert_unchanged", check_then_rewrite)
    np.testing.assert_array_equal(ds.get_scattering(num_frames=0), IMAGE)


@pytest.mark.parametrize("name", ["a.tpx", "a.tpx.000"])
def test_build_qmap_records_the_note_and_no_range(fake_timepix, tmp_path, capsys, name):
    fake_timepix(det_size=(8, 8), get_scattering=lambda self, **k: np.ones((8, 8)))
    _write_raw_scan(tmp_path / "scan_metadata.hdf", np.zeros((8, 8)))
    out = tmp_path / "q.h5"
    bins = ["--dq-num", "2", "--sq-num", "4", "--dp-num", "1", "--sp-num", "1"]
    assert run([_touch(tmp_path, name), "-o", str(out), *bins]) == 0
    assert "averaged frame range unknown" in capsys.readouterr().err
    record = read_partition_file(out)
    assert record.frame_note == "averaged frame range unknown"
    assert "source_frames" not in record.attrs


@pytest.mark.parametrize(
    "opened,listed", [("SCAN.TPX", "scan.tpx"), ("caf\u00e9.tpx", "cafe\u0301.tpx")]
)
def test_set_listed_in_another_spelling(
    fake_timepix, tmp_path, monkeypatch, opened, listed
):
    # A volume can ignore case or normalize Unicode: the folder then lists other
    # names than the one the file was opened with.
    fake_timepix(det_size=(2, 3), get_scattering=_image)
    paths = [_touch(tmp_path, f"{opened}.00{i}") for i in range(2)]
    names = [f"{listed}.000", f"{listed}.001", f"{listed}.002", "other.tpx.003"]
    monkeypatch.setattr(timepix.os, "listdir", lambda folder: names)
    assert get_format_loader(paths[0]).backing_files == tuple(paths)
    out = load_raw_average(paths[0], "APS_8IDI", num_frames=0)
    assert set(paths) <= set(out["input_paths"])
    ids = {(info.st_dev, info.st_ino) for info in map(os.stat, paths)}
    assert ids <= set(out["input_ids"])


def test_file_that_joins_the_set_during_the_read(fake_timepix, tmp_path):
    first = _touch(tmp_path, "a.tpx.000")

    def join(self, **kwargs):
        _touch(tmp_path, "a.tpx.001")
        return IMAGE

    fake_timepix(det_size=(2, 3), get_scattering=join)
    with pytest.raises(OSError, match=r"the files of a\.tpx\.000 changed; reopen it"):
        get_format_loader(first).get_scattering(num_frames=0)


def test_average_without_a_finite_pixel_is_refused(fake_timepix, tmp_path):
    image = np.full((2, 3), np.nan)
    fake_timepix(det_size=(2, 3), get_scattering=lambda self, **k: image.copy())
    path = _touch(tmp_path)
    with pytest.raises(RawDataReadError, match="no finite pixel"):
        load_raw_average(path, "APS_8IDI", num_frames=0)
    image[0, 0] = 1.0  # some bad pixels are normal
    out = load_raw_average(path, "APS_8IDI", num_frames=0)
    np.testing.assert_array_equal(out["scattering"], image)


def test_growing_file_is_read(fake_timepix, tmp_path):
    path = _touch(tmp_path)

    def grow(self, *args, **kwargs):
        with open(path, "ab") as f:
            f.write(b"more")
        return IMAGE

    fake_timepix(det_size=(2, 3), get_scattering=grow)
    np.testing.assert_array_equal(get_format_loader(path).get_scattering(), IMAGE)


@pytest.mark.parametrize("name", ["a.tpx", "a.tpx.000"])
def test_load_records_no_range_for_timepix(fake_timepix, tmp_path, name):
    fake_timepix(det_size=(2, 3), get_scattering=_image)
    out = load_raw_average(_touch(tmp_path, name), "APS_8IDI", num_frames=0)
    assert out["frame_range"] is None and out["frame_count"] is None
    assert out["frame_note"] == "averaged frame range unknown"
    metadata_note, frame_note = out["notes"]  # the status line
    assert metadata_note.startswith("no metadata read: ")
    assert frame_note == "averaged frame range unknown"
    assert out["scattering"].dtype == np.float64


def test_timepix_preview_refused(fake_timepix, tmp_path):
    fake_timepix(det_size=(2, 3), get_scattering=_image)
    worker = RawFramePreviewWorker(_touch(tmp_path), begin_idx=0, count=1, request_id=1)
    with pytest.raises(ValueError, match="frame preview requires a frame stack"):
        worker.do_work()


@pytest.mark.skipif(
    not os.environ.get("XPCS_TIMEPIX_SAMPLE"), reason="needs a real Timepix file"
)
def test_real_timepix():
    ds = get_format_loader(os.environ["XPCS_TIMEPIX_SAMPLE"])
    assert isinstance(ds, TimepixDataset)
    image = ds.get_scattering(num_frames=0)
    assert image.size and image.dtype == np.float64
    assert np.isfinite(image).all()
