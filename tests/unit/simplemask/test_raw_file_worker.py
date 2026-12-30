"""Unit tests for raw_file_worker.py -- run do_work() directly, no QThreadPool."""

import os
import types
from pathlib import Path
from unittest.mock import Mock, patch

import h5py
import numpy as np
import pytest

from xpcsviewer.simplemask import raw_file_worker
from xpcsviewer.simplemask.raw_file_worker import RawFileLoadWorker
from xpcsviewer.simplemask.reader import io_utils
from xpcsviewer.simplemask.reader.base_reader import LoaderReader
from xpcsviewer.simplemask.reader.exceptions import RawDataReadError
from xpcsviewer.simplemask.reader.formats import ScatteringDataset, hdf

from .conftest import _write_raw_scan


class _FakeReader:
    """Stand-in for a FileReader subclass, avoiding real file IO in this test."""

    frame_count = 3
    frame_note = ""
    metadata_note = ""
    averaged_frames = (0, 3, 3)
    inputs_complete = True
    loader = None

    def __init__(self, fname):
        self.fname = fname
        self.input_paths = (os.path.abspath(fname),)
        self.input_ids = ()
        self.stype = "Transmission"
        self.metadata_is_placeholder = False
        self.scat = None
        self.metadata = None

    def prepare_data(self, **kwargs):
        self.scat = np.full((4, 4), 3.0, dtype=np.float32)
        self.metadata = {
            "energy": 10.0,
            "beam_center_x": 2.0,
            "beam_center_y": 2.0,
            "detector_shape_x": 4,
            "detector_shape_y": 4,
            "pixel_size": 75e-6,
            "detector_distance": 5.0,
        }


class _FakeFailingReader(_FakeReader):
    def prepare_data(self, **kwargs):
        raise RuntimeError("simulated read failure")


def test_preview_worker_reports_effective_range(monkeypatch):
    image = np.array([[30.0, 40.0]])
    loader = Mock(spec=hdf.HdfDataset, frame_count=3)
    loader.get_frames_mean.return_value = image
    monkeypatch.setattr(
        raw_file_worker, "get_format_loader", lambda path: loader, raising=False
    )

    worker = raw_file_worker.RawFramePreviewWorker("scan.h5", 2, 8, 7)
    result = worker.do_work()

    loader.get_frames_mean.assert_called_once_with(
        2, 3, check_cancelled=worker.check_cancelled
    )
    assert (result["begin_idx"], result["end_idx"], result["request_id"]) == (2, 3, 7)
    np.testing.assert_array_equal(result["image"], image)


def test_do_work_returns_scattering_and_adapted_metadata():
    with patch(
        "xpcsviewer.simplemask.raw_file_worker.get_handler",
        return_value=_FakeReader("scan.h5"),
    ):
        worker = RawFileLoadWorker("scan.h5", "APS_8IDI")
        result = worker.do_work()

    assert result["scattering"].shape == (4, 4)
    assert result["metadata"]["bcx"] == pytest.approx(2.0)
    assert result["metadata"]["pix_dim"] == pytest.approx(0.075)
    assert result["metadata_is_placeholder"] is False


def test_do_work_wraps_failure_as_raw_data_read_error():
    with patch(
        "xpcsviewer.simplemask.raw_file_worker.get_handler",
        return_value=_FakeFailingReader("bad.h5"),
    ):
        worker = RawFileLoadWorker("bad.h5", "APS_8IDI")
        with pytest.raises(RawDataReadError) as exc_info:
            worker.do_work()

    assert exc_info.value.path == "bad.h5"


def test_do_work_wraps_adapter_failure_as_raw_data_read_error():
    # to_kernel_metadata() raising (e.g. a missing required field) must also
    # cross the worker boundary as RawDataReadError, not an unwrapped
    # KeyError -- this was a real bug caught in review: adaptation used to
    # run outside the try block.
    class _IncompleteMetadataReader(_FakeReader):
        def prepare_data(self, **kwargs):
            self.scat = np.zeros((2, 2), dtype=np.float32)
            self.metadata = {"energy": 10.0}  # missing every other required field

    with patch(
        "xpcsviewer.simplemask.raw_file_worker.get_handler",
        return_value=_IncompleteMetadataReader("incomplete.h5"),
    ):
        worker = RawFileLoadWorker("incomplete.h5", "APS_8IDI")
        with pytest.raises(RawDataReadError) as exc_info:
            worker.do_work()

    assert exc_info.value.path == "incomplete.h5"
    assert isinstance(exc_info.value.cause, KeyError)


def test_do_work_propagates_placeholder_flag():
    class _PlaceholderReader(_FakeReader):
        def prepare_data(self, **kwargs):
            super().prepare_data(**kwargs)
            self.metadata_is_placeholder = True

    with patch(
        "xpcsviewer.simplemask.raw_file_worker.get_handler",
        return_value=_PlaceholderReader("scan.h5"),
    ):
        worker = RawFileLoadWorker("scan.h5", "APS_8IDI")
        result = worker.do_work()

    assert result["metadata_is_placeholder"] is True


def test_raw_worker_passes_range_and_returns_stack_metadata():
    reader = _FakeReader("scan.h5")
    with (
        patch("xpcsviewer.simplemask.raw_file_worker.get_handler", return_value=reader),
        patch.object(reader, "prepare_data", wraps=reader.prepare_data) as prepare,
    ):
        worker = RawFileLoadWorker(
            "scan.h5", "APS_8IDI", "sample", begin_idx=1, num_frames=20
        )
        result = worker.do_work()

    prepare.assert_called_once_with(
        begin_idx=1,
        num_frames=20,
        num_processes=1,
        check_cancelled=worker.check_cancelled,
    )
    assert result["frame_count"] == 3
    assert Path(result["source_path"]).is_absolute()
    assert result["request_id"] == "sample"
    assert result["qmap_result"][0]["q"].shape == (4, 4)


def test_raw_worker_default_retains_representative_pick():
    reader = _FakeReader("scan.h5")
    with (
        patch("xpcsviewer.simplemask.raw_file_worker.get_handler", return_value=reader),
        patch.object(reader, "prepare_data", wraps=reader.prepare_data) as prepare,
    ):
        worker = RawFileLoadWorker("scan.h5", "APS_8IDI")
        worker.do_work()

    prepare.assert_called_once_with(
        begin_idx=0,
        num_frames=-1,
        num_processes=1,
        check_cancelled=worker.check_cancelled,
    )


@pytest.fixture
def frame_stack(tmp_path):
    path = tmp_path / "scan.H5"
    with h5py.File(path, "w") as file:
        file["/entry/data/data"] = np.arange(1001, dtype=np.uint16).reshape(-1, 1, 1)
    return str(path)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, 499.5),
        ({"num_frames": 0}, 500.0),
        ({"begin_idx": 999, "num_frames": 20}, 999.5),
        ({"begin_idx": 999, "num_frames": 0}, 999.5),
    ],
)
def test_raw_worker_averages_requested_frames(frame_stack, kwargs, expected):
    result = RawFileLoadWorker(frame_stack, "APS_8IDI", **kwargs).do_work()
    np.testing.assert_array_equal(result["scattering"], [[expected]])
    assert result["frame_count"] == 1001


@pytest.mark.parametrize("cancel", [False, True], ids=["all", "cancel"])
def test_raw_worker_all_frames_use_one_bounded_reduction(
    frame_stack, monkeypatch, cancel
):
    worker = RawFileLoadWorker(frame_stack, "APS_8IDI", num_frames=0)
    opened = []
    slices = []
    open_file = h5py.File
    get_slice = h5py.Dataset.__getitem__
    average_frames = hdf.average_frames_parallel

    def record_open(*args, **kwargs):
        handle = open_file(*args, **kwargs)
        opened.append(handle)
        return handle

    def record_slice(dataset, index):
        data = get_slice(dataset, index)
        slices.append(index)
        if cancel:
            worker.cancel()
        return data

    def inspect_reduction(*args, **kwargs):
        with monkeypatch.context() as reduction:
            reduction.setattr(h5py, "File", record_open)
            reduction.setattr(h5py.Dataset, "__getitem__", record_slice)
            reduction.setattr(
                io_utils,
                "create_pool",
                Mock(side_effect=AssertionError("pool started")),
            )
            return average_frames(*args, **kwargs)

    monkeypatch.setattr(hdf, "average_frames_parallel", inspect_reduction)
    finished, cancelled, errors = [], [], []
    worker.signals.finished.connect(finished.append)
    worker.signals.cancelled.connect(lambda *args: cancelled.append(args))
    worker.signals.error.connect(lambda *args: errors.append(args))
    worker.run()

    assert len(opened) == 1
    assert not opened[0].id.valid
    assert not errors
    if cancel:
        assert slices == [slice(0, 32)]
        assert cancelled[0][0] == worker.worker_id
        assert not finished
    else:
        assert len(slices) == 32
        assert all(0 < interval.stop - interval.start <= 32 for interval in slices)
        assert not cancelled
        np.testing.assert_array_equal(finished[0]["scattering"], [[500.0]])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("detector_distance", 0.0),
        ("pixel_size", -1.0),
        ("energy", np.inf),
        ("beam_center_x", np.nan),
    ],
)
def test_raw_worker_rejects_invalid_geometry_before_qmap(field, value):
    class InvalidGeometryReader(_FakeReader):
        def prepare_data(self, **kwargs):
            super().prepare_data(**kwargs)
            self.metadata[field] = value

    with (
        patch(
            "xpcsviewer.simplemask.raw_file_worker.get_handler",
            return_value=InvalidGeometryReader("bad.h5"),
        ),
        patch("xpcsviewer.simplemask.qmap.compute_transmission_qmap") as compute,
        pytest.raises(RawDataReadError, match=field),
    ):
        RawFileLoadWorker("bad.h5", "APS_8IDI").do_work()

    compute.assert_not_called()


def test_raw_worker_rejects_geometry_shape_mismatch_before_qmap():
    class MismatchedShapeReader(_FakeReader):
        def prepare_data(self, **kwargs):
            super().prepare_data(**kwargs)
            self.metadata["detector_shape_x"] = 3

    with (
        patch(
            "xpcsviewer.simplemask.raw_file_worker.get_handler",
            return_value=MismatchedShapeReader("bad.h5"),
        ),
        patch(
            "xpcsviewer.simplemask.raw_file_worker.compute_qmap",
            side_effect=AssertionError("Q-map should not be computed"),
        ),
        pytest.raises(RawDataReadError, match="geometry shape.*scattering image shape"),
    ):
        RawFileLoadWorker("bad.h5", "APS_8IDI").do_work()


def test_load_reports_sidecar_and_frame_range(tmp_path):
    from xpcsviewer.simplemask.raw_file_worker import load_raw_average

    raw = _write_raw_scan(tmp_path / "s.h5", np.ones((1200, 8, 8), np.uint16))
    full = load_raw_average(raw, "APS_8IDI", num_frames=0)
    assert full["frame_range"] == (0, 1200) and full["input_paths"] == (
        str(tmp_path / "s.h5"),
    )
    subset = load_raw_average(
        raw, "APS_8IDI"
    )  # worker default -1: the first max(1000, 1200 // 5) frames
    assert subset["frame_range"] == (0, 1000)
    assert full["frame_note"] == subset["frame_note"] == ""
    assert "request_id" not in full


def test_single_image_has_no_range_and_no_note(tmp_path):
    from xpcsviewer.simplemask.raw_file_worker import load_raw_average

    load = load_raw_average(
        _write_raw_scan(tmp_path / "s.h5", np.full((8, 8), 10.0)), "APS_8IDI"
    )
    assert load["frame_range"] is None and load["frame_note"] == ""


def test_reader_note_marks_an_unknown_range(tmp_path, monkeypatch):
    from xpcsviewer.simplemask.raw_file_worker import load_raw_average

    monkeypatch.setattr(
        LoaderReader,
        "frame_note",
        property(lambda self: "averaged frame range unknown"),
    )
    load = load_raw_average(
        _write_raw_scan(tmp_path / "s.h5", np.ones((1200, 8, 8), np.uint16)),
        "APS_8IDI",
        num_frames=0,
    )
    assert (
        load["frame_range"] is None
        and load["frame_note"] == "averaged frame range unknown"
    )
    assert load["frame_count"] == 1200


def test_worker_adds_request_id(tmp_path):
    raw = _write_raw_scan(tmp_path / "s.h5", np.full((8, 8), 10.0))
    result = RawFileLoadWorker(raw, "APS_8IDI", "rid").do_work()
    assert result["request_id"] == "rid"


def test_worker_result_carries_frame_range(tmp_path):
    raw = _write_raw_scan(tmp_path / "s.h5", np.full((8, 8), 10.0))
    assert RawFileLoadWorker(raw, "APS_8IDI", "rid").do_work()["frame_range"] is None


def test_frame_range_comes_from_the_read_that_made_the_average(tmp_path, monkeypatch):
    from xpcsviewer.simplemask.raw_file_worker import load_raw_average
    from xpcsviewer.simplemask.reader.beamlines.aps_8idi import APS8IDIReader

    raw = _write_raw_scan(tmp_path / "s.h5", np.ones((4, 8, 8), np.uint16))
    # The stack grew after the first inspection: the reader still reports 2 frames.
    monkeypatch.setattr(APS8IDIReader, "frame_count", property(lambda self: 2))
    load = load_raw_average(raw, "APS_8IDI", num_frames=0)
    assert load["frame_range"] == (0, 4) and load["frame_count"] == 4


def test_unverifiable_range_is_dropped_with_a_note(tmp_path, monkeypatch):
    from xpcsviewer.simplemask.raw_file_worker import load_raw_average
    from xpcsviewer.simplemask.reader.beamlines.aps_8idi import APS8IDIReader

    raw = _write_raw_scan(tmp_path / "s.h5", np.ones((4, 8, 8), np.uint16))
    monkeypatch.setattr(APS8IDIReader, "averaged_frames", property(lambda self: None))
    load = load_raw_average(raw, "APS_8IDI", num_frames=0)
    assert load["frame_range"] is None and load["frame_note"]


def test_worker_reads_the_file_named_at_construction(tmp_path, monkeypatch):
    for name, value in (("a", 10.0), ("b", 20.0)):
        (tmp_path / name).mkdir()
        _write_raw_scan(tmp_path / name / "raw.h5", np.full((8, 8), value))
    monkeypatch.chdir(tmp_path / "a")
    worker = RawFileLoadWorker("raw.h5", "APS_8IDI", "rid")
    monkeypatch.chdir(tmp_path / "b")
    result = worker.do_work()
    assert result["scattering"][0, 0] == 10.0
    assert result["source_path"] == str(tmp_path / "a" / "raw.h5")


def test_read_error_names_the_original_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RawDataReadError, match="missing.h5"):
        RawFileLoadWorker("missing.h5", "APS_8IDI", "rid").do_work()


def test_inputs_complete_flag_and_legacy_worker_keys(tmp_path):
    from xpcsviewer.simplemask.raw_file_worker import load_raw_average

    raw = _write_raw_scan(tmp_path / "s.h5", np.full((8, 8), 10.0))
    assert load_raw_average(raw, "APS_8IDI")["inputs_complete"] is True
    result = RawFileLoadWorker(raw, "APS_8IDI", "rid").do_work()
    assert {
        "scattering",
        "metadata",
        "metadata_is_placeholder",
        "source_path",
        "frame_count",
        "request_id",
        "qmap_result",
    } <= set(result)


def test_virtual_dataset_marks_the_inputs_incomplete(tmp_path):
    from xpcsviewer.simplemask.raw_file_worker import load_raw_average

    with h5py.File(tmp_path / "pieces.h5", "w") as f:
        f["image"] = np.full((8, 8), 10.0)
    raw = _write_raw_scan(tmp_path / "v.h5", np.zeros((8, 8)))
    with h5py.File(raw, "a") as f:
        del f["/entry/data/data"]
        layout = h5py.VirtualLayout(shape=(8, 8), dtype="f8")
        layout[...] = h5py.VirtualSource("pieces.h5", "/image", shape=(8, 8))
        f.create_virtual_dataset("/entry/data/data", layout)
    assert load_raw_average(raw, "APS_8IDI")["inputs_complete"] is False


def test_the_raw_loader_hands_over_the_inodes_of_the_image_and_its_sidecar(tmp_path):
    raw = tmp_path / "scan.h5"
    with h5py.File(raw, "w") as f:
        f["/entry/data/data"] = np.full((8, 8), 10.0)
    sidecar = Path(
        _write_raw_scan(tmp_path / "scan_metadata.hdf", np.full((8, 8), 10.0))
    )
    result = raw_file_worker.load_raw_average(str(raw), "APS_8IDI")
    expected = {(os.stat(p).st_dev, os.stat(p).st_ino) for p in (raw, sidecar)}
    assert expected <= set(result["input_ids"])


class _StubLoader(ScatteringDataset):
    """A non-HDF5 frame-stack loader, the kind later formats add."""

    def __init__(self, frame_count=5, fname="x.imm"):
        super().__init__(fname)
        self.frame_count = frame_count
        self.det_size = (4, 4)

    def get_scattering(
        self,
        num_frames=-1,
        begin_idx=0,
        num_processes=None,
        *,
        check_cancelled=None,
    ):
        if self.frame_count is not None:
            self.read_range = (0, self.frame_count, self.frame_count)
        self.notes.append("dropped 3 trailing bytes")  # found while reading
        return np.full((4, 4), 3.0)

    def get_frames_mean(self, begin_idx, end_idx, *, check_cancelled=None):
        return np.full((4, 4), float(begin_idx))


class _StubLoaderReader(LoaderReader):
    def _get_metadata(self, metadata_fname=None):
        fake = _FakeReader(self.fname)
        fake.prepare_data()
        return fake.metadata


def test_preview_accepts_any_loader_with_frames(monkeypatch):
    monkeypatch.setattr(
        raw_file_worker, "get_format_loader", lambda path: _StubLoader()
    )
    result = raw_file_worker.RawFramePreviewWorker("x.imm", 2, 10, 1).do_work()
    assert result["end_idx"] == 5
    assert result["image"][0, 0] == 2


def test_preview_refuses_a_loader_without_a_frame_count(monkeypatch):
    monkeypatch.setattr(
        raw_file_worker, "get_format_loader", lambda path: _StubLoader(None)
    )
    with pytest.raises(ValueError, match="frame preview requires a frame stack"):
        raw_file_worker.RawFramePreviewWorker("x.tpx", 0, 1, 1).do_work()


_VALID = np.arange(16).reshape(4, 4) % 2 == 0


def _load(monkeypatch, file_mask=None, loader=None):
    """load_raw_average on a _FakeReader; ``loader`` holds stub loader attributes."""
    reader = _FakeReader("x.bin")
    if loader is not None:
        reader.loader = types.SimpleNamespace(
            **{
                "notes": [],
                "frame_note": "",
                "default_frame_average": 1,
                "valid_pixels": None,
                **loader,
            }
        )
    if file_mask is not None:
        prepare = reader.prepare_data

        def prepare_with_mask(**kwargs):
            prepare(**kwargs)
            reader.metadata["mask"] = file_mask

        reader.prepare_data = prepare_with_mask
    monkeypatch.setattr(raw_file_worker, "get_handler", lambda *a, **k: reader)
    return raw_file_worker.load_raw_average("x.bin", "APS_8IDI")


def test_valid_pixels_seed_the_mask(monkeypatch):
    mask = _load(monkeypatch, loader={"valid_pixels": _VALID})["metadata"]["mask"]
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask, _VALID)


@pytest.mark.parametrize("dtype", [bool, np.uint8, np.float64])
def test_valid_pixels_are_anded_with_the_file_mask(monkeypatch, dtype):
    keep = np.arange(16).reshape(4, 4) < 8
    # 2 & True == 0: a nonzero file-mask value must still mean "keep"
    file_mask = keep.astype(dtype) * (1 if dtype is bool else 2)
    out = _load(monkeypatch, file_mask, {"valid_pixels": _VALID})
    assert out["metadata"]["mask"].dtype == bool
    np.testing.assert_array_equal(out["metadata"]["mask"], _VALID & keep)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
def test_a_nonfinite_or_negative_file_mask_value_is_masked(monkeypatch, bad):
    file_mask = np.ones((4, 4))
    file_mask[0, 0] = bad  # the kernel keeps only finite values above 0
    out = _load(monkeypatch, file_mask, {"valid_pixels": np.ones((4, 4), bool)})
    assert np.flatnonzero(~out["metadata"]["mask"]).tolist() == [0]


def test_file_mask_alone_is_passed_through(monkeypatch):
    file_mask = np.full((4, 4), 2, np.uint8)
    out = _load(monkeypatch, file_mask)
    assert out["metadata"]["mask"] is file_mask


@pytest.mark.parametrize(
    "valid,file_mask",
    [
        (np.ones((4, 1), bool), None),
        (np.ones((4, 4), bool), np.ones((4, 1), bool)),
    ],
)
def test_a_mask_of_another_shape_fails_the_load(monkeypatch, valid, file_mask):
    with pytest.raises(RawDataReadError, match="shape"):
        _load(monkeypatch, file_mask, {"valid_pixels": valid})


def test_a_reader_without_a_loader_has_no_notes(monkeypatch):
    out = _load(monkeypatch)
    assert out["notes"] == []
    assert out["default_frame_average"] == 1
    assert out["frame_note"] == ""
    assert "mask" not in out["metadata"]


def test_a_readers_own_note_is_not_repeated_in_notes(monkeypatch):
    note = "averaged image from an unknown number of frames"
    monkeypatch.setattr(_FakeReader, "frame_note", note)
    out = _load(monkeypatch)
    assert (out["frame_note"], out["notes"], out["frame_range"]) == (note, [], None)


def test_an_unverified_range_note_is_not_in_notes(monkeypatch):
    monkeypatch.setattr(_FakeReader, "averaged_frames", None)
    out = _load(monkeypatch, loader={})
    assert out["frame_note"] == "averaged frame range unverified"
    assert out["notes"] == []


def _load_stub(monkeypatch, loader):
    reader = _StubLoaderReader(loader.fname, loader)
    monkeypatch.setattr(raw_file_worker, "get_handler", lambda *a, **k: reader)
    return raw_file_worker.load_raw_average(loader.fname, "APS_8IDI")


def test_a_non_hdf_loader_reports_its_frame_count_and_range(monkeypatch, caplog):
    loader = _StubLoader()
    loader.default_frame_average = 100
    out = _load_stub(monkeypatch, loader)
    assert (out["frame_count"], out["frame_range"]) == (5, (0, 5))
    assert out["frame_note"] == ""
    assert out["notes"] == ["dropped 3 trailing bytes"]
    assert out["default_frame_average"] == 100
    assert "dropped 3 trailing bytes" in caplog.text


def test_a_loaders_frame_note_reaches_the_load(monkeypatch):
    loader = _StubLoader(None)
    loader.frame_note = "averaged frame range unknown"
    out = _load_stub(monkeypatch, loader)
    assert out["frame_note"] == "averaged frame range unknown"
    assert out["frame_range"] is None
    assert out["notes"] == ["dropped 3 trailing bytes", "averaged frame range unknown"]
    assert loader.notes == ["dropped 3 trailing bytes"]


def test_loader_backing_files_are_inputs_once_each(tmp_path):
    names = [str(tmp_path / f"s.bin.00{i}") for i in range(6)]
    for name in names:
        Path(name).write_bytes(b"x")
    loader = _StubLoader(fname=names[3])  # the user picked module 3
    loader.backing_files = tuple(names)
    reader = _StubLoaderReader(names[3], loader)
    real = [os.path.realpath(n) for n in names]
    assert reader.input_paths[0] == names[3]
    assert sorted(reader.input_paths) == sorted(set(names) | set(real))
    assert len(reader.input_ids) == 6
