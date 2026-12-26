"""Unit tests for reader/io_utils.py frame-range resolution and averaging."""

import os
import time
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests.unit.simplemask.conftest import symlink_or_skip
from xpcsviewer.simplemask.reader import io_utils
from xpcsviewer.simplemask.reader.io_utils import (
    average_frames_parallel,
    dataset_files,
    dataset_inputs,
    decode_counts,
    hdf5_inputs,
    link_files,
    resolve_frame_range,
    with_real_paths,
)


class TestDecodeCounts:
    def test_uint16_overflow_value_becomes_negative(self):
        # 65535 is the max uint16 value (the detector's reserved invalid-pixel
        # code) and decodes to -1; the array is widened (R6-02), not viewed as
        # int16, so ordinary counts above 32767 are kept.
        arr = np.array([65535, 0, 100], dtype=np.uint16)
        result = decode_counts(arr)
        assert result.dtype.kind == "i" and result.dtype.itemsize > 2
        np.testing.assert_array_equal(result, [-1, 0, 100])

    def test_signed_array_passthrough(self):
        arr = np.array([1, -2, 3], dtype=np.int32)
        result = decode_counts(arr)
        assert result is arr


class TestResolveFrameRange:
    def test_positive_num_frames_clamped_to_end(self):
        assert (
            resolve_frame_range(total_frames=100, start_frame=90, num_frames=50) == 10
        )

    def test_positive_num_frames_within_range(self):
        assert resolve_frame_range(total_frames=100, start_frame=0, num_frames=20) == 20

    def test_zero_means_all_remaining(self):
        assert resolve_frame_range(total_frames=100, start_frame=30, num_frames=0) == 70

    def test_none_means_all_remaining(self):
        assert (
            resolve_frame_range(total_frames=100, start_frame=30, num_frames=None) == 70
        )

    def test_negative_means_representative_subset_floor(self):
        # total_frames // 5 = 200, max(1000, 200) = 1000
        assert (
            resolve_frame_range(total_frames=1000, start_frame=0, num_frames=-1) == 1000
        )

    def test_negative_means_representative_subset_fraction(self):
        # total_frames // 5 = 2000, max(1000, 2000) = 2000
        assert (
            resolve_frame_range(total_frames=10000, start_frame=0, num_frames=-1)
            == 2000
        )

    def test_negative_subset_clamped_to_remaining(self):
        # representative subset would be 1000, but only 40 frames remain
        assert (
            resolve_frame_range(total_frames=100, start_frame=60, num_frames=-1) == 40
        )

    def test_start_frame_out_of_range_raises(self):
        with pytest.raises(ValueError):
            resolve_frame_range(total_frames=100, start_frame=100, num_frames=10)

    def test_negative_start_frame_raises(self):
        with pytest.raises(ValueError):
            resolve_frame_range(total_frames=100, start_frame=-1, num_frames=10)


class TestAverageFramesParallel:
    def _write_stack(self, path, n_frames=5, shape=(4, 6), fill_value=None):
        with h5py.File(path, "w") as f:
            if fill_value is None:
                data = np.arange(
                    n_frames * shape[0] * shape[1], dtype=np.uint16
                ).reshape((n_frames, *shape))
            else:
                data = np.full((n_frames, *shape), fill_value, dtype=np.uint16)
            f.create_dataset("/entry/data/data", data=data)

    def test_averages_all_frames_by_default(self, tmp_path):
        fname = str(tmp_path / "stack.h5")
        self._write_stack(fname, n_frames=4, shape=(2, 2), fill_value=10)
        result = average_frames_parallel(fname, num_frames=0)
        assert result.shape == (2, 2)
        assert result.dtype == np.float64
        np.testing.assert_allclose(result, 10.0)

    def test_averages_frame_subset(self, tmp_path):
        fname = str(tmp_path / "stack.h5")
        with h5py.File(fname, "w") as f:
            # frame 0 is all zeros, frame 1 is all tens; average of just frame 1 is 10
            data = np.zeros((2, 3, 3), dtype=np.uint16)
            data[1] = 10
            f.create_dataset("/entry/data/data", data=data)
        result = average_frames_parallel(fname, start_frame=1, num_frames=1)
        np.testing.assert_allclose(result, 10.0)

    def test_averages_via_multiprocessing_pool_path(self, tmp_path):
        # num_frames (40) >= default chunk_size (32) exercises the
        # multiprocessing.Pool branch, not the single-process shortcut.
        fname = str(tmp_path / "big_stack.h5")
        self._write_stack(fname, n_frames=40, shape=(2, 2), fill_value=10)
        result = average_frames_parallel(fname, num_frames=40)
        assert result.shape == (2, 2)
        assert result.dtype == np.float64
        np.testing.assert_allclose(result, 10.0)

    def test_rejects_non_3d_dataset(self, tmp_path):
        fname = str(tmp_path / "flat.h5")
        with h5py.File(fname, "w") as f:
            f.create_dataset("/entry/data/data", data=np.zeros((4, 4)))
        with pytest.raises(ValueError):
            average_frames_parallel(fname)


def _write_stack(path, stack):
    with h5py.File(path, "w") as f:
        f["/entry/data/data"] = stack


class TestAverageFramesPrecision:
    def test_multiprocess_matches_single_process(self, tmp_path):
        stack = np.full((64, 1, 1), 1_000_000, dtype=np.uint32)
        stack[31] = 1_000_002
        stack[63] = 1_000_001
        path = str(tmp_path / "stack.h5")
        _write_stack(path, stack)

        one = average_frames_parallel(path, num_frames=64, num_processes=1)
        two = average_frames_parallel(path, num_frames=64, num_processes=2)

        expected = stack.mean(dtype=np.float64)  # 1000000.046875 in float32
        assert one.dtype == two.dtype == np.float64
        np.testing.assert_array_equal(one, expected)
        np.testing.assert_array_equal(two, expected)


class TestAverageFramesLogsRange:
    def test_subset_is_logged(self, tmp_path, caplog):
        path = str(tmp_path / "stack.h5")
        _write_stack(path, np.ones((6000, 2, 2), dtype=np.uint16))
        caplog.set_level("INFO", logger="xpcsviewer.simplemask.reader.io_utils")
        average_frames_parallel(path, num_frames=-1, num_processes=1)
        assert "Averaging frames [0, 1200) of 6000 (partial range)" in (caplog.text)

    def test_full_range_is_logged_without_subset_note(self, tmp_path, caplog):
        path = str(tmp_path / "stack.h5")
        _write_stack(path, np.ones((40, 2, 2), dtype=np.uint16))
        caplog.set_level("INFO", logger="xpcsviewer.simplemask.reader.io_utils")
        average_frames_parallel(path, num_frames=0, num_processes=1)
        assert "Averaging frames [0, 40) of 40" in caplog.text
        assert "partial range" not in caplog.text

    def test_pool_branch_is_logged(self, tmp_path, caplog):
        path = str(tmp_path / "stack.h5")
        _write_stack(path, np.ones((64, 2, 2), dtype=np.uint16))
        caplog.set_level("INFO", logger="xpcsviewer.simplemask.reader.io_utils")
        average_frames_parallel(path, num_frames=64, num_processes=2)
        assert "Averaging frames [0, 64) of 64" in caplog.text
        assert "using 2 cores to load 64 frames" in caplog.text


class TestAverageFramesWorkers:
    @pytest.fixture
    def stack(self, tmp_path):
        """A 64-frame stack: two chunks of 32; the mean is 7.5."""
        data = np.zeros((64, 1, 1), dtype=np.uint16)
        data[:32] = 5
        data[32:] = 10
        path = str(tmp_path / "stack.h5")
        _write_stack(path, data)
        return path

    @pytest.fixture
    def spies(self, monkeypatch):
        """Record worker_count's ceiling (it returns 1) and create_pool's argument."""
        ceilings, pool_sizes = [], []
        create_pool = io_utils.create_pool

        def record_worker_count(ceiling):
            ceilings.append(ceiling)
            return 1

        def record_create_pool(max_workers):
            pool_sizes.append(max_workers)
            return create_pool(max_workers)

        monkeypatch.setattr(io_utils, "worker_count", record_worker_count)
        monkeypatch.setattr(io_utils, "create_pool", record_create_pool)
        return ceilings, pool_sizes

    def test_default_process_count_comes_from_worker_count(self, stack, spies):
        ceilings, pool_sizes = spies
        result = average_frames_parallel(stack, num_frames=64)
        assert ceilings == [2]
        assert pool_sizes == [1]
        np.testing.assert_array_equal(result, [[7.5]])

    def test_explicit_process_count_is_not_replaced(self, stack, spies):
        ceilings, pool_sizes = spies
        average_frames_parallel(stack, num_frames=64, num_processes=2)
        average_frames_parallel(stack, num_frames=64, num_processes=8)
        assert ceilings == []
        assert pool_sizes == [2, 2]  # 8 is clamped to the two chunks


def _chunk_that_fails(file_path, dataset_name, start_idx, end_idx):
    """Stand-in for process_chunk; module-level so that workers can import it."""
    Path(f"{file_path}.{start_idx}.pid").write_text(str(os.getpid()))
    if start_idx == 0:
        return np.zeros((2, 2))
    raise RuntimeError("chunk-boom")


def test_a_failing_chunk_raises_in_the_caller_and_its_workers_exit(
    tmp_path, monkeypatch, process_ended
):
    path = str(tmp_path / "stack.h5")
    _write_stack(path, np.ones((64, 2, 2), dtype=np.uint16))
    monkeypatch.setattr(io_utils, "process_chunk", _chunk_that_fails)

    with pytest.raises(RuntimeError, match="chunk-boom"):
        average_frames_parallel(path, num_frames=64, num_processes=2)

    pid_files = [Path(f"{path}.{start}.pid") for start in (0, 32)]
    assert all(pid_file.exists() for pid_file in pid_files)
    for pid_file in pid_files:
        assert process_ended(int(pid_file.read_text()))


def _same(paths, *expected):
    return {os.path.realpath(p) for p in paths} == {
        os.path.realpath(e) for e in expected
    }


def test_external_storage_files_are_listed(tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "raw.bin").write_bytes(b"")
    (tmp_path / "abs.bin").write_bytes(b"")
    with h5py.File(tmp_path / "sub" / "scan.h5", "w") as f:
        f.create_dataset(
            "d",
            (4,),
            "f4",
            external=[("raw.bin", 0, 16), (str(tmp_path / "abs.bin"), 0, 16)],
        )
    with h5py.File(tmp_path / "sub" / "scan.h5", "r") as f:
        files = dataset_files(f["d"])
    # beside the HDF5 file (a relocated name) and as given
    assert _same(
        files,
        tmp_path / "sub" / "scan.h5",
        tmp_path / "sub" / "raw.bin",
        tmp_path / "abs.bin",
    )


def test_external_storage_prefix_variable_is_searched(tmp_path, monkeypatch):
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    (prefix / "raw.bin").write_bytes(b"")
    with h5py.File(tmp_path / "scan.h5", "w") as f:
        f.create_dataset("d", (4,), "f4", external=[("raw.bin", 0, 16)])
    monkeypatch.setenv("HDF5_EXTFILE_PREFIX", str(prefix))
    with h5py.File(tmp_path / "scan.h5", "r") as f:
        assert prefix / "raw.bin" in map(Path, dataset_files(f["d"]))


def _link_chain(tmp_path):
    """a.h5 /x -> b.h5 /y (soft link to /z) -> c.h5 /w -> d.h5 data."""
    with h5py.File(tmp_path / "d.h5", "w") as f:
        f["data"] = np.arange(4)
    with h5py.File(tmp_path / "c.h5", "w") as f:
        f["w"] = h5py.ExternalLink("d.h5", "/data")
    with h5py.File(tmp_path / "b.h5", "w") as f:
        f["z"] = h5py.ExternalLink("c.h5", "/w")
        f["y"] = h5py.SoftLink("/z")
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["g/x"] = h5py.ExternalLink("b.h5", "/y")


def test_every_hop_of_an_external_link_chain_is_listed(tmp_path):
    _link_chain(tmp_path)
    with h5py.File(tmp_path / "a.h5", "r") as f:
        files, complete = link_files(f, "/g/x")
        every, every_complete = hdf5_inputs(f, "/g/x")
        assert f["/g/x"][()].tolist() == [0, 1, 2, 3]
    assert complete and every_complete
    assert _same(files, tmp_path / "b.h5", tmp_path / "c.h5", tmp_path / "d.h5")
    assert _same(every, tmp_path / "b.h5", tmp_path / "c.h5", tmp_path / "d.h5")


def test_a_link_into_a_group_lists_the_group_file(tmp_path):
    with h5py.File(tmp_path / "t.h5", "w") as f:
        f["grp/value"] = 3.0
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["grp"] = h5py.ExternalLink("t.h5", "/grp")
    with h5py.File(tmp_path / "a.h5", "r") as f:
        assert _same(link_files(f, "/grp/value")[0], tmp_path / "t.h5")
        assert _same(hdf5_inputs(f, "/grp/value")[0], tmp_path / "t.h5")


def test_plain_path_has_no_link_files(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["x/y"] = 1
        assert link_files(f, "/x/y") == ([], True)
        assert link_files(f, "/missing/y") == ([], True)


def test_an_unreadable_link_target_makes_the_list_incomplete(tmp_path):
    (tmp_path / "t.h5").write_bytes(b"not hdf5")
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["x"] = h5py.ExternalLink("t.h5", "/x")
        files, complete = link_files(f, "/x")
    assert not complete and _same(files, tmp_path / "t.h5")


def test_a_virtual_dataset_makes_hdf5_inputs_incomplete(tmp_path):
    with h5py.File(tmp_path / "pieces.h5", "w") as f:
        f["image"] = np.ones((2, 2))
    with h5py.File(tmp_path / "a.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(2, 2), dtype="f8")
        layout[...] = h5py.VirtualSource("pieces.h5", "/image", shape=(2, 2))
        f.create_virtual_dataset("/v", layout)
    with h5py.File(tmp_path / "a.h5", "r") as f:
        files, complete = hdf5_inputs(f, "/v")
    assert not complete and _same(files, tmp_path / "a.h5", tmp_path / "pieces.h5")


def test_with_real_paths_keeps_the_spelling_and_adds_the_real_file(tmp_path):
    (tmp_path / "real.h5").write_bytes(b"")
    try:
        os.symlink(tmp_path / "real.h5", tmp_path / "alias.h5")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    out = with_real_paths([str(tmp_path / "alias.h5"), "relative.h5"])
    assert out == (
        str(tmp_path / "alias.h5"),
        os.path.join(os.getcwd(), "relative.h5"),
        os.path.realpath(tmp_path / "real.h5"),
    )


def test_a_link_to_a_missing_file_is_incomplete(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["x"] = h5py.ExternalLink("gone.h5", "/x")
        assert link_files(f, "/x") == ([], False)


def test_a_soft_link_to_a_missing_object_is_incomplete(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["x"] = h5py.SoftLink("/nowhere")
        assert link_files(f, "/x") == ([], False)


def test_a_dead_end_keeps_the_files_found_on_the_way(tmp_path):
    with h5py.File(tmp_path / "b.h5", "w") as f:
        f["y"] = h5py.ExternalLink("gone.h5", "/y")
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["x"] = h5py.ExternalLink("b.h5", "/y")
        files, complete = link_files(f, "/x")
    assert not complete and _same(files, tmp_path / "b.h5")


def test_external_storage_without_a_file_is_incomplete(tmp_path):
    with h5py.File(tmp_path / "scan.h5", "w") as f:
        f.create_dataset("d", (4,), "f4", external=[("nothing.bin", 0, 16)])
    with h5py.File(tmp_path / "scan.h5", "r") as f:
        files, found = dataset_inputs(f["d"])
    assert not found and _same(files, tmp_path / "scan.h5")
    (tmp_path / "nothing.bin").write_bytes(b"")
    with h5py.File(tmp_path / "scan.h5", "r") as f:
        assert dataset_inputs(f["d"])[1]


def test_an_enumeration_failure_is_incomplete_and_keeps_the_known_file(
    tmp_path, monkeypatch
):
    with h5py.File(tmp_path / "scan.h5", "w") as f:
        f["d"] = np.ones(3)

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(io_utils, "_collect_files", boom)
    with h5py.File(tmp_path / "scan.h5", "r") as f:
        files, found = dataset_inputs(f["d"])
    assert not found and _same(files, tmp_path / "scan.h5")


def _chain(tmp_path, hops):
    """c0.h5 /x -> c1.h5 /x -> ... -> c{hops}.h5 /x (a dataset)."""
    with h5py.File(tmp_path / f"c{hops}.h5", "w") as f:
        f["x"] = np.arange(3)
    for i in range(hops - 1, -1, -1):
        with h5py.File(tmp_path / f"c{i}.h5", "w") as f:
            f["x"] = h5py.ExternalLink(f"c{i + 1}.h5", "/x")


def test_an_eight_hop_chain_opens_each_file_once(tmp_path, monkeypatch):
    _chain(tmp_path, 8)
    monkeypatch.setenv("HDF5_EXT_PREFIX", str(tmp_path))  # one more spelling per file
    monkeypatch.chdir(tmp_path)  # and the working directory another
    opened = []
    real_file = h5py.File

    def counting(name, *args, **kwargs):
        opened.append(os.fspath(name))
        return real_file(name, *args, **kwargs)

    monkeypatch.setattr(io_utils.h5py, "File", counting)
    with real_file(tmp_path / "c0.h5", "r") as f:
        files, complete = hdf5_inputs(f, "/x")
    assert complete
    assert _same(files, *(tmp_path / f"c{i}.h5" for i in range(1, 9)))
    assert len(opened) <= 9, opened


def test_a_chain_beyond_the_depth_cap_is_incomplete(tmp_path):
    _chain(tmp_path, 12)
    with h5py.File(tmp_path / "c0.h5", "r") as f:
        assert link_files(f, "/x")[1] is False


def test_a_link_cycle_terminates(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["x"] = h5py.ExternalLink("b.h5", "/y")
    with h5py.File(tmp_path / "b.h5", "w") as f:
        f["y"] = h5py.ExternalLink("a.h5", "/x")
    with h5py.File(tmp_path / "a.h5", "r") as f:
        files, complete = link_files(f, "/x")
    assert _same(files, tmp_path / "b.h5", tmp_path / "a.h5")
    assert complete is False  # HDF5 refuses to read it: not a verified input set


def test_a_soft_link_cycle_is_incomplete(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["x"] = h5py.SoftLink("/y")
        f["y"] = h5py.SoftLink("/x")
    with h5py.File(tmp_path / "a.h5", "r") as f:
        assert link_files(f, "/x")[1] is False


def test_a_file_reached_twice_without_a_cycle_stays_complete(tmp_path):
    with h5py.File(tmp_path / "end.h5", "w") as f:
        f["v"] = np.arange(3)
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["x"] = h5py.ExternalLink("end.h5", "/v")
        f["y"] = h5py.SoftLink("/x")
        f["z"] = h5py.SoftLink("/y")
    with h5py.File(tmp_path / "a.h5", "r") as f:
        files, complete = link_files(f, "/z")
    assert complete
    assert _same(files, tmp_path / "end.h5")


def _alias_tree(tmp_path):
    """alias/top.h5 -> alias/wrapper.h5 (a symlink to real/wrapper.h5) -> hop.h5 -> pix.h5.

    HDF5 resolves the wrapper's relative link against the spelling it opened, so
    the hop read is alias/hop.h5, not real/hop.h5.
    """
    real, alias = tmp_path / "real", tmp_path / "alias"
    real.mkdir()
    alias.mkdir()
    for where, value in ((real, 1.0), (alias, 2.0)):
        with h5py.File(where / "pix.h5", "w") as f:
            f["image"] = np.full((8, 8), value)
        with h5py.File(where / "hop.h5", "w") as f:
            f["image"] = h5py.ExternalLink("pix.h5", "/image")
    with h5py.File(real / "wrapper.h5", "w") as f:
        f["x"] = h5py.ExternalLink("hop.h5", "/image")
    symlink_or_skip(alias / "wrapper.h5", real / "wrapper.h5")
    with h5py.File(alias / "top.h5", "w") as f:
        f["x"] = h5py.ExternalLink("wrapper.h5", "/x")
    return real, alias


def test_a_symlinked_wrapper_lists_the_hop_beside_the_alias(tmp_path):
    real, alias = _alias_tree(tmp_path)
    with h5py.File(alias / "top.h5", "r") as f:
        assert f["/x"][0, 0] == 2.0  # HDF5 read the alias-side hop
        files, complete = link_files(f, "/x")
        hop = alias / "hop.h5"
        assert complete
        assert os.path.realpath(hop) in {os.path.realpath(p) for p in files}
        assert os.path.realpath(real / "wrapper.h5") in {
            os.path.realpath(p) for p in files
        }


def test_a_group_literally_named_dotdot_is_not_collapsed(tmp_path):
    with h5py.File(tmp_path / "mid.h5", "w") as f:
        f["image"] = h5py.ExternalLink("end.h5", "/image")
    with h5py.File(tmp_path / "end.h5", "w") as f:
        f["image"] = np.ones((2, 2))
    with h5py.File(tmp_path / "top.h5", "w") as f:
        f.create_group("e/d/x/..")
        f["e/d/x/../data"] = h5py.ExternalLink("mid.h5", "/image")
        f["e/d/data"] = h5py.SoftLink("/e/d/x/../data")
    with h5py.File(tmp_path / "top.h5", "r") as f:
        assert f["/e/d/data"].shape == (2, 2)
        files, complete = link_files(f, "/e/d/data")
    assert complete
    assert _same(files, tmp_path / "mid.h5", tmp_path / "end.h5")


class TestFileIds:
    def test_an_existing_file_is_identified_and_a_missing_one_is_left_out(
        self, tmp_path
    ):
        from xpcsviewer.simplemask.reader.io_utils import file_ids

        present = tmp_path / "present.h5"
        present.write_bytes(b"x")
        st = present.stat()

        ids = file_ids([str(present), str(tmp_path / "gone.h5")])

        assert ids == (((st.st_dev, st.st_ino),) if st.st_ino else ())

    def test_a_name_that_is_not_a_path_is_left_out_not_raised(self):
        from xpcsviewer.simplemask.reader.io_utils import file_ids

        assert file_ids(["bad\x00name.h5"]) == ()


class TestFileRevision:
    """``assert_unchanged`` allows appends and refuses every other change."""

    @staticmethod
    def _file(tmp_path, name="a.bin"):
        path = tmp_path / name
        path.write_bytes(b"12345678")
        return path

    def test_untouched_and_appended_files_pass(self, tmp_path):
        path = self._file(tmp_path)
        revision = io_utils.file_revision(str(path))
        io_utils.assert_unchanged(str(path), revision)
        with path.open("ab") as f:
            f.write(b"9")
        io_utils.assert_unchanged(str(path), revision)

    @pytest.mark.skipif(os.name == "nt", reason="Windows has no inode change time")
    def test_rewrite_with_the_timestamp_put_back(self, tmp_path):
        path = tmp_path / "a.bin"
        path.write_bytes(bytes(4096))
        before = path.stat()
        revision = io_utils.file_revision(str(path))
        time.sleep(0.05)  # past one tick of the clock behind the change time
        path.write_bytes(bytes(4095) + b"1")  # behind the first KiB
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with pytest.raises(OSError, match="changed while being read"):
            io_utils.assert_unchanged(str(path), revision)

    @pytest.mark.parametrize("append", ["before stat", "after stat"])
    def test_append_while_the_revision_is_taken(self, tmp_path, monkeypatch, append):
        path, real_stat, calls = self._file(tmp_path), os.stat, []

        def stat_with_append(*args, **kwargs):
            calls.append(1)
            early = real_stat(*args, **kwargs)
            if len(calls) == 1:
                with path.open("ab") as f:
                    f.write(b"abcdefgh")
            return early if append == "after stat" else real_stat(*args, **kwargs)

        monkeypatch.setattr(io_utils.os, "stat", stat_with_append)
        revision = io_utils.file_revision(str(path))
        assert len(revision.head) == revision.identity.size
        io_utils.assert_unchanged(str(path), revision)

    @pytest.mark.parametrize(
        "change", ["shorter", "rewritten", "replaced", "replaced by a longer file"]
    )
    def test_other_changes_raise(self, tmp_path, change):
        path = self._file(tmp_path)
        revision = io_utils.file_revision(str(path))
        if change == "shorter":
            os.truncate(path, 4)
        elif change == "rewritten":  # same size, newer time
            os.utime(path, ns=(0, revision.identity.mtime_ns + 1_000_000))
        else:
            other = self._file(tmp_path, "b.bin")
            if change == "replaced by a longer file":  # with the same start
                other.write_bytes(path.read_bytes() + b"9")
            os.replace(other, path)
        with pytest.raises(OSError, match="a.bin changed while being read"):
            io_utils.assert_unchanged(str(path), revision)
