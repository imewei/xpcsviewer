"""Unit tests for SimpleMask save/load functionality.

Tests mask persistence to HDF5 files, dimension validation,
and round-trip accuracy.
"""

import os
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests.unit.simplemask.conftest import FULL
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel
from xpcsviewer.utils.export_guard import ExportCollisionError


class TestMaskSave:
    """Tests for save_mask functionality."""

    def test_save_mask_creates_file(self):
        """save_mask should create HDF5 file."""
        kernel = SimpleMaskKernel()
        detector_image = np.ones((100, 200), dtype=np.float64)
        metadata = {
            "bcx": 100,
            "bcy": 50,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        }
        kernel.read_data(detector_image, metadata)

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            save_path = f.name

        try:
            kernel.save_mask(save_path)
            assert Path(save_path).exists()
        finally:
            Path(save_path).unlink(missing_ok=True)

    def test_save_mask_contains_mask_dataset(self):
        """Saved file should contain 'mask' dataset."""
        kernel = SimpleMaskKernel()
        detector_image = np.ones((100, 200), dtype=np.float64)
        metadata = {
            "bcx": 100,
            "bcy": 50,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        }
        kernel.read_data(detector_image, metadata)

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            save_path = f.name

        try:
            kernel.save_mask(save_path)

            with h5py.File(save_path, "r") as hf:
                assert "mask" in hf
                assert hf["mask"].shape == (100, 200)
        finally:
            Path(save_path).unlink(missing_ok=True)

    def test_save_mask_preserves_shape(self):
        """Saved mask should preserve original shape."""
        kernel = SimpleMaskKernel()
        detector_image = np.ones((512, 1024), dtype=np.float64)
        metadata = {
            "bcx": 512,
            "bcy": 256,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        }
        kernel.read_data(detector_image, metadata)

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            save_path = f.name

        try:
            kernel.save_mask(save_path)

            with h5py.File(save_path, "r") as hf:
                assert hf["mask"].shape == (512, 1024)
                assert tuple(hf.attrs["shape"]) == (512, 1024)
        finally:
            Path(save_path).unlink(missing_ok=True)

    def test_save_mask_stores_version(self):
        """Saved file should contain version attribute."""
        kernel = SimpleMaskKernel()
        detector_image = np.ones((100, 200), dtype=np.float64)
        metadata = {
            "bcx": 100,
            "bcy": 50,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        }
        kernel.read_data(detector_image, metadata)

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            save_path = f.name

        try:
            kernel.save_mask(save_path)

            with h5py.File(save_path, "r") as hf:
                assert "version" in hf.attrs
        finally:
            Path(save_path).unlink(missing_ok=True)

    def test_save_mask_without_data(self):
        """save_mask should handle no mask gracefully."""
        kernel = SimpleMaskKernel()
        # No data loaded

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            save_path = f.name

        try:
            kernel.save_mask(save_path)
            # Should not create file or should create empty file
            # Implementation allows empty save
        finally:
            Path(save_path).unlink(missing_ok=True)


class TestMaskLoad:
    """Tests for load_mask functionality."""

    def test_load_mask_from_file(self):
        """load_mask should load mask from HDF5 file."""
        kernel = SimpleMaskKernel()
        detector_image = np.ones((100, 200), dtype=np.float64)
        metadata = {
            "bcx": 100,
            "bcy": 50,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        }
        kernel.read_data(detector_image, metadata)

        # Create test mask file
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            save_path = f.name

        try:
            # Create a mask with some False values
            test_mask = np.ones((100, 200), dtype=np.uint8)
            test_mask[20:40, 50:100] = 0  # Masked region

            with h5py.File(save_path, "w") as hf:
                hf.create_dataset("mask", data=test_mask)

            success = kernel.load_mask(save_path)
            assert success
        finally:
            Path(save_path).unlink(missing_ok=True)

    def test_load_mask_without_kernel_init(self):
        """load_mask should return False if kernel not initialized."""
        kernel = SimpleMaskKernel()
        # No read_data called

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            save_path = f.name

        try:
            with h5py.File(save_path, "w") as hf:
                hf.create_dataset("mask", data=np.ones((100, 200), dtype=np.uint8))

            success = kernel.load_mask(save_path)
            assert not success
        finally:
            Path(save_path).unlink(missing_ok=True)


class TestMaskRoundTrip:
    """Tests for save/load round-trip accuracy."""

    def test_round_trip_preserves_all_ones(self):
        """Round-trip should preserve all-ones mask."""
        kernel = SimpleMaskKernel()
        detector_image = np.ones((100, 200), dtype=np.float64)
        metadata = {
            "bcx": 100,
            "bcy": 50,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        }
        kernel.read_data(detector_image, metadata)

        original_mask = kernel.mask.copy()

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            save_path = f.name

        try:
            kernel.save_mask(save_path)

            # Create new kernel and load
            kernel2 = SimpleMaskKernel()
            kernel2.read_data(detector_image, metadata)
            kernel2.load_mask(save_path)

            # Compare masks
            np.testing.assert_array_equal(kernel2.mask, original_mask)
        finally:
            Path(save_path).unlink(missing_ok=True)

    def test_round_trip_preserves_mask_pattern(self):
        """Round-trip should preserve mask pattern."""
        kernel = SimpleMaskKernel()
        detector_image = np.ones((100, 200), dtype=np.float64)
        metadata = {
            "bcx": 100,
            "bcy": 50,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        }
        kernel.read_data(detector_image, metadata)

        # Modify mask with pattern
        kernel.mask[10:30, 20:50] = False
        kernel.mask[60:80, 100:150] = False

        original_mask = kernel.mask.copy()

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            save_path = f.name

        try:
            kernel.save_mask(save_path)

            # Load and compare
            with h5py.File(save_path, "r") as hf:
                loaded_mask = hf["mask"][:]

            # Saved as uint8, convert back to bool for comparison
            loaded_mask_bool = loaded_mask.astype(bool)
            np.testing.assert_array_equal(loaded_mask_bool, original_mask)
        finally:
            Path(save_path).unlink(missing_ok=True)


class TestMaskFileFormat:
    """Tests for HDF5 file format compliance."""

    def test_mask_uses_compression(self):
        """Large masks should use compression."""
        kernel = SimpleMaskKernel()
        detector_image = np.ones((1024, 2048), dtype=np.float64)
        metadata = {
            "bcx": 1024,
            "bcy": 512,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        }
        kernel.read_data(detector_image, metadata)

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            save_path = f.name

        try:
            kernel.save_mask(save_path)

            with h5py.File(save_path, "r") as hf:
                # Check compression is applied
                assert hf["mask"].compression == "lzf"
        finally:
            Path(save_path).unlink(missing_ok=True)

    def test_mask_stored_as_uint8(self):
        """Mask should be stored as uint8 to save space."""
        kernel = SimpleMaskKernel()
        detector_image = np.ones((100, 200), dtype=np.float64)
        metadata = {
            "bcx": 100,
            "bcy": 50,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        }
        kernel.read_data(detector_image, metadata)

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            save_path = f.name

        try:
            kernel.save_mask(save_path)

            with h5py.File(save_path, "r") as hf:
                assert hf["mask"].dtype == np.uint8
        finally:
            Path(save_path).unlink(missing_ok=True)


class TestMaskDimensionValidation:
    """Tests for mask dimension validation (indirect via kernel)."""

    def test_mask_shape_attribute_stored(self):
        """Shape should be stored as file attribute."""
        kernel = SimpleMaskKernel()
        detector_image = np.ones((256, 512), dtype=np.float64)
        metadata = {
            "bcx": 256,
            "bcy": 128,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        }
        kernel.read_data(detector_image, metadata)

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            save_path = f.name

        try:
            kernel.save_mask(save_path)

            with h5py.File(save_path, "r") as hf:
                assert "shape" in hf.attrs
                stored_shape = tuple(hf.attrs["shape"])
                assert stored_shape == (256, 512)
        finally:
            Path(save_path).unlink(missing_ok=True)


class TestMaskInputs:
    """``load_mask`` remembers every file the mask was read from."""

    @pytest.fixture
    def loaded_kernel(self, kernel):
        return kernel

    def test_linked_mask_data_and_aliases_are_remembered(self, loaded_kernel, tmp_path):
        with h5py.File(tmp_path / "data.h5", "w") as f:
            f["mask"] = np.ones((8, 8), np.uint8)
        with h5py.File(tmp_path / "mask.h5", "w") as f:
            f["mask"] = h5py.ExternalLink("data.h5", "/mask")
        assert loaded_kernel.load_mask(str(tmp_path / "mask.h5"))
        real = {os.path.realpath(p) for p in loaded_kernel.mask_inputs}
        assert {
            os.path.realpath(tmp_path / "mask.h5"),
            os.path.realpath(tmp_path / "data.h5"),
        } <= real
        assert loaded_kernel.mask_inputs_complete

    def test_a_refused_mask_file_is_still_remembered(self, loaded_kernel, tmp_path):
        with h5py.File(tmp_path / "wrong.h5", "w") as f:
            f["mask"] = np.ones((3, 3), np.uint8)
        assert not loaded_kernel.load_mask(str(tmp_path / "wrong.h5"))
        assert str(tmp_path / "wrong.h5") in loaded_kernel.mask_inputs

    def test_a_virtual_mask_is_incomplete_until_new_data_is_read(
        self, loaded_kernel, tmp_path
    ):
        with h5py.File(tmp_path / "pieces.h5", "w") as f:
            f["image"] = np.ones((8, 8), np.uint8)
        with h5py.File(tmp_path / "mask.h5", "w") as f:
            layout = h5py.VirtualLayout(shape=(8, 8), dtype="u1")
            layout[...] = h5py.VirtualSource("pieces.h5", "/image", shape=(8, 8))
            f.create_virtual_dataset("/mask", layout)
        assert loaded_kernel.load_mask(str(tmp_path / "mask.h5"))
        assert not loaded_kernel.mask_inputs_complete
        loaded_kernel.read_data(np.ones((8, 8)), dict(FULL))
        assert loaded_kernel.mask_inputs == () and loaded_kernel.mask_inputs_complete

    def test_save_partition_refuses_a_loaded_mask_file_but_save_mask_may_reuse_it(
        self, loaded_kernel, tmp_path
    ):
        with h5py.File(tmp_path / "mask.h5", "w") as f:
            f["mask"] = np.ones((8, 8), np.uint8)
        assert loaded_kernel.load_mask(str(tmp_path / "mask.h5"))
        loaded_kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
        before = (tmp_path / "mask.h5").read_bytes()
        with pytest.raises(ExportCollisionError):
            loaded_kernel.save_partition(str(tmp_path / "mask.h5"), replace=True)
        assert (tmp_path / "mask.h5").read_bytes() == before
        loaded_kernel.save_mask(str(tmp_path / "mask.h5"))  # load, edit, save back

    def test_save_partition_never_replaces_a_file_when_mask_inputs_are_incomplete(
        self, loaded_kernel, tmp_path
    ):
        with h5py.File(tmp_path / "pieces.h5", "w") as f:
            f["image"] = np.ones((8, 8), np.uint8)
        with h5py.File(tmp_path / "hop.h5", "w") as f:
            f["image"] = h5py.ExternalLink("pieces.h5", "/image")
        with h5py.File(tmp_path / "mask.h5", "w") as f:
            layout = h5py.VirtualLayout(shape=(8, 8), dtype="u1")
            layout[...] = h5py.VirtualSource("hop.h5", "/image", shape=(8, 8))
            f.create_virtual_dataset("/mask", layout)
        assert loaded_kernel.load_mask(str(tmp_path / "mask.h5"))
        assert not loaded_kernel.mask_inputs_complete
        loaded_kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
        before = (tmp_path / "hop.h5").read_bytes()
        with pytest.raises(FileExistsError, match="mask"):
            loaded_kernel.save_partition(str(tmp_path / "hop.h5"), replace=True)
        assert (tmp_path / "hop.h5").read_bytes() == before
        # a new file still publishes
        loaded_kernel.save_partition(str(tmp_path / "new.h5"))
        assert (tmp_path / "new.h5").exists()

    def test_a_new_name_is_published_without_replacing_when_inputs_are_incomplete(
        self, loaded_kernel, tmp_path, monkeypatch
    ):
        from xpcsviewer.simplemask import partition_file

        with h5py.File(tmp_path / "pieces.h5", "w") as f:
            f["image"] = np.ones((8, 8), np.uint8)
        with h5py.File(tmp_path / "mask.h5", "w") as f:
            layout = h5py.VirtualLayout(shape=(8, 8), dtype="u1")
            layout[...] = h5py.VirtualSource("pieces.h5", "/image", shape=(8, 8))
            f.create_virtual_dataset("/mask", layout)
        assert loaded_kernel.load_mask(str(tmp_path / "mask.h5"))
        assert not loaded_kernel.mask_inputs_complete
        loaded_kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
        new = tmp_path / "new.h5"
        real_write = partition_file._write

        def write_then_a_rival_publishes(record, tmp):
            real_write(record, tmp)
            new.write_bytes(b"another writer")

        monkeypatch.setattr(partition_file, "_write", write_then_a_rival_publishes)
        with pytest.raises(FileExistsError):
            loaded_kernel.save_partition(str(new), replace=True)
        assert new.read_bytes() == b"another writer"

    def test_a_confirmed_destination_that_vanished_is_reported_as_changed(
        self, loaded_kernel, tmp_path
    ):
        from xpcsviewer.utils.atomic_publish import file_identity

        with h5py.File(tmp_path / "pieces.h5", "w") as f:
            f["image"] = np.ones((8, 8), np.uint8)
        with h5py.File(tmp_path / "mask.h5", "w") as f:
            layout = h5py.VirtualLayout(shape=(8, 8), dtype="u1")
            layout[...] = h5py.VirtualSource("pieces.h5", "/image", shape=(8, 8))
            f.create_virtual_dataset("/mask", layout)
        assert loaded_kernel.load_mask(str(tmp_path / "mask.h5"))
        assert not loaded_kernel.mask_inputs_complete
        loaded_kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
        confirmed = tmp_path / "confirmed.h5"
        confirmed.write_bytes(b"old")
        identity = file_identity(str(confirmed))
        confirmed.unlink()
        with pytest.raises(FileExistsError, match="confirmed.h5.*changed"):
            loaded_kernel.save_partition(
                str(confirmed), replace=True, confirmed_identity=identity
            )
        assert not confirmed.exists()

    def test_a_confirmed_destination_removed_between_checks_is_never_recreated(
        self, loaded_kernel, tmp_path, monkeypatch
    ):
        from xpcsviewer.utils.atomic_publish import file_identity

        with h5py.File(tmp_path / "pieces.h5", "w") as f:
            f["image"] = np.ones((8, 8), np.uint8)
        with h5py.File(tmp_path / "mask.h5", "w") as f:
            layout = h5py.VirtualLayout(shape=(8, 8), dtype="u1")
            layout[...] = h5py.VirtualSource("pieces.h5", "/image", shape=(8, 8))
            f.create_virtual_dataset("/mask", layout)
        assert loaded_kernel.load_mask(str(tmp_path / "mask.h5"))
        loaded_kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
        target = tmp_path / "confirmed.h5"
        target.write_bytes(b"old")
        identity = file_identity(str(target))
        real_lexists = os.path.lexists
        calls = []

        def lexists_then_remove(path):
            seen = real_lexists(path)
            if os.fspath(path) == str(target):
                calls.append(seen)
                if len(calls) == 1 and seen:
                    target.unlink()  # gone right after the first observation
            return seen

        monkeypatch.setattr(os.path, "lexists", lexists_then_remove)
        with pytest.raises(FileExistsError):
            loaded_kernel.save_partition(
                str(target), replace=True, confirmed_identity=identity
            )
        monkeypatch.undo()
        assert not target.exists()

    def test_a_confirmation_without_replace_is_the_same_error_as_with_complete_inputs(
        self, loaded_kernel, tmp_path
    ):
        from xpcsviewer.utils.atomic_publish import file_identity

        with h5py.File(tmp_path / "pieces.h5", "w") as f:
            f["image"] = np.ones((8, 8), np.uint8)
        with h5py.File(tmp_path / "mask.h5", "w") as f:
            layout = h5py.VirtualLayout(shape=(8, 8), dtype="u1")
            layout[...] = h5py.VirtualSource("pieces.h5", "/image", shape=(8, 8))
            f.create_virtual_dataset("/mask", layout)
        assert loaded_kernel.load_mask(str(tmp_path / "mask.h5"))
        loaded_kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
        target = tmp_path / "t.h5"
        target.write_bytes(b"old")
        with pytest.raises(ValueError, match="requires replace=True"):
            loaded_kernel.save_partition(
                str(target), confirmed_identity=file_identity(str(target))
            )
        assert target.read_bytes() == b"old"

    def test_a_renamed_loaded_mask_is_still_protected(self, loaded_kernel, tmp_path):
        mask = tmp_path / "loaded-mask.h5"
        with h5py.File(mask, "w") as f:
            f["mask"] = np.ones((8, 8), np.uint8)
        assert loaded_kernel.load_mask(str(mask))
        loaded_kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
        renamed = tmp_path / "renamed-mask.h5"
        mask.rename(renamed)
        before = renamed.read_bytes()
        with pytest.raises(ExportCollisionError):
            loaded_kernel.save_partition(str(renamed), replace=True)
        assert renamed.read_bytes() == before
        loaded_kernel.clear_data()
        assert loaded_kernel.input_identities() == ()

    def test_a_source_that_vanishes_during_the_install_does_not_abort_it(
        self, tmp_path, monkeypatch
    ):
        from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

        source = tmp_path / "vanishing.h5"
        source.write_bytes(b"x")
        real_stat = os.stat
        calls = []

        def stat_then_vanish(path, *args, **kwargs):
            if os.fspath(path) == str(source):
                calls.append(path)
                if len(calls) > 1:
                    raise FileNotFoundError(path)
                result = real_stat(path, *args, **kwargs)
                source.unlink()
                return result
            return real_stat(path, *args, **kwargs)

        monkeypatch.setattr(os, "stat", stat_then_vanish)
        kernel = SimpleMaskKernel()
        assert kernel.read_data(
            np.full((8, 8), 10.0), dict(FULL, source_file=str(source))
        )
        monkeypatch.undo()
        assert kernel.mask is not None and kernel.qmap is not None
        assert kernel.metadata["source_file"] == str(source)

    @pytest.mark.skipif(
        sys.platform == "win32", reason="Windows cannot rename a file that is open"
    )
    def test_a_mask_renamed_between_the_two_snapshots_keeps_its_identity(
        self, loaded_kernel, tmp_path, monkeypatch
    ):
        from xpcsviewer.simplemask import area_mask

        mask = tmp_path / "loaded-mask.h5"
        with h5py.File(mask, "w") as f:
            f["mask"] = np.ones((8, 8), np.uint8)
        renamed = tmp_path / "renamed-mask.h5"
        real_inputs = area_mask.hdf5_inputs

        def inputs_then_rename(f, key):
            result = real_inputs(f, key)
            mask.rename(renamed)  # the open handle still reads the original
            return result

        monkeypatch.setattr(area_mask, "hdf5_inputs", inputs_then_rename)
        assert loaded_kernel.load_mask(str(mask))
        monkeypatch.undo()
        loaded_kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
        before = renamed.read_bytes()
        with pytest.raises(ExportCollisionError):
            loaded_kernel.save_partition(str(renamed), replace=True)
        assert renamed.read_bytes() == before


class TestSnapshotSource:
    """The source snapshot is bookkeeping: it must never stop an install."""

    @pytest.mark.parametrize("error", [OSError("boom"), ValueError("embedded null")])
    def test_a_failed_path_resolution_gives_nothing_instead_of_raising(
        self, tmp_path, monkeypatch, error
    ):
        from xpcsviewer.simplemask import simplemask_kernel

        source = tmp_path / "scan.h5"
        source.write_bytes(b"x")

        def fail(_path):
            raise error

        monkeypatch.setattr(simplemask_kernel.os.path, "realpath", fail)

        assert simplemask_kernel._snapshot_source(str(source)) == ((), ())
