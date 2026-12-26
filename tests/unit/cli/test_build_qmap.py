import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import h5py
import matplotlib.figure
import numpy as np
import pytest

from tests.unit.simplemask._result_files import make_result_h5
from tests.unit.simplemask.conftest import (
    _image_file,
    _vds_scan,
    _write_raw_scan,
    symlink_or_skip,
)
from tests.unit.simplemask.partition_helpers import (
    DEEP_VARIANTS,
    LINK_VARIANTS,
    case_clash_message,
    deep_links,
    one_line,
    standing_link,
)
from xpcsviewer.cli import build_qmap
from xpcsviewer.cli.build_qmap import add_build_qmap_parser, run_build_qmap
from xpcsviewer.simplemask.partition_file import partition_digest, read_partition_file
from xpcsviewer.simplemask.partition_report import render_partition_report
from xpcsviewer.simplemask.reader import SUPPORTED_BEAMLINES
from xpcsviewer.simplemask.reader.beamlines.aps_8idi import METADATA_KEYMAPS
from xpcsviewer.simplemask.reader.io_utils import file_ids
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

BINS = [
    "--bcx",
    "4",
    "--bcy",
    "4",
    "--dq-num",
    "2",
    "--sq-num",
    "4",
    "--dp-num",
    "1",
    "--sp-num",
    "1",
]


GEOMETRY = ["--det-dist-mm", "4000", "--pix-dim-mm", "0.075", "--energy-kev", "10"]


def run(argv):
    p = argparse.ArgumentParser()
    add_build_qmap_parser(p.add_subparsers(dest="cmd"))
    return run_build_qmap(p.parse_args(["build-qmap", *argv]))


@pytest.fixture
def raw(tmp_path):
    return Path(_write_raw_scan(tmp_path / "scan.h5", np.full((8, 8), 10.0)))


@pytest.fixture
def stack(tmp_path):  # 1200 frames: above the 1000-frame subset threshold
    return _write_raw_scan(tmp_path / "stack.h5", np.ones((1200, 8, 8), np.uint16))


def test_build_qmap_writes_file(tmp_path, raw):
    assert run([str(raw), "-o", str(tmp_path / "q.h5"), *BINS]) == 0
    rec = read_partition_file(tmp_path / "q.h5")
    assert (
        rec.static_num_pts == (4, 1)
        and json.loads(rec.attrs["geometry_source"])["bcx"] == "user"
    )


def test_default_averages_every_frame_and_records_it(tmp_path, stack):
    assert run([stack, "-o", str(tmp_path / "q.h5"), *BINS]) == 0
    rec = read_partition_file(tmp_path / "q.h5")
    assert json.loads(rec.attrs["source_frames"]) == {
        "begin": 0,
        "end": 1200,
        "total": 1200,
    }
    assert rec.frame_note == ""
    with h5py.File(tmp_path / "q.h5", "r") as f:
        assert "source_frame_note" not in f["/qmap"].attrs  # known range: no note


def test_requested_range_is_recorded(tmp_path, stack):
    assert (
        run(
            [
                stack,
                "-o",
                str(tmp_path / "q.h5"),
                "--begin-idx",
                "100",
                "--num-frames",
                "50",
                *BINS,
            ]
        )
        == 0
    )
    assert json.loads(
        read_partition_file(tmp_path / "q.h5").attrs["source_frames"]
    ) == {"begin": 100, "end": 150, "total": 1200}


def test_unknown_range_average_stores_the_note(tmp_path, stack, monkeypatch):
    from xpcsviewer.simplemask.reader.base_reader import LoaderReader

    monkeypatch.setattr(
        LoaderReader,
        "frame_note",
        property(lambda self: "averaged frame range unknown"),
    )
    assert run([stack, "-o", str(tmp_path / "q.h5"), *BINS]) == 0
    rec = read_partition_file(tmp_path / "q.h5")
    assert (
        rec.frame_note == "averaged frame range unknown"
        and "source_frames" not in rec.attrs
    )


def test_num_frames_zero_is_a_usage_error(stack, tmp_path):
    with pytest.raises(SystemExit) as e:
        run([stack, "-o", str(tmp_path / "q.h5"), "--num-frames", "0"])
    assert e.value.code == 2


def test_mask_output_alias_refused(tmp_path, raw):
    mask = tmp_path / "mask.h5"
    with h5py.File(mask, "w") as f:
        f["mask"] = np.ones((8, 8), np.uint8)
    before = mask.read_bytes()
    assert (
        run([str(raw), "--mask", str(mask), "-o", str(mask), "--overwrite", *BINS]) == 1
    )
    assert mask.read_bytes() == before


def test_metadata_sidecar_is_protected(tmp_path, capsys):
    bare = (
        tmp_path / "scan.h5"
    )  # image only: the reader must find scan_metadata.hdf beside it
    with h5py.File(bare, "w") as f:
        f["/entry/data/data"] = np.full((8, 8), 10.0)
    sidecar = Path(
        _write_raw_scan(tmp_path / "scan_metadata.hdf", np.zeros((8, 8)), distance=4.0)
    )
    before = sidecar.read_bytes()
    assert run([str(bare), "-o", str(sidecar), "--overwrite", *BINS]) == 1
    assert sidecar.read_bytes() == before and "input file" in capsys.readouterr().err


def test_sidecar_renamed_onto_the_output_is_protected(tmp_path, capsys, monkeypatch):
    bare = tmp_path / "scan.h5"
    with h5py.File(bare, "w") as f:
        f["/entry/data/data"] = np.full((8, 8), 10.0)
    sidecar = Path(
        _write_raw_scan(tmp_path / "scan_metadata.hdf", np.zeros((8, 8)), distance=4.0)
    )
    before = sidecar.read_bytes()
    output = tmp_path / "out.h5"
    compute = SimpleMaskKernel.compute_partition

    def compute_then_rename(self, *args, **kwargs):  # the rename races the save
        result = compute(self, *args, **kwargs)
        os.replace(sidecar, output)
        return result

    monkeypatch.setattr(SimpleMaskKernel, "compute_partition", compute_then_rename)
    assert run([str(bare), "-o", str(output), "--overwrite", *BINS]) == 1
    assert output.read_bytes() == before and "input file" in capsys.readouterr().err


def test_renamed_external_detector_file_is_protected(
    tmp_path, raw, capsys, monkeypatch
):
    frames = tmp_path / "frames.h5"
    with h5py.File(raw, "r+") as f, h5py.File(frames, "w") as data:
        data["data"] = f["/entry/data/data"][()]
        del f["/entry/data/data"]
        f["/entry/data/data"] = h5py.ExternalLink("frames.h5", "/data")
    before = frames.read_bytes()
    output = tmp_path / "out.h5"
    compute = SimpleMaskKernel.compute_partition

    def compute_then_rename(self, *args, **kwargs):  # the rename races the save
        result = compute(self, *args, **kwargs)
        os.replace(frames, output)
        return result

    monkeypatch.setattr(SimpleMaskKernel, "compute_partition", compute_then_rename)
    assert run([str(raw), "-o", str(output), "--overwrite", *BINS]) == 1
    assert output.read_bytes() == before and "input file" in capsys.readouterr().err


def test_nondefault_mask_key(tmp_path, raw):
    mask = tmp_path / "mask.h5"
    m = np.ones((8, 8), np.uint8)
    m[0, 0] = 0
    with h5py.File(mask, "w") as f:
        f["/exchange/mask"] = m
    assert (
        run(
            [
                str(raw),
                "--mask",
                str(mask),
                "--mask-key",
                "/exchange/mask",
                "-o",
                str(tmp_path / "q.h5"),
                *BINS,
            ]
        )
        == 0
    )
    assert read_partition_file(tmp_path / "q.h5").mask[0, 0] == 0


def test_unreadable_mask_names_the_cause(tmp_path, raw, capsys):
    mask = tmp_path / "mask.h5"
    with h5py.File(mask, "w") as f:
        f["/a"] = np.ones((8, 8), np.uint8)  # no dataset named by --mask-key
    assert run([str(raw), "--mask", str(mask), "-o", str(tmp_path / "q.h5")]) == 1
    err = capsys.readouterr().err
    assert str(mask) in err and "doesn't exist" in err
    assert "detector shape" not in err
    assert not (tmp_path / "q.h5").exists()


def test_placeholder_geometry_without_flags_fails(tmp_path, capsys):
    bare = tmp_path / "bare.h5"
    with h5py.File(bare, "w") as f:
        f["/entry/data/data"] = np.full((8, 8), 10.0)  # no metadata: placeholder
    assert run([str(bare), "-o", str(tmp_path / "q.h5")]) == 1
    assert "assumed" in capsys.readouterr().err and not (tmp_path / "q.h5").exists()


def test_flags_confirm_geometry(tmp_path):
    bare = tmp_path / "bare.h5"
    with h5py.File(bare, "w") as f:
        f["/entry/data/data"] = np.full((8, 8), 10.0)
    argv = [
        str(bare),
        "-o",
        str(tmp_path / "q.h5"),
        "--det-dist-mm",
        "4000",
        "--pix-dim-mm",
        "0.075",
        "--energy-kev",
        "10",
        *BINS,
    ]
    assert run(argv) == 0
    assert read_partition_file(tmp_path / "q.h5").geometry[
        "detector_distance_m"
    ] == pytest.approx(4.0)


def test_existing_output_needs_overwrite(tmp_path, raw):
    out = tmp_path / "q.h5"
    out.write_bytes(b"original")
    assert (
        run([str(raw), "-o", str(out), *BINS]) == 1 and out.read_bytes() == b"original"
    )
    assert run(
        [str(raw), "-o", str(out), "--overwrite", *BINS]
    ) == 0 and read_partition_file(out).static_num_pts == (4, 1)


def test_output_equal_to_raw_is_refused(tmp_path, raw):
    before = raw.read_bytes()
    assert (
        run([str(raw), "-o", str(raw), "--overwrite", *BINS]) == 1
        and raw.read_bytes() == before
    )


def test_non_nesting_bins_fail(tmp_path, raw, capsys):
    argv = [
        str(raw),
        "-o",
        str(tmp_path / "q.h5"),
        "--bcx",
        "4",
        "--bcy",
        "4",
        "--dq-num",
        "3",
        "--sq-num",
        "5",
        "--dp-num",
        "1",
        "--sp-num",
        "1",
    ]
    assert (
        run(argv) == 1
        and "sq_num=5 must be a multiple of dq_num=3; next valid value is 6"
        in capsys.readouterr().err
    )


def test_beamline_choices_follow_reader():
    p = argparse.ArgumentParser()
    sub = add_build_qmap_parser(p.add_subparsers(dest="cmd"))
    assert (
        tuple(next(a for a in sub._actions if a.dest == "beamline").choices)
        == SUPPORTED_BEAMLINES
    )


def test_help_smoke():
    import subprocess
    import sys

    r = subprocess.run(
        [sys.executable, "-m", "xpcsviewer.cli_main", "build-qmap", "--help"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows resolves '..' lexically, before a symlink is followed",
)
def test_symlink_dotdot_alias_of_the_raw_file_is_protected(tmp_path):
    (tmp_path / "a" / "sub").mkdir(parents=True)
    raw = Path(_write_raw_scan(tmp_path / "a" / "raw.h5", np.full((8, 8), 10.0)))
    symlink_or_skip((tmp_path / "alias"), tmp_path / "a" / "sub")
    via_alias = os.path.join(tmp_path, "alias", "..", "raw.h5")  # the OS opens a/raw.h5
    before = raw.read_bytes()
    # h5py.is_hdf5 rejects this spelling, so the geometry is a placeholder: confirm it.
    argv = [via_alias, "-o", str(raw), "--overwrite", *GEOMETRY, *BINS]
    assert run(argv) == 1
    assert raw.read_bytes() == before


def _link_to_detector(tmp_path):
    detector = tmp_path / "detector.h5"
    with h5py.File(detector, "w") as f:
        f["image"] = np.full((8, 8), 10.0)
    linking = Path(_write_raw_scan(tmp_path / "linking.h5", np.zeros((8, 8))))
    with h5py.File(linking, "a") as f:
        del f["/entry/data/data"]
        f["/entry/data/data"] = h5py.ExternalLink("detector.h5", "/image")
    return linking, detector


def test_external_link_backing_file_is_protected(tmp_path):
    linking, detector = _link_to_detector(tmp_path)
    before = detector.read_bytes()
    assert run([str(linking), "-o", str(detector), "--overwrite", *BINS]) == 1
    assert detector.read_bytes() == before


def test_unreadable_metadata_sidecar_is_still_protected(tmp_path):
    bare = tmp_path / "scan.h5"
    with h5py.File(bare, "w") as f:
        f["/entry/data/data"] = np.full((8, 8), 10.0)
    sidecar = tmp_path / "scan_metadata.hdf"
    sidecar.write_bytes(b"not an hdf5 file")  # inspected, then the placeholder is used
    assert run([str(bare), "-o", str(sidecar), "--overwrite", *GEOMETRY, *BINS]) == 1
    assert sidecar.read_bytes() == b"not an hdf5 file"


def test_raw_backed_save_records_the_source_file(tmp_path, raw):
    assert run([str(raw), "-o", str(tmp_path / "q.h5"), *BINS]) == 0
    assert read_partition_file(tmp_path / "q.h5").source_file == str(raw)


def test_help_needs_neither_pyqtgraph_nor_the_loader():
    code = (
        "import sys, runpy\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] == 'pyqtgraph':\n"
        "            raise ImportError('blocked ' + name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "sys.argv = ['xpcsviewer', sys.argv[1], '--help']\n"
        "try:\n"
        "    runpy.run_module('xpcsviewer.cli_main', run_name='__main__')\n"
        "except SystemExit as e:\n"
        "    sys.exit(e.code)\n"
    )
    for command in ("twotime", "build-qmap"):
        r = subprocess.run(
            [sys.executable, "-c", code, command], capture_output=True, text=True
        )
        assert r.returncode == 0, (command, r.stderr[-500:])


def test_registry_drives_get_reader_and_choices(tmp_path, raw, monkeypatch):
    from xpcsviewer.simplemask import reader as reader_pkg

    entry = reader_pkg.READERS["APS_8IDI"]
    monkeypatch.setitem(reader_pkg.READERS, "FAKE", entry)
    assert type(reader_pkg.get_reader("FAKE", str(raw))).__name__ == "APS8IDIReader"
    monkeypatch.delitem(reader_pkg.READERS, "APS_8IDI")
    with pytest.raises(ValueError, match="unsupported beamline"):
        reader_pkg.get_reader("APS_8IDI", str(raw))


def test_retargeted_external_link_is_protected(tmp_path, monkeypatch):
    from xpcsviewer.simplemask.reader.formats.hdf import HdfDataset

    linking, _ = _link_to_detector(tmp_path)
    retargeted = tmp_path / "retargeted.h5"
    with h5py.File(retargeted, "w") as f:
        f["image"] = np.full((8, 8), 30.0)
    original_init = HdfDataset.__init__

    def init_then_retarget(self, fname, *args, **kwargs):
        original_init(self, fname, *args, **kwargs)  # the inspection sees detector.h5
        with h5py.File(fname, "a") as f:
            del f["/entry/data/data"]
            f["/entry/data/data"] = h5py.ExternalLink("retargeted.h5", "/image")

    monkeypatch.setattr(HdfDataset, "__init__", init_then_retarget)
    before = retargeted.read_bytes()
    assert run([str(linking), "-o", str(retargeted), "--overwrite", *BINS]) == 1
    assert retargeted.read_bytes() == before


@pytest.mark.parametrize("shape", [(8, 8), (2, 8, 8)])
def test_virtual_dataset_sources_are_protected(tmp_path, shape):
    source = tmp_path / "pieces.h5"
    with h5py.File(source, "w") as f:
        f["image"] = np.full(shape, 10.0)
    vds = Path(_write_raw_scan(tmp_path / "vds.h5", np.zeros((8, 8))))
    with h5py.File(vds, "a") as f:
        del f["/entry/data/data"]
        layout = h5py.VirtualLayout(shape=shape, dtype="f8")
        layout[...] = h5py.VirtualSource("pieces.h5", "/image", shape=shape)
        f.create_virtual_dataset("/entry/data/data", layout)
    before = source.read_bytes()
    assert run([str(vds), "-o", str(source), "--overwrite", *BINS]) == 1
    assert source.read_bytes() == before


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows resolves '..' lexically, before a symlink is followed",
)
def test_raw_backed_save_keeps_an_absolute_alias_spelling(tmp_path):
    (tmp_path / "a" / "sub").mkdir(parents=True)
    _write_raw_scan(tmp_path / "a" / "raw.h5", np.full((8, 8), 10.0))
    symlink_or_skip((tmp_path / "alias"), tmp_path / "a" / "sub")
    via_alias = os.path.join(tmp_path, "alias", "..", "raw.h5")
    out = tmp_path / "q.h5"
    assert run([via_alias, "-o", str(out), *GEOMETRY, *BINS]) == 0
    assert read_partition_file(out).source_file == via_alias


def test_parser_choices_follow_the_supported_list(monkeypatch):
    from xpcsviewer.constants import beamlines

    monkeypatch.setattr(beamlines, "SUPPORTED_BEAMLINES", ("FAKE",))
    p = argparse.ArgumentParser()
    add_build_qmap_parser(p.add_subparsers(dest="cmd"))
    with pytest.raises(SystemExit):
        p.parse_args(["build-qmap", "x", "-o", "y", "--beamline", "APS_8IDI"])
    assert (
        p.parse_args(["build-qmap", "x", "-o", "y", "--beamline", "FAKE"]).beamline
        == "FAKE"
    )


def _assert_source_is_protected(tmp_path, scan, source):
    # HDF5 really reads the source (an unrelated destination succeeds) ...
    assert run([str(scan), "-o", str(tmp_path / "ok.h5"), *BINS]) == 0
    # ... so it must not be replaceable.
    before = source.read_bytes()
    assert run([str(scan), "-o", str(source), "--overwrite", *BINS]) == 1
    assert source.read_bytes() == before


def test_vds_prefix_environment_source_is_protected(tmp_path, monkeypatch):
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    source = _image_file(prefix / "pieces.h5")
    monkeypatch.setenv("HDF5_VDS_PREFIX", str(prefix))
    _assert_source_is_protected(
        tmp_path, _vds_scan(tmp_path / "vds.h5", "pieces.h5"), source
    )


def test_vds_cwd_fallback_source_is_protected(tmp_path, monkeypatch):
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    source = _image_file(elsewhere / "pieces.h5")
    monkeypatch.chdir(elsewhere)
    _assert_source_is_protected(
        tmp_path, _vds_scan(tmp_path / "vds.h5", "pieces.h5"), source
    )


def test_vds_missing_absolute_source_relocated_beside_the_file_is_protected(tmp_path):
    source = _image_file(tmp_path / "pieces.h5")
    scan = _vds_scan(tmp_path / "vds.h5", "/no/such/dir/pieces.h5")
    _assert_source_is_protected(tmp_path, scan, source)


def test_nested_vds_source_is_protected(tmp_path):
    leaf = _image_file(tmp_path / "leaf.h5")
    with h5py.File(tmp_path / "mid.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(8, 8), dtype="f8")
        layout[...] = h5py.VirtualSource("leaf.h5", "/image", shape=(8, 8))
        f.create_virtual_dataset("/image", layout)
    _assert_source_is_protected(
        tmp_path, _vds_scan(tmp_path / "vds.h5", "mid.h5"), leaf
    )


def test_external_storage_file_is_protected(tmp_path):
    external = tmp_path / "frames.bin"
    scan = Path(_write_raw_scan(tmp_path / "external.h5", np.zeros((8, 8))))
    with h5py.File(scan, "r+") as f:
        del f["/entry/data/data"]
        data = f["/entry/data"].create_dataset(
            "data",
            (8, 8),
            np.float32,
            external=[(str(external), 0, h5py.h5f.UNLIMITED)],
        )
        data[...] = np.full((8, 8), 10.0)
    _assert_source_is_protected(tmp_path, scan, external)


def test_linked_metadata_target_is_protected(tmp_path):
    calibration = tmp_path / "calibration.h5"
    with h5py.File(calibration, "w") as f:
        f["energy"] = 10.0
    scan = Path(_write_raw_scan(tmp_path / "scan.h5", np.full((8, 8), 10.0)))
    with h5py.File(scan, "r+") as f:
        del f[METADATA_KEYMAPS["energy"]]
        f[METADATA_KEYMAPS["energy"]] = h5py.ExternalLink("calibration.h5", "/energy")
    _assert_source_is_protected(tmp_path, scan, calibration)


def _mask_file(path, key="mask"):
    with h5py.File(path, "w") as f:
        f[key] = np.ones((8, 8), np.uint8)
    return path


def test_linked_mask_data_is_protected(tmp_path, raw):
    backing = _mask_file(tmp_path / "mask_data.h5")
    with h5py.File(tmp_path / "mask.h5", "w") as f:
        f["mask"] = h5py.ExternalLink("mask_data.h5", "/mask")
    mask = ["--mask", str(tmp_path / "mask.h5")]
    assert run([str(raw), "-o", str(tmp_path / "ok.h5"), *mask, *BINS]) == 0
    before = backing.read_bytes()
    assert run([str(raw), "-o", str(backing), "--overwrite", *mask, *BINS]) == 1
    assert backing.read_bytes() == before


def test_virtual_mask_refuses_overwrite_but_not_a_new_file(tmp_path, raw):
    _mask_file(tmp_path / "pieces.h5", key="image")
    with h5py.File(tmp_path / "mask.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(8, 8), dtype="u1")
        layout[...] = h5py.VirtualSource("pieces.h5", "/image", shape=(8, 8))
        f.create_virtual_dataset("/mask", layout)
    mask = ["--mask", str(tmp_path / "mask.h5")]
    existing = tmp_path / "existing.h5"
    existing.write_bytes(b"keep")
    assert run([str(raw), "-o", str(existing), "--overwrite", *mask, *BINS]) == 1
    assert existing.read_bytes() == b"keep"
    assert run([str(raw), "-o", str(tmp_path / "new.h5"), *mask, *BINS]) == 0


def _vds_shape_prefix_relocated(tmp_path, monkeypatch):
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    source = _image_file(prefix / "pieces.h5")
    monkeypatch.setenv("HDF5_VDS_PREFIX", str(prefix))
    return _vds_scan(tmp_path / "vds.h5", "/no/such/dir/pieces.h5"), source


def _vds_shape_cwd_relocated(tmp_path, monkeypatch):
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    source = _image_file(elsewhere / "pieces.h5")
    monkeypatch.chdir(elsewhere)
    return _vds_scan(tmp_path / "vds.h5", "/no/such/dir/pieces.h5"), source


def _vds_shape_same_file_mapping(tmp_path, monkeypatch):
    with h5py.File(tmp_path / "mid.h5", "w") as f:
        f["real"] = np.full((8, 8), 10.0)
        layout = h5py.VirtualLayout(shape=(8, 8), dtype="f8")
        layout[...] = h5py.VirtualSource(".", "/real", shape=(8, 8))
        f.create_virtual_dataset("/image", layout)
    return _vds_scan(tmp_path / "vds.h5", "mid.h5"), tmp_path / "mid.h5"


def _vds_shape_chain_past_the_cap(tmp_path, monkeypatch):
    depth = 11  # more links than the nesting cap
    _image_file(tmp_path / f"f{depth}.h5")
    for i in range(depth - 1, 0, -1):
        with h5py.File(tmp_path / f"f{i}.h5", "w") as f:
            layout = h5py.VirtualLayout(shape=(8, 8), dtype="f8")
            layout[...] = h5py.VirtualSource(f"f{i + 1}.h5", "/image", shape=(8, 8))
            f.create_virtual_dataset("/image", layout)
    return _vds_scan(tmp_path / "vds.h5", "f1.h5"), tmp_path / f"f{depth}.h5"


def _vds_shape_symlink_dotdot(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("Windows resolves '..' lexically, before a symlink is followed")
    (tmp_path / "sub").mkdir()
    symlink_or_skip((tmp_path / "alias"), tmp_path / "sub")
    source = _image_file(tmp_path / "pieces.h5")
    return _vds_scan(tmp_path / "vds.h5", "alias/../pieces.h5"), source


VDS_SHAPES = [
    _vds_shape_prefix_relocated,
    _vds_shape_cwd_relocated,
    _vds_shape_same_file_mapping,
    _vds_shape_chain_past_the_cap,
    _vds_shape_symlink_dotdot,
]


@pytest.mark.parametrize("shape", VDS_SHAPES, ids=lambda f: f.__name__[11:])
def test_overwrite_with_a_virtual_input_is_refused_but_a_new_file_saves(
    tmp_path, monkeypatch, shape, capsys
):
    scan, source = shape(tmp_path, monkeypatch)
    before = source.read_bytes()
    assert run([str(scan), "-o", str(source), "--overwrite", *BINS]) == 1
    err = capsys.readouterr().err
    assert f"{scan}: its source files cannot all be determined" in err
    assert "virtual datasets or unresolved links" in err
    assert source.read_bytes() == before
    assert run([str(scan), "-o", str(tmp_path / "new.h5"), *BINS]) == 0


def test_virtual_input_still_never_clobbers_without_overwrite(tmp_path):
    scan = _vds_scan(tmp_path / "vds.h5", "pieces.h5")
    _image_file(tmp_path / "pieces.h5")
    out = tmp_path / "q.h5"
    out.write_bytes(b"original")
    assert run([str(scan), "-o", str(out), *BINS]) == 1
    assert out.read_bytes() == b"original"


def test_plain_and_external_link_inputs_keep_working_with_overwrite(tmp_path, raw):
    linking, _ = _link_to_detector(tmp_path)
    for n, scan in enumerate((raw, linking)):
        out = tmp_path / f"q{n}.h5"
        assert run([str(scan), "-o", str(out), *BINS]) == 0
        assert run([str(scan), "-o", str(out), "--overwrite", *BINS]) == 0


def test_absent_fallback_candidate_does_not_block_a_new_output(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    _image_file(data / "leaf.h5")
    scan = _vds_scan(data / "vds.h5", "leaf.h5")
    calling = tmp_path / "calling"
    calling.mkdir()
    monkeypatch.chdir(calling)
    assert run([str(scan), "-o", str(calling / "leaf.h5"), *BINS]) == 0


def test_symlink_retargeted_after_the_read_still_protects_the_original(
    tmp_path, monkeypatch
):
    from xpcsviewer.simplemask import raw_file_worker

    first = Path(_write_raw_scan(tmp_path / "A.h5", np.full((8, 8), 10.0)))
    second = Path(_write_raw_scan(tmp_path / "B.h5", np.full((8, 8), 20.0)))
    link = tmp_path / "link.h5"
    symlink_or_skip(link, first)
    real_load = raw_file_worker.load_raw_average

    def load_then_retarget(*args, **kwargs):
        load = real_load(*args, **kwargs)
        link.unlink()
        symlink_or_skip(link, second)  # the link no longer leads to A
        return load

    monkeypatch.setattr(raw_file_worker, "load_raw_average", load_then_retarget)
    before = first.read_bytes()
    assert run([str(link), "-o", str(first), "--overwrite", *BINS]) == 1
    assert first.read_bytes() == before


@pytest.mark.parametrize(
    "error,shown",
    [(AssertionError(), "AssertionError"), (KeyError("x"), "KeyError: 'x'")],
)
def test_unexpected_error_names_its_type(
    tmp_path, raw, monkeypatch, capsys, error, shown
):
    from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

    def fail(self, *args, **kwargs):
        raise error

    monkeypatch.setattr(SimpleMaskKernel, "compute_partition", fail)
    assert run([str(raw), "-o", str(tmp_path / "q.h5"), *BINS]) == 1
    assert f"build-qmap: {shown}" in capsys.readouterr().err


def test_interrupt_exits_130():
    code = (
        "import sys\n"
        "import xpcsviewer.cli.build_qmap as m\n"
        "def interrupted(args):\n"
        "    raise KeyboardInterrupt\n"
        "m.run_build_qmap = interrupted\n"
        "sys.argv = ['xpcsviewer', 'build-qmap', 'x.h5', '-o', 'y.h5']\n"
        "from xpcsviewer import cli_main\n"
        "cli_main.main()\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 130, r.stderr[-500:]
    assert "build-qmap: interrupted" in r.stderr


@pytest.mark.parametrize(
    "flags",
    [
        ["--energy-kev", "-1"],
        ["--energy-kev", "nan"],
        ["--det-dist-mm", "0"],
        ["--pix-dim-mm", "inf"],
        ["--bcx", "nan"],
    ],
)
def test_invalid_geometry_flags_fail_and_write_nothing(tmp_path, raw, flags, capsys):
    assert run([str(raw), "-o", str(tmp_path / "q.h5"), *GEOMETRY, *BINS, *flags]) == 1
    assert not (tmp_path / "q.h5").exists()
    assert flags[0].lstrip("-").split("-")[0] in capsys.readouterr().err


def _stderr_line(text):
    """The ``build-qmap:`` failure as printed: from its prefix to the line end."""
    assert text.count("build-qmap:") == 1, text
    return text[text.index("build-qmap:") :].split("\n")[0]


def test_failure_is_one_stderr_line_even_when_the_path_has_line_breaks(
    tmp_path, capsys
):
    name = str(tmp_path / "one\ntwo\rthree.h5")  # a name that does not exist
    assert run([name, "-o", str(tmp_path / "q.h5"), *BINS]) == 1
    line = _stderr_line(capsys.readouterr().err)
    assert "one\\ntwo\\rthree.h5" in line and "\r" not in line


def test_an_aliased_input_with_a_newline_in_its_name_is_one_line(tmp_path, capsys):
    scan = tmp_path / "scan.h5"
    _write_raw_scan(scan, np.full((8, 8), 10.0))
    odd = tmp_path / "one\ntwo.h5"
    try:
        os.link(scan, odd)
    except OSError:
        pytest.skip("hard links or such names are not available here")
    assert run([str(odd), "-o", str(scan), "--overwrite", *BINS]) == 1
    line = _stderr_line(capsys.readouterr().err)
    assert "input file" in line and "one\\ntwo.h5" in line


def test_dispatcher_prints_the_failure_as_one_line(tmp_path):
    scan = tmp_path / "scan.h5"
    _write_raw_scan(scan, np.full((8, 8), 10.0))
    odd = tmp_path / "one\ntwo.h5"
    try:
        os.link(scan, odd)
    except OSError:
        pytest.skip("hard links or such names are not available here")
    code = (
        "import sys\n"
        f"sys.argv = ['xpcsviewer', 'build-qmap', {str(odd)!r}, '-o', {str(scan)!r},"
        " '--overwrite', '--bcx', '4', '--bcy', '4']\n"
        "from xpcsviewer import cli_main\n"
        "cli_main.main()\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 1, r.stderr[-500:]
    assert "one\\ntwo.h5" in _stderr_line(r.stderr)


def test_diagnostics_name_the_raw_file(tmp_path, raw, capsys):
    bins = ["--dq-num", "3", "--sq-num", "5", "--dp-num", "1", "--sp-num", "1"]
    assert (
        run([str(raw), "-o", str(tmp_path / "q.h5"), "--bcx", "4", "--bcy", "4", *bins])
        == 1
    )
    line = _stderr_line(capsys.readouterr().err)
    assert str(raw) in line and "next valid value is 6" in line


def test_assumed_geometry_diagnostic_names_the_raw_file(tmp_path, capsys):
    bare = tmp_path / "bare.h5"
    with h5py.File(bare, "w") as f:
        f["/entry/data/data"] = np.full((8, 8), 10.0)
    assert run([str(bare), "-o", str(tmp_path / "q.h5")]) == 1
    line = _stderr_line(capsys.readouterr().err)
    assert str(bare) in line and "assumed geometry" in line


def test_invalid_geometry_diagnostic_names_the_raw_file(tmp_path, raw, capsys):
    assert run([str(raw), "-o", str(tmp_path / "q.h5"), "--energy-kev", "-1"]) == 1
    assert str(raw) in _stderr_line(capsys.readouterr().err)


def test_a_validation_failure_at_the_save_names_the_output(
    tmp_path, raw, capsys, monkeypatch
):
    from xpcsviewer.simplemask import partition_file
    from xpcsviewer.simplemask.utils import PartitionValidationError

    def refuse(record):
        raise PartitionValidationError("energy_kev: must be finite and positive")

    monkeypatch.setattr(partition_file, "validate_partition", refuse)
    out = tmp_path / "q.h5"
    assert run([str(raw), "-o", str(out), *GEOMETRY, *BINS]) == 1
    line = _stderr_line(capsys.readouterr().err)
    assert str(out) in line and "energy_kev" in line


def test_a_negative_bin_count_names_the_raw_file(tmp_path, raw, capsys):
    argv = [str(raw), "-o", str(tmp_path / "q.h5"), *BINS]
    argv[argv.index("--dq-num") + 1] = "-4"
    assert run(argv) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"build-qmap: {raw}: ")
    assert "must be at least 1" in err and "ValueError" not in err
    assert not (tmp_path / "q.h5").exists()


def test_a_mask_with_unlisted_inputs_names_the_mask_file(tmp_path, raw, capsys):
    _image_file(tmp_path / "pieces.h5")
    with h5py.File(tmp_path / "mask.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(8, 8), dtype="u1")
        layout[...] = h5py.VirtualSource("pieces.h5", "/image", shape=(8, 8))
        f.create_virtual_dataset("/mask", layout)
    existing = tmp_path / "q.h5"
    existing.write_bytes(b"original")
    argv = [
        str(raw),
        "-o",
        str(existing),
        "--overwrite",
        "--mask",
        str(tmp_path / "mask.h5"),
        *BINS,
    ]
    assert run(argv) == 1
    assert f"{tmp_path / 'mask.h5'}: its source files" in capsys.readouterr().err
    assert existing.read_bytes() == b"original"


def test_a_symlinked_wrappers_alias_side_hop_is_protected(tmp_path):
    real, alias = tmp_path / "real", tmp_path / "alias"
    real.mkdir()
    alias.mkdir()
    for where, value in ((real, 10.0), (alias, 20.0)):
        with h5py.File(where / "pix.h5", "w") as f:
            f["image"] = np.full((8, 8), value)
        with h5py.File(where / "hop.h5", "w") as f:  # an intermediate, not the pixels
            f["image"] = h5py.ExternalLink("pix.h5", "/image")
    with h5py.File(real / "wrapper.h5", "w") as f:
        f["x"] = h5py.ExternalLink("hop.h5", "/image")
    symlink_or_skip(alias / "wrapper.h5", real / "wrapper.h5")
    scan = Path(_write_raw_scan(alias / "scan.h5", np.zeros((8, 8))))
    with h5py.File(scan, "a") as f:
        del f["/entry/data/data"]
        f["/entry/data/data"] = h5py.ExternalLink("wrapper.h5", "/x")
    hop = alias / "hop.h5"
    before = hop.read_bytes()
    assert run([str(scan), "-o", str(hop), "--overwrite", *BINS]) == 1
    assert hop.read_bytes() == before


def test_a_literal_dotdot_group_does_not_hide_a_hop(tmp_path):
    mid, end = tmp_path / "literal-mid.h5", tmp_path / "end.h5"
    with h5py.File(end, "w") as f:
        f["image"] = np.full((8, 8), 10.0)
    with h5py.File(mid, "w") as f:
        f["image"] = h5py.ExternalLink("end.h5", "/image")
    scan = Path(_write_raw_scan(tmp_path / "scan.h5", np.zeros((8, 8))))
    with h5py.File(scan, "a") as f:
        del f["/entry/data/data"]
        f.create_group("entry/data/x/..")
        f["entry/data/x/../data"] = h5py.ExternalLink("literal-mid.h5", "/image")
        f["/entry/data/data"] = h5py.SoftLink("/entry/data/x/../data")
    before = mid.read_bytes()
    assert run([str(scan), "-o", str(mid), "--overwrite", *BINS]) == 1
    assert mid.read_bytes() == before
    assert run([str(scan), "-o", str(tmp_path / "new.h5"), *BINS]) == 0


def _bins(dq, sq, dp, sp):
    return [
        "--bcx",
        "4",
        "--bcy",
        "4",
        "--dq-num",
        str(dq),
        "--sq-num",
        str(sq),
        "--dp-num",
        str(dp),
        "--sp-num",
        str(sp),
    ]


@pytest.fixture
def raw9(tmp_path):
    return _write_raw_scan(tmp_path / "scan9.h5", np.ones((9, 9)))


def test_log_style_flag(tmp_path, raw9):
    out = tmp_path / "q.h5"
    assert (
        run(
            [
                raw9,
                "-o",
                str(out),
                "--mode",
                "q-phi",
                "--style",
                "logarithmic",
                *_bins(2, 4, 1, 1),
            ]
        )
        == 0
    )
    rec = read_partition_file(out)
    opts = json.loads(rec.attrs["partition_options"])
    assert (
        opts["style"] == "logarithmic" and opts["excluded_pixels"]["nonpositive"] == 1
    )  # q == 0 at the beam centre
    assert (
        rec.dynamic_num_pts == (2, 1)
        and rec.static_num_pts == (4, 1)
        and not rec.mask[4, 4]
    )


def test_x_y_mode_flag(tmp_path, raw9):
    out = tmp_path / "q.h5"
    assert run([raw9, "-o", str(out), "--mode", "x-y", *_bins(3, 9, 3, 9)]) == 0
    rec = read_partition_file(out)
    assert rec.map_names == ("x", "y") and rec.map_units == ("pixel", "pixel")
    assert rec.dynamic_num_pts == (3, 3) and rec.static_num_pts == (9, 9)


def test_general_axes_flag(tmp_path, raw9):
    out = tmp_path / "q.h5"
    assert (
        run(
            [
                raw9,
                "-o",
                str(out),
                "--mode",
                "general",
                "--axes",
                "TTH,q",
                *_bins(2, 4, 1, 1),
            ]
        )
        == 0
    )
    rec = read_partition_file(out)
    assert (
        rec.map_names == ("TTH", "q")
        and rec.dynamic_num_pts == (2, 1)
        and rec.static_num_pts == (4, 1)
    )


def test_ellipse_mode_flag(tmp_path, raw9):
    out = tmp_path / "q.h5"
    assert run([raw9, "-o", str(out), "--mode", "ellipse", *_bins(2, 4, 2, 4)]) == 0
    rec = read_partition_file(out)
    assert rec.map_names == ("eq", "ephi") and rec.map_units == ("1", "deg")
    assert rec.dynamic_num_pts == (2, 2) and rec.static_num_pts == (4, 4)
    assert set(json.loads(rec.attrs["partition_options"])["ellipse"]) == {
        "x0",
        "y0",
        "angle_deg",
        "major",
        "minor",
        "pixels",
    }


def test_offset_and_fold_flags_reach_the_options(tmp_path, raw9):
    out = tmp_path / "q.h5"
    assert (
        run(
            [
                raw9,
                "-o",
                str(out),
                "--phi-offset",
                "45",
                "--symmetry-fold",
                "4",
                *_bins(2, 4, 4, 8),
            ]
        )
        == 0
    )
    opts = json.loads(read_partition_file(out).attrs["partition_options"])
    assert opts["phi_offset"] == 45.0 and opts["symmetry_fold"] == 4


def test_axes_syntax_is_checked_before_the_raw_file(tmp_path, capsys):
    assert (
        run(
            [
                str(tmp_path / "missing.h5"),
                "-o",
                str(tmp_path / "q.h5"),
                "--mode",
                "general",
            ]
        )
        == 2
    )
    assert "--axes" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--mode", "general"],
        ["--mode", "q-phi", "--axes", "q,x"],
        ["--mode", "general", "--axes", "q"],
        ["--mode", "general", "--axes", "q,"],
    ],
)
def test_axes_usage_errors_exit_2(tmp_path, raw9, capsys, argv):
    out = tmp_path / "q.h5"
    assert run([raw9, "-o", str(out), *argv, *_bins(2, 4, 1, 1)]) == 2
    assert "--axes" in capsys.readouterr().err and not out.exists()


def test_non_multiple_is_not_rounded(tmp_path, raw9, capsys):
    out = tmp_path / "q.h5"
    assert run([raw9, "-o", str(out), *_bins(10, 15, 1, 1)]) == 1
    assert "next valid value is 20" in capsys.readouterr().err and not out.exists()


def test_offset_without_angular_axis_is_refused(tmp_path, raw9, capsys):
    out = tmp_path / "q.h5"
    assert (
        run(
            [
                raw9,
                "-o",
                str(out),
                "--mode",
                "x-y",
                "--phi-offset",
                "30",
                *_bins(3, 9, 3, 9),
            ]
        )
        == 1
    )
    assert "no angular axis" in capsys.readouterr().err and not out.exists()


def test_general_mode_may_not_name_the_ellipse_axes(tmp_path, raw9, capsys):
    out = tmp_path / "q.h5"
    assert (
        run(
            [
                raw9,
                "-o",
                str(out),
                "--mode",
                "general",
                "--axes",
                "eq,ephi",
                *_bins(2, 4, 1, 1),
            ]
        )
        == 2
    )
    assert "--mode ellipse" in capsys.readouterr().err and not out.exists()


def test_unrecognised_argument_is_a_usage_error(tmp_path, raw9):
    with pytest.raises(SystemExit) as exc:  # argparse rejects it: per-group is GUI-only
        run([raw9, "-o", str(tmp_path / "q.h5"), "--per-group", *_bins(2, 4, 1, 1)])
    assert exc.value.code == 2


def test_excluded_pixels_are_reported_on_stderr(tmp_path, raw9, capsys):
    out = tmp_path / "q.h5"
    args = [raw9, "-o", str(out), "--mode", "general", "--axes", "qx,qy"]
    assert run([*args, "--style", "logarithmic", *_bins(2, 4, 1, 1)]) == 0
    opts = json.loads(read_partition_file(out).attrs["partition_options"])
    count = opts["excluded_pixels"]["nonpositive"]
    assert count > 1
    assert (
        capsys.readouterr().err == f"build-qmap: {count} pixels with qx <= 0 excluded\n"
    )


def test_nothing_is_reported_when_no_pixel_is_excluded(tmp_path, raw9, capsys):
    assert run([raw9, "-o", str(tmp_path / "q.h5"), *_bins(2, 4, 1, 1)]) == 0
    assert capsys.readouterr().err == ""


def test_unknown_general_axis_exits_1(tmp_path, raw, capsys):
    out = tmp_path / "q.h5"
    argv = [str(raw), "-o", str(out), *BINS, "--mode", "general", "--axes", "q,nope"]
    assert run(argv) == 1
    err = capsys.readouterr().err
    # the dedicated handler's "<file>: <reason>" form, not the outer handler's type name
    assert f"build-qmap: {raw}: " in err and "nope" in err and not out.exists()


def test_an_unexpected_value_error_names_its_type(tmp_path, raw, capsys, monkeypatch):
    def boom(self, *args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(SimpleMaskKernel, "compute_partition", boom)
    assert run([str(raw), "-o", str(tmp_path / "q.h5"), *BINS]) == 1
    assert "ValueError: boom" in capsys.readouterr().err


# ----------------------------------------------------------------------------
# --report (combine-report project, Task 3)
# ----------------------------------------------------------------------------


def wrap_load(monkeypatch, **override):
    """Wrap the real ``load_raw_average``, overriding only the named fields."""
    from xpcsviewer.simplemask import raw_file_worker

    real = raw_file_worker.load_raw_average

    def wrapped(*args, **kwargs):
        return real(*args, **kwargs) | override

    monkeypatch.setattr(raw_file_worker, "load_raw_average", wrapped)


def spy_render(monkeypatch):
    """Record ``(record, output, kwargs)`` of every call and render for real."""
    seen = []
    real = render_partition_report

    def spy(record, output, **kw):
        seen.append((record, output, kw))
        return real(record, output, **kw)

    monkeypatch.setattr(build_qmap, "render_partition_report", spy, raising=False)
    return seen


def test_build_qmap_report_flag(tmp_path, raw):
    rep = tmp_path / "r.pdf"
    assert (
        run([str(raw), "-o", str(tmp_path / "q.h5"), "--report", str(rep), *BINS]) == 0
    )
    assert read_partition_file(tmp_path / "q.h5").static_num_pts == (4, 1)
    assert rep.read_bytes()[:4] == b"%PDF"


def test_build_qmap_report_is_rendered_from_the_written_file(
    tmp_path, stack, monkeypatch
):
    seen = []
    real = render_partition_report
    monkeypatch.setattr(
        build_qmap,
        "render_partition_report",
        lambda rec, out, **kw: seen.append((rec, kw)) or real(rec, out, **kw),
        raising=False,
    )
    argv = [
        str(stack),
        "-o",
        str(tmp_path / "q.h5"),
        "--report",
        str(tmp_path / "r.png"),
    ]
    assert run([*argv, *BINS]) == 0
    rec, kw = seen[0]
    # what is on disk
    assert json.loads(rec.attrs["source_frames"]) == {
        "begin": 0,
        "end": 1200,
        "total": 1200,
    }
    # the in-memory record has no digest attr; the writer sets it
    assert (
        partition_digest(rec)
        == read_partition_file(tmp_path / "q.h5").attrs["content_sha256"]
    )
    assert kw["image_note"] == f"{stack}, frames [0, 1200) of 1200"
    # the saved partition is an input of the renderer
    assert kw["input_paths"] == [str(stack), str(tmp_path / "q.h5")]
    assert kw["replace"] is False


def test_build_qmap_report_does_not_call_a_two_d_source_an_unknown_average(
    tmp_path, raw, monkeypatch
):
    seen = []
    real = render_partition_report
    monkeypatch.setattr(
        build_qmap,
        "render_partition_report",
        lambda rec, out, **kw: seen.append(kw) or real(rec, out, **kw),
        raising=False,
    )
    argv = [str(raw), "-o", str(tmp_path / "q.h5"), "--report", str(tmp_path / "r.png")]
    assert run([*argv, *BINS]) == 0
    # 01's raw fixture is one 2-D image: frame_range None, frame_note ""
    assert seen[0]["image_note"] == f"{raw}, single image"
    # nothing stored, so a later report of the file never says "single image"
    assert read_partition_file(tmp_path / "q.h5").frame_note == ""


def test_build_qmap_report_prints_the_reader_note_for_an_unknown_range(
    tmp_path, stack, monkeypatch
):
    from xpcsviewer.simplemask.reader.base_reader import LoaderReader

    # as 01's test_reader_note_marks_an_unknown_range
    monkeypatch.setattr(
        LoaderReader,
        "frame_note",
        property(lambda self: "averaged frame range unknown"),
    )
    seen = []
    real = render_partition_report
    monkeypatch.setattr(
        build_qmap,
        "render_partition_report",
        lambda rec, out, **kw: seen.append(kw) or real(rec, out, **kw),
        raising=False,
    )
    argv = [
        str(stack),
        "-o",
        str(tmp_path / "q.h5"),
        "--report",
        str(tmp_path / "r.png"),
    ]
    assert run([*argv, *BINS]) == 0
    assert seen[0]["image_note"] == f"{stack}, averaged frame range unknown"
    # 01 stored it, so the saved file reports it later
    assert (
        read_partition_file(tmp_path / "q.h5").frame_note
        == "averaged frame range unknown"
    )


@pytest.mark.parametrize(
    "target,message",
    [("output", "already written"), ("raw", "input file"), ("sidecar", "input file")],
)
def test_build_qmap_report_aliases_refused_before_any_write(
    tmp_path, capsys, target, message
):
    """Each collision type has its own diagnostic; the input cases go through the
    real loader via a `.pdf` symlink."""
    bare = tmp_path / "scan.h5"
    with h5py.File(bare, "w") as f:
        f["/entry/data/data"] = np.full((8, 8), 10.0)
    sidecar = Path(
        _write_raw_scan(tmp_path / "scan_metadata.hdf", np.zeros((8, 8)), distance=4.0)
    )
    out = tmp_path / "q.pdf"
    rep = out if target == "output" else tmp_path / "r.pdf"
    if rep != out:
        rep.symlink_to({"raw": bare, "sidecar": sidecar}[target])
    before = {f: f.read_bytes() for f in (bare, sidecar)}
    assert (
        run([str(bare), "-o", str(out), "--report", str(rep), "--overwrite", *BINS])
        == 1
    )
    assert not out.exists()
    assert all(f.read_bytes() == b for f, b in before.items())
    assert message in capsys.readouterr().err


def test_build_qmap_bad_report_suffix_writes_nothing(tmp_path, raw):
    argv = [str(raw), "-o", str(tmp_path / "q.h5"), "--report", str(tmp_path / "r.svg")]
    assert run([*argv, *BINS]) == 1
    assert not (tmp_path / "q.h5").exists()


def test_build_qmap_report_suffix_is_checked_before_the_raw_file_is_read(
    tmp_path, raw, monkeypatch
):
    from xpcsviewer.simplemask import raw_file_worker

    loads = []
    real = raw_file_worker.load_raw_average

    def loader(*a, **kw):
        loads.append(a)
        return real(*a, **kw)

    monkeypatch.setattr(raw_file_worker, "load_raw_average", loader)
    argv = [str(raw), "-o", str(tmp_path / "q.h5"), "--report", "r.svg"]
    assert run([*argv, *BINS]) == 1
    assert loads == [] and not (tmp_path / "q.h5").exists()


def test_build_qmap_bare_pdf_name_leaves_no_partition_and_upper_case_succeeds(
    tmp_path, raw
):
    out = tmp_path / "q.h5"
    assert (
        run([str(raw), "-o", str(out), "--report", str(tmp_path / ".pdf"), *BINS]) == 1
    )
    assert not out.exists()
    assert (
        run([str(raw), "-o", str(out), "--report", str(tmp_path / "R.PDF"), *BINS]) == 0
    )
    assert (tmp_path / "R.PDF").read_bytes()[:4] == b"%PDF"


def test_build_qmap_report_without_overwrite_keeps_existing_outputs(tmp_path, raw):
    out, rep = tmp_path / "q.h5", tmp_path / "r.pdf"
    out.write_bytes(b"old")
    rep.write_bytes(b"old")
    assert run([str(raw), "-o", str(out), "--report", str(rep), *BINS]) == 1
    assert out.read_bytes() == b"old" and rep.read_bytes() == b"old"
    assert (
        run([str(raw), "-o", str(out), "--report", str(rep), "--overwrite", *BINS]) == 0
    )
    assert read_partition_file(out).static_num_pts == (4, 1)
    assert rep.read_bytes()[:4] == b"%PDF"


def test_build_qmap_existing_report_is_refused_before_the_partition_is_written(
    tmp_path, raw, capsys
):
    out, rep = tmp_path / "q.h5", tmp_path / "r.pdf"
    rep.write_bytes(b"old")
    # preflight: nothing is written
    assert run([str(raw), "-o", str(out), "--report", str(rep), *BINS]) == 1
    assert not out.exists() and rep.read_bytes() == b"old"
    assert "--overwrite" in capsys.readouterr().err


def test_build_qmap_dangling_report_link_is_refused_before_any_write(
    tmp_path, raw, capsys
):
    out, rep = tmp_path / "q.h5", tmp_path / "r.pdf"
    rep.symlink_to(tmp_path / "missing.pdf")
    assert run([str(raw), "-o", str(out), "--report", str(rep), *BINS]) == 1
    assert not out.exists() and not (tmp_path / "missing.pdf").exists()
    assert "--overwrite" in capsys.readouterr().err


def test_build_qmap_dangling_output_link_is_refused_before_any_write(
    tmp_path, raw, capsys
):
    out, rep = tmp_path / "q.h5", tmp_path / "r.pdf"
    out.symlink_to(tmp_path / "missing.h5")
    assert run([str(raw), "-o", str(out), "--report", str(rep), *BINS]) == 1
    assert not (tmp_path / "missing.h5").exists() and not rep.exists()
    assert "--overwrite" in capsys.readouterr().err


def test_build_qmap_report_retargeted_at_the_saved_partition_is_refused(
    tmp_path, raw, monkeypatch, capsys
):
    out, rep = tmp_path / "q.h5", tmp_path / "r.pdf"
    real = render_partition_report

    def retarget_then_render(record, output, **kw):
        # the report name is not an alias at preflight; after the save it resolves
        # to the partition
        Path(output).symlink_to(out)
        return real(record, output, **kw)

    monkeypatch.setattr(
        build_qmap, "render_partition_report", retarget_then_render, raising=False
    )
    assert (
        run([str(raw), "-o", str(out), "--report", str(rep), "--overwrite", *BINS]) == 1
    )
    assert read_partition_file(out).static_num_pts == (4, 1)
    assert out.read_bytes()[:4] != b"%PDF"  # the partition was not replaced by the PDF
    err = capsys.readouterr().err
    assert "partition saved to" in err and "input file" in err


def test_build_qmap_report_appearing_after_the_preflight_survives(
    tmp_path, raw, monkeypatch, capsys
):
    out, rep = tmp_path / "q.h5", tmp_path / "r.pdf"
    real_savefig = matplotlib.figure.Figure.savefig

    def appear_then_save(self, target, *a, **kw):
        # the file appears while the report is staged, after the entry check
        rep.write_bytes(b"theirs")
        return real_savefig(self, target, *a, **kw)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", appear_then_save)
    assert run([str(raw), "-o", str(out), "--report", str(rep), *BINS]) == 1
    # report failure after a successful publish: the partition stays
    assert rep.read_bytes() == b"theirs"
    assert read_partition_file(out).static_num_pts == (4, 1)
    assert "partition saved to" in capsys.readouterr().err


def test_build_qmap_report_failure_keeps_partition(tmp_path, raw, monkeypatch, capsys):
    monkeypatch.setattr(
        build_qmap,
        "render_partition_report",
        Mock(side_effect=OSError("disk full")),
        raising=False,
    )
    argv = [str(raw), "-o", str(tmp_path / "q.h5"), "--report", str(tmp_path / "r.pdf")]
    assert run([*argv, *BINS]) == 1
    assert read_partition_file(tmp_path / "q.h5").static_num_pts == (4, 1)
    err = capsys.readouterr().err
    assert "partition saved to" in err and "disk full" in err
    assert not (tmp_path / "r.pdf").exists()


def test_build_qmap_report_with_incomplete_raw_inputs_needs_a_new_name(
    tmp_path, raw, monkeypatch, capsys
):
    wrap_load(monkeypatch, inputs_complete=False)
    out, rep = tmp_path / "q.h5", tmp_path / "r.pdf"
    rep.write_bytes(b"old")
    assert (
        run([str(raw), "-o", str(out), "--report", str(rep), "--overwrite", *BINS]) == 1
    )
    assert "cannot all be determined" in capsys.readouterr().err
    assert rep.read_bytes() == b"old" and not out.exists()
    argv = [str(raw), "-o", str(out), "--report", str(tmp_path / "new.pdf"), *BINS]
    assert run(argv) == 0
    assert (tmp_path / "new.pdf").read_bytes()[:4] == b"%PDF"


def test_build_qmap_report_identities_are_load_kernel_then_output(
    tmp_path, raw, monkeypatch
):
    wrap_load(monkeypatch, input_ids=((1, 2),))
    seen = spy_render(monkeypatch)
    kernels = []
    real_save = SimpleMaskKernel.save_partition

    def save(self, *args, **kwargs):
        kernels.append((self, kwargs))
        return real_save(self, *args, **kwargs)

    monkeypatch.setattr(SimpleMaskKernel, "save_partition", save)
    out = tmp_path / "q.h5"
    assert (
        run([str(raw), "-o", str(out), "--report", str(tmp_path / "r.pdf"), *BINS]) == 0
    )
    kernel, save_kwargs = kernels[0]
    assert seen[0][2]["input_identities"] == [
        (1, 2),
        *kernel.input_identities(),
        *file_ids([out]),
    ]
    # the partition save keeps the raw load's identities and nothing else
    assert tuple(save_kwargs["input_identities"]) == ((1, 2),)


def test_build_qmap_report_protected_paths_are_unique_and_include_the_output(
    tmp_path, raw, monkeypatch
):
    seen = spy_render(monkeypatch)
    out = tmp_path / "q.h5"
    assert (
        run([str(raw), "-o", str(out), "--report", str(tmp_path / "r.pdf"), *BINS]) == 0
    )
    paths = seen[0][2]["input_paths"]
    assert len(paths) == len(set(paths)) and str(out) in paths and str(raw) in paths


def test_build_qmap_report_renamed_sidecar_onto_the_output_is_protected(
    tmp_path, capsys, monkeypatch
):
    bare = tmp_path / "scan.h5"
    with h5py.File(bare, "w") as f:
        f["/entry/data/data"] = np.full((8, 8), 10.0)
    sidecar = Path(
        _write_raw_scan(tmp_path / "scan_metadata.hdf", np.zeros((8, 8)), distance=4.0)
    )
    before = sidecar.read_bytes()
    output = tmp_path / "out.h5"
    compute = SimpleMaskKernel.compute_partition

    def compute_then_rename(self, *args, **kwargs):  # the rename races the save
        result = compute(self, *args, **kwargs)
        os.replace(sidecar, output)
        return result

    monkeypatch.setattr(SimpleMaskKernel, "compute_partition", compute_then_rename)
    argv = [
        str(bare),
        "-o",
        str(output),
        "--report",
        str(tmp_path / "r.pdf"),
        "--overwrite",
    ]
    assert run([*argv, *BINS]) == 1
    assert output.read_bytes() == before and not (tmp_path / "r.pdf").exists()
    assert "input file" in capsys.readouterr().err


def test_build_qmap_report_after_the_output_is_renamed_onto_the_report_is_refused(
    tmp_path, raw, monkeypatch, capsys
):
    out, rep = tmp_path / "q.h5", tmp_path / "r.pdf"
    real = render_partition_report
    moved = []

    def rename_then_render(record, output, **kw):
        moved.append(out.read_bytes())
        os.replace(out, rep)  # the just-saved partition now sits on the report name
        return real(record, output, **kw)

    monkeypatch.setattr(
        build_qmap, "render_partition_report", rename_then_render, raising=False
    )
    assert (
        run([str(raw), "-o", str(out), "--report", str(rep), "--overwrite", *BINS]) == 1
    )
    assert rep.read_bytes() == moved[0] and moved[0][:4] != b"%PDF"
    assert "partition saved to" in capsys.readouterr().err


def test_build_qmap_report_name_that_is_a_mask_backing_file_is_protected(tmp_path, raw):
    backing = _mask_file(tmp_path / "r.pdf")  # HDF5 content under a report name
    with h5py.File(tmp_path / "m.h5", "w") as f:
        f["mask"] = h5py.ExternalLink("r.pdf", "/mask")
    before = backing.read_bytes()
    mask_before = (tmp_path / "m.h5").read_bytes()
    out = tmp_path / "q.h5"
    argv = [str(raw), "-o", str(out), "--mask", str(tmp_path / "m.h5")]
    assert run([*argv, "--report", str(backing), "--overwrite", *BINS]) == 1
    assert backing.read_bytes() == before
    assert (tmp_path / "m.h5").read_bytes() == mask_before
    assert not out.exists()


_LEXICAL_DOTDOT = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Win32 collapses 'alias/..' lexically before the file system sees it, so "
    "no walk through the link happens",
)


@_LEXICAL_DOTDOT
def test_build_qmap_report_spelling_is_not_collapsed_through_a_symlink(
    tmp_path, raw, monkeypatch
):
    work = tmp_path / "work"
    work.mkdir()
    deep = tmp_path / "elsewhere" / "deep"
    deep.mkdir(parents=True)
    symlink_or_skip(work / "alias", deep)
    monkeypatch.chdir(work)
    seen = spy_render(monkeypatch)
    # alias/../q.pdf is elsewhere/q.pdf; abspath would fold it onto work/q.pdf
    assert run([str(raw), "-o", "alias/../q.pdf", "--report", "q.pdf", *BINS]) == 0
    assert (tmp_path / "elsewhere" / "q.pdf").exists() and (work / "q.pdf").exists()
    assert os.path.join(os.getcwd(), "alias/../q.pdf") in seen[0][2]["input_paths"]


def test_build_qmap_report_shows_the_written_digest_and_layout_version(
    tmp_path, raw, monkeypatch
):
    seen = spy_render(monkeypatch)
    texts: list[str] = []
    real_savefig = matplotlib.figure.Figure.savefig

    def capture(self, target, *a, **kw):
        texts.extend(t.get_text() for t in self.texts)
        return real_savefig(self, target, *a, **kw)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", capture)
    out = tmp_path / "q.h5"
    assert (
        run([str(raw), "-o", str(out), "--report", str(tmp_path / "r.pdf"), *BINS]) == 0
    )
    stored = read_partition_file(out).attrs["content_sha256"]
    shown = "\n".join(texts)
    assert f"content_sha256: {stored[:16]}" in shown
    assert "layout_version: 1" in shown
    assert seen[0][2]["title"] == "q.h5" and "q.h5" in shown


def test_build_qmap_report_name_that_is_a_mask_backing_file_is_protected_by_path(
    tmp_path, raw, monkeypatch
):
    """On a file system without inode numbers no identity covers the mask's backing
    file, so only ``kernel.mask_inputs`` (a path) can protect it."""
    monkeypatch.setattr(SimpleMaskKernel, "input_identities", lambda self: ())
    wrap_load(monkeypatch, input_ids=())
    backing = _mask_file(tmp_path / "r.pdf")  # HDF5 content under a report name
    with h5py.File(tmp_path / "m.h5", "w") as f:
        f["mask"] = h5py.ExternalLink("r.pdf", "/mask")
    before = backing.read_bytes()
    out = tmp_path / "q.h5"
    argv = [str(raw), "-o", str(out), "--mask", str(tmp_path / "m.h5")]
    assert run([*argv, "--report", str(backing), "--overwrite", *BINS]) == 1
    assert backing.read_bytes() == before and not out.exists()


def test_build_qmap_empty_report_name_is_refused_through_the_entry_point(tmp_path, raw):
    out = tmp_path / "q.h5"
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "xpcsviewer.cli_main",
            "build-qmap",
            str(raw),
            "-o",
            str(out),
            "--report",
            "",
            *BINS,
            *GEOMETRY,
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1, done.stderr
    assert "report file name must end in .pdf or .png" in done.stderr
    assert not out.exists()
    assert not list(tmp_path.glob("*.pdf")) and not list(tmp_path.glob("*.png"))


# ------------------------------------------------- review round 2


def test_build_qmap_empty_mask_name_is_refused_through_the_entry_point(tmp_path, raw):
    out = tmp_path / "q.h5"
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "xpcsviewer.cli_main",
            "build-qmap",
            str(raw),
            "-o",
            str(out),
            "--mask",
            "",
            *BINS,
            *GEOMETRY,
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1, done.stderr
    assert "could not load a mask" in done.stderr
    assert not out.exists()


# ------------------------------------------------- review round 3


@pytest.mark.parametrize("spelling", ["/", "/."])
@pytest.mark.parametrize("which", ["output", "report"])
def test_build_qmap_destination_spelled_as_a_directory_is_refused(
    tmp_path, raw, which, spelling
):
    from tests.unit.simplemask.conftest import symlink_or_skip

    name = {"output": "q.h5", "report": "r.pdf"}[which]
    link, target = tmp_path / name, tmp_path / f"{name}.target"
    symlink_or_skip(link, target)
    names = {"output": str(tmp_path / "q2.h5"), "report": str(tmp_path / "r2.pdf")}
    names[which] = f"{link}{spelling}"
    before = sorted(p.name for p in tmp_path.iterdir())
    argv = [str(raw), "-o", names["output"], "--report", names["report"], *BINS]
    assert run(argv) == 1
    assert not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == before


# ------------------------------------------------- review round 6


@pytest.mark.parametrize("which", ["output", "report"])
def test_build_qmap_destination_through_a_missing_parent_is_refused(
    tmp_path, raw, which
):
    from tests.unit.simplemask.conftest import symlink_or_skip

    name = {"output": "q.h5", "report": "r.pdf"}[which]
    link, target = tmp_path / name, tmp_path / f"{name}.target"
    symlink_or_skip(link, target)
    names = {"output": str(tmp_path / "q2.h5"), "report": str(tmp_path / "r2.pdf")}
    names[which] = f"{tmp_path}/missing/../{name}"
    before = sorted(p.name for p in tmp_path.iterdir())
    argv = [str(raw), "-o", names["output"], "--report", names["report"], *BINS]
    assert run(argv) == 1
    assert not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_build_qmap_destinations_with_a_real_parent_still_export(
    tmp_path, raw, monkeypatch
):
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path)
    argv = [str(raw), "-o", "sub/../q.h5", "--report", "sub/../r.pdf", *BINS]
    assert run(argv) == 0
    assert (tmp_path / "q.h5").stat().st_size > 0
    assert (tmp_path / "r.pdf").stat().st_size > 0


@pytest.mark.parametrize("which", ["output", "report"])
def test_build_qmap_destination_that_is_a_directory_is_refused_up_front(
    tmp_path, raw, capsys, which
):
    directory = tmp_path / ("q.h5" if which == "output" else "r.pdf")
    directory.mkdir()
    names = {"output": str(tmp_path / "new.h5"), "report": str(tmp_path / "new.pdf")}
    names[which] = str(directory)
    argv = [str(raw), "-o", names["output"], "--report", names["report"], *BINS]
    assert run([*argv, "--overwrite"]) == 1
    assert "is a directory" in capsys.readouterr().err
    assert not (tmp_path / "new.h5").exists() and not (tmp_path / "new.pdf").exists()
    assert list(directory.iterdir()) == []


# ------------------------------------------------- review round 10


@pytest.mark.parametrize("which", ["output", "report"])
def test_build_qmap_through_a_link_that_leads_into_a_file_is_refused(
    tmp_path, raw, which
):
    name = {"output": "q.h5", "report": "r.pdf"}[which]
    spare = tmp_path / "spare"
    spare.write_bytes(b"precious")
    symlink_or_skip(tmp_path / name, "spare/.")
    names = {"output": str(tmp_path / "q2.h5"), "report": str(tmp_path / "r2.pdf")}
    names[which] = str(tmp_path / name)
    before = sorted(p.name for p in tmp_path.iterdir())
    argv = [str(raw), "-o", names["output"], "--report", names["report"], *BINS]
    assert run([*argv, "--overwrite"]) == 1
    assert spare.read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == before


# ------------------------------------------------- review round 11


@_LEXICAL_DOTDOT
@pytest.mark.parametrize("which", ["output", "report"])
def test_build_qmap_through_a_walk_into_a_file_is_refused(tmp_path, raw, which):
    name = {"output": "q.h5", "report": "r.pdf"}[which]
    (tmp_path / "other" / "sub").mkdir(parents=True)
    symlink_or_skip(tmp_path / "alias", "other/sub")
    symlink_or_skip(tmp_path / "other" / name, f"../{name}/.")
    (tmp_path / name).write_bytes(b"precious")
    names = {"output": str(tmp_path / "q2.h5"), "report": str(tmp_path / "r2.pdf")}
    names[which] = f"{tmp_path}/alias/../{name}"
    before = sorted(p.name for p in tmp_path.iterdir())
    argv = [str(raw), "-o", names["output"], "--report", names["report"], *BINS]
    assert run([*argv, "--overwrite"]) == 1
    assert (tmp_path / name).read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == before


# ------------------------------------------------- review round 12


@pytest.mark.parametrize("variant", LINK_VARIANTS)
@pytest.mark.parametrize("which", ["output", "report"])
def test_build_qmap_over_a_standing_link_with_an_unopenable_target_is_refused(
    tmp_path, raw, which, variant
):
    name = {"output": "q.h5", "report": "r.pdf"}[which]
    link = standing_link(tmp_path, name, variant)
    names = {"output": str(tmp_path / "q2.h5"), "report": str(tmp_path / "r2.pdf")}
    names[which] = str(link)
    before = sorted(p.name for p in tmp_path.iterdir())
    argv = [str(raw), "-o", names["output"], "--report", names["report"], *BINS]
    assert run([*argv, "--overwrite"]) == 1
    assert (tmp_path / "keep").read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert not (tmp_path / "missing").exists() and not (tmp_path / "nodir").exists()


_EVIL = "a\nb\rc"
_NEEDS_LINE_BREAK_NAME = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows forbids a line break in a file name, so the case cannot create it",
)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param("existing_report", marks=_NEEDS_LINE_BREAK_NAME),
        pytest.param("existing_output", marks=_NEEDS_LINE_BREAK_NAME),
        "missing_raw",
        "missing_mask",
        "bad_report_suffix",
        "output_spelled_as_directory",
        pytest.param("directory_output", marks=_NEEDS_LINE_BREAK_NAME),
    ],
)
def test_build_qmap_failures_stay_on_one_line_for_names_with_line_breaks(
    tmp_path, raw, capsys, case
):
    evil = tmp_path / f"{_EVIL}.pdf"
    out, argv = str(tmp_path / "q.h5"), [*BINS]
    if case == "existing_report":
        evil.write_bytes(b"x")
        argv = [str(raw), "-o", out, "--report", str(evil), *BINS]
    elif case == "existing_output":
        (tmp_path / f"{_EVIL}.h5").write_bytes(b"x")
        argv = [str(raw), "-o", str(tmp_path / f"{_EVIL}.h5"), *BINS]
    elif case == "missing_raw":
        argv = [str(tmp_path / f"{_EVIL}.h5"), "-o", out, *BINS]
    elif case == "missing_mask":
        argv = [str(raw), "-o", out, "--mask", str(tmp_path / _EVIL), *BINS]
    elif case == "bad_report_suffix":
        argv = [str(raw), "-o", out, "--report", str(tmp_path / f"{_EVIL}.txt"), *BINS]
    elif case == "output_spelled_as_directory":
        argv = [str(raw), "-o", f"{tmp_path}/{_EVIL}/", *BINS]
    else:
        (tmp_path / _EVIL).mkdir()
        argv = [str(raw), "-o", str(tmp_path / _EVIL), "--overwrite", *BINS]
    assert run(argv) != 0
    one_line(capsys)


# ------------------------------------------------- review round 13


@pytest.mark.parametrize("variant", DEEP_VARIANTS)
@pytest.mark.parametrize("which", ["output", "report"])
def test_build_qmap_beyond_the_symlink_limit_is_refused(tmp_path, raw, which, variant):
    name = {"output": "q.h5", "report": "r.pdf"}[which]
    spelled = deep_links(tmp_path, name, variant)
    names = {"output": str(tmp_path / "q2.h5"), "report": str(tmp_path / "r2.pdf")}
    names[which] = spelled
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    argv = [str(raw), "-o", names["output"], "--report", names["report"], *BINS]
    assert run([*argv, "--overwrite"]) == 1
    assert (tmp_path / "real" / "keep").read_bytes() == b"precious"
    after = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert after == before


# ------------------------------------------------- review round 14


def _tree(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


@pytest.mark.parametrize(
    "out, report",
    [
        ("New.pdf", "new.pdf"),
        ("R.png", "r.PNG"),
        ("caf\u00e9.pdf", "cafe\u0301.pdf"),  # NFC against NFD
    ],
)
def test_build_qmap_outputs_that_differ_only_in_case_are_refused_before_any_write(
    tmp_path, raw, capsys, out, report
):
    # a case-insensitive volume (macOS, Windows) makes the two names one target, which
    # the guard may report as already written; a case-sensitive one gets "letter case"
    folds = case_clash_message(tmp_path) != "letter case"
    says = ("letter case", "already written") if folds else ("letter case",)
    before = _tree(tmp_path)
    argv = [str(raw), "-o", str(tmp_path / out), "--report", str(tmp_path / report)]
    assert run([*argv, *BINS]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and any(s in err for s in says)
    assert _tree(tmp_path) == before


def test_build_qmap_output_that_differs_from_the_raw_input_only_in_case_is_refused(
    tmp_path, raw, capsys
):
    expected = case_clash_message(tmp_path)  # "letter case", or the input itself
    before = _tree(tmp_path)
    assert run([str(raw), "-o", str(tmp_path / raw.name.upper()), *BINS]) == 1
    assert expected in capsys.readouterr().err
    assert _tree(tmp_path) == before
    assert raw.read_bytes()


def test_build_qmap_outputs_in_different_directories_are_not_confused(tmp_path, raw):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    argv = [str(raw), "-o", str(tmp_path / "a" / "q.h5")]
    argv += ["--report", str(tmp_path / "b" / "Q.pdf"), *BINS]
    assert run(argv) == 0


# ------------------------------------------------- review round 15


@pytest.mark.parametrize("spelling", ["symlink", "dotdot", "relative"])
def test_build_qmap_two_spellings_of_one_directory_are_refused_before_any_write(
    tmp_path, raw, capsys, monkeypatch, spelling
):
    (tmp_path / "Results").mkdir()
    monkeypatch.chdir(tmp_path)
    if spelling == "symlink":
        symlink_or_skip(tmp_path / "results", "Results")
        out, report = "Results/q.pdf", "results/q.pdf"
    elif spelling == "dotdot":
        out, report = "Results/q.pdf", "Results/../Results/q.pdf"
    else:
        out, report = "Results/q.pdf", str(tmp_path / "Results" / "q.pdf")
    before = _tree(tmp_path)
    argv = [str(raw), "-o", out, "--report", report, *BINS]
    assert run(argv) == 1
    assert capsys.readouterr().err.count("\n") == 1
    assert _tree(tmp_path) == before


def _log_args(tmp_path, raw9, *extra):
    return [
        raw9,
        "-o",
        str(tmp_path / "q.h5"),
        "--mode",
        "general",
        "--axes",
        "qx,qy",
        "--style",
        "logarithmic",
        *_bins(2, 4, 1, 1),
        *extra,
    ]


def test_report_failure_after_the_save_leaves_one_stderr_line(
    tmp_path, raw9, capsys, monkeypatch
):
    def disk_full(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(build_qmap, "render_partition_report", disk_full, raising=False)
    argv = _log_args(tmp_path, raw9, "--report", str(tmp_path / "r.pdf"))
    assert run(argv) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert "partition saved to" in err
    assert (tmp_path / "q.h5").exists()  # published as before
    assert not (tmp_path / "r.pdf").exists()


def test_exclusion_notice_is_printed_once_after_a_report_succeeds(
    tmp_path, raw9, capsys
):
    argv = _log_args(tmp_path, raw9, "--report", str(tmp_path / "r.pdf"))
    assert run(argv) == 0
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert "pixels with qx <= 0 excluded" in err


# ------------------------------------------------- review round 19


def test_build_qmap_empty_output_name_is_refused_before_any_input_is_read(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    read = Mock(side_effect=AssertionError("an input was read"))
    monkeypatch.setattr("xpcsviewer.simplemask.raw_file_worker.load_raw_average", read)
    before = sorted(p.name for p in tmp_path.iterdir())
    assert run([str(tmp_path / "missing.h5"), "-o", "", *BINS]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "empty file name" in err
    read.assert_not_called()
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_one_shot_loader_iterables_protect_both_the_preflight_and_the_save(
    tmp_path, raw, monkeypatch
):
    """``input_paths`` / ``input_ids`` that can be read once reach both sites."""
    from xpcsviewer.simplemask import raw_file_worker

    load = raw_file_worker.load_raw_average

    def one_shot(*args, **kwargs):
        result = load(*args, **kwargs)
        result["input_paths"] = (p for p in result["input_paths"])
        result["input_ids"] = (i for i in result["input_ids"])
        return result

    seen = {}
    save = SimpleMaskKernel.save_partition

    def spy(self, *args, **kwargs):
        seen["paths"] = list(kwargs["input_paths"])
        seen["ids"] = list(kwargs["input_identities"])
        return save(self, *args, **kwargs)

    monkeypatch.setattr(raw_file_worker, "load_raw_average", one_shot)
    monkeypatch.setattr(SimpleMaskKernel, "save_partition", spy)
    assert (
        run(
            [
                str(raw),
                "-o",
                str(tmp_path / "q.h5"),
                "--report",
                str(tmp_path / "r.pdf"),
                *BINS,
            ]
        )
        == 0
    )
    assert str(raw) in seen["paths"]  # the partition publication protects the raw file
    assert set(file_ids([str(raw)])) <= set(seen["ids"])


# ------------------------------------------------- review-pr


def test_a_failed_report_keeps_the_exclusion_notes_on_the_same_line(
    tmp_path, raw9, capsys, monkeypatch
):
    def disk_full(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(build_qmap, "render_partition_report", disk_full, raising=False)
    argv = _log_args(tmp_path, raw9, "--report", str(tmp_path / "r.pdf"))
    assert run(argv) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and err.startswith("build-qmap: partition saved to ")
    assert "report not written: disk full" in err  # the documented wording
    assert "pixels with qx <= 0 excluded" in err  # not lost behind the failure
    assert (tmp_path / "q.h5").exists() and not (tmp_path / "r.pdf").exists()


@pytest.mark.parametrize(
    ("mask", "problem"), [(np.full((6, 7), 2), "mask"), (None, None)]
)
def test_result_file_with_a_rejected_mask_says_so(tmp_path, capsys, mask, problem):
    source = make_result_h5(tmp_path, mask=mask)
    out = tmp_path / "q.h5"
    bins = ["--dq-num", "2", "--sq-num", "4", "--dp-num", "1", "--sp-num", "1"]
    assert run([source, "-o", str(out), *bins]) == 0
    err = capsys.readouterr().err
    if problem is None:
        assert err == ""
    else:
        assert f"{problem}: /xpcs/qmap/mask" in err and "0 and 1" in err
        assert "saved partition not used" in err and "file mask not applied" in err


def test_result_file_with_a_broken_partition_says_the_mask_was_applied(
    tmp_path, capsys
):
    source = make_result_h5(tmp_path, drop="static_index_mapping")
    bins = ["--dq-num", "2", "--sq-num", "4", "--dp-num", "1", "--sp-num", "1"]
    assert run([source, "-o", str(tmp_path / "q.h5"), *bins]) == 0
    err = capsys.readouterr().err
    assert "static_index_mapping" in err and "(file mask applied)" in err


def test_loader_notes_are_printed(tmp_path, raw, monkeypatch, capsys):
    wrap_load(monkeypatch, notes=["n1", "n2"])
    assert run([str(raw), "-o", str(tmp_path / "q.h5"), *BINS]) == 0
    assert capsys.readouterr().err.startswith("build-qmap: n1. n2")


def test_loader_notes_survive_a_failed_report(tmp_path, raw, monkeypatch, capsys):
    wrap_load(monkeypatch, notes=["n1"])
    monkeypatch.setattr(
        build_qmap,
        "render_partition_report",
        Mock(side_effect=OSError("full")),
        raising=False,
    )
    argv = [str(raw), "-o", str(tmp_path / "q.h5"), *BINS]
    assert run([*argv, "--report", str(tmp_path / "q.pdf")]) == 1
    err = capsys.readouterr().err
    assert "report not written: full. n1" in err and err.count("\n") == 1
