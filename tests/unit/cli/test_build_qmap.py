import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests.unit.simplemask.conftest import _write_raw_scan
from xpcsviewer.cli.build_qmap import add_build_qmap_parser, run_build_qmap
from xpcsviewer.simplemask.partition_file import read_partition_file
from xpcsviewer.simplemask.reader import SUPPORTED_BEAMLINES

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
    from xpcsviewer.simplemask.reader.base_reader import FileReader

    monkeypatch.setattr(
        FileReader, "frame_note", property(lambda self: "averaged frame range unknown")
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
        and "static bin 2 spans dynamic bins 1 and 2" in capsys.readouterr().err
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
