"""A Rigaku 3M set through the loading and ``build-qmap`` paths."""

import json
from pathlib import Path

import numpy as np
import pytest

from tests.unit.cli.test_build_qmap import run
from tests.unit.simplemask.conftest import _write_raw_scan
from tests.unit.simplemask.reader.conftest import write_gray
from xpcsviewer.simplemask import raw_file_worker
from xpcsviewer.simplemask.partition_file import read_partition_file
from xpcsviewer.simplemask.qmap import compute_qmap
from xpcsviewer.simplemask.raw_file_worker import load_raw_average
from xpcsviewer.simplemask.reader.formats.rigaku import LAYOUT_BIX
from xpcsviewer.utils.atomic_publish import publish_file
from xpcsviewer.utils.export_guard import ExportCollisionError


def test_load_reports_all_six_modules_as_inputs(make_rigaku_3m):
    stem = make_rigaku_3m()
    loaded = load_raw_average(f"{stem}.003", "APS_8IDI", num_frames=0)
    paths = loaded["input_paths"]
    assert paths[0] == f"{stem}.003" and paths.count(f"{stem}.003") == 1
    assert {f"{stem}.00{n}" for n in range(6)} <= set(paths)
    assert len(loaded["input_ids"]) == 6
    # the gaps reach the kernel's mask
    assert loaded["metadata"]["mask"].sum() == 6 * 512 * 1024


@pytest.mark.parametrize("n", range(6))
def test_publishing_over_a_module_file_is_refused(make_rigaku_3m, n):
    stem = make_rigaku_3m()
    loaded = load_raw_average(f"{stem}.003", "APS_8IDI", num_frames=0)
    target = Path(f"{stem}.00{n}")
    before = target.read_bytes()
    with pytest.raises(ExportCollisionError, match="input file"):
        publish_file(
            str(target),
            lambda p: Path(p).write_bytes(b"x"),
            replace=True,
            input_paths=loaded["input_paths"],
        )
    assert target.read_bytes() == before


def test_a_module_renamed_during_the_load_stays_an_input(make_rigaku_3m, monkeypatch):
    stem = make_rigaku_3m()
    module, renamed = Path(f"{stem}.002"), Path(f"{stem}.old")
    st = module.stat()

    def rename_then_compute(*args):
        module.rename(renamed)
        return compute_qmap(*args)

    monkeypatch.setattr(raw_file_worker, "compute_qmap", rename_then_compute)
    loaded = load_raw_average(f"{stem}.003", "APS_8IDI", num_frames=0)
    assert renamed.exists() and (st.st_dev, st.st_ino) in loaded["input_ids"]


def test_build_qmap_refuses_a_module_as_output(make_rigaku_3m, capsys):
    stem = make_rigaku_3m()
    target = Path(f"{stem}.002")
    before = target.read_bytes()
    argv = [f"{stem}.003", "-o", str(target), "--overwrite"]
    argv += ["--bcx", "1000", "--bcy", "800", "--det-dist-mm", "4000"]
    argv += ["--pix-dim-mm", "0.075", "--energy-kev", "10"]
    argv += ["--dq-num", "2", "--sq-num", "4", "--dp-num", "1", "--sp-num", "1"]
    assert run(argv) == 1 and target.read_bytes() == before
    assert "input file" in capsys.readouterr().err


BINS = ["--dq-num", "2", "--sq-num", "4", "--dp-num", "1", "--sp-num", "1"]


@pytest.mark.parametrize(
    "suffix", [".imm", ".bin", ".bin.000", ".bix", ".tif", ".tiff"]
)
def test_build_qmap_reads_each_new_suffix(
    tmp_path, make_imm, make_rigaku, make_rigaku_3m, suffix
):
    frames = np.ones((3, 8, 8), np.uint16)
    events = [(f, 0, 1) for f in range(3)]
    argv = []
    if suffix == ".imm":
        path = make_imm(frames)
    elif suffix == ".bin":
        path = make_rigaku(events)
    elif suffix == ".bix":
        path = make_rigaku(events, LAYOUT_BIX, name="a.bix")
    elif suffix == ".bin.000":
        path = make_rigaku_3m({n: events for n in range(6)}) + ".000"
    else:
        path = str(tmp_path / f"s{suffix}")
        write_gray(path, frames)
        argv = ["--beamline", "NativeFiles", "--bcx", "4", "--bcy", "4"]
        argv += ["--det-dist-mm", "4000", "--pix-dim-mm", "0.075"]
        argv += ["--energy-kev", "10"]
    if suffix not in (".tif", ".tiff"):  # the 8-ID-I geometry comes from the sidecar
        _write_raw_scan(tmp_path / "scan_metadata.hdf", np.zeros((8, 8)))
    out = tmp_path / "q.h5"
    assert run([path, "-o", str(out), *argv, *BINS]) == 0
    record = read_partition_file(out)
    assert json.loads(record.attrs["source_frames"]) == {
        "begin": 0,
        "end": 3,
        "total": 3,
    }


def test_build_qmap_refuses_to_choose_among_sidecars(tmp_path, make_rigaku, capsys):
    path = make_rigaku([(0, 0, 1)], name="scan.bin")
    for name in ("aaaa", "bbbb"):
        _write_raw_scan(tmp_path / f"{name}_metadata.hdf", np.zeros((8, 8)))
    out = tmp_path / "q.h5"
    assert run([path, "-o", str(out), *BINS]) == 1 and not out.exists()
    err = capsys.readouterr().err
    assert "assumed geometry" in err and "none is named scan_metadata.hdf" in err


@pytest.mark.parametrize("name", ["scan.tif", "scan.TIFF"])
def test_tiff_never_takes_the_geometry_of_a_scan_beside_it(tmp_path, capsys, name):
    _write_raw_scan(tmp_path / "other_metadata.hdf", np.zeros((8, 8)))
    write_gray(str(tmp_path / name), np.ones((3, 8, 8), np.uint16))
    out = tmp_path / "q.h5"
    assert run([str(tmp_path / name), "-o", str(out), *BINS]) == 1  # 8-ID-I by default
    assert "--beamline NativeFiles" in capsys.readouterr().err
    assert not out.exists()
