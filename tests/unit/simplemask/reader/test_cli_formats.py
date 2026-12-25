"""A Rigaku 3M set through the loading and ``build-qmap`` paths."""

from pathlib import Path

import pytest

from tests.unit.cli.test_build_qmap import run
from xpcsviewer.simplemask.raw_file_worker import load_raw_average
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
