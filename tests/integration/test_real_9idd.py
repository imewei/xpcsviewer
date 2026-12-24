"""Real-data acceptance test of the APS 9-ID-D source; skipped without a real file.

``XPCS_9IDD_SAMPLE`` is one permitted 9-ID-D raw file. ``XPCS_9IDD_REFERENCE`` is a
JSON object with ``incident_angle_deg``, ``direct_px`` ([x, y]) and ``source``, a
string saying where they came from. When ``direct_px`` was copied from the file,
its check is a regression check, not a calibration of the geometry.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from xpcsviewer.simplemask.partition_file import read_partition_file
from xpcsviewer.simplemask.raw_file_worker import load_raw_average
from xpcsviewer.simplemask.reader import adapter
from xpcsviewer.simplemask.reader.beamlines.aps_9idd import get_nexus_metadata
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel
from xpcsviewer.utils.export_guard import ExportCollisionError


@pytest.fixture(scope="module")
def sample():
    path = os.environ.get("XPCS_9IDD_SAMPLE")
    if not path:
        pytest.skip("XPCS_9IDD_SAMPLE is not set: needs a real 9-ID-D raw file")
    if not os.path.isfile(path):
        pytest.fail(f"XPCS_9IDD_SAMPLE is set but is not a file: {path}")
    return os.path.abspath(path)


@pytest.fixture(scope="module")
def reference():
    path = os.environ.get("XPCS_9IDD_REFERENCE")
    if not path:
        pytest.skip("XPCS_9IDD_REFERENCE is not set: the reference record is required")
    with open(path, encoding="utf-8") as f:
        ref = json.load(f)
    if not isinstance(ref, dict):
        pytest.fail(f"XPCS_9IDD_REFERENCE {path}: the JSON top level must be an object")
    missing = {"incident_angle_deg", "direct_px", "source"} - ref.keys()
    source = ref.get("source")
    if missing or not isinstance(source, str) or not source.strip():
        pytest.fail(
            f"XPCS_9IDD_REFERENCE {path}: missing {sorted(missing)} "
            "or 'source' is not a nonblank string"
        )
    pixel = ref["direct_px"]
    numbers = [ref["incident_angle_deg"], *(pixel if isinstance(pixel, list) else [])]
    if len(numbers) != 3 or not all(
        type(v) in (int, float) and math.isfinite(v) for v in numbers
    ):
        pytest.fail(
            f"XPCS_9IDD_REFERENCE {path}: 'incident_angle_deg' must be a finite "
            "number and 'direct_px' two finite numbers"
        )
    return ref


def _digest(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def test_real_9idd_in_process(sample, reference, tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "REFLECTION_ENABLED", True)
    # Work on copies: the last step tries to overwrite every input.
    copy = shutil.copy(sample, tmp_path)
    for p in Path(sample).parent.glob("*_metadata.hdf"):
        shutil.copy(p, tmp_path)

    res = load_raw_average(copy, "APS_9IDD")
    k = SimpleMaskKernel()
    k.read_data(res["scattering"], res["metadata"], qmap_result=res["qmap_result"])

    assert k.metadata["stype"] == "Reflection"
    assert res["metadata_is_placeholder"] is False
    assert k.assumed_geometry() == frozenset()
    assert set(k.geometry_source().values()) == {"file"}
    assert os.path.abspath(copy) in res["input_paths"]
    used = get_nexus_metadata(copy)["meta_fname"]  # the data file or its sidecar
    assert os.path.abspath(used) in res["input_paths"]

    md = k.metadata
    col, row = reference["direct_px"]
    assert md["alpha_i_deg"] == pytest.approx(reference["incident_angle_deg"], abs=1e-3)
    assert md["bcx"] == pytest.approx(col, abs=1.0)
    assert md["bcy"] == pytest.approx(row, abs=1.0)
    # True by construction of the Q-map: no evidence about distance or pixel size.
    assert k.qmap["alpha_f"][round(row), round(col)] == pytest.approx(
        -md["alpha_i_deg"], abs=0.01
    )

    k.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    out = tmp_path / "r.h5"
    k.save_partition(str(out), input_paths=res["input_paths"])
    assert read_partition_file(out).attrs["layout_version"] == 2

    # A copy can still link to the original data: never probe a file outside.
    inside = os.path.realpath(tmp_path)
    for path in res["input_paths"]:
        assert os.path.commonpath([os.path.realpath(path), inside]) == inside
    before = {p: _digest(p) for p in res["input_paths"]}
    for path in res["input_paths"]:
        with pytest.raises(ExportCollisionError):
            k.save_partition(path, input_paths=res["input_paths"], replace=True)
    assert {p: _digest(p) for p in res["input_paths"]} == before


# `reference` only gates: same skip rule as the in-process test.
def test_build_qmap_cli_subprocess(sample, reference, tmp_path):
    out = tmp_path / "r.h5"
    code = "from xpcsviewer.cli_main import main; main()"
    done = subprocess.run(
        [sys.executable, "-c", code, "build-qmap", sample]
        + ["--beamline", "APS_9IDD", "-o", str(out)],
        capture_output=True,
        text=True,
        timeout=280,
    )
    assert done.returncode == 0, done.stderr
    assert read_partition_file(out).attrs["layout_version"] == 2
