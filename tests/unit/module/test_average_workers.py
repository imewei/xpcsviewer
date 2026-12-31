"""``num_workers`` caps the averaging reader pool."""

import h5py
import numpy as np
import pytest

from tests.unit.test_review_r3_average import K, _write_nexus
from xpcsviewer.module import average_toolbox
from xpcsviewer.module.average_toolbox import AverageToolbox


@pytest.fixture
def pool_sizes(monkeypatch):
    monkeypatch.setattr(average_toolbox.multiprocessing, "cpu_count", lambda: 8)
    monkeypatch.setattr(
        average_toolbox.MemoryMonitor,
        "is_memory_pressure_high",
        staticmethod(lambda *_: False),
    )
    sizes = []
    real = average_toolbox.ThreadPoolExecutor
    monkeypatch.setattr(
        average_toolbox,
        "ThreadPoolExecutor",
        lambda max_workers: sizes.append(max_workers) or real(max_workers=max_workers),
    )
    return sizes


@pytest.fixture
def sixteen_inputs(tmp_path):
    folder = tmp_path / "inputs"
    folder.mkdir()
    names = [f"f{i:02d}.hdf" for i in range(16)]
    for i, name in enumerate(names):
        _write_nexus(
            folder / name, saxs=float(i + 1)
        )  # saxs_2d of file i is constant i + 1
    return str(folder), names


def _run(inputs, out_dir, **kw):
    work_dir, names = inputs
    out_dir.mkdir(exist_ok=True)
    job = AverageToolbox(work_dir=work_dir, flist=names, jid=1)
    job.do_average(save_path=str(out_dir / "o.hdf"), fields=["saxs_2d"], **kw)


def _read_saxs_2d(out_dir):
    with h5py.File(out_dir / "o.hdf", "r") as f:
        return f[K["saxs_2d"]][()]


def test_auto_pool_is_four_for_sixteen_inputs(pool_sizes, sixteen_inputs, tmp_path):
    _run(sixteen_inputs, tmp_path)
    assert pool_sizes == [4]


def test_num_workers_lowers_the_pool(pool_sizes, sixteen_inputs, tmp_path):
    _run(sixteen_inputs, tmp_path, num_workers=2)
    assert pool_sizes == [2]


def test_one_worker_takes_the_sequential_path(pool_sizes, sixteen_inputs, tmp_path):
    _run(sixteen_inputs, tmp_path, num_workers=1)
    assert pool_sizes == []


def test_more_than_the_cap_changes_nothing(pool_sizes, sixteen_inputs, tmp_path):
    _run(sixteen_inputs, tmp_path, num_workers=8)
    assert pool_sizes == [4]


def test_same_result_for_every_worker_count(pool_sizes, sixteen_inputs, tmp_path):
    outs = []
    for n in (None, 1, 2):
        _run(sixteen_inputs, tmp_path / str(n), num_workers=n)
        outs.append(_read_saxs_2d(tmp_path / str(n)))
    assert pool_sizes == [4, 2]  # and one run without a pool
    for o in outs[1:]:
        np.testing.assert_allclose(
            o, outs[0], rtol=1e-12
        )  # same merge order in both paths
