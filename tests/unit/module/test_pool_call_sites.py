"""The dormant process-pool call sites create their pools through ``create_pool``."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from xpcsviewer.module import average_toolbox, twotime_utils


class _StubPool:
    def __init__(self):
        self.shutdown_calls = []

    def shutdown(self, wait=True):
        self.shutdown_calls.append(wait)


def test_get_process_pool_builds_its_pool_with_create_pool(monkeypatch):
    seen = []

    def fake_create_pool(max_workers):
        seen.append(max_workers)
        return _StubPool()

    monkeypatch.setattr(twotime_utils, "create_pool", fake_create_pool)
    monkeypatch.setattr(twotime_utils, "_process_pool", None)
    monkeypatch.setattr(twotime_utils, "_pool_size", None)

    first = twotime_utils.get_process_pool(3)
    assert seen == [3]
    assert twotime_utils.get_process_pool(3) is first
    assert seen == [3]

    second = twotime_utils.get_process_pool(5)
    assert second is not first
    assert seen == [3, 5]
    assert first.shutdown_calls == [False]


def test_get_all_c2_from_hdf_uses_create_pool(monkeypatch, tmp_path):
    path = str(tmp_path / "c2.h5")
    prefix = twotime_utils.key_map_nexus["c2_prefix"]
    with h5py.File(path, "w") as f:
        grp = f.create_group(prefix)
        for i in range(6):
            grp.create_dataset(f"c2_{i:02d}", data=np.triu(np.full((2, 2), i + 1.0)))

    seen = []
    recorded = []

    class _MapPool:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, it):
            args = list(it)
            recorded.extend(args)
            return [fn(x) for x in args]

    def fake_create_pool(max_workers):
        seen.append(max_workers)
        return _MapPool()

    monkeypatch.setattr(twotime_utils, "create_pool", fake_create_pool)

    result = twotime_utils.get_all_c2_from_hdf(path, num_workers=3, correct_diag=False)

    assert seen == [3]
    max_size = 512
    assert recorded == [(path, f"c2_{i:02d}", max_size, False) for i in range(6)]
    expected = np.array([np.full((2, 2), i + 1.0) for i in range(6)])
    assert result["c2_all"].shape == (6, 2, 2)
    np.testing.assert_array_equal(result["c2_all"], expected)


_FIELDS = ["saxs_2d", "saxs_1d", "g2", "g2_err"]


def _patch_do_average(monkeypatch, create_pool):
    state = {"in_pool": False}
    submitted = []

    class _Future:
        def __init__(self, fn, args):
            self._call = (fn, args)

        def result(self, timeout=None):
            fn, args = self._call
            state["in_pool"] = True
            try:
                return fn(*args)
            finally:
                state["in_pool"] = False

    class _Executor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, *args):
            submitted.append(args)
            return _Future(fn, args)

    def fake_process(args):
        # The serial fallback calls this outside the pool; fail instead of masking.
        if not state["in_pool"]:
            raise AssertionError("_process_file_for_average ran outside the pool")
        return average_toolbox._FileOutcome(
            "accepted", 1.0, 1.0, {key: np.ones(2) for key in _FIELDS}
        )

    def fake_create_pool(max_workers):
        create_pool.append(max_workers)
        return _Executor()

    monkeypatch.setattr(average_toolbox, "create_pool", fake_create_pool)
    monkeypatch.setattr(average_toolbox, "_process_file_for_average", fake_process)
    monkeypatch.setattr(average_toolbox, "put", lambda *a, **k: None)
    return submitted


@pytest.mark.parametrize("n_jobs, workers, expected", [(2, None, 2), (None, 3, 3)])
def test_do_average_runs_its_files_through_create_pool(
    monkeypatch, tmp_path, n_jobs, workers, expected
):
    created = []
    submitted = _patch_do_average(monkeypatch, created)
    if workers is not None:
        monkeypatch.setattr(average_toolbox, "worker_count", lambda ceiling: workers)
    names = [f"f{i}.h5" for i in range(4)]
    for name in names:  # real inputs; the first is the output's metadata template
        h5py.File(tmp_path / name, "w").close()

    baseline = average_toolbox.do_average(
        names,
        work_dir=str(tmp_path),
        save_path=str(tmp_path / "out.h5"),
        fields=_FIELDS,
        n_jobs=n_jobs,
    )

    assert created == [expected]
    # every file went through the pool, once each, in input order
    assert [args[0][0] for args in submitted] == names
    assert len(baseline) == 4
