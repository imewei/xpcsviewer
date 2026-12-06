"""Tests for xpcsviewer.utils.process_pool.

The viewer starts worker processes from a multi-threaded GUI process. A worker
forked from it inherits whatever locks other threads hold at that instant and
can then block forever. These tests pin down that workers are not forked from
the caller, that their number follows the machine, and that workers do not
outlive the process that owns the pool.
"""

import os
import subprocess
import sys
import threading
import time
import warnings

import psutil
import pytest

from xpcsviewer.utils import process_pool
from xpcsviewer.utils.process_pool import create_pool, worker_context, worker_count


class _Memory:
    def __init__(self, available_gb: float) -> None:
        self.available = int(available_gb * 2**30)


@pytest.fixture
def machine(monkeypatch):
    """Return a function that makes this process see a machine of the given size."""

    def _machine(
        usable_cpus: int, physical_cores: int, available_gb: float = 64.0
    ) -> None:
        monkeypatch.setattr(
            os, "sched_getaffinity", lambda _pid: set(range(usable_cpus)), raising=False
        )
        monkeypatch.setattr(os, "cpu_count", lambda: usable_cpus)
        monkeypatch.setattr(
            psutil,
            "cpu_count",
            lambda logical=True: usable_cpus if logical else physical_cores,
        )
        monkeypatch.setattr(psutil, "virtual_memory", lambda: _Memory(available_gb))

    return _machine


def test_starting_a_pool_does_not_fork_the_calling_process():
    """Python warns when a multi-threaded process forks; starting a pool must not."""
    stop = threading.Event()
    other_thread = threading.Thread(target=stop.wait)  # the viewer runs many threads
    other_thread.start()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pool = create_pool(2)
            try:
                worker_parent = pool.submit(os.getppid).result(timeout=60)
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
    finally:
        stop.set()
        other_thread.join()

    assert [str(w.message) for w in caught if "fork()" in str(w.message)] == []
    expected = "forkserver" if sys.platform.startswith("linux") else "spawn"
    assert worker_context().get_start_method() == expected
    if sys.platform.startswith("linux"):
        # the worker is a child of the fork server, not of this process
        assert worker_parent != os.getpid()


@pytest.mark.parametrize(
    ("usable_cpus", "physical_cores", "available_gb", "expected"),
    [
        (128, 64, 1400.0, 32),  # big workstation: the ceiling
        (8, 4, 16.0, 3),  # 4-core/8-thread laptop: physical cores, less one
        (4, 64, 1400.0, 3),  # big machine, but this process is confined to 4 CPUs
        (16, 16, 1.0, 3),  # 1 GB free holds 3 workers: memory is the limit
        (8, 8, 3.0, 7),  # 8-core laptop with 3 GB free: cores are the limit
        (8, 8, 1.0, 3),  # the same with 1 GB free: memory is the limit
        (8, 8, 0.1, 1),  # never fewer than one worker
        (1, 1, 16.0, 1),  # single core
    ],
)
def test_worker_count_follows_the_cpus_and_memory_available(
    machine, usable_cpus, physical_cores, available_gb, expected
):
    machine(usable_cpus, physical_cores, available_gb)
    assert worker_count(ceiling=32) == expected


def test_worker_count_never_exceeds_the_ceiling(machine):
    machine(usable_cpus=128, physical_cores=64)
    assert worker_count(ceiling=5) == 5


def test_worker_count_with_a_zero_ceiling_is_one(machine):
    machine(usable_cpus=8, physical_cores=8)
    assert worker_count(ceiling=0) == 1


def test_worker_count_without_sched_getaffinity_uses_cpu_count(monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(psutil, "cpu_count", lambda logical=True: None)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: _Memory(64.0))
    assert worker_count(ceiling=32) == 7


def test_worker_count_when_the_affinity_query_is_denied_uses_cpu_count(monkeypatch):
    def denied(_pid):
        raise OSError(38, "Function not implemented")

    monkeypatch.setattr(os, "sched_getaffinity", denied, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(psutil, "cpu_count", lambda logical=True: None)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: _Memory(64.0))
    assert worker_count(ceiling=32) == 7


def test_create_pool_clamps_workers_to_the_platform_limit(monkeypatch):
    monkeypatch.setattr(process_pool, "_MAX_POOL_WORKERS", 3)
    pool = create_pool(10)
    try:
        # private attribute: ProcessPoolExecutor has no public accessor for it
        assert pool._max_workers == 3
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


_OWNER_SCRIPT = """
import os, sys
import time
from xpcsviewer.utils.process_pool import create_pool

if __name__ == "__main__":
    path = sys.argv[1]
    pool = create_pool(2)
    pid = pool.submit(os.getpid).result(timeout=60)
    with open(path + ".tmp", "w") as f:
        f.write(str(pid))
    os.replace(path + ".tmp", path)
    time.sleep(600)
"""


def test_workers_exit_when_the_process_that_owns_the_pool_is_killed(
    process_ended, tmp_path
):
    """A viewer that crashes cannot shut its pools down; its workers must not stay."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    ready = tmp_path / "worker_pid"
    owner = subprocess.Popen(
        [sys.executable, "-c", _OWNER_SCRIPT, str(ready)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    worker = None
    ended = False
    try:
        deadline = time.monotonic() + 60
        while not ready.exists():
            if time.monotonic() > deadline:
                pytest.fail("the pool owner did not report a worker pid within 60 s")
            time.sleep(0.05)
        pid = int(ready.read_text())
        # the Process object remembers the creation time, so it names this exact
        # process even if the pid is recycled
        worker = psutil.Process(pid)
        owner.kill()
        owner.wait(timeout=10)
        ended = process_ended(pid)
        assert ended
    finally:
        if owner.poll() is None:
            owner.kill()
        owner.wait(timeout=10)
        if worker is not None and not ended:
            try:
                if worker.is_running():
                    worker.kill()
            except psutil.NoSuchProcess:
                pass
