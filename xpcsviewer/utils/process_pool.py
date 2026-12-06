"""Worker processes for CPU-bound work started from the (multi-threaded) viewer.

How worker processes are started, how many of them a machine can carry, and how
they are made to exit with the process that owns the pool.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import connection
from multiprocessing.context import BaseContext

import psutil

# How workers are started (see worker_context()).
_START_METHOD = "forkserver" if sys.platform.startswith("linux") else "spawn"

# Every worker imports the package (numpy, scipy, ...) for itself: about 100 MB
# of private memory (measured), plus headroom for the data it works on.
_WORKER_BYTES = 150 * 2**20

# share of the memory available right now that workers may take up
_WORKER_MEMORY_SHARE = 0.5

# ProcessPoolExecutor refuses more than 61 workers on Windows; None: no limit.
_MAX_POOL_WORKERS: int | None = 61 if sys.platform == "win32" else None


def worker_context() -> BaseContext:
    """Return the multiprocessing context every worker pool has to be created with.

    Never a plain ``fork`` of the caller. The viewer is multi-threaded, and a
    forked child inherits every lock in the state it had at that instant,
    including locks held by threads that do not exist in the child -- for
    example the buffer lock of ``sys.stdout``/``sys.stderr`` while another
    thread is writing to it. Such a worker runs its tasks, then blocks for
    good when it flushes those streams on its way out, and the interpreter
    waits for it at exit.

    On Linux workers are forked from the fork server instead, a helper process
    that runs no Python thread but its own. Elsewhere they are spawned, which
    is the platform default there.
    """
    return multiprocessing.get_context(_START_METHOD)


def exit_with_parent() -> None:
    """Pool initializer: make this worker exit once the process owning the pool is gone.

    A pool worker waits for its next task indefinitely. When the owner dies
    without shutting its pools down -- it is killed, or it crashes -- the
    workers, and the fork server that waits for them, would stay behind.
    """
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch() -> None:
        connection.wait([parent.sentinel])  # ready when the parent process ends
        os._exit(1)

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()


def create_pool(max_workers: int | None) -> ProcessPoolExecutor:
    """Create a process pool whose workers are safe to start from the viewer.

    Workers that have finished initialising exit when the process that owns
    the pool dies; a worker still importing or stuck at startup has no
    watcher yet.

    Args:
        max_workers: Upper bound on worker processes (``None``: the stdlib
            default). Clamped to the platform limit. The pool
            starts a worker only when a task needs one.
    """
    if max_workers is not None and _MAX_POOL_WORKERS is not None:
        max_workers = min(max_workers, _MAX_POOL_WORKERS)
    return ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=worker_context(),
        initializer=exit_with_parent,
    )


def worker_count(ceiling: int) -> int:
    """Return how many CPU-bound workers this machine can carry right now.

    - CPUs: the cores this process may run on (a batch system, a container or
      ``taskset`` can make that fewer than the machine has), counted as
      physical cores, less one that stays with the GUI.
    - Memory: every worker imports the package itself, so no more workers than
      fit into half of the memory available right now.

    Args:
        ceiling: Never return more than this.

    Returns:
        A worker count between 1 and *ceiling* (1 if *ceiling* is below 1).
    """
    try:
        usable = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # absent (macOS, Windows) or denied
        usable = os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) or usable
    count = min(usable, physical) - 1
    budget = psutil.virtual_memory().available * _WORKER_MEMORY_SHARE
    count = min(count, int(budget // _WORKER_BYTES))
    return max(1, min(count, ceiling))
