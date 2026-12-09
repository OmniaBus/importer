"""Per-tile work of one build on several CPU cores (forked worker processes).

A build decides a whole z11 cell + its margin rings (~100 z14 tiles) in one process; the per-tile
passes (terrain carve + ground conform, meshes) take most of its time and do not depend on each
other. `fork_map` runs such a pass in forked workers: they see the decided region exactly as the
parent holds it (copy-on-write, nothing is pickled on the way in), and the results come back in
item order. Each item is computed by the same code on the same inputs as in a single process, so
the output does not depend on the number of workers."""

from __future__ import annotations

import gc
import multiprocessing
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from collections.abc import Callable, Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")

MAX_AUTO_JOBS = 4  # a standard GitHub runner (4 vCPU, 16 GB): more workers only cost memory there
ENV_JOBS = "OMNIABUS_JOBS"
TASKS_PER_WORKER = 6  # items per worker and pool (see fork_map)
# A pool gets no more workers than the memory available when it is forked allows: each may add up
# to WORKER_MEMORY of its own (a dense cell's tile peaks at ~1.4 GB), and MEMORY_RESERVE stays free.
# With room for one worker only, the batch runs in this process.
WORKER_MEMORY = 3 << 29  # 1.5 GiB
MEMORY_RESERVE = 1 << 30

class JobsError(ValueError):
    """An invalid OMNIABUS_JOBS."""


_job: Callable | None = None  # the function of the running fork_map (inherited by the forked workers)


def default_jobs() -> int:
    """Worker processes for a build: $OMNIABUS_JOBS if set (1 = everything in this process),
    else the usable CPUs, at most MAX_AUTO_JOBS."""
    env = os.environ.get(ENV_JOBS, "").strip()
    if env:
        try:
            n = int(env)
        except ValueError:
            raise JobsError(f"{ENV_JOBS} must be a whole number, got {env!r}") from None
        if n < 1:
            raise JobsError(f"{ENV_JOBS} must be at least 1, got {n}")
        return n
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        cpus = os.cpu_count() or 1
    return max(1, min(cpus, MAX_AUTO_JOBS))


def available_memory() -> int | None:
    """Bytes of memory this process can still get without swapping: the system's MemAvailable,
    and below the limit of its cgroup (v2) if it has one (a container); None if unknown."""
    free = None
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    free = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError, IndexError):
        pass
    try:
        with open("/proc/self/cgroup", encoding="ascii") as f:
            path = next((line[3:].strip() for line in f if line.startswith("0::")), None)
        if path is not None:
            base = f"/sys/fs/cgroup{path}"
            with open(f"{base}/memory.max", encoding="ascii") as f:
                limit = f.read().strip()
            if limit != "max":
                with open(f"{base}/memory.current", encoding="ascii") as f:
                    used = int(f.read().strip())
                # The cgroup's usage counts its page cache (the DEM and extract just read); the
                # inactive part of it is given back before anything is killed.
                with open(f"{base}/memory.stat", encoding="ascii") as f:
                    cache = next((int(line.split()[1]) for line in f if line.startswith("inactive_file ")), 0)
                room = int(limit) - used + cache
                free = room if free is None else min(free, room)
    except (OSError, ValueError):
        pass
    return free


def workers_for(jobs: int, items: int) -> int:
    """Workers for a pool of `items` items: at most `jobs`, and as many as the memory allows."""
    n = min(jobs, items)
    free = available_memory()
    if free is not None:
        n = min(n, max(1, (free - MEMORY_RESERVE) // WORKER_MEMORY))
    return n


def _worker_init() -> None:
    """Make a worker the out-of-memory killer's first choice: the main process holds the decided
    region (far larger), but killing a worker fails the build at once (BrokenProcessPool), with a
    clear error, while killing the main process would leave nothing to report it."""
    try:
        with open("/proc/self/oom_score_adj", "w", encoding="ascii") as f:
            f.write("500")
    except OSError:
        pass  # not Linux, or not allowed: only the choice of victim changes


def _call(item):
    return _job(item)


def fork_map(fn: Callable[[T], R], items: Iterable[T], jobs: int) -> Iterator[R]:
    """fn(item) for every item, yielded in item order. With jobs > 1 (and fork available) the
    calls run in `jobs` forked workers; `fn` must then return everything it decides (changes it
    makes to objects of the parent stay in the worker). An exception in a call is raised here."""
    global _job
    items = list(items)
    # Fork only on Linux: on macOS system libraries (Accelerate, libdispatch) are not fork-safe.
    if jobs <= 1 or len(items) <= 1 or not sys.platform.startswith("linux"):
        for it in items:
            yield fn(it)
        return
    if _job is not None:
        raise RuntimeError("fork_map does not nest")
    _job = fn
    # Objects that exist now are never collected in the workers: the collector does not write to
    # their pages, so they stay shared with the parent instead of being copied into every worker.
    gc.collect()
    gc.freeze()
    try:
        # A fresh pool per batch of items, forked from this thread: what a worker copies from the
        # parent (the pages of every object whose reference count it touches) and what it prepares
        # (shapely indexes) would otherwise add up over a pass, to ~1.4 GB per worker on a dense
        # cell. (Pool(maxtasksperchild) would refork from its handler thread instead.)
        step = jobs * TASKS_PER_WORKER
        for b in range(0, len(items), step):
            batch = items[b:b + step]
            n = workers_for(jobs, len(batch))
            if n > 1:
                yield from _pool_imap(batch, n)
            else:
                for it in batch:
                    yield fn(it)
    finally:
        _job = None
        gc.unfreeze()


def _pool_imap(items: list, workers: int) -> Iterator:
    """A process pool (not multiprocessing.Pool: when a worker dies, e.g. killed for memory,
    BrokenProcessPool is raised here instead of the lost item being waited for forever)."""
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"), initializer=_worker_init)
    try:
        with warnings.catch_warnings():
            # Python warns about fork() in a process with threads (BLAS, GDAL pools); the workers
            # only compute on in-memory arrays and geometries, they never use those threads' locks.
            # (With fork the workers are all started on the first submit, from this thread.)
            warnings.filterwarnings("ignore", message=r".*use of fork\(\) may lead to deadlocks", category=DeprecationWarning)
            results = pool.map(_call, items)
        yield from results
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
