import os
import warnings

import pytest

from omniabus_importer import parallel


def _square_with_pid(x):
    return x * x, os.getpid()


@pytest.fixture(autouse=True)
def _memory_unknown(monkeypatch):
    """Pools of the full size whatever the test machine has free (one test sets it)."""
    monkeypatch.setattr(parallel, "available_memory", lambda: None)


def test_results_in_item_order_from_fresh_workers_per_batch():
    items = list(range(3 * 2 * parallel.TASKS_PER_WORKER + 5))  # several pools of 2 workers
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no fork-in-a-threaded-process warning escapes
        out = list(parallel.fork_map(_square_with_pid, items, 2))
    assert [v for v, _ in out] == [x * x for x in items]
    pids = {pid for _, pid in out}
    assert os.getpid() not in pids
    # A fresh pool of 2 per batch of 2 x TASKS_PER_WORKER items: no worker outlives its batch.
    step = 2 * parallel.TASKS_PER_WORKER
    batch_of = {pid: {i // step for i, (_, q) in enumerate(out) if q == pid} for pid in pids}
    assert all(len(b) == 1 for b in batch_of.values())
    assert len(pids) >= -(-len(items) // step)  # at least one fresh worker per batch


def test_one_job_runs_in_this_process():
    assert {pid for _, pid in parallel.fork_map(_square_with_pid, range(5), 1)} == {os.getpid()}


def _fail_on_three(x):
    if x == 3:
        raise ValueError("three")
    return x


def test_an_exception_in_a_worker_is_raised_here():
    with pytest.raises(ValueError, match="three"):
        list(parallel.fork_map(_fail_on_three, range(8), 3))
    assert parallel._job is None
    assert list(parallel.fork_map(_fail_on_three, [0, 1], 2)) == [0, 1]  # usable again


def test_default_jobs(monkeypatch):
    monkeypatch.delenv(parallel.ENV_JOBS, raising=False)
    assert 1 <= parallel.default_jobs() <= parallel.MAX_AUTO_JOBS
    monkeypatch.setenv(parallel.ENV_JOBS, "7")
    assert parallel.default_jobs() == 7
    monkeypatch.setenv(parallel.ENV_JOBS, "0")
    with pytest.raises(ValueError):
        parallel.default_jobs()


def test_workers_are_limited_by_the_available_memory(monkeypatch):
    monkeypatch.setattr(parallel, "available_memory", lambda: parallel.MEMORY_RESERVE + 2 * parallel.WORKER_MEMORY + 5)
    assert parallel.workers_for(4, 100) == 2
    assert parallel.workers_for(4, 1) == 1
    monkeypatch.setattr(parallel, "available_memory", lambda: None)
    assert parallel.workers_for(4, 100) == 4
    # Room for one worker only: the batch runs in this process.
    monkeypatch.setattr(parallel, "available_memory", lambda: parallel.MEMORY_RESERVE)
    assert parallel.workers_for(4, 100) == 1
    assert {pid for _, pid in parallel.fork_map(_square_with_pid, range(5), 4)} == {os.getpid()}


def test_available_memory_reads_meminfo(monkeypatch):
    monkeypatch.undo()
    free = parallel.available_memory()
    assert free is None or free > 0


def _killed_on_two(x):
    if x == 2:
        os.kill(os.getpid(), 9)  # as the kernel's OOM killer would
    return x


def test_a_killed_worker_fails_the_map_instead_of_hanging():
    from concurrent.futures.process import BrokenProcessPool
    with pytest.raises(BrokenProcessPool):
        list(parallel.fork_map(_killed_on_two, range(6), 2))
    assert parallel._job is None


def test_no_fork_off_linux(monkeypatch):
    monkeypatch.setattr(parallel.sys, "platform", "darwin")
    assert {pid for _, pid in parallel.fork_map(_square_with_pid, range(5), 4)} == {os.getpid()}


def _oom_score_adj(_):
    with open("/proc/self/oom_score_adj", encoding="ascii") as f:
        return int(f.read())


@pytest.mark.skipif(not os.path.exists("/proc/self/oom_score_adj"), reason="Linux only")
def test_workers_are_the_oom_killers_first_choice():
    assert set(parallel.fork_map(_oom_score_adj, range(3), 2)) == {500}
