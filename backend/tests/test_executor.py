"""The real background executor: one worker thread, crash isolation, clean shutdown.

execute_run and the database are replaced with fakes, so this tests only the threading.
"""

import threading
from contextlib import contextmanager

import pytest

from app.experiments import executor as executor_module
from app.experiments.executor import ThreadRunExecutor

# Captured at import, before the autouse guard in conftest replaces them for each test.
REAL_START = ThreadRunExecutor.start
REAL_SUBMIT = ThreadRunExecutor.submit


class FakeDeps:
    def __init__(self) -> None:
        self.sessions_opened = 0

    @contextmanager
    def session_scope(self):
        self.sessions_opened += 1
        yield "session"


@pytest.fixture
def real_executor(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ThreadRunExecutor, "start", REAL_START)
    monkeypatch.setattr(ThreadRunExecutor, "submit", REAL_SUBMIT)
    recovered: list[object] = []
    monkeypatch.setattr(executor_module, "recover_interrupted_runs", lambda db: recovered.append(db) or 2)
    deps = FakeDeps()
    ex = ThreadRunExecutor(deps)  # type: ignore[arg-type]
    yield ex, deps, recovered
    ex.shutdown()


def test_start_recovers_interrupted_runs_once(real_executor) -> None:
    ex, deps, recovered = real_executor
    ex.start()
    ex.start()  # second call is a no-op
    assert recovered == ["session"]
    assert deps.sessions_opened == 1


def test_runs_execute_one_at_a_time_in_submission_order(real_executor, monkeypatch) -> None:
    ex, _, _ = real_executor
    order: list[int] = []
    active = 0
    max_active = 0
    lock = threading.Lock()
    done = threading.Event()

    def fake_execute(run_id, deps, should_stop):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        order.append(run_id)
        with lock:
            active -= 1
        if run_id == 3:
            done.set()

    monkeypatch.setattr(executor_module, "execute_run", fake_execute)
    for run_id in (1, 2, 3):
        ex.submit(run_id)
    assert done.wait(5)
    assert order == [1, 2, 3]
    assert max_active == 1


def test_a_crashing_run_does_not_kill_the_worker(real_executor, monkeypatch) -> None:
    ex, _, _ = real_executor
    done = threading.Event()

    def fake_execute(run_id, deps, should_stop):
        if run_id == 1:
            raise RuntimeError("bug in run 1")
        done.set()

    monkeypatch.setattr(executor_module, "execute_run", fake_execute)
    ex.submit(1)
    ex.submit(2)
    assert done.wait(5)


def test_shutdown_signals_the_running_run_and_drops_queued_ones(real_executor, monkeypatch) -> None:
    ex, _, _ = real_executor
    started = threading.Event()
    executed: list[int] = []
    saw_stop: list[bool] = []

    def fake_execute(run_id, deps, should_stop):
        executed.append(run_id)
        started.set()
        # A real run checks should_stop between questions; wait for the signal here.
        for _ in range(500):
            if should_stop():
                saw_stop.append(True)
                return
            threading.Event().wait(0.01)

    monkeypatch.setattr(executor_module, "execute_run", fake_execute)
    ex.submit(1)
    ex.submit(2)  # still queued when shutdown starts
    assert started.wait(5)
    ex.shutdown()
    assert executed == [1]  # run 2 was cancelled; startup recovery marks it interrupted
    assert saw_stop == [True]


def test_startup_survives_an_unavailable_database(monkeypatch) -> None:
    monkeypatch.setattr(ThreadRunExecutor, "start", REAL_START)

    class DownDeps:
        @contextmanager
        def session_scope(self):
            raise ConnectionError("database down")
            yield  # pragma: no cover

    ex = ThreadRunExecutor(DownDeps())  # type: ignore[arg-type]
    try:
        ex.start()  # logs the problem instead of preventing the API from starting
    finally:
        ex.shutdown()
