"""Model-based tests of the two gates that order waiting calls (``sidecar.PriorityLock`` and
``sidecar.AsyncPriorityGate``, #75): hypothesis runs random arrivals in random priority classes, releases and
cancellations against a small model of the queue, and after every step checks the gate agrees with it.

What both gates document, and the model states on its own:
- the gate goes to the highest waiting class first (``PRIORITY_CLASSES`` order), in arrival order within a class
- the holder is never pre-empted: a later, higher call waits for the release
- ``waiting()`` counts the waiting calls per class, every class named
- a cancelled waiter is never granted the gate and never leaves it held: one cancelled in the moment the gate was
  handed to it passes the gate on

Cancellation is the async gate's (a request task cancelled while it waits). A thread waiting on ``PriorityLock`` has no
way to be cancelled from outside, so its model has arrivals, non-blocking attempts and releases.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule, run_state_machine_as_test

from argus_retina.sidecar import AsyncPriorityGate, PriorityLock

# The model's own copy of the order, most urgent first, not the code's constant.
CLASSES = ("realtime", "interactive", "batch", "background")
classes = st.sampled_from(CLASSES)
unknown_classes = st.text(max_size=8).filter(lambda c: c not in CLASSES)
WAIT_S = 10.0


class Queue:
    """The model: who holds the gate, who waits, and the order the gate was granted in."""

    def __init__(self) -> None:
        self.holder: int | None = None
        self.waiters: list[tuple[int, int, str]] = []  # (rank, arrival, class); the arrival number names the caller
        self.granted: list[int] = []
        self.arrivals = 0

    def arrive(self, priority: str) -> int:
        """A caller arrives: granted at once when nothing holds or waits, else queued. Returns its number."""
        self.arrivals += 1
        caller = self.arrivals
        if self.holder is None and not self.waiters:
            self._grant(caller)
        else:
            self.waiters.append((CLASSES.index(priority), caller, priority))
        return caller

    def release(self) -> int | None:
        """The holder lets go: the gate passes to the most urgent, longest-waiting caller, if any."""
        assert self.holder is not None
        self.holder = None
        if not self.waiters:
            return None
        head = min(self.waiters)
        self.waiters.remove(head)
        self._grant(head[1])
        return head[1]

    def leave(self, caller: int) -> None:
        self.waiters = [w for w in self.waiters if w[1] != caller]

    def _grant(self, caller: int) -> None:
        self.holder = caller
        self.granted.append(caller)

    def waiting(self) -> dict[str, int]:
        return {c: sum(1 for _rank, _caller, priority in self.waiters if priority == c) for c in CLASSES}


def until(condition, what: str) -> None:
    deadline = time.monotonic() + WAIT_S
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.0005)


# ── PriorityLock: threads ───────────────────────────────────────────────────


class PriorityLockQueue(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.lock = PriorityLock()
        self.model = Queue()
        self.granted: list[int] = []  # appended by each thread once it holds the lock
        self.threads: list[threading.Thread] = []

    def teardown(self) -> None:
        while self.model.holder is not None:  # let every waiting thread through, so none outlives the test
            self._release()
        for thread in self.threads:
            thread.join(WAIT_S)
            assert not thread.is_alive()

    def _queued(self) -> int:
        return sum(self.lock.waiting().values())

    @rule(priority=classes)
    def arrive(self, priority: str) -> None:
        caller = self.model.arrive(priority)

        def call() -> None:
            assert self.lock.acquire(priority) is True
            self.granted.append(caller)  # the thread ends holding the lock; the model's holder releases it

        thread = threading.Thread(target=call, name=f"caller-{caller}", daemon=True)
        self.threads.append(thread)
        thread.start()
        # The next step starts only once this caller is in line (or through), so arrival order is the step order.
        want = len(self.model.waiters)
        until(lambda: self._queued() == want and len(self.granted) == len(self.model.granted), f"caller {caller}")

    def _release(self) -> None:
        self.model.release()
        self.lock.release()
        want = len(self.model.granted)
        until(lambda: len(self.granted) == want, "the next caller to be granted the lock")

    @precondition(lambda self: self.model.holder is not None)
    @rule()
    def release(self) -> None:
        self._release()

    @precondition(lambda self: self.model.holder is None)
    @rule()
    def release_when_nothing_holds_it(self) -> None:
        with pytest.raises(RuntimeError):
            self.lock.release()

    @rule(priority=classes)
    def try_without_waiting(self, priority: str) -> None:
        """``acquire(blocking=False)``: only when nothing holds or waits, whatever the class. It never queues."""
        free = self.model.holder is None and not self.model.waiters
        assert self.lock.acquire(priority, blocking=False) is free
        if free:
            self.model.arrive(priority)
            self.granted.append(self.model.holder)

    @rule(priority=unknown_classes, blocking=st.booleans())
    def an_unknown_class_is_refused(self, priority: str, blocking: bool) -> None:
        with pytest.raises(ValueError):
            self.lock.acquire(priority, blocking)

    @invariant()
    def the_lock_agrees_with_the_model(self) -> None:
        assert self.granted == self.model.granted  # by class, then arrival; no one twice, no one early
        assert self.lock.waiting() == self.model.waiting()
        assert set(self.lock.waiting()) == set(CLASSES)


def test_the_priority_lock_grants_by_class_then_arrival_for_any_sequence() -> None:
    # Each step starts or wakes a real thread: fewer, longer runs than the default say as much for less.
    run_state_machine_as_test(PriorityLockQueue, settings=settings(stateful_step_count=30, deadline=None))


# ── AsyncPriorityGate: tasks on an event loop, with cancellation ────────────


class AsyncGateQueue(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.loop = asyncio.new_event_loop()
        self.gate = AsyncPriorityGate()
        self.model = Queue()
        self.granted: list[int] = []
        self.tasks: dict[int, asyncio.Task[None]] = {}
        self.cancelled: set[int] = set()

    def teardown(self) -> None:
        try:
            # Whatever is left: cancel every waiter, release the holder. The gate must come back free.
            for caller in [w[1] for w in self.model.waiters]:
                self._cancel(caller)
            self._settle()
            if self.model.holder is not None:
                self.model.release()
                self.gate.release()
            self._settle()
            self.check()
            assert all(task.done() for task in self.tasks.values())
            with pytest.raises(RuntimeError):  # nothing holds it: no cancelled waiter kept it
                self.gate.release()
        finally:
            self.loop.close()

    def _settle(self) -> None:
        """Run the loop until every task has gone as far as it can."""

        async def spin() -> None:
            for _ in range(4):
                await asyncio.sleep(0)

        self.loop.run_until_complete(spin())

    def _cancel(self, caller: int) -> None:
        self.tasks[caller].cancel()
        self.cancelled.add(caller)
        self.model.leave(caller)

    def _arrive(self, priority: str) -> int:
        caller = self.model.arrive(priority)

        async def call() -> None:
            await self.gate.acquire(priority)
            self.granted.append(caller)

        self.tasks[caller] = self.loop.create_task(call(), name=f"caller-{caller}")
        return caller

    @rule(priority=classes)
    def arrive(self, priority: str) -> None:
        self._arrive(priority)
        self._settle()

    @rule(priorities=st.lists(classes, min_size=2, max_size=5))
    def arrive_together(self, priorities: list[str]) -> None:
        """Several calls in one turn of the loop: their order is the order their tasks were made in."""
        for priority in priorities:
            self._arrive(priority)
        self._settle()

    @precondition(lambda self: self.model.holder is not None)
    @rule()
    def release(self) -> None:
        self.model.release()
        self.gate.release()
        self._settle()

    @precondition(lambda self: self.model.holder is None)
    @rule()
    def release_when_nothing_holds_it(self) -> None:
        with pytest.raises(RuntimeError):
            self.gate.release()

    @precondition(lambda self: self.model.waiters)
    @rule(data=st.data(), settle=st.booleans())
    def cancel_a_waiter(self, data: st.DataObject, settle: bool) -> None:
        """A waiting call is cancelled. With *settle* false the next step runs before its task has noticed."""
        caller = data.draw(st.sampled_from([w[1] for w in self.model.waiters]))
        self._cancel(caller)
        if settle:
            self._settle()

    @precondition(lambda self: self.model.holder is not None and self.model.waiters)
    @rule()
    def cancel_the_waiter_the_gate_was_just_handed_to(self) -> None:
        """The release hands the gate to the next waiter, and that call is cancelled before it runs again: it never
        holds the gate, which passes to the one after it."""
        handed = min(self.model.waiters)[1]
        self.gate.release()
        self._cancel(handed)
        self.model.release()  # the model skips the cancelled caller: the gate goes to the next in line
        self._settle()

    @precondition(lambda self: self.model.holder is not None and self.model.waiters)
    @rule(data=st.data())
    def cancel_some_waiters_then_release(self, data: st.DataObject) -> None:
        """Waiters cancelled in the same turn as the release are skipped by it."""
        waiting = [w[1] for w in self.model.waiters]
        for caller in data.draw(st.lists(st.sampled_from(waiting), min_size=1, unique=True)):
            self._cancel(caller)
        self.model.release()
        self.gate.release()
        self._settle()

    @rule(priority=unknown_classes)
    def an_unknown_class_is_refused(self, priority: str) -> None:
        with pytest.raises(ValueError):
            self.loop.run_until_complete(self.gate.acquire(priority))

    def check(self) -> None:
        assert self.granted == self.model.granted  # by class, then arrival; no one twice, no one early
        for caller, task in self.tasks.items():
            if caller in self.cancelled:
                # A cancelled waiter was never granted the gate, and its call ends as cancelled, nothing else.
                assert caller not in self.granted
                assert not task.done() or task.cancelled()
            elif caller in self.granted:
                assert task.done() and task.exception() is None
            else:
                assert not task.done()  # still waiting
        assert set(self.gate.waiting()) == set(CLASSES)

    @invariant()
    def the_gate_agrees_with_the_model(self) -> None:
        self.check()
        if all(self.tasks[c].done() for c in self.cancelled):
            assert self.gate.waiting() == self.model.waiting()
        else:
            # A waiter cancelled a moment ago is still counted until its task runs (the next step may come first);
            # no one else is, and no one is missing.
            counted, want = self.gate.waiting(), self.model.waiting()
            pending = [c for c in self.cancelled if not self.tasks[c].done()]
            assert all(want[c] <= counted[c] for c in CLASSES)
            assert sum(counted.values()) - sum(want.values()) <= len(pending)


def test_the_async_gate_grants_by_class_then_arrival_and_survives_any_cancellation() -> None:
    run_state_machine_as_test(AsyncGateQueue, settings=settings(stateful_step_count=40, deadline=None))
