"""Model-based test of ``sidecar.Resident``'s lifecycle (#75): hypothesis runs random sequences of loads, leased
loads, requests, unloads and wakes, with a loader and a lease that can fail, against a small model of what each should
do, and after every step checks the resident agrees with it. No GPU and no weights: the loader, the lease and the
model are fakes.

Example tests in ``test_sidecar.py`` cover the known paths one by one; this checks that no order of them breaks what
``Resident`` documents:
- ``ready`` and ``accepting`` follow the table below, in every state, ``loading`` included
- a CPU resident never unloads; a GPU one refuses an unload with ``Busy`` while work runs, and with ``NotReady`` while
  it loads
- a load that failed keeps its reason through a refused lease and an unload, until a load succeeds
- a refused lease is ``NotReady`` with the reason kept, and never takes a loaded model away
- every request takes one lease and gives it back, and nothing is left busy

One thread drives it. "While work runs" and "while it loads" are reached from inside the fake work and the fake loader,
which call back into the resident.
"""

from __future__ import annotations

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule, run_state_machine_as_test

from argus_retina.sidecar import Busy, NotReady, Resident

# (device, state) -> (ready, accepting). ``ready``: a request would be served, which a GPU model that is unloaded
# counts as (it loads on demand). ``accepting``: a request goes on to run, which a GPU model that failed to load also
# does (the request tries the load again) while staying not ready, so its health check still reports the failure.
TABLE = {
    ("cpu", "unloaded"): (False, False),
    ("cpu", "loading"): (False, False),
    ("cpu", "cpu"): (True, True),
    ("cpu", "error"): (False, False),
    ("gpu", "unloaded"): (True, True),
    ("gpu", "loading"): (False, False),
    ("gpu", "gpu"): (True, True),
    ("gpu", "error"): (False, True),
}
LEASE_FAILURES = ("ok", "refused", "timed out")  # ok, the coordinator refusing to make a lease, a lease not granted


class LoadFailed(RuntimeError):
    pass


class WorkFailed(RuntimeError):
    pass


class ResidentLifecycle(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.resident: Resident
        self.device = "cpu"
        # What the next load and the next lease do; a rule sets them before it calls the resident.
        self.load_fails = False
        self.lease = "ok"
        self.attempt = 0
        # The fakes' own records.
        self.loads = 0  # loader calls
        self.models: list[object] = []  # every model a load returned
        self.held = 0  # leases held now
        self.leases = 0  # leases granted in all
        self.releases = 0  # release callbacks run
        self.seen_while_loading: list[tuple[str, bool, bool]] = []
        # The model: is a model loaded, the state /health names, and the kept reason as (kind, text).
        self.loaded = False
        self.state = "unloaded"
        self.reason: tuple[str, str] | None = None
        self.expected_loads = 0
        self.expected_leases = 0
        self.expected_releases = 0

    # ── the fakes ───────────────────────────────────────────────────────────

    def _loader(self) -> object:
        self.loads += 1
        resident = self.resident
        self.seen_while_loading.append((resident.state, resident.ready, resident.accepting))
        # While it loads: an admin unload or wake is refused, not queued behind the load.
        if self.device == "gpu":
            with pytest.raises(NotReady, match="loading"):
                resident.unload()
        else:
            assert resident.unload() is False
        with pytest.raises(NotReady, match="loading"):
            resident.wake()
        if self.load_fails:
            raise LoadFailed(f"load {self.attempt} failed")
        self.models.append(object())
        return self.models[-1]

    def _lease(self):  # noqa: ANN202 - a context manager, as argus_cortex.gpu's lease is
        machine = self

        class Held:
            def __enter__(self) -> None:
                if machine.lease == "timed out":
                    raise TimeoutError(f"lease {machine.attempt} timed out")
                assert machine.held == 0, "two leases held at once"
                machine.held += 1
                machine.leases += 1

            def __exit__(self, *exc_info: object) -> None:
                machine.held -= 1

        if self.lease == "refused":
            raise ConnectionError(f"lease {self.attempt} refused")
        return Held()

    def _released(self, fails: bool) -> None:
        self.releases += 1
        if fails:
            raise RuntimeError("release failed")

    @initialize(device=st.sampled_from(["cpu", "gpu"]), leased=st.booleans())
    def build(self, device: str, leased: bool) -> None:
        self.device = device
        self.release_fails = False
        self.resident = Resident(
            "Model",
            self._loader,
            {"model": "fake"},
            device=device,  # type: ignore[arg-type]
            release=lambda: self._released(self.release_fails),
            # A lease belongs to a GPU image; a CPU one has none.
            lease=self._lease if device == "gpu" and leased else None,
        )
        self.leased = device == "gpu" and leased

    # ── the model's steps ───────────────────────────────────────────────────

    def _arm(self, load_fails: bool = False, lease: str = "ok") -> None:
        self.attempt += 1
        self.load_fails, self.lease = load_fails, lease

    def _model_load(self) -> None:
        """A load: nothing when a model is loaded, else the loader runs and its outcome is the state."""
        if self.loaded:
            return
        self.expected_loads += 1
        if self.load_fails:
            self.state, self.reason = "error", ("load", f"LoadFailed: load {self.attempt} failed")
        else:
            self.loaded, self.state, self.reason = True, self.device, None

    def _model_lease(self, startup: bool = False) -> bool:
        """Whether the lease is had. A refusal is the kept reason and leaves a missing model ``unloaded``, unless a
        load failed: that reason stays. A refused *startup* lease says nothing about a model that is loaded."""
        if not self.leased or self.lease == "ok":
            self.expected_leases += self.leased
            return True
        if self.state != "error" and not (startup and self.loaded):
            self.reason = ("lease", f"lease {self.attempt} {self.lease}")
            if not self.loaded:
                self.state = "unloaded"
        return False

    # ── rules ───────────────────────────────────────────────────────────────

    @rule(fails=st.booleans())
    def load(self, fails: bool) -> None:
        self._arm(load_fails=fails)
        self.resident.load()  # never raises: the failure is reported on /health
        self._model_load()

    @rule(fails=st.booleans(), lease=st.sampled_from(LEASE_FAILURES))
    def load_leased(self, fails: bool, lease: str) -> None:
        self._arm(load_fails=fails, lease=lease)
        self.resident.load_leased()  # the startup load: never raises either
        if self._model_lease(startup=True):
            self._model_load()

    @rule(fails=st.booleans(), lease=st.sampled_from(LEASE_FAILURES), work_fails=st.booleans())
    def run(self, fails: bool, lease: str, work_fails: bool) -> None:
        self._arm(load_fails=fails, lease=lease)
        resident = self.resident
        ran: list[object] = []

        def work(model: object) -> str:
            ran.append(model)
            # While work runs: the resident is busy, holds its one lease, and refuses an unload.
            assert resident.health()["busy"] is True and resident.health()["idle_s"] is None
            assert self.held == (1 if self.leased else 0)
            if self.device == "gpu":
                with pytest.raises(Busy) as busy:
                    resident.unload()
                assert busy.value.active == 1
            else:
                assert resident.unload() is False
            resident.wake()  # loaded already: nothing to do, and not an error
            if work_fails:
                raise WorkFailed("the model raised")
            return "done"

        if not self._model_lease():
            with pytest.raises(NotReady, match="no GPU lease"):
                resident.run(work)
            assert not ran
            return
        if not self.loaded and self.device == "gpu":  # unloaded or failed: a GPU model loads again on a request
            self._model_load()
        if not self.loaded:
            with pytest.raises(NotReady, match=f"Model is {self.state}"):
                resident.run(work)
            assert not ran
            return
        self.reason = None  # the lease was had and the model is there: an earlier refusal no longer applies
        if work_fails:
            with pytest.raises(WorkFailed):  # the model's own error, as itself
                resident.run(work)
        else:
            assert resident.run(work) == "done"
        assert ran == [self.models[-1]]  # the work ran once, on the model the last load returned

    @rule(release_fails=st.booleans())
    def unload(self, release_fails: bool) -> None:
        self.release_fails = release_fails
        freed = self.resident.unload()
        if self.device == "cpu":
            assert freed is False  # a CPU image never unloads
            return
        assert freed is self.loaded
        if self.loaded:
            self.expected_releases += 1  # a failing release is logged; the model stays dropped
            self.loaded, self.state, self.reason = False, "unloaded", None
        elif self.state != "error":  # nothing freed from a failed load: its failure stays reported
            self.state, self.reason = "unloaded", None

    @rule(fails=st.booleans())
    def wake(self, fails: bool) -> None:
        if self.device == "cpu" and self.state == "error":
            # A failed CPU load is not retried: wake() refuses and leaves the reason.
            with pytest.raises(NotReady, match="error"):
                self.resident.wake()
            return
        self._arm(load_fails=fails)
        was_loaded = self.loaded
        self._model_load()
        if self.loaded:
            self.resident.wake()  # takes no lease: argus-iris made the room itself
            assert was_loaded or self.reason is None
        else:
            with pytest.raises(NotReady, match=f"load {self.attempt} failed"):
                self.resident.wake()

    @rule(priority=st.text(max_size=8).filter(lambda p: p not in ("realtime", "interactive", "batch", "background")))
    def run_with_an_unknown_priority(self, priority: str) -> None:
        with pytest.raises(ValueError):
            self.resident.run(lambda model: "done", priority)

    # ── invariants ──────────────────────────────────────────────────────────

    @invariant()
    def state_and_reason_match_the_model(self) -> None:
        resident = self.resident
        assert resident.state == self.state
        if self.reason is None:
            assert resident.error == ""
        elif self.reason[0] == "load":
            assert resident.error == self.reason[1]
        else:
            assert resident.error.startswith("no GPU lease") and resident.error.endswith(self.reason[1])
        assert (resident._model is not None) is self.loaded
        assert self.loaded == (self.state in ("cpu", "gpu"))
        if self.device == "cpu":
            assert self.state != "gpu"
            assert self.loaded or not self.models  # a CPU model, once loaded, is never dropped

    @invariant()
    def ready_and_accepting_follow_the_table(self) -> None:
        resident = self.resident
        assert (resident.ready, resident.accepting) == TABLE[(self.device, resident.state)]
        for state, ready, accepting in self.seen_while_loading:
            assert state == "loading" and (ready, accepting) == TABLE[(self.device, "loading")]

    @invariant()
    def health_says_the_same(self) -> None:
        body = self.resident.health()
        assert body["model_state"] == self.state and body["device"] == self.device
        assert body.get("error", "") == self.resident.error  # the key is there only with a reason
        assert ("error" in body) == (self.reason is not None)
        assert (body["idle_s"] is not None) == self.loaded

    @invariant()
    def nothing_is_left_busy_or_leased(self) -> None:
        assert self.resident._busy == 0 and self.resident.health()["busy"] is False
        assert self.held == 0
        assert sum(self.resident.health()["queued"].values()) == 0
        # The lock is free again: an unload is answered, not refused as busy.
        assert self.resident._lock.acquire(blocking=False) is True
        self.resident._lock.release()

    @invariant()
    def the_fakes_were_called_as_often_as_the_model_expects(self) -> None:
        assert self.loads == self.expected_loads
        assert self.leases == self.expected_leases
        assert self.releases == self.expected_releases


def test_no_sequence_of_loads_requests_unloads_and_wakes_breaks_the_resident() -> None:
    run_state_machine_as_test(ResidentLifecycle, settings=settings(stateful_step_count=40, deadline=None))
