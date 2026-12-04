"""The counter example: a lost update found by message timing alone, and its fix."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from worldline import scenario as registry
from worldline.systems.counter import ATOMIC, LOST_UPDATE, TICK_US
from worldline.world import CLIENT_ID_BASE

ROOT = Path(__file__).resolve().parent.parent


def failing_seeds() -> list[int]:
    return [seed for seed in range(100) if not LOST_UPDATE.run(seed).ok]


def increment(at_us: int, client: int) -> tuple:
    """A planned operation: client number ``client`` adds one at ``at_us``."""
    return (at_us, client, "incr", "counter", None)


def test_both_scenarios_are_registered_on_import():
    assert registry.get("counter-lost-update") is LOST_UPDATE
    assert registry.get("counter-atomic") is ATOMIC


def test_plans_have_no_faults_and_are_the_same_for_both_scenarios():
    for seed in range(20):
        plan = LOST_UPDATE.plan(seed)
        assert plan == ATOMIC.plan(seed)
        assert plan.faults == ()
        assert plan.net.drop_rate == plan.net.duplicate_rate == 0
        assert len(plan.ops) == LOST_UPDATE.clients * LOST_UPDATE.increments
        assert all(at_us % TICK_US == 0 for at_us, *_ in plan.ops)


def test_a_lost_update_is_reported_with_its_numbers():
    result = LOST_UPDATE.run(failing_seeds()[0])
    violation = result.violation
    counter, acked = violation.evidence["counter"], violation.evidence["acked"]
    assert violation.kind == "lost-update"
    assert violation.title == f"counter is {counter} after {acked} acknowledged increments"
    assert counter < acked == len(result.plan.ops)
    assert violation.at_us == LOST_UPDATE.duration_us  # found by the check at the end
    assert result.summary == {"counter": counter, "acked": acked}


def test_the_atomic_counter_holds_where_read_then_write_loses_updates():
    seeds = failing_seeds()
    assert len(seeds) >= 3
    for seed in seeds:
        result = ATOMIC.run(seed)
        assert result.ok
        assert result.summary["counter"] == result.summary["acked"] == len(result.plan.ops)


def test_clients_run_exactly_the_operations_of_the_plan_they_are_given():
    plan = LOST_UPDATE.plan(2)
    fewer = plan.with_(ops=plan.ops[1::2])
    result = LOST_UPDATE.run(2, fewer, keep_trace=True)
    invoked = [(event[0], event[3]) for event in result.trace if event[1] == "invoke"]
    assert invoked == [(at_us, CLIENT_ID_BASE + client) for at_us, client, *_ in fewer.ops]
    assert result.summary["acked"] == len(fewer.ops)


def test_two_clients_on_one_tick_lose_an_update_whatever_the_delays():
    one_tick = (increment(TICK_US, 0), increment(TICK_US, 1))
    two_ticks = (increment(TICK_US, 0), increment(2 * TICK_US, 1))
    for seed in range(30):  # thirty different draws of message delays
        plan = LOST_UPDATE.plan(seed)
        lost = LOST_UPDATE.run(seed, plan.with_(ops=one_tick), keep_trace=True)
        assert lost.violation.title == "counter is 1 after 2 acknowledged increments"
        notes = [event[3] for event in lost.trace if event[1] == "note"]
        assert notes == ["read 0, will write 1", "read 0, will write 1"]
        assert LOST_UPDATE.run(seed, plan.with_(ops=two_ticks)).ok
        assert ATOMIC.run(seed, plan.with_(ops=one_tick)).ok


def test_fingerprints_are_the_same_in_processes_with_other_hash_seeds():
    """String hashing is randomised per process; a run must not depend on it."""
    runs = [LOST_UPDATE.run(seed) for seed in range(6)]
    assert any(not run.ok for run in runs)  # a failing run is compared too
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from worldline.systems.counter import LOST_UPDATE;"
        "print(*(LOST_UPDATE.run(seed).fingerprint for seed in range(6)))"
    )
    for hash_seed in ("0", "1"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        out = subprocess.run(
            [sys.executable, "-c", script, str(ROOT)],
            capture_output=True, text=True, env=env, cwd=ROOT, check=True,
        )
        assert out.stdout.split() == [run.fingerprint for run in runs]
