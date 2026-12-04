"""A seed is a complete description of a Raft run, in any process and however it is stepped."""

from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from worldline import Fault
from worldline.systems.raft.scenarios import LINEARIZABLE, LIVE, RAFT, STALE_READ_SCENARIO

ROOT = Path(__file__).resolve().parent.parent

#: A passing chaos run, and a failing one whose trace ends in a violation.
RUNS = ((RAFT, 3), (STALE_READ_SCENARIO, 5))


def test_same_seed_same_fingerprint():
    for scenario, seed in RUNS:
        first, second = scenario.run(seed), scenario.run(seed)
        assert first.fingerprint == second.fingerprint
        assert first.violation == second.violation and first.summary == second.summary
    assert RAFT.run(3).fingerprint != RAFT.run(4).fingerprint
    assert not STALE_READ_SCENARIO.run(5).ok


def test_fingerprint_is_identical_in_other_interpreters_with_other_hash_seeds():
    """String hashing is randomised per process; no run may depend on it."""
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from worldline.systems.raft.scenarios import RAFT, STALE_READ_SCENARIO;"
        "print(RAFT.run(3).fingerprint, STALE_READ_SCENARIO.run(5).fingerprint)"
    )
    here = " ".join(scenario.run(seed).fingerprint for scenario, seed in RUNS)
    for hash_seed in ("0", "1", "4242"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        out = subprocess.run(
            [sys.executable, "-c", script, str(ROOT)],
            capture_output=True, text=True, env=env, cwd=ROOT, check=True,
        )
        assert out.stdout.strip() == here, f"PYTHONHASHSEED={hash_seed}"


def test_a_live_session_with_injected_faults_replays_as_a_fresh_run():
    session = LIVE.open(7)
    session.advance(10_000_000)
    session.inject(Fault(12_000_000, "crash", ("leader", 1_500_000)))
    session.advance(20_000_000)
    session.inject(Fault(25_000_000, "isolate", (2, 3_000_000)))
    session.inject(Fault(25_000_000, "crash", (4, 500_000)))  # the same instant
    stepped = session.advance()
    session.close()
    assert session.finished and len(session.plan.faults) == 3

    fresh = LIVE.run(7, session.plan, keep_trace=True)
    assert fresh.fingerprint == stepped.fingerprint
    assert fresh.trace == stepped.trace
    assert stepped.ok and stepped.summary["linearizability"] == LINEARIZABLE
    assert stepped.summary["max_term"] > 1, "crashing the leader forced an election"


def test_the_live_scenario_is_a_light_steady_minute():
    plan = LIVE.plan(0)
    assert plan.faults == () and plan.duration_us == 60_000_000
    starts = [op[0] for op in plan.ops]
    assert len(starts) == 240 and {op[1] for op in plan.ops} == {0, 1}
    assert starts[0] < 2_000_000 and starts[-1] > 55_000_000
    per_ten_seconds = Counter(t // 10_000_000 for t in starts)
    assert sorted(per_ten_seconds) == list(range(6))
    assert all(20 <= count <= 60 for count in per_ten_seconds.values()), per_ten_seconds
    result = LIVE.run(0)
    assert result.ok and result.summary["ops"] == {"ok": 240, "info": 0}
    # Cheap to step through: a five-node cluster that is quiet most of the time.
    assert result.stats["messages"] < 120 * 60
