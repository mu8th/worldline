"""The correct Raft store: no violation of any kind, whatever goes wrong around it.

Every run here has all planted bugs switched off and must pass all of the
scenario's own checks: the Figure 3 properties while the run goes, the logs
compared at the end, and linearizability of the client history. On top of
those, an audit written for these tests confirms that every node that applied
a log index applied the same command there.

A few hundred seeds run by default. Set ``WORLDLINE_SOAK=1`` to run thousands.
"""

from __future__ import annotations

import os

import pytest

from worldline.faults import CHAOS, FaultProfile
from worldline.network import NetConfig
from worldline.scenario import RunResult
from worldline.systems.raft.messages import Entry
from worldline.systems.raft.node import LOG_NAME
from worldline.systems.raft.scenarios import LINEARIZABLE, RaftScenario
from worldline.trace import Event
from worldline.world import World

soak = pytest.mark.skipif(
    not os.environ.get("WORLDLINE_SOAK"), reason="set WORLDLINE_SOAK=1 to run thousands of seeds"
)

#: Harsher than CHAOS: more crashes and partitions, aimed at the leader more
#: often, on a network that loses and duplicates one message in twenty.
HARSH = FaultProfile(crash_rate=3.0, partition_rate=2.0, loss_rate=0.5, aim_at_leader=0.6)
LOSSY = NetConfig(drop_rate=0.05, duplicate_rate=0.05)
HOSTILITY = {"chaos": (CHAOS, NetConfig()), "harsh": (HARSH, LOSSY)}


def correct_cluster(nodes: int, profile: FaultProfile, net: NetConfig) -> RaftScenario:
    """The correct store with ``nodes`` nodes, under ``profile`` on ``net``."""
    scenario = RaftScenario()
    scenario.name = f"test-raft-{nodes}"
    scenario.nodes = nodes
    scenario.profile = profile
    scenario.net = net
    return scenario


class AppliedCommands:
    """Every log entry any node applied, by index, read off its log as it commits.

    A node applies the entries up to its commit index right after it reports
    the commit, so the entries between two reports of one incarnation are the
    ones it applied in between.
    """

    def __init__(self, world: World) -> None:
        self._world = world
        #: Log index -> the first entry applied there by any node.
        self.at_index: dict[int, Entry] = {}
        #: ``(index, pid)`` for every node that applied something else.
        self.disagreements: list[tuple[int, int]] = []
        self._applied: dict[tuple[int, int], int] = {}
        world.observe(self._on_event)

    def _on_event(self, event: Event) -> None:
        if event[1] != "commit":
            return
        _at_us, _kind, pid, index, _term = event
        proc = self._world.procs[pid]
        log = proc.disk.entries(LOG_NAME)
        incarnation = (pid, proc.incarnation)
        for i in range(self._applied.get(incarnation, 0) + 1, index + 1):
            if self.at_index.setdefault(i, log[i - 1]) != log[i - 1]:
                self.disagreements.append((i, pid))
        self._applied[incarnation] = index


def audited_run(scenario: RaftScenario, seed: int) -> tuple[RunResult, AppliedCommands]:
    session = scenario.open(seed, keep_trace=False)
    applied = AppliedCommands(session.world)
    try:
        return session.advance(), applied
    finally:
        session.close()


def assert_correct(scenario: RaftScenario, seeds: range) -> None:
    for seed in seeds:
        result, applied = audited_run(scenario, seed)
        violation = result.violation
        assert violation is None, f"seed {seed}: {violation.kind}: {violation.title}"
        assert result.stats["virtual_us"] == scenario.duration_us
        assert result.summary["linearizability"] == LINEARIZABLE, f"seed {seed}"
        assert not applied.disagreements, f"seed {seed}: {applied.disagreements}"
        assert applied.at_index, f"seed {seed}: nothing was ever applied"


@pytest.mark.parametrize("hostility", sorted(HOSTILITY))
@pytest.mark.parametrize("nodes", [3, 5])
def test_no_violation_of_any_kind(nodes, hostility):
    assert_correct(correct_cluster(nodes, *HOSTILITY[hostility]), range(200))


@soak
@pytest.mark.parametrize("hostility", sorted(HOSTILITY))
@pytest.mark.parametrize("nodes", [3, 5])
def test_no_violation_of_any_kind_soak(nodes, hostility):
    assert_correct(correct_cluster(nodes, *HOSTILITY[hostility]), range(200, 2200))


@pytest.mark.parametrize("nodes", [3, 5])
def test_a_calm_run_completes_every_operation(nodes):
    scenario = correct_cluster(nodes, FaultProfile(), NetConfig())
    for seed in range(20):
        summary = scenario.run(seed).summary
        assert summary["ops"] == {"ok": scenario.operations, "info": 0}, f"seed {seed}"
        assert summary["elections"] >= 1 and summary["committed"] > scenario.operations
        assert summary["linearizability"] == LINEARIZABLE


def test_the_summary_follows_the_leader():
    scenario = correct_cluster(5, CHAOS, NetConfig())
    summary = scenario.run(3).summary
    leaders = summary["leaders"]
    assert leaders[0] == [0, -1, 0]
    times = [when for when, _pid, _term in leaders]
    assert times == sorted(times)
    led = [term for _when, pid, term in leaders if pid != -1]
    assert led == sorted(set(led)) and led, "a node leads only a term later than any led before"
    assert summary["max_term"] >= led[-1]
