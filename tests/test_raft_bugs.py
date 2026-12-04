"""The planted bugs: each is one marked mistake, and its scenario finds it fast and honestly.

Fast: exploring seeds from 0 reaches a failing seed within a stated bound, and
the failure is the kind of violation the bug causes. Honestly: the same
scenario with the bug switched off passes every seed of a few hundred (thousands
with ``WORLDLINE_SOAK=1``), so what the settings provoke is the bug and not
something any implementation would fail.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from worldline import scenario as registry
from worldline.explore import explore
from worldline.systems import raft
from worldline.systems.raft import (
    ACK_BEFORE_FSYNC,
    CATALOGUE,
    COMMIT_ANY_TERM,
    ELECTION_SAFETY,
    LEADER_COMPLETENESS,
    NO_DEDUP,
    STALE_READ,
    TRUNCATE_ON_APPEND,
    VOTE_WITHOUT_LOG_CHECK,
)
from worldline.systems.raft.scenarios import (
    BUG_SCENARIOS,
    LINEARIZABILITY,
    LINEARIZABLE,
    LIVE,
    RAFT,
)

soak = pytest.mark.skipif(
    not os.environ.get("WORLDLINE_SOAK"), reason="set WORLDLINE_SOAK=1 to run thousands of seeds"
)

#: Each bug's scenario fails within this many seeds, counting from 0.
SEED_BOUND = 50

#: The violations each bug can cause. Losing an acknowledged vote breaks
#: election safety; losing an acknowledged entry breaks leader completeness.
EXPECTED_KINDS = {
    ACK_BEFORE_FSYNC: {LEADER_COMPLETENESS, ELECTION_SAFETY},
    COMMIT_ANY_TERM: {LEADER_COMPLETENESS},
    VOTE_WITHOUT_LOG_CHECK: {LEADER_COMPLETENESS},
    TRUNCATE_ON_APPEND: {LEADER_COMPLETENESS},
    STALE_READ: {LINEARIZABILITY},
    NO_DEDUP: {LINEARIZABILITY},
}

BUG_IDS = list(CATALOGUE)


def test_every_bug_is_one_marked_place_in_the_code():
    package = Path(raft.__file__).parent
    source = "\n".join(path.read_text(encoding="utf-8") for path in package.glob("*.py"))
    for bug_id in CATALOGUE:
        assert source.count(f"# BUG {bug_id}:") == 1, bug_id


def test_every_bug_is_described_for_a_person():
    for bug_id, bug in CATALOGUE.items():
        assert bug.id == bug_id
        assert bug.title and bug.rule and bug.fix
        assert len(bug.story) >= 3 and all(bug.story)
        assert "Figure" in bug.rule or "Section" in bug.rule


def test_every_bug_has_a_registered_scenario():
    assert set(BUG_SCENARIOS) == set(CATALOGUE) == set(EXPECTED_KINDS)
    for bug_id, scenario in BUG_SCENARIOS.items():
        assert registry.get(f"raft-{bug_id}") is scenario
        assert scenario.bug is CATALOGUE[bug_id]
        assert scenario.config.bugs == {bug_id}
        assert scenario.title and scenario.description
    for scenario in (RAFT, LIVE):
        assert registry.get(scenario.name) is scenario
        assert scenario.bug is None and not scenario.config.bugs


@pytest.mark.parametrize("bug_id", BUG_IDS)
def test_the_scenario_finds_its_bug_within_the_bound(bug_id):
    scenario = BUG_SCENARIOS[bug_id]
    found = explore(scenario, range(SEED_BOUND), stop_after=1)
    first = found.first_failure
    assert first is not None, f"{scenario.name}: no failure in {SEED_BOUND} seeds"
    assert first.kind in EXPECTED_KINDS[bug_id], f"{scenario.name} seed {first.seed}: {first.title}"
    # The seed brings the whole run back, and its report is plain data.
    replay = scenario.run(first.seed)
    assert replay.fingerprint == first.fingerprint
    report = json.loads(json.dumps(replay.violation.to_json()))
    assert report["kind"] == first.kind and report["evidence"]


def test_the_fixed_twin_differs_only_in_the_bug():
    for scenario in BUG_SCENARIOS.values():
        twin = scenario.fixed()
        assert twin.bug is None and not twin.config.bugs
        assert replace(twin.config, bugs=scenario.config.bugs) == scenario.config
        # Same faults, operations, duration and network for every seed.
        assert twin.plan(11) == scenario.plan(11)
        assert (twin.nodes, twin.clients, twin.disk) == (
            scenario.nodes,
            scenario.clients,
            scenario.disk,
        )


def assert_fixed_twin_passes(bug_id: str, seeds: range) -> None:
    twin = BUG_SCENARIOS[bug_id].fixed()
    found = explore(twin, seeds, stop_after=1)
    first = found.first_failure
    assert first is None, f"{twin.name} seed {first.seed}: {first.kind}: {first.title}"
    assert all(run.summary["linearizability"] == LINEARIZABLE for run in found.runs)


@pytest.mark.parametrize("bug_id", BUG_IDS)
def test_the_correct_code_passes_the_scenarios_settings(bug_id):
    assert_fixed_twin_passes(bug_id, range(200))


@soak
@pytest.mark.parametrize("bug_id", BUG_IDS)
def test_the_correct_code_passes_the_scenarios_settings_soak(bug_id):
    assert_fixed_twin_passes(bug_id, range(200, 2200))
