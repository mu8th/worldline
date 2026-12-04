"""Exploring: one summary per seed, and the same answer with or without worker processes."""

from __future__ import annotations

import concurrent.futures
import itertools
import json
import os
import sys

import pytest

from worldline.explore import Exploration, RunSummary, explore
from worldline.systems.counter import ATOMIC, LOST_UPDATE, LostUpdate


def seeds_of(exploration: Exploration) -> list[int]:
    return [run.seed for run in exploration.runs]


def test_explore_finds_the_lost_update_and_nothing_wrong_with_the_atomic_counter():
    found = explore(LOST_UPDATE, range(300))
    failure = found.first_failure
    assert failure is not None and not failure.ok and failure.kind == "lost-update"
    assert seeds_of(found) == list(range(failure.seed + 1))  # it stops at the first failure

    clean = explore(ATOMIC, range(300), stop_after=None)
    assert seeds_of(clean) == list(range(300))
    assert clean.failures == [] and clean.first_failure is None


def test_a_summary_is_what_a_replay_of_its_seed_shows():
    failure = explore(LOST_UPDATE, range(300)).first_failure
    replay = LOST_UPDATE.run(failure.seed)
    assert failure == RunSummary.from_result(replay, elapsed_ms=0.0)  # timing is not compared


def test_stop_after_ends_the_exploration_at_the_nth_failure():
    every = explore(LOST_UPDATE, range(100), stop_after=None)
    failing = [run.seed for run in every.failures]
    assert len(failing) >= 3
    for n in (1, 2, 3):
        found = explore(LOST_UPDATE, range(100), stop_after=n)
        assert found.runs == every.runs[: failing[n - 1] + 1]
    with pytest.raises(ValueError, match="stop_after"):
        explore(LOST_UPDATE, range(100), stop_after=0)


def test_on_result_sees_each_run_in_the_order_of_the_seeds():
    seen: list[RunSummary] = []
    found = explore(LOST_UPDATE, [39, 2, 5, 32], stop_after=None, on_result=seen.append)
    assert seen == found.runs
    assert [run.seed for run in seen] == [39, 2, 5, 32]


def test_a_time_budget_stops_starting_new_runs():
    assert explore(ATOMIC, range(100), time_budget_s=0).runs == []
    budget_s = 0.2
    found = explore(ATOMIC, itertools.count(), stop_after=None, time_budget_s=budget_s)
    assert seeds_of(found) == list(range(len(found.runs)))  # endless seeds, and yet it returned
    assert budget_s <= found.elapsed_s < budget_s + 1.0


def test_two_workers_give_the_same_summaries_as_one():
    alone = explore(LOST_UPDATE, range(40), stop_after=None)
    shared = explore(LOST_UPDATE, range(40), stop_after=None, workers=2)
    assert shared.parallel and not alone.parallel
    assert shared.runs == alone.runs  # every field but elapsed_ms
    assert len(alone.failures) >= 2

    first = explore(LOST_UPDATE, range(40), workers=2)
    assert first.runs == alone.runs[: alone.failures[0].seed + 1]
    with pytest.raises(ValueError, match="workers"):
        explore(LOST_UPDATE, range(40), workers=0)


def test_a_scenario_that_is_not_the_registered_one_runs_in_this_process():
    copy = LostUpdate()  # named like LOST_UPDATE, but not the object registered under that name
    found = explore(copy, range(10), stop_after=None, workers=2)
    assert not found.parallel
    assert found.runs == explore(LOST_UPDATE, range(10), stop_after=None).runs


def test_without_processes_the_runs_stay_in_this_process(monkeypatch):
    # CPython compiled to WebAssembly has no _multiprocessing module, so the
    # process pool cannot even be imported there.
    monkeypatch.delattr(concurrent.futures, "ProcessPoolExecutor")
    monkeypatch.setitem(sys.modules, "concurrent.futures.process", None)
    found = explore(LOST_UPDATE, range(10), stop_after=None, workers=2)
    assert not found.parallel
    assert found.runs == explore(LOST_UPDATE, range(10), stop_after=None).runs


def test_an_exploration_is_plain_json():
    found = explore(LOST_UPDATE, range(100))
    data = json.loads(json.dumps(found.to_json()))
    assert data["scenario"] == "counter-lost-update" and data["parallel"] is False
    assert [run["seed"] for run in data["runs"]] == seeds_of(found)
    assert data["runs"][-1] == found.first_failure.to_json()
    assert data["runs"][-1]["ok"] is False and data["runs"][-1]["kind"] == "lost-update"


@pytest.mark.skipif(not os.environ.get("WORLDLINE_SOAK"), reason="set WORLDLINE_SOAK=1 to run")
def test_soak_many_seeds_with_and_without_workers():
    clean = explore(ATOMIC, range(20_000), stop_after=None, workers=4)
    assert clean.parallel and clean.failures == []
    alone = explore(LOST_UPDATE, range(5_000), stop_after=None)
    assert explore(LOST_UPDATE, range(5_000), stop_after=None, workers=4).runs == alone.runs
