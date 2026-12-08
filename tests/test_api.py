"""The JSON API: endpoints, the encoded run and its slices, request checks, handle()."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from worldline import Fault, __version__, api
from worldline import scenario as registry
from worldline.rng import Rng
from worldline.scenario import Plan, Scenario
from worldline.systems.counter import LOST_UPDATE
from worldline.systems.raft import CATALOGUE, STALE_READ
from worldline.systems.raft.scenarios import RAFT, STALE_READ_SCENARIO
from worldline.trace import CUT, DEAD, DROPPED, SENT

ROOT = Path(__file__).resolve().parent.parent


async def idle(ctx):
    return None


class CasFails(Scenario):
    """Fails exactly when its plan holds a cas, so shrinking must keep that operation alone."""

    name = "test-api-cas-fails"
    nodes = 1
    clients = 2
    duration_us = 100_000

    def workload(self, rng):
        return [
            (10_000, 0, "put", "x", 7),
            (20_000, 1, "get", "x", None),
            (30_000, 0, "cas", "x", (7, 9)),
        ]

    def build(self, world, plan):
        world.add_node(idle)
        for _ in range(self.clients):
            world.add_client(idle)
        return plan

    def check(self, world, plan):
        if any(kind == "cas" for _at_us, _client, kind, _key, _arg in plan.ops):
            world.fail("cas-planned", "the plan holds a cas")


class Unbuildable(Scenario):
    name = "test-api-unbuildable"

    def build(self, world, plan):
        raise RuntimeError("this scenario cannot be built")


CAS_FAILS = registry.register(CasFails())
registry.register(Unbuildable())

#: Seed 55 of the raft scenario passes, and shows every message fate, crashes,
#: partitions, bursts of loss and operations that gave up.
SEED = 55

#: Arrays whose rows start with their time.
DATED = ("roles", "lifecycle", "network", "commits", "votes", "notes", "other")
#: Arrays whose rows start with an id, and the column of the time that dates a row.
KEYED = {"messages": 1, "ops": 5}
EVENT_ARRAYS = (*KEYED, *DATED)


def merge(held: dict, update: dict, from_us: int) -> dict:
    """What a client holds after merging ``update``, asked for with ``from_us``, into ``held``.

    The merge that :func:`worldline.api.encode_run` documents, written as a client would.
    """
    merged = dict(update)
    for name in DATED:
        merged[name] = [row for row in held[name] if row[0] < from_us] + update[name]
    for name, dated_by in KEYED.items():
        rows = {row[0]: row for row in held[name] if row[dated_by] < from_us}
        for row in update[name]:
            rows[row[0]] = row  # a known id keeps its place; a new one goes at the end
        merged[name] = list(rows.values())
    return merged


def floats_in(value) -> list[float]:
    if isinstance(value, float):
        return [value]
    if isinstance(value, (list, tuple)):
        return [found for item in value for found in floats_in(item)]
    return []


def assert_plain_json(response: dict) -> None:
    """The response is exactly what JSON gives back, and no event row in it holds a float."""
    assert json.loads(json.dumps(response, allow_nan=False)) == response
    encoded = response.get("run", response)
    for name in EVENT_ARRAYS:
        for row in encoded.get(name, []):
            assert not floats_in(row), (name, row)


def without_live(encoded: dict) -> dict:
    return {key: value for key, value in encoded.items() if key != "live"}


@pytest.fixture(scope="module")
def raft_run():
    """The raft scenario's run of :data:`SEED` with its trace, and its encoding."""
    return RAFT.run(SEED, keep_trace=True), api.run({"scenario": RAFT.name, "seed": SEED})


# ── scenarios ─────────────────────────────────────────────────────────────


def test_scenarios_lists_every_registered_scenario_in_registration_order():
    response = api.scenarios()
    assert_plain_json(response)
    assert response["version"] == __version__
    assert [entry["name"] for entry in response["scenarios"]] == registry.names()
    by_name = {entry["name"]: entry for entry in response["scenarios"]}
    assert by_name["counter-lost-update"] == {
        "name": "counter-lost-update",
        "title": LOST_UPDATE.title,
        "description": LOST_UPDATE.description,
        "nodes": 1,
        "clients": 3,
        "duration_us": 5_000_000,
        "bug": None,
    }
    bug = CATALOGUE[STALE_READ]
    assert by_name[STALE_READ_SCENARIO.name]["bug"] == {
        "id": "stale-read",
        "title": bug.title,
        "rule": bug.rule,
        "story": list(bug.story),
        "fix": bug.fix,
    }
    assert api.scenarios({}) == response


def test_importing_the_api_registers_every_scenario_that_ships():
    """A process that imports the API and nothing else finds every built-in scenario."""
    script = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); from worldline import api;"
        "print(json.dumps(api.scenarios()))"
    )
    out = subprocess.run(
        [sys.executable, "-c", script, str(ROOT)],
        capture_output=True, text=True, cwd=ROOT, check=True,
    )
    listed = {entry["name"]: entry["bug"] for entry in json.loads(out.stdout)["scenarios"]}
    assert list(listed) == [
        "counter-lost-update", "counter-atomic", "raft", "raft-ack-before-fsync",
        "raft-commit-any-term", "raft-vote-without-log-check", "raft-truncate-on-append",
        "raft-stale-read", "raft-no-dedup", "raft-live",
    ]
    bugs = {name: bug["id"] for name, bug in listed.items() if bug is not None}
    assert bugs == {f"raft-{bug_id}": bug_id for bug_id in CATALOGUE}


def test_plans_of_the_built_in_scenarios_are_accepted_back():
    """Every plan the API hands out passes its checks when a client sends it back."""
    for name in registry.names():
        scenario = registry.get(name)
        if not type(scenario).__module__.startswith("worldline."):
            continue  # defined by a test
        for seed in range(20):
            plan = scenario.plan(seed).to_json()
            request = {"scenario": scenario.name, "seed": seed, "until_us": 0, "trace": False}
            echoed = api.run({**request, "plan": json.loads(json.dumps(plan))})
            assert echoed["plan"] == plan


# ── The encoded run ───────────────────────────────────────────────────────


def test_a_raft_run_is_encoded_field_by_field(raft_run):
    result, encoded = raft_run
    assert_plain_json(encoded)
    trace = result.trace

    def events(*kinds):
        return [event for event in trace if event[1] in kinds]

    assert list(encoded) == [
        "v", "scenario", "seed", "fingerprint", "duration_us", "end_us", "procs", "labels",
        "messages", "role_names", "roles", "lifecycle", "network", "commits", "votes", "notes",
        "ops", "other", "violation", "plan", "fault_text", "stats", "summary",
    ]
    assert encoded["v"] == api.FORMAT_VERSION == 1
    assert (encoded["scenario"], encoded["seed"]) == (RAFT.name, SEED)
    assert encoded["fingerprint"] == result.fingerprint
    assert encoded["duration_us"] == encoded["end_us"] == 3_000_000
    assert encoded["procs"] == [
        *({"id": pid, "name": f"n{pid + 1}", "kind": "node"} for pid in range(5)),
        *({"id": 100 + i, "name": f"c{i + 1}", "kind": "client"} for i in range(3)),
    ]

    labels = encoded["labels"]
    assert labels == list(dict.fromkeys(event[5] for event in events("msg")))
    assert sorted(labels) == [
        "AppendEntries", "AppendReply", "ClientReply", "ClientRequest", "RequestVote", "Vote",
    ]
    expected: dict[int, list] = {}
    for event in events("msg", "lost"):
        if event[1] == "msg":
            at_us, _, mid, src, dst, label, tag, arrive_us, fate = event
            expected[mid] = [mid, at_us, arrive_us, src, dst, labels.index(label), tag, fate]
        else:
            expected[event[2]][7] = event[3]
    messages = encoded["messages"]
    assert messages == list(expected.values())
    fates = Counter(row[7] for row in messages)
    assert set(fates) == {SENT, DROPPED, CUT, DEAD}
    for _mid, send_us, arrive_us, _src, _dst, _label, _tag, fate in messages:
        if fate == DROPPED:
            assert arrive_us == -1
        elif fate in (SENT, DEAD):
            assert arrive_us >= send_us + 2_000
    stats = encoded["stats"]
    assert len(messages) == stats["messages"]
    assert len(messages) - fates[SENT] == stats["lost"]
    arrived = [row for row in messages if row[7] == SENT and row[2] <= encoded["end_us"]]
    assert len(arrived) == stats["delivered"]

    role_names = encoded["role_names"]
    assert role_names == list(api.ROLE_NAMES) == ["follower", "candidate", "leader"]
    assert encoded["roles"] == [
        [at_us, pid, role_names.index(role), term] for at_us, _, pid, role, term in events("role")
    ]
    lifecycle = encoded["lifecycle"]
    assert lifecycle == [
        [at_us, pid, 0 if kind == "crash" else 1] for at_us, kind, pid in events("crash", "restart")
    ]
    assert {up for _, _, up in lifecycle} == {0, 1}
    network = encoded["network"]
    assert network == [list(e) for e in events("partition", "heal", "cut", "mend", "netcfg")]
    assert {row[1] for row in network} == {"partition", "heal", "netcfg"}
    assert encoded["commits"] == [[at_us, *fields] for at_us, _, *fields in events("commit")]
    assert encoded["votes"] == [[at_us, *fields] for at_us, _, *fields in events("vote")]
    assert encoded["notes"] == [[at_us, *fields] for at_us, _, *fields in events("note")]
    assert encoded["commits"] and encoded["votes"] and encoded["notes"]
    assert encoded["ops"] == [op.to_json() for op in result.history]
    assert len(encoded["ops"]) == 40
    assert {row[7] for row in encoded["ops"]} == {"ok", "info"}
    assert encoded["other"] == []

    assert encoded["violation"] is None
    assert Plan.from_json(json.loads(json.dumps(encoded["plan"]))) == result.plan
    assert encoded["fault_text"] == [fault.describe(result.names) for fault in result.plan.faults]
    assert any(text.startswith("crash the leader for ") for text in encoded["fault_text"])
    assert encoded["stats"] == result.stats
    assert encoded["summary"] == result.summary


def test_a_counter_run_is_encoded_with_its_violation():
    encoded = api.run({"scenario": "counter-lost-update", "seed": 2})
    assert_plain_json(encoded)
    title = "counter is 8 after 9 acknowledged increments"
    assert encoded["violation"] == {
        "kind": "lost-update",
        "title": title,
        "detail": encoded["violation"]["detail"],
        "at_us": 5_000_000,
        "evidence": {"counter": 8, "acked": 9},
    }
    assert encoded["end_us"] == encoded["duration_us"] == 5_000_000
    assert encoded["other"] == [[5_000_000, "violation", "lost-update", title]]
    assert encoded["procs"] == [
        {"id": 0, "name": "n1", "kind": "node"},
        *({"id": 100 + i, "name": f"c{i + 1}", "kind": "client"} for i in range(3)),
    ]
    assert encoded["labels"] == ["Read", "Reply", "Write"]
    assert {(row[6], row[7]) for row in encoded["messages"]} == {(-1, SENT)}  # no term, none lost
    assert encoded["role_names"] == list(api.ROLE_NAMES) and encoded["roles"] == []
    for name in ("lifecycle", "network", "commits", "votes"):
        assert encoded[name] == []
    assert len(encoded["notes"]) == 9
    assert all(re.fullmatch(r"read \d+, will write \d+", text) for _, _, text in encoded["notes"])
    assert len(encoded["ops"]) == 9
    assert all(row[2:5] == ["incr", "counter", None] and row[7] == "ok" for row in encoded["ops"])
    assert encoded["plan"]["faults"] == [] and encoded["fault_text"] == []
    assert encoded["summary"] == {"counter": 8, "acked": 9}


def test_without_the_trace_a_run_is_encoded_without_its_event_arrays(raft_run):
    _, full = raft_run
    lean = api.run({"scenario": RAFT.name, "seed": SEED, "trace": False})
    assert list(lean) == [
        "v", "scenario", "seed", "fingerprint", "duration_us", "end_us", "procs", "violation",
        "plan", "fault_text", "stats", "summary",
    ]
    assert lean == {key: full[key] for key in lean}


def test_slices_merged_by_a_client_rebuild_the_whole_encoding(raft_run):
    _, full = raft_run
    # Cut once while a message that will be lost is in flight, and later while an
    # operation is waiting for its answer.
    in_flight = next(row for row in full["messages"] if row[7] in (CUT, DEAD) and row[2] > 0)
    first_cut = in_flight[1] + 1
    waiting = next(row for row in full["ops"] if row[5] > first_cut and row[6] - row[5] > 100_000)
    second_cut = waiting[5] + 1

    request = {"scenario": RAFT.name, "seed": SEED}
    held = api.run({**request, "until_us": first_cut})
    assert [row[7] for row in held["messages"] if row[0] == in_flight[0]] == [SENT]
    assert full["labels"][: len(held["labels"])] == held["labels"]

    middle = api.run({**request, "from_us": first_cut, "until_us": second_cut})
    assert any(row[1] < first_cut <= row[2] for row in middle["messages"])
    assert len(middle["messages"]) < len(full["messages"])
    held = merge(held, middle, first_cut)
    assert [row[6] for row in held["ops"] if row[0] == waiting[0]] == [-1]

    rest = api.run({**request, "from_us": second_cut})
    assert any(row[5] < second_cut for row in rest["ops"])
    assert merge(held, rest, second_cut) == full


@pytest.mark.skipif(not os.environ.get("WORLDLINE_SOAK"), reason="soak test: set WORLDLINE_SOAK=1")
def test_soak_slices_rebuild_the_whole_encoding_for_many_seeds_and_cuts():
    for seed in range(300):
        request = {"scenario": RAFT.name, "seed": seed}
        full = api.run(request)
        rng = Rng(seed, "cuts")
        cuts = sorted(rng.randint(1, full["end_us"]) for _ in range(3))
        held = api.run({**request, "until_us": cuts[0]})
        for cut, until_us in zip(cuts, [*cuts[1:], None], strict=True):
            window = {**request, "from_us": cut}
            if until_us is not None:
                window["until_us"] = until_us
            held = merge(held, api.run(window), cut)
        assert held == full, seed


# ── explore and shrink ────────────────────────────────────────────────────


def test_explore_reports_every_seed_it_ran_and_the_first_failure():
    found = api.explore(
        {"scenario": "counter-lost-update", "seed_start": 0, "count": 50, "stop_after": 1}
    )
    assert_plain_json(found)
    assert list(found) == ["scenario", "seed_start", "tried", "elapsed_ms", "runs", "first_failure"]
    assert (found["scenario"], found["seed_start"], found["tried"]) == ("counter-lost-update", 0, 3)
    assert found["first_failure"] == 2
    assert [(run["seed"], run["ok"], run["kind"]) for run in found["runs"]] == [
        (0, True, None), (1, True, None), (2, False, "lost-update"),
    ]
    rerun = api.run({"scenario": "counter-lost-update", "seed": 2, "trace": False})
    assert found["runs"][2]["fingerprint"] == rerun["fingerprint"]

    passing = api.explore({"scenario": "counter-atomic", "seed_start": 100, "count": 20})
    assert passing["first_failure"] is None and passing["tried"] == 20
    assert [run["seed"] for run in passing["runs"]] == list(range(100, 120))

    hurried = api.explore(
        {"scenario": "counter-atomic", "seed_start": 0, "count": 500, "time_budget_ms": 1}
    )
    assert 1 <= hurried["tried"] < 500


def test_shrink_keeps_what_the_failure_needs_and_describes_the_original_plan():
    steps: list[dict] = []
    shrunk = api.shrink({"scenario": CAS_FAILS.name, "seed": 0}, on_step=steps.append)
    assert_plain_json(shrunk)
    assert shrunk["kind"] == "cas-planned"
    assert shrunk["op_text"] == ["c1 put x = 7", "c2 get x", "c1 cas x 7 -> 9"]
    assert shrunk["kept_ops"] == [2] and shrunk["fault_text"] == []
    assert steps == shrunk["steps"] and steps
    assert shrunk["run"]["plan"] == shrunk["minimal"]
    assert shrunk["run"]["violation"]["kind"] == "cas-planned"

    counter = api.shrink({"scenario": "counter-lost-update", "seed": 2, "max_runs": 50})
    assert_plain_json(counter)
    assert len(counter["op_text"]) == 9
    assert all(re.fullmatch(r"c[123] incr counter", text) for text in counter["op_text"])
    assert len(counter["kept_ops"]) == 2 and counter["runs"] <= 50
    assert counter["run"]["violation"]["kind"] == "lost-update"
    assert len(counter["run"]["ops"]) == 2


# ── live ──────────────────────────────────────────────────────────────────


def test_live_equals_run_with_the_same_plan():
    faults = [
        [900_000, "crash", "leader", 300_000],
        [400_000, "isolate", 1, 200_000],
        [900_000, "loss", 200_000, 100_000],  # same instant as the crash: stays after it
    ]
    window = {"from_us": 500_000, "until_us": 1_100_000}
    lived = api.live({"scenario": RAFT.name, "seed": SEED, "faults": faults, **window})
    assert_plain_json(lived)
    schedule = (Fault.from_json(faults[1]), Fault.from_json(faults[0]), Fault.from_json(faults[2]))
    plan = RAFT.plan(SEED).with_(faults=schedule)
    ran = api.run({"scenario": RAFT.name, "seed": SEED, "plan": plan.to_json(), **window})
    assert without_live(lived) == ran
    assert lived["end_us"] == 1_100_000

    # The check covers every operation invoked so far, those still waiting included:
    # at 1.1 s, operations begun around the leader's crash are still waiting for an answer.
    invoked = api.run({"scenario": RAFT.name, "seed": SEED, "plan": plan.to_json(),
                       "until_us": window["until_us"]})["ops"]
    assert any(row[6] == -1 for row in invoked)
    assert lived["live"] == {
        "checked_ops": len(invoked), "linearizable": True, "exhausted": False, "message": "",
    }

    past_the_end = {"faults": [], "from_us": 2_500_000, "until_us": 9_000_000}
    assert api.live({"scenario": RAFT.name, "seed": SEED, **past_the_end})["end_us"] == 3_000_000


def test_live_steps_through_raft_live_unless_told_otherwise():
    lived = api.live({"seed": 0, "faults": [], "from_us": 0, "until_us": 1_000_000})
    assert lived["scenario"] == api.LIVE_SCENARIO == "raft-live"
    assert lived["end_us"] == 1_000_000 and lived["duration_us"] == 60_000_000
    assert lived["live"]["linearizable"] and lived["live"]["checked_ops"] > 0


def test_live_refuses_a_scenario_whose_operations_the_checker_does_not_model():
    window = {"faults": [], "from_us": 0, "until_us": 1_000_000}
    with pytest.raises(ValueError, match="'incr'"):
        api.live({"scenario": "counter-lost-update", "seed": 2, **window})


def test_live_windows_with_a_fault_added_on_the_way_rebuild_the_run_of_the_final_plan():
    crash = [1_000_000, "crash", "leader", 400_000]  # placed at the start of the second window
    request = {"scenario": RAFT.name, "seed": SEED}
    held = api.live({**request, "faults": [], "from_us": 0, "until_us": 1_000_000})
    for from_us in (1_000_000, 2_000_000):
        window = {"faults": [crash], "from_us": from_us, "until_us": from_us + 1_000_000}
        held = merge(held, api.live({**request, **window}), from_us)
    final = RAFT.plan(SEED).with_(faults=(Fault.from_json(crash),))
    assert without_live(held) == api.run({**request, "plan": final.to_json()})


# ── Checks on requests ────────────────────────────────────────────────────

RUN = {"scenario": RAFT.name, "seed": SEED}
EXPLORE = {"scenario": "counter-atomic", "seed_start": 0, "count": 5}
SHRINK = {"scenario": "counter-lost-update", "seed": 2}
LIVE = {"scenario": RAFT.name, "seed": SEED, "faults": [], "from_us": 0, "until_us": 1_000_000}


def plan_with(**changes) -> dict:
    return {**RUN, "plan": {**RAFT.plan(SEED).to_json(), **changes}}


def net_with(**changes) -> dict:
    net = {"latency_us": [2_000, 12_000], "drop_rate": 0.0, "duplicate_rate": 0.0}
    return plan_with(net={**net, **changes})


def without(request: dict, name: str) -> dict:
    return {key: value for key, value in request.items() if key != name}


REJECTED = [
    ("scenarios", {"verbose": True}, "the request has an unknown field 'verbose' (expected: none)"),
    ("run", [RUN], "the request must be an object, not an array"),
    ("run", {"seed": 0}, "scenario is required"),
    ("run", {**RUN, "scenario": 7}, "scenario must be a string, not an integer"),
    ("run", {**RUN, "scenario": "nope"}, "unknown scenario 'nope' (known: counter-lost-update"),
    ("run", {**RUN, "seed": "0"}, "seed must be an integer, not a string"),
    ("run", {**RUN, "seed": True}, "seed must be an integer, not a boolean"),
    ("run", {**RUN, "seed": 1.0}, "seed must be an integer, not a floating-point number"),
    ("run", {**RUN, "seed": -1}, "seed must be between 0 and 9,007,199,254,740,991, not -1"),
    ("run", {**RUN, "seed": 2**53}, "not 9,007,199,254,740,992"),
    ("run", {**RUN, "sede": 1}, "the request has an unknown field 'sede' (expected: scenario,"),
    ("run", {**RUN, "until_us": -5}, "until_us must be between 0"),
    ("run", {**RUN, "from_us": 10, "until_us": 5}, "from_us (10) is after until_us (5)"),
    ("run", {**RUN, "trace": "yes"}, "trace must be true or false, not a string"),
    ("run", {**RUN, "plan": [1]}, "plan must be an object, not an array"),
    ("run", {**RUN, "plan": without(RAFT.plan(SEED).to_json(), "net")}, "plan.net is required"),
    ("run", plan_with(duration_us=3_000_001), "plan.duration_us must be between 1 and 3,000,000"),
    ("run", plan_with(faults=[[0, "heal"]] * 257), "plan.faults holds 257 faults; at most 256 a"),
    ("run", plan_with(faults=["crash"]), "plan.faults[0] must be an array: [at_us, kind, argu"),
    ("run", plan_with(faults=[[-1, "heal"]]), "plan.faults[0] at_us must be between 0 and 3,0"),
    ("run", plan_with(faults=[[0, "explode"]]), "plan.faults[0] has an unknown kind 'explode'"),
    ("run", plan_with(faults=[[0, "crash", 5]]), 'plan.faults[0] target must be "leader" or a n'),
    ("run", plan_with(faults=[[0, "crash", 0, 1, 2]]), "gives crash 3 arguments; it takes 1 or 2"),
    ("run", plan_with(faults=[[0, "heal", 1]]), "plan.faults[0] gives heal 1 arguments; it take"),
    ("run", plan_with(faults=[[0, "crash", 0, -1]]), "plan.faults[0] duration must be between 0"),
    ("run", plan_with(faults=[[0, "partition", [[0, 1], [1, 2]]]]), "puts process 1 in more than"),
    ("run", plan_with(faults=[[0, "partition", [[0], []]]]), "groups[1] must be a non-empty arr"),
    ("run", plan_with(faults=[[0, "cut", 0, 99]]), "second end must be a process id, a node from"),
    ("run", plan_with(faults=[[0, "loss", 1_000_001]]), "ppm must be between 0 and 1,000,000"),
    ("run", plan_with(faults=[[0, "latency", 9_000, 2]]), "hi_us must be between 9,000 and 3,0"),
    ("run", plan_with(ops=[[0, 0, "get", "x"]]), "plan.ops[0] must be an array: [at_us, client,"),
    ("run", plan_with(ops=[[0, 3, "get", "x", None]]), "plan.ops[0] client must be between 0 and"),
    ("run", plan_with(ops=[[0, 0, "", "x", None]]), "kind must be a string of 1 to 64 characters"),
    ("run", plan_with(ops=[[0, 0, "get", "k" * 65, None]]), "key is longer than 64 characters"),
    ("run", plan_with(ops=[[0, 0, "put", "x", 0.5]]), "arg must be null, a boolean, an integer o"),
    ("run", plan_with(ops=[[0, 0, "cas", "x", [0.5, 1]]]), "arg item must be null, a boolean, "),
    ("run", plan_with(ops=[[0, 0, "cas", "x", [1] * 9]]), "plan.ops[0] arg holds 9 values; at m"),
    ("run", plan_with(ops=[[0, 0, "get", "x", None]] * 501), "holds 501 operations; at most 500"),
    ("run", net_with(drop_rate=1.5), "plan.net.drop_rate must be a number from 0 to 1"),
    ("run", net_with(duplicate_rate=True), "plan.net.duplicate_rate must be a number from 0 to 1"),
    ("run", net_with(latency_us=[5]), "plan.net.latency_us must be an array: [lo_us, hi_us]"),
    ("run", net_with(jitter_us=5), "plan.net has an unknown field 'jitter_us'"),
    ("explore", without(EXPLORE, "seed_start"), "seed_start is required"),
    ("explore", {**EXPLORE, "count": 0}, "count must be between 1 and 500, not 0"),
    ("explore", {**EXPLORE, "count": 501}, "count must be between 1 and 500, not 501"),
    ("explore", {**EXPLORE, "seed_start": 2**53 - 3}, "the last seed, seed_start + count - 1, mu"),
    ("explore", {**EXPLORE, "stop_after": 0}, "stop_after must be between 1 and 500, not 0"),
    ("explore", {**EXPLORE, "time_budget_ms": 10_001}, "time_budget_ms must be between 1 and 1"),
    ("shrink", {**SHRINK, "max_runs": 2001}, "max_runs must be between 1 and 2,000, not 2,001"),
    ("shrink", {**SHRINK, "time_budget_ms": 0}, "time_budget_ms must be between 1 and 10,000"),
    ("shrink", {**SHRINK, "scenario": "counter-atomic"}, "counter-atomic seed 2 does not fail"),
    ("live", without(LIVE, "faults"), "faults is required"),
    ("live", {**LIVE, "scenario": "nope"}, "unknown scenario 'nope'"),
    ("live", {**LIVE, "from_us": -1}, "from_us must be between 0"),
    ("live", {**LIVE, "until_us": -1}, "until_us must be between 0"),
    ("live", {**LIVE, "from_us": 500, "until_us": 100}, "until_us (100) is before from_us (500)"),
    ("live", {**LIVE, "until_us": 15_000_001}, "until_us is 15,000,001 us past from_us; a windo"),
    ("live", {**LIVE, "faults": [[0, "heal"]] * 65}, "faults holds 65 faults; at most 64 are all"),
    ("live", {**LIVE, "faults": "crash"}, "faults must be an array, not a string"),
    ("live", {**LIVE, "faults": [{"at_us": 0}]}, "faults[0] must be an array: [at_us, kind, arg"),
    ("live", {**LIVE, "faults": [[-5, "crash", 0]]}, "faults[0] at_us must be between 0 and 3,0"),
    ("live", {**LIVE, "faults": [[0, "isolate", "all"]]}, 'faults[0] target must be "leader" or'),
]


@pytest.mark.parametrize(
    ("command", "payload", "message"), REJECTED, ids=[case[2] for case in REJECTED]
)
def test_requests_that_fail_a_check_are_rejected_with_a_clear_message(command, payload, message):
    endpoint = getattr(api, command)
    with pytest.raises(ValueError, match=re.escape(message)):
        endpoint(payload)


# ── handle ────────────────────────────────────────────────────────────────


def test_handle_answers_in_json_and_turns_every_failure_into_an_error():
    request = {"scenario": "counter-lost-update", "seed": 2}
    answer = api.handle("run", json.dumps(request))
    assert json.loads(answer) == json.loads(json.dumps(api.run(request)))
    assert json.loads(api.handle("scenarios", "{}")) == json.loads(json.dumps(api.scenarios()))

    failures = [
        ("launch", "{}", "unknown command 'launch' (known: scenarios, run, explore, shrink, live)"),
        (None, "{}", "unknown command None"),
        ("run", None, "the payload must be a string of JSON, not NoneType"),
        ("run", "{", "the payload is not valid JSON: Expecting property name"),
        ("run", '{"seed": NaN}', "the payload is not valid JSON: NaN is not a JSON value"),
        # How far the json module reads into this before giving up depends on
        # the Python version and the platform's stack, and so does its reason.
        ("run", "[" * 100_000, "the payload is not valid JSON: "),
        ("run", " " * 1_000_001, "the payload is 1,000,001 characters long; at most 1,000,000"),
        ("run", "[]", "the request must be an object, not an array"),
        ("run", '{"scenario": "counter-lost-update", "seed": -1}', "seed must be between 0"),
        ("run", '{"scenario": "test-api-unbuildable", "seed": 0}',
         "internal error: RuntimeError: this scenario cannot be built"),
    ]
    for command, payload, message in failures:
        reply = json.loads(api.handle(command, payload))
        assert list(reply) == ["error"] and reply["error"].startswith(message), reply


def test_a_payload_the_json_module_cannot_descend_into_says_so(monkeypatch):
    def give_up(*args, **kwargs):
        raise RecursionError

    with monkeypatch.context() as patch:
        patch.setattr(api.json, "loads", give_up)
        answer = api.handle("run", "[[1]]")
    assert json.loads(answer) == {"error": "the payload is not valid JSON: it is nested too deeply"}
