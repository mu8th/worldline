"""Scenario: seed -> plan -> run, and plans as replaceable data."""

from __future__ import annotations

import json

import pytest

from worldline import Fault, NetConfig, Trace
from worldline import scenario as registry
from worldline.faults import FaultProfile
from worldline.scenario import Plan, Scenario


class Relay(Scenario):
    """Clients send numbers to node 0; it must end up having seen all of them."""

    name = "test-relay"
    title = "Relay"
    nodes = 2
    clients = 1
    duration_us = 500_000
    profile = FaultProfile(crash_rate=4.0, crash_us=(20_000, 60_000))

    def workload(self, rng):
        return [(10_000 * (i + 1), 0, "send", "n", i) for i in range(20)]

    def build(self, world, plan):
        seen: list[int] = []

        async def node(ctx):
            while True:
                _src, value = await ctx.recv()
                seen.append(value)

        async def client(ctx):
            for at_us, _client, _kind, _key, arg in plan.ops:
                if at_us > ctx.now_us():
                    await ctx.sleep_us(at_us - ctx.now_us())
                ctx.send(0, arg)

        for _ in range(self.nodes):
            world.add_node(node)
        world.add_client(client)
        return seen

    def check(self, world, state):
        missing = sorted(set(range(20)) - set(state))
        if missing:
            world.fail("lost-message", f"node n1 never saw {len(missing)} values",
                       missing=missing)

    def summarize(self, world, state):
        return {"seen": len(state)}


class CrashIsFatal(Scenario):
    """Three idle nodes. The run fails the moment one of them crashes."""

    name = "test-crash-is-fatal"
    nodes = 3

    def build(self, world, plan):
        async def node(ctx):
            await ctx.recv()

        def watch(event):
            if event[1] == "crash":
                world.fail("crash", f"process {event[2]} crashed")

        for _ in range(self.nodes):
            world.add_node(node)
        world.observe(watch)


def test_plan_is_a_pure_function_of_the_seed():
    scenario = Relay()
    assert scenario.plan(5) == scenario.plan(5)
    assert scenario.plan(5) != scenario.plan(6)
    assert len(scenario.plan(5).ops) == 20


def test_run_reports_violation_fingerprint_and_summary():
    scenario = Relay()
    results = [scenario.run(seed) for seed in range(30)]
    failed = [r for r in results if not r.ok]
    assert failed, "a crashing node loses messages for some seed"
    first = failed[0]
    assert first.violation.kind == "lost-message"
    assert first.summary["seen"] < 20
    assert first.trace is None and first.history is None
    again = scenario.run(first.seed, keep_trace=True)
    assert again.fingerprint == first.fingerprint
    assert again.trace[-1][1] == "violation"
    assert again.names == {0: "n1", 1: "n2", 100: "c1"}


def test_a_given_plan_overrides_the_seeds_plan():
    scenario = Relay()
    seed = next(s for s in range(30) if not scenario.run(s).ok)
    calm = scenario.plan(seed).with_(faults=())
    assert scenario.run(seed, calm).ok
    one_fault = calm.with_(faults=(Fault(95_000, "crash", (0, 30_000)),))
    result = scenario.run(seed, one_fault)
    assert not result.ok and result.plan is one_fault


def test_stopping_early_skips_the_final_check():
    scenario = Relay()
    seed = next(s for s in range(30) if not scenario.run(s).ok)
    partial = scenario.run(seed, until_us=5_000)
    assert partial.ok and partial.stats["virtual_us"] == 5_000


def test_session_with_injected_faults_equals_a_fresh_run_of_the_final_plan():
    scenario = Relay()
    calm = scenario.plan(3).with_(faults=())
    session = scenario.open(3, calm)
    session.advance(40_000)
    session.inject(Fault(95_000, "crash", (0, 30_000)))
    session.advance(90_000)
    assert session.now_us == 90_000 and not session.finished
    session.inject(Fault(95_000, "isolate", (1, 10_000)))  # same instant as the crash
    session.inject(Fault(200_000, "loss", (300_000, 50_000)))
    stepped = session.advance()
    assert session.finished and len(session.plan.faults) == 3
    session.close()

    fresh = scenario.run(3, session.plan, keep_trace=True)
    assert fresh.fingerprint == stepped.fingerprint
    assert fresh.trace == stepped.trace
    assert not fresh.ok and fresh.violation == stepped.violation

    with pytest.raises(ValueError, match="already at"):
        again = scenario.open(3, calm)
        again.advance(50_000)
        again.inject(Fault(50_000, "heal"))


def test_an_injected_fault_goes_before_a_restart_due_at_the_same_instant():
    """The crash schedules its own restart for 125 ms while the run is going.
    A fault injected later for that instant must still fire first, as it does
    in a fresh run, where every fault of the plan is scheduled before the run."""
    scenario = Relay()
    session = scenario.open(3, scenario.plan(3).with_(faults=()))
    session.inject(Fault(95_000, "crash", (0, 30_000)))
    session.advance(100_000)
    session.inject(Fault(125_000, "crash", (0,)))
    stepped = session.advance()
    session.close()

    fresh = scenario.run(3, session.plan, keep_trace=True)
    assert fresh.trace == stepped.trace
    lifecycle = [event[1:] for event in fresh.trace if event[1] in ("crash", "restart")]
    assert lifecycle == [("crash", 0), ("restart", 0)]  # the second crash found n1 down


def test_a_result_keeps_the_trace_its_fingerprint_was_taken_of():
    """The violation stops the run between two faults due at the same instant.
    Closing the world applies the second one, and that must not reach the result."""
    plan = Plan(faults=(Fault(400_000, "crash", (1,)), Fault(400_000, "isolate", (2,))))
    session = CrashIsFatal().open(0, plan)
    result = session.advance()
    session.close()
    assert len(session.world.trace.events) > len(result.trace)  # the isolation came after
    assert result.trace[-1][1] == "violation"
    retraced = Trace()
    for event in result.trace:
        retraced.add(event)
    assert retraced.fingerprint() == result.fingerprint


def test_session_steps_add_up_to_one_run():
    scenario = Relay()
    whole = scenario.run(8, keep_trace=True)
    session = scenario.open(8)
    for until_us in range(25_000, scenario.duration_us + 1, 25_000):
        partial = session.advance(until_us)
    session.close()
    assert partial.fingerprint == whole.fingerprint and partial.violation == whole.violation


def test_plan_round_trips_through_json():
    plan = Plan(
        faults=(Fault(1_000, "partition", (((0,), (1, 2)), 5_000)), Fault(9_000, "heal")),
        ops=((100, 0, "cas", "x", (1, 2)), (200, 1, "get", "x", None)),
        duration_us=123_456,
        net=NetConfig(latency_us=(1, 2), drop_rate=0.25, duplicate_rate=0.5),
    )
    data = plan.to_json()
    assert json.loads(json.dumps(data)) == data  # lists only, as JSON gives them back
    assert Plan.from_json(data) == plan
    # A missing field is an error, not the kernel's default in place of the scenario's.
    with pytest.raises(KeyError, match="net"):
        Plan.from_json({name: value for name, value in data.items() if name != "net"})


def test_registry():
    scenario = registry.register(Relay())
    assert registry.get("test-relay") is scenario
    assert "test-relay" in registry.names()
    with pytest.raises(ValueError):
        registry.register(Relay())
    with pytest.raises(KeyError, match="known"):
        registry.get("nope")
