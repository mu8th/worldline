"""Shrinking: the smallest plan that still fails the same way, under the same seed."""

from __future__ import annotations

import json
import os

import pytest

from worldline import Fault, NetConfig
from worldline.scenario import Plan, Scenario
from worldline.shrink import MARGIN_US, ShrinkResult, ShrinkStep, shrink
from worldline.systems.counter import LOST_UPDATE


class Fragile(Scenario):
    """Three nodes gossip and a client pings n1. The run fails the moment n2 crashes."""

    name = "test-fragile"
    nodes = 3
    clients = 1
    duration_us = 1_000_000

    def build(self, world, plan):
        async def node(ctx):
            while True:
                ctx.broadcast("gossip")
                await ctx.sleep_us(10_000)

        async def client(ctx):
            for at_us, _client, kind, _key, _arg in plan.ops:
                if at_us > ctx.now_us():
                    await ctx.sleep_us(at_us - ctx.now_us())
                ctx.send(0, kind)

        def watch(event):
            if event[1] == "crash" and event[2] == 1:
                world.fail("n2-crashed", "n2 crashed", "n2 must stay up for the whole run.")

        for _ in range(self.nodes):
            world.add_node(node)
        world.add_client(client)
        world.observe(watch)


FRAGILE = Fragile()
SEED = 7

#: The fault that breaks the run: n2 (process 1) crashes at 0.4 s.
CULPRIT = Fault(400_000, "crash", (1, 100_000))

#: The culprit among faults of every other kind, pings, and lossy, duplicating links.
PLAN = Plan(
    faults=(
        Fault(50_000, "partition", (((0,), (1, 2)), 100_000)),
        Fault(120_000, "loss", (300_000, 80_000)),
        Fault(150_000, "crash", (0, 60_000)),
        Fault(200_000, "isolate", (2, 50_000)),
        Fault(260_000, "crash", (2, 30_000)),
        Fault(300_000, "cut", (0, 1, 40_000)),
        Fault(350_000, "latency", (1_000, 4_000)),
        CULPRIT,
        Fault(420_000, "crash", (0,)),
        Fault(600_000, "heal"),
        Fault(700_000, "crash", (2, 50_000)),
        Fault(800_000, "partition", (((0, 1), (2,)),)),
    ),
    ops=tuple((at_us, 0, "ping", "n1", None) for at_us in range(25_000, 1_000_000, 75_000)),
    duration_us=1_000_000,
    net=NetConfig(drop_rate=0.05, duplicate_rate=0.05),
)


@pytest.fixture(scope="module")
def shrunk() -> ShrinkResult:
    return shrink(FRAGILE, SEED, PLAN)


def test_one_crash_among_many_faults_shrinks_to_exactly_that_fault(shrunk):
    minimal = shrunk.minimal
    assert minimal.faults == (CULPRIT,) and minimal.ops == ()
    assert minimal.duration_us == CULPRIT.at_us + MARGIN_US
    assert minimal.net.drop_rate == minimal.net.duplicate_rate == 0
    assert shrunk.kind == shrunk.result.violation.kind == "n2-crashed"
    assert shrunk.result.violation.at_us == CULPRIT.at_us
    assert {step.phase for step in shrunk.steps} == {"duration", "faults", "ops", "network"}
    assert FRAGILE.run(SEED, minimal.with_(faults=())).ok  # 1-minimal: the crash is needed


def test_indices_refer_to_the_original_plan(shrunk):
    assert shrunk.original is PLAN
    assert shrunk.kept_faults == (PLAN.faults.index(CULPRIT),) and shrunk.kept_ops == ()
    assert shrunk.minimal.faults == tuple(PLAN.faults[i] for i in shrunk.kept_faults)
    # The first step ended the run just after the crash and dropped what came later.
    end_us = CULPRIT.at_us + MARGIN_US
    later_faults = tuple(i for i, fault in enumerate(PLAN.faults) if fault.at_us > end_us)
    later_ops = tuple(i for i, op in enumerate(PLAN.ops) if op[0] > end_us)
    assert shrunk.steps[0] == ShrinkStep(
        phase="duration",
        removed_faults=later_faults,
        removed_ops=later_ops,
        reproduced=True,
        faults_left=len(PLAN.faults) - len(later_faults),
        ops_left=len(PLAN.ops) - len(later_ops),
        duration_us=end_us,
    )


def test_a_lost_update_shrinks_to_the_two_increments_that_collide():
    seed = next(seed for seed in range(300) if not LOST_UPDATE.run(seed).ok)
    original = LOST_UPDATE.plan(seed)
    result = shrink(LOST_UPDATE, seed)
    ops = result.minimal.ops
    assert len(ops) == 2 and ops == tuple(original.ops[i] for i in result.kept_ops)
    (tick_a, client_a, *_), (tick_b, client_b, *_) = ops
    assert tick_a == tick_b and client_a != client_b
    assert result.result.violation.title == "counter is 1 after 2 acknowledged increments"
    assert result.result.seed == seed and result.result.trace[-1][1] == "violation"
    # The check at the end of the run found it, so there was no duration to cut.
    assert {step.phase for step in result.steps} == {"ops"}
    # Two is the true minimum: no single increment of the original plan is lost...
    for op in original.ops:
        assert LOST_UPDATE.run(seed, original.with_(ops=(op,))).ok
    # ...and taking either of the two away makes the failure disappear.
    for i in range(len(ops)):
        assert LOST_UPDATE.run(seed, result.minimal.with_(ops=ops[:i] + ops[i + 1:])).ok


def test_every_step_arrives_through_on_step(shrunk):
    seen: list[ShrinkStep] = []
    result = shrink(FRAGILE, SEED, PLAN, on_step=seen.append)
    assert seen == result.steps == shrunk.steps  # and shrinking twice takes the same steps
    assert result.runs == 1 + len(seen)  # the starting plan, then one run per step


def test_max_runs_and_the_time_budget_bound_the_search():
    capped = shrink(FRAGILE, SEED, PLAN, max_runs=5)
    assert capped.runs == 5 and len(capped.steps) == 4
    assert capped.result.violation.kind == "n2-crashed"  # the best plan so far still fails
    assert len(capped.minimal.faults) < len(PLAN.faults)

    out_of_time = shrink(FRAGILE, SEED, PLAN, time_budget_s=0)
    assert out_of_time.runs == 1 and out_of_time.steps == []
    assert out_of_time.minimal is PLAN


def test_only_a_failing_plan_can_be_shrunk():
    with pytest.raises(ValueError, match="does not fail"):
        shrink(FRAGILE, SEED, PLAN.with_(faults=()))
    passing = next(seed for seed in range(300) if LOST_UPDATE.run(seed).ok)
    with pytest.raises(ValueError, match="does not fail"):
        shrink(LOST_UPDATE, passing)
    with pytest.raises(ValueError, match="not 'lost-update'"):
        shrink(FRAGILE, SEED, PLAN, kind="lost-update")
    with pytest.raises(ValueError, match="max_runs"):
        shrink(FRAGILE, SEED, PLAN, max_runs=0)


def test_a_result_is_plain_json_and_its_minimal_plan_replays(shrunk):
    data = json.loads(json.dumps(shrunk.to_json()))
    assert Plan.from_json(data["original"]) == PLAN
    minimal = Plan.from_json(data["minimal"])
    assert minimal == shrunk.minimal
    assert FRAGILE.run(data["seed"], minimal, keep_trace=True).trace == shrunk.result.trace
    assert data["kept_faults"] == list(shrunk.kept_faults)
    assert data["steps"] == [step.to_json() for step in shrunk.steps]


@pytest.mark.skipif(not os.environ.get("WORLDLINE_SOAK"), reason="set WORLDLINE_SOAK=1 to run")
def test_soak_shrinking_is_exact_across_many_seeds():
    failing = [seed for seed in range(10_000) if not LOST_UPDATE.run(seed).ok]
    assert len(failing) > 500
    for seed in failing:
        assert len(shrink(LOST_UPDATE, seed).minimal.ops) == 2, seed
    for seed in range(200):
        assert shrink(FRAGILE, seed, PLAN).minimal.faults == (CULPRIT,), seed
