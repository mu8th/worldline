"""The pytest decorator: one run per seed, the failing seed named, and WORLDLINE_SEED to narrow."""

from __future__ import annotations

import asyncio
import doctest

import pytest

import worldline.testing
from worldline.testing import SEED_VARIABLE, simulate

#: The first seed whose network lets the second message overtake the first.
OVERTAKEN = 3


def echo_test(seeds: list[int]):
    """A test that assumes the network keeps order: it fails when a seed's delays disagree."""

    @simulate(seeds=100)
    async def replies_arrive_in_order(world):
        seeds.append(world.seed)

        async def echo(ctx):
            while True:
                sender, message = await ctx.recv()
                ctx.send(sender, message)

        replies = []

        async def client(ctx):
            ctx.send(0, "first")
            await ctx.sleep_us(5_000)
            ctx.send(0, "second")
            for _ in range(2):
                replies.append((await ctx.recv())[1])

        world.add_node(echo)
        world.add_client(client)
        await asyncio.sleep(0.1)
        assert replies == ["first", "second"], f"replies came back as {replies}"

    return replies_arrive_in_order


def test_the_example_in_the_module_docstring_runs(monkeypatch):
    monkeypatch.delenv(SEED_VARIABLE, raising=False)
    result = doctest.testmod(worldline.testing)
    assert result.failed == 0 and result.attempted >= 3


def test_the_first_failing_seed_is_named_with_how_to_run_it_alone(monkeypatch):
    monkeypatch.delenv(SEED_VARIABLE, raising=False)
    seeds: list[int] = []
    with pytest.raises(AssertionError) as failure:
        echo_test(seeds)()
    assert seeds == list(range(OVERTAKEN + 1))  # a fresh world per seed, stopping at the failure
    # pytest adds its own explanation of the failed assert between the two lines.
    lines = str(failure.value).splitlines()
    assert lines[0] == (
        f"seed {OVERTAKEN} failed: AssertionError: replies came back as ['second', 'first']"
    )
    assert lines[-1] == f"Set WORLDLINE_SEED={OVERTAKEN} to run only that seed."
    assert isinstance(failure.value.__cause__, AssertionError)  # the test's own traceback


def test_worldline_seed_runs_that_seed_alone_with_the_same_outcome(monkeypatch):
    for _ in range(2):
        monkeypatch.setenv(SEED_VARIABLE, str(OVERTAKEN))
        seeds: list[int] = []
        with pytest.raises(AssertionError, match=f"seed {OVERTAKEN} failed"):
            echo_test(seeds)()
        assert seeds == [OVERTAKEN]

    monkeypatch.setenv(SEED_VARIABLE, str(OVERTAKEN - 1))
    seeds = []
    echo_test(seeds)()
    assert seeds == [OVERTAKEN - 1]

    monkeypatch.setenv(SEED_VARIABLE, "three")
    with pytest.raises(ValueError, match="WORLDLINE_SEED must be a whole number"):
        echo_test([])()


@pytest.mark.parametrize("count", [1, 3])
@simulate(seeds=5)
async def test_other_parameters_are_left_for_pytest_to_supply(world, count, tmp_path):
    assert tmp_path.is_dir()
    received = []

    async def sink(ctx):
        while True:
            received.append((await ctx.recv())[1])

    async def source(ctx):
        for n in range(count):
            ctx.send(0, n)

    world.add_node(sink)
    world.add_client(source)
    await asyncio.sleep(1)
    assert sorted(received) == list(range(count))


def failure_of(test) -> str:
    with pytest.raises(AssertionError) as failure:
        simulate(seeds=3)(test)()
    return str(failure.value)


def test_a_process_that_raises_or_a_reported_violation_fails_the_seed(monkeypatch):
    monkeypatch.delenv(SEED_VARIABLE, raising=False)

    async def crashing_process(world):
        async def broken(ctx):
            raise RuntimeError("no such key")

        world.add_node(broken)
        await asyncio.sleep(1)

    assert failure_of(crashing_process).startswith(
        "seed 0 failed: exception: n1 raised RuntimeError: no such key"
    )

    async def violation(world):
        await asyncio.sleep(0.5)
        world.fail("stale-read", "c1 read 3 after 4 was acknowledged")

    assert failure_of(violation).startswith(
        "seed 0 failed: stale-read: c1 read 3 after 4 was acknowledged"
    )


def test_a_test_that_cannot_finish_fails_instead_of_hanging(monkeypatch):
    monkeypatch.delenv(SEED_VARIABLE, raising=False)

    async def waits_forever(world):
        await asyncio.get_running_loop().create_future()

    assert "still waiting when nothing was left to happen" in failure_of(waits_forever)

    async def heartbeats_forever(world):
        async def heartbeat(ctx):
            while True:
                await ctx.sleep_us(100_000)

        world.add_node(heartbeat)
        await asyncio.get_running_loop().create_future()

    with pytest.raises(AssertionError, match="still running after 2,000,000 us of virtual"):
        simulate(seeds=1, timeout_us=2_000_000)(heartbeats_forever)()

    async def spins(world):
        while True:
            await asyncio.sleep(0)

    monkeypatch.setattr(worldline.testing, "MAX_STEPS", 1_000)
    assert "still busy after 1,000 callbacks" in failure_of(spins)


def test_interleave_lets_the_seed_reorder_tasks_that_are_ready_together(monkeypatch):
    monkeypatch.delenv(SEED_VARIABLE, raising=False)

    async def two_tasks_append(world):
        order = []

        async def append(name):
            order.append(name)

        await asyncio.gather(append("a"), append("b"))
        assert order == ["a", "b"], f"order was {order}"

    simulate(seeds=50)(two_tasks_append)()  # first come, first served: every seed agrees
    with pytest.raises(AssertionError, match="order was"):
        simulate(seeds=50, interleave=True)(two_tasks_append)()
    with pytest.raises(ValueError, match="seeds"):
        simulate(seeds=0)
