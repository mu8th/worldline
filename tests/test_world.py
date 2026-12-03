"""World: processes, network, disk, faults, and the determinism guarantee."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

from worldline import DiskConfig, Fault, NetConfig, World
from worldline.faults import CHAOS, apply, generate, install, schedule_from_json, schedule_to_json
from worldline.trace import CUT, DEAD, DROPPED, SENT

ROOT = Path(__file__).resolve().parent.parent


async def echo(ctx):
    while True:
        src, message = await ctx.recv()
        ctx.send(src, ("echo", message))


def ping_world(seed: int, **kwargs) -> tuple[World, list]:
    """Two echo nodes and one client that pings them and records the replies."""
    world = World(seed, **kwargs)
    world.add_node(echo)
    world.add_node(echo)
    replies: list = []

    async def client(ctx):
        for i in range(20):
            ctx.send(i % 2, i)
            await ctx.sleep_us(10_000)
        while True:
            replies.append(await ctx.recv())

    world.add_client(client)
    return world, replies


def test_messages_are_delayed_within_the_configured_range():
    world, replies = ping_world(1, net=NetConfig(latency_us=(1_000, 5_000)))
    world.run(until_us=1_000_000)
    assert sorted(m[1][1] for m in replies) == list(range(20))
    sends = [e for e in world.trace.events if e[1] == "msg"]
    assert len(sends) == 40
    for t, _, _mid, _src, _dst, _label, _tag, arrive, fate in sends:
        assert fate == SENT and 1_000 <= arrive - t <= 5_000
    world.close()


def test_same_seed_same_fingerprint_and_different_seed_differs():
    def fingerprint(seed: int) -> str:
        world, _ = ping_world(seed, net=NetConfig(drop_rate=0.2, duplicate_rate=0.1))
        install(world, generate(world.rng.fork("faults"), world.node_ids, 500_000, CHAOS))
        world.run(until_us=600_000)
        result = world.trace.fingerprint()
        world.close()
        return result

    assert fingerprint(42) == fingerprint(42)
    assert fingerprint(42) != fingerprint(43)


def test_fingerprint_is_identical_in_another_process_with_another_hash_seed():
    """String hashing is randomised per process; a run must not depend on it."""
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from tests.test_world import ping_world;"
        "from worldline import NetConfig;"
        "from worldline.faults import CHAOS, generate, install;"
        "w, _ = ping_world(7, net=NetConfig(drop_rate=0.2, duplicate_rate=0.1));"
        "install(w, generate(w.rng.fork('faults'), w.node_ids, 500_000, CHAOS));"
        "w.run(until_us=600_000); print(w.trace.fingerprint())"
    )
    seen = set()
    for hash_seed in ("0", "1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        out = subprocess.run(
            [sys.executable, "-c", script, str(ROOT)],
            capture_output=True, text=True, env=env, cwd=ROOT, check=True,
        )
        seen.add(out.stdout.strip())
    assert len(seen) == 1 and len(next(iter(seen))) == 64


def test_loss_and_duplication():
    world, replies = ping_world(3, net=NetConfig(drop_rate=0.5))
    world.run(until_us=1_000_000)
    fates = [e[8] for e in world.trace.events if e[1] == "msg"]
    assert DROPPED in fates and SENT in fates
    assert 0 < len(replies) < 20
    world.close()

    world, replies = ping_world(3, net=NetConfig(duplicate_rate=1.0))
    world.run(until_us=1_000_000)
    assert len(replies) == 80  # every ping doubled, every echo doubled
    world.close()


def test_partition_blocks_listed_endpoints_only():
    world, replies = ping_world(5)
    world.net.partition([0], [1])
    assert world.net.blocked(0, 1) and world.net.blocked(1, 0)
    assert not world.net.blocked(100, 0) and not world.net.blocked(100, 1)
    world.net.partition([0, 100], [1])
    assert world.net.blocked(100, 1) and not world.net.blocked(100, 0)
    world.run(until_us=1_000_000)
    assert {m[0] for m in replies} == {0}
    assert any(e[1] == "msg" and e[8] == CUT for e in world.trace.events)
    world.net.heal()
    assert not world.net.blocked(100, 1)
    world.close()


def test_message_in_flight_is_lost_if_the_link_is_cut_or_the_target_dies():
    world, _ = ping_world(5, net=NetConfig(latency_us=(50_000, 50_000)))
    world.at(20_000, world.net.partition, [100], [0, 1])
    world.at(120_000, world.net.heal)
    world.at(130_000, world.crash, 1)
    world.run(until_us=1_000_000)
    reasons = [e[3] for e in world.trace.events if e[1] == "lost"]
    assert CUT in reasons and DEAD in reasons
    world.close()


def test_crash_cancels_tasks_and_restart_runs_main_again():
    world = World(9)
    boots: list[int] = []
    ticks: list[tuple[int, int]] = []

    async def node(ctx):
        boots.append(ctx.incarnation)

        async def ticker():
            while True:
                await ctx.sleep_us(10_000)
                ticks.append((ctx.incarnation, ctx.now_us()))

        ctx.spawn(ticker())
        while True:
            await ctx.recv()

    world.add_node(node)
    world.at(35_000, world.crash, 0)
    world.at(80_000, world.restart, 0)
    world.run(until_us=105_000)
    assert boots == [0, 1]
    assert [t for inc, t in ticks if inc == 0] == [10_000, 20_000, 30_000]
    assert [t for inc, t in ticks if inc == 1] == [90_000, 100_000]
    kinds = [e[1] for e in world.trace.events]
    assert kinds.count("crash") == 1 and kinds.count("restart") == 1
    assert not world.crash(5) and not world.restart(0)  # unknown / already up
    world.close()


def test_dead_context_cannot_act():
    world = World(9)
    captured = []

    async def node(ctx):
        captured.append(ctx)
        try:
            await ctx.recv()
        finally:
            ctx.send(1, "from the grave")
            ctx.emit("ghost")
            ctx.note("ghost")

    world.add_node(node)
    world.add_node(echo)
    world.at(1_000, world.crash, 0)
    world.run(until_us=50_000)
    assert not captured[0].alive
    assert [e[1] for e in world.trace.events] == ["crash"]
    world.close()


def test_timers_are_messages_and_die_with_the_process():
    world = World(2)
    got: list = []

    async def node(ctx):
        ctx.timer(5_000, "tick")
        cancelled = ctx.timer(6_000, "never")
        cancelled.cancel()
        ctx.timer(50_000, "after-crash")
        while True:
            got.append(await ctx.recv())

    world.add_node(node)
    world.at(20_000, world.crash, 0)
    world.run(until_us=100_000)
    assert got == [(0, "tick")]
    world.close()


def test_disk_keeps_only_synced_writes_across_a_crash():
    world = World(4, disk=DiskConfig(fsync_us=(1_000, 1_000)))
    seen: list = []

    async def node(ctx):
        disk = ctx.disk
        seen.append((ctx.incarnation, disk.get("term", 0), list(disk.entries("log"))))
        if ctx.incarnation == 0:
            disk.put("term", 1)
            disk.append("log", "a")
            disk.append("log", "b")
            await disk.fsync()  # durable at t = 1 ms
            disk.put("term", 2)
            disk.append("log", "c")
            disk.truncate("log", 1)
            disk.append("log", "x")
            assert disk.entries("log") == ["a", "x"] and disk.dirty
            await ctx.sleep_us(10_000)  # crash arrives before any sync
        await ctx.recv()

    world.add_node(node)
    world.at(5_000, world.crash, 0)
    world.at(6_000, world.restart, 0)
    world.run(until_us=50_000)
    assert seen == [(0, 0, []), (1, 1, ["a", "b"])]
    world.close()


def test_crash_during_fsync_loses_the_write():
    world = World(4, disk=DiskConfig(fsync_us=(10_000, 10_000)))
    seen: list = []

    async def node(ctx):
        seen.append(ctx.disk.get("vote"))
        if ctx.incarnation == 0:
            ctx.disk.put("vote", "n2")
            await ctx.disk.fsync()
            seen.append("synced")
        await ctx.recv()

    world.add_node(node)
    world.at(4_000, world.crash, 0)
    world.at(5_000, world.restart, 0)
    world.run(until_us=50_000)
    assert seen == [None, None]
    world.close()


def test_exception_in_a_process_is_a_violation_and_stops_the_run():
    world = World(1)

    async def node(ctx):
        await ctx.sleep_us(5_000)
        raise RuntimeError("invariant broken")

    world.add_node(node)
    world.run(until_us=1_000_000)
    assert world.violation is not None
    assert world.violation.kind == "exception"
    assert "invariant broken" in world.violation.title
    assert world.violation.at_us == 5_000
    assert world.now_us == 5_000  # stopped at the violation
    assert world.trace.events[-1][1] == "violation"
    world.close()


def test_exception_in_a_spawned_task_is_reported():
    world = World(1)

    async def node(ctx):
        async def worker():
            raise KeyError("lost")

        ctx.spawn(worker())
        await ctx.recv()

    world.add_node(node)
    world.run(until_us=1_000)
    assert world.violation is not None and "KeyError" in world.violation.title
    world.close()


def test_only_the_first_violation_is_kept():
    world = World(1, stop_on_violation=False)
    world.add_node(echo)
    world.at(10, world.fail, "first", "first failure")
    world.at(20, world.fail, "second", "second failure")
    world.run(until_us=100)
    assert world.violation.kind == "first" and world.now_us == 100
    world.close()


def test_roles_and_leader_targeted_faults():
    world = World(6)

    async def node(ctx):
        ctx.role("leader" if ctx.id == 1 else "follower", 3)
        await ctx.recv()

    for _ in range(3):
        world.add_node(node)
    world.run(until_us=1_000)
    assert world.leader() == 1
    apply(world, Fault(0, "crash", ("leader", 50_000)))
    assert not world.procs[1].up and world.leader() is None
    apply(world, Fault(0, "crash", ("leader",)))  # nobody leads: nothing happens
    assert world.procs[0].up and world.procs[2].up
    world.run(until_us=60_000)
    assert world.procs[1].up and world.procs[1].incarnation == 1
    world.close()


def test_timed_partition_heals_unless_replaced():
    world = World(6)
    for _ in range(3):
        world.add_node(echo)
    install(world, [
        Fault(1_000, "isolate", (0, 10_000)),
        Fault(5_000, "partition", (((0, 1), (2,)),)),
        Fault(30_000, "loss", (500_000, 5_000)),
    ])
    world.run(until_us=20_000)
    assert world.net.blocked(1, 2) and not world.net.blocked(0, 1)  # the later one stands
    world.run(until_us=32_000)
    assert world.net.drop_rate == 0.5
    world.run(until_us=40_000)
    assert world.net.drop_rate == 0.0
    world.close()


def test_any_subset_of_a_schedule_is_a_valid_schedule():
    full = generate(World(11).rng.fork("faults"), [0, 1, 2], 4_000_000, CHAOS)
    assert len(full) > 5
    for skip in range(len(full)):
        world = World(11)
        for _ in range(3):
            world.add_node(echo)
        install(world, full[:skip] + full[skip + 1:])
        world.run(until_us=4_500_000)
        assert world.violation is None
        world.close()


def test_schedule_round_trips_through_json_and_describes_itself():
    faults = [
        Fault(1_000, "crash", ("leader", 120_000)),
        Fault(2_000, "partition", (((0, 1), (2, 3, 4)), 300_000)),
        Fault(3_000, "isolate", (2,)),
        Fault(4_000, "loss", (250_000, 100_000)),
        Fault(5_000, "heal"),
    ]
    assert schedule_from_json(schedule_to_json(faults)) == faults
    assert faults[0].describe() == "crash the leader for 120 ms"
    assert faults[1].describe() == "partition n1 n2 | n3 n4 n5 for 300 ms"
    assert faults[3].describe() == "drop 25% of messages for 100 ms"


def test_plain_asyncio_code_runs_inside_a_process():
    world = World(8)
    out: list = []

    async def node(ctx):
        queue: asyncio.Queue = asyncio.Queue()

        async def producer():
            for i in range(3):
                await asyncio.sleep(0.01)
                queue.put_nowait(i)

        ctx.spawn(producer())
        try:
            async with asyncio.timeout(0.025):
                while True:
                    out.append(await queue.get())
        except TimeoutError:
            out.append(("timeout", ctx.now_us()))

    world.add_node(node)
    world.run(until_us=1_000_000)
    assert out == [0, 1, ("timeout", 25_000)]
    world.close()
