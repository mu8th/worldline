"""The parts of the Raft store on their own: state machine, configuration, workload, checker."""

from __future__ import annotations

from collections import Counter

import pytest

from worldline import Rng, World
from worldline.history import OK
from worldline.systems.raft import (
    CANDIDATE,
    CAS,
    ELECTION_SAFETY,
    FOLLOWER,
    GET,
    LEADER,
    LEADER_COMPLETENESS,
    LOG_MATCHING,
    NO_DEDUP,
    PUT,
    STALE_READ,
    STATE_MACHINE_SAFETY,
    KvStore,
    RaftChecker,
    RaftConfig,
    mixed_workload,
)
from worldline.systems.raft.messages import ClientRequest, Entry
from worldline.systems.raft.node import LOG_NAME
from worldline.systems.raft.scenarios import RAFT

# ── The state machine ─────────────────────────────────────────────────────


def command(seq: int, kind: str, key: str, arg=None, client: int = 100) -> ClientRequest:
    return ClientRequest(client, seq, kind, key, arg)


def test_the_store_applies_put_get_and_cas():
    kv = KvStore()
    assert kv.apply(command(1, GET, "x")) is None
    assert kv.apply(command(2, PUT, "x", 5)) is None
    assert kv.apply(command(3, GET, "x")) == 5
    assert kv.apply(command(4, CAS, "x", (4, 6))) is False
    assert kv.apply(command(5, CAS, "x", (5, 6))) is True
    assert kv.apply(command(6, CAS, "y", (None, 1))) is True
    assert (kv.read("x"), kv.read("y"), kv.read("z")) == (6, 1, None)


def test_a_repeated_command_is_answered_without_running_again():
    kv = KvStore()
    cas = command(1, CAS, "x", (None, 1))
    assert kv.apply(cas) is True
    assert kv.apply(cas) is True  # the first answer, not a second attempt
    kv.apply(command(2, PUT, "x", 7))
    assert kv.apply(cas) is None  # older than the last one applied: nobody waits for it
    assert kv.read("x") == 7


def test_without_dedup_a_repeated_command_runs_again():
    kv = KvStore(frozenset({NO_DEDUP}))
    cas = command(1, CAS, "x", (None, 1))
    assert kv.apply(cas) is True
    assert kv.apply(cas) is False
    put = command(2, PUT, "x", 5)
    kv.apply(put)
    kv.apply(command(1, PUT, "x", 8, client=101))
    kv.apply(put)
    assert kv.read("x") == 5  # the retried put undid another client's later write


# ── Configuration and workload ────────────────────────────────────────────


def test_a_misspelt_bug_id_is_refused():
    with pytest.raises(ValueError, match="unknown bug ids"):
        RaftConfig(bugs=frozenset({"stale-reads"}))
    assert RaftConfig(bugs={STALE_READ}).bugs == frozenset({STALE_READ})


def test_the_workload_writes_unique_values_in_time_order():
    ops = mixed_workload(Rng(3), clients=3, count=300, until_us=1_000_000)
    assert [op[0] for op in ops] == sorted(op[0] for op in ops)
    assert all(0 <= op[0] <= 1_000_000 for op in ops)
    assert {op[1] for op in ops} == {0, 1, 2}
    kinds = Counter(op[2] for op in ops)
    assert kinds[GET] > kinds[CAS] > 0 and kinds[PUT] > kinds[CAS]
    planned: dict[str, int] = {}
    written = []
    for _at_us, _client, kind, key, arg in ops:
        if kind == CAS:
            assert arg[0] == planned.get(key), "a cas expects the value planned last"
        if kind != GET:
            planned[key] = arg if kind == PUT else arg[1]
            written.append(planned[key])
    assert len(written) == len(set(written)), "no two writes store the same value"


def test_some_cas_succeed_and_some_fail():
    results = Counter()
    for seed in range(10):
        for op in RAFT.run(seed, keep_trace=True).history:
            if op.kind == CAS and op.outcome == OK:
                results[op.result] += 1
    assert results[True] and results[False]


# ── The checker, on runs built by hand ────────────────────────────────────


def put(client: int, seq: int, value: int, term: int) -> Entry:
    return Entry(term, command(seq, PUT, "x", value, client=client))


async def idle(ctx):
    await ctx.recv()


def checked_world(*mains) -> tuple[World, RaftChecker]:
    """Nodes running ``mains``, and the clients c1 and c2 whose commands their logs hold."""
    world = World(1)
    checker = RaftChecker(world)
    for main in mains:
        world.add_node(main)
    world.add_client(idle)
    world.add_client(idle)
    return world, checker


def node_with(log: list[Entry], *, role: str = FOLLOWER, term: int = 1, commit: int = 0,
              after_us: int = 0):
    """A node that holds ``log``, announces ``role`` in ``term`` and commits ``commit``."""

    async def main(ctx):
        for entry in log:
            ctx.disk.append(LOG_NAME, entry)
        if after_us:
            await ctx.sleep_us(after_us)
        if role == LEADER:
            ctx.role(CANDIDATE, term)
        ctx.role(role, term)
        if commit:
            ctx.emit("commit", ctx.id, commit, log[commit - 1].term)
        await ctx.recv()

    return main


async def two_faced_voter(ctx):
    ctx.emit("vote", ctx.id, 0, 2)
    ctx.emit("vote", ctx.id, 1, 2)
    await ctx.recv()


def test_the_checker_sees_two_leaders_in_one_term():
    world, _ = checked_world(
        node_with([], role=LEADER, term=2, after_us=1_000),
        node_with([], role=LEADER, term=2, after_us=2_000),
        two_faced_voter,
    )
    world.run(until_us=10_000)
    violation = world.violation
    assert violation.kind == ELECTION_SAFETY and violation.at_us == 2_000
    assert violation.evidence["leaders"] == [0, 1] and violation.evidence["term"] == 2
    assert violation.evidence["double_votes"] == [
        {"voter": 2, "candidates": [0, 1], "times_us": [0, 0]}
    ]
    assert "n3 voted for n1" in violation.detail


def test_the_checker_sees_a_leader_without_a_committed_entry():
    committed = put(100, 1, 7, term=1)
    world, _ = checked_world(
        node_with([committed], role=LEADER, term=1, commit=1),
        node_with([], role=LEADER, term=2, after_us=5_000),
    )
    world.run(until_us=10_000)
    violation = world.violation
    assert violation.kind == LEADER_COMPLETENESS
    assert violation.evidence["leader"] == 1 and violation.evidence["index"] == 1
    assert violation.evidence["committed_by"] == 0 and violation.evidence["elected_us"] == 5_000
    assert violation.evidence["entry"] == "c1's put x=7"
    assert "c1's put x=7 of term 1" in violation.detail


def test_the_checker_sees_two_nodes_commit_different_entries():
    world, _ = checked_world(
        node_with([put(100, 1, 7, term=1)], commit=1),
        node_with([put(101, 1, 9, term=1)], commit=1, after_us=1_000),
    )
    world.run(until_us=10_000)
    violation = world.violation
    assert violation.kind == STATE_MACHINE_SAFETY
    assert violation.evidence == {
        "index": 1, "nodes": [0, 1], "entry_terms": [1, 1], "committed_us": [0, 1_000]
    }


def test_the_final_check_compares_logs_at_rest():
    shared = Entry(2)
    world, checker = checked_world(
        node_with([put(100, 1, 7, term=1), shared]),
        node_with([put(101, 1, 9, term=1), shared]),
    )
    world.run(until_us=10_000)
    assert world.violation is None
    checker.final_check()
    violation = world.violation
    assert violation.kind == LOG_MATCHING
    assert violation.evidence["differ_at"] == 1 and violation.evidence["index"] == 2


def test_logs_that_agree_pass_the_final_check():
    log = [put(100, 1, 7, term=1), Entry(2), put(101, 1, 9, term=2)]
    world, checker = checked_world(
        node_with(log, commit=3), node_with(log[:2], commit=2), node_with(log[:1])
    )
    world.run(until_us=10_000)
    checker.final_check()
    assert world.violation is None
