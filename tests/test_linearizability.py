"""The linearizability checker: verdicts, explanations, agreement with brute force, speed."""

from __future__ import annotations

import os
import time
from itertools import combinations, permutations
from typing import Any

import pytest

from worldline.checkers import LinearizabilityResult, check, linearizability
from worldline.history import FAIL, INFO, OK, Op
from worldline.rng import Rng
from worldline.world import CLIENT_ID_BASE

C1, C2, C3, C4 = range(CLIENT_ID_BASE, CLIENT_ID_BASE + 4)
PUT, GET, CAS = "put", "get", "cas"


# ── Building histories ────────────────────────────────────────────────────
# Times are in microseconds. An operation's id is its position in the history.


def put(client, key, value, start_us, end_us, outcome=OK):
    return client, PUT, key, value, start_us, end_us, outcome, None


def get(client, key, result, start_us, end_us, outcome=OK):
    return client, GET, key, None, start_us, end_us, outcome, result


def cas(client, key, expected, new, result, start_us, end_us, outcome=OK):
    return client, CAS, key, (expected, new), start_us, end_us, outcome, result


def history(*operations) -> list[Op]:
    return [Op(op_id, *fields) for op_id, fields in enumerate(operations)]


def linearizable(*operations) -> bool:
    result = check(history(*operations))
    assert not result.exhausted
    return result.ok


# ── Verdicts ──────────────────────────────────────────────────────────────


def test_an_empty_history_is_linearizable():
    assert check([]) == LinearizabilityResult(True)


def test_a_sequential_history_is_linearizable():
    result = check(
        history(
            put(C1, "x", 1, 0, 10_000),
            get(C1, "x", 1, 20_000, 30_000),
            cas(C1, "x", 1, 2, True, 40_000, 50_000),
            get(C1, "x", 2, 60_000, 70_000),
        )
    )
    assert result.ok
    assert (result.key, result.message, result.ops) == (None, "", ())
    assert (result.checked, result.exhausted) == (4, False)


def test_a_key_nobody_wrote_reads_as_none():
    assert linearizable(get(C1, "x", None, 0, 10_000))


def test_a_read_concurrent_with_two_writes_may_see_either_or_neither():
    for seen in (None, 1, 2):
        assert linearizable(
            put(C1, "x", 1, 0, 100_000),
            put(C2, "x", 2, 10_000, 90_000),
            get(C3, "x", seen, 20_000, 30_000),
        )


def test_once_two_writes_are_acknowledged_every_later_read_agrees_on_the_last():
    writes = put(C1, "x", 1, 0, 100_000), put(C2, "x", 2, 10_000, 90_000)
    first_read = get(C3, "x", 1, 200_000, 210_000)
    assert linearizable(*writes, first_read, get(C4, "x", 1, 300_000, 310_000))
    assert not linearizable(*writes, first_read, get(C4, "x", 2, 300_000, 310_000))


def test_real_time_order_holds_across_clients():
    write = put(C1, "x", 1, 0, 10_000)
    assert not linearizable(write, get(C2, "x", None, 20_000, 30_000))
    assert linearizable(write, get(C2, "x", None, 5_000, 30_000))


def test_operations_that_meet_at_one_instant_are_concurrent():
    """The history keeps times, not the order of two events in the same
    microsecond, so a completion and an invocation then may be in either order."""
    assert linearizable(put(C1, "x", 1, 0, 10_000), get(C2, "x", None, 10_000, 20_000))


def test_cas_swaps_only_from_the_value_it_expects():
    assert linearizable(
        cas(C1, "x", None, 1, True, 0, 10_000),
        cas(C2, "x", 1, 2, True, 20_000, 30_000),
        cas(C1, "x", 1, 3, False, 40_000, 50_000),
        get(C2, "x", 2, 60_000, 70_000),
    )
    assert not linearizable(
        cas(C1, "x", None, 1, True, 0, 10_000),
        cas(C2, "x", None, 2, True, 20_000, 30_000),
    )


# ── Operations whose outcome is unknown, and failed ones ─────────────────


def test_a_timed_out_write_may_take_effect_long_after_its_client_gave_up():
    assert linearizable(
        put(C1, "x", 1, 0, 10_000, INFO),
        get(C2, "x", None, 100_000, 110_000),
        get(C2, "x", 1, 200_000, 210_000),
    )


def test_a_timed_out_write_may_never_take_effect():
    for gave_up_us in (10_000, None):
        assert linearizable(
            put(C1, "x", 1, 0, 10_000),
            put(C2, "x", 2, 20_000, gave_up_us, INFO),
            get(C1, "x", 1, 100_000, 110_000),
            get(C1, "x", 1, 200_000, 210_000),
        )


def test_a_timed_out_write_cannot_take_effect_before_it_was_invoked():
    result = check(history(get(C2, "x", 5, 0, 10_000), put(C1, "x", 5, 20_000, 30_000, INFO)))
    assert (result.ok, result.ops) == (False, (0, 1))
    assert result.message == (
        "c2 read x = 5 between 0.000 ms and 10.000 ms, but no write of 5 had begun by then: "
        "c1's put x = 5 began at 20.000 ms."
    )


def test_a_timed_out_cas_takes_effect_only_where_it_would_succeed():
    first = put(C1, "x", 1, 0, 10_000)
    later = get(C1, "x", 2, 40_000, 50_000)
    assert linearizable(first, cas(C2, "x", 1, 2, None, 20_000, 30_000, INFO), later)
    assert not linearizable(first, cas(C2, "x", 5, 2, None, 20_000, 30_000, INFO), later)


def test_a_read_that_timed_out_constrains_nothing():
    assert linearizable(put(C1, "x", 1, 0, 10_000), get(C2, "x", None, 20_000, 30_000, INFO))


def test_failed_operations_never_took_effect():
    assert linearizable(put(C1, "x", 1, 0, 10_000, FAIL), get(C2, "x", None, 20_000, 30_000))
    result = check(history(put(C1, "x", 1, 0, 10_000, FAIL), get(C2, "x", 1, 20_000, 30_000)))
    assert (result.ok, result.checked, result.ops) == (False, 1, (1,))


# ── Explanations ──────────────────────────────────────────────────────────


def test_a_stale_read_names_the_write_it_missed():
    result = check(
        history(
            put(C1, "x", 4, 1_000_000, 1_100_000),
            put(C1, "x", 7, 1_150_000, 1_180_040),
            get(C2, "x", 4, 1_204_512, 1_212_003),
        )
    )
    assert (result.ok, result.key, result.ops) == (False, "x", (1, 2))
    assert result.message == (
        "c2 read x = 4 between 1204.512 ms and 1212.003 ms, but c1's put x = 7 had been "
        "acknowledged at 1180.040 ms and nothing wrote 4 after that."
    )


def test_a_stale_read_past_writes_that_may_have_come_between():
    """A third write was in flight, but it wrote 9, not the 4 that was read."""
    result = check(
        history(
            put(C1, "x", 4, 0, 10_000),
            put(C1, "x", 7, 20_000, 30_000),
            put(C3, "x", 9, 25_000, 90_000),
            get(C2, "x", 4, 40_000, 50_000),
        )
    )
    assert result.ops == (1, 3)
    assert result.message == (
        "c2 read x = 4 between 40.000 ms and 50.000 ms, but c1's put x = 7 had been "
        "acknowledged at 30.000 ms and nothing wrote 4 after that."
    )


def test_a_successful_cas_reads_the_value_it_expected():
    result = check(
        history(
            put(C1, "x", 4, 0, 10_000),
            put(C1, "x", 7, 20_000, 30_000),
            cas(C2, "x", 4, 9, True, 40_000, 50_000),
        )
    )
    assert result.ops == (1, 2)
    assert result.message == (
        "c2's cas x from 4 to 9 succeeded between 40.000 ms and 50.000 ms, but c1's put x = 7 "
        "had been acknowledged at 30.000 ms and nothing wrote 4 after that."
    )


def test_a_read_that_missed_every_write_is_a_stale_read_of_none():
    """A write in flight might have come between, but it wrote 2, not None."""
    result = check(
        history(
            put(C1, "x", 1, 0, 10_000),
            put(C3, "x", 2, 5_000, 90_000),
            get(C2, "x", None, 20_000, 30_000),
        )
    )
    assert result.ops == (0, 2)
    assert result.message == (
        "c2 read x = None between 20.000 ms and 30.000 ms, but c1's put x = 1 had been "
        "acknowledged at 10.000 ms and nothing wrote None after that."
    )


def test_a_lost_write_names_the_write_that_was_not_seen():
    result = check(history(put(C1, "x", 7, 0, 10_000), get(C2, "x", None, 20_000, 30_000)))
    assert result.ops == (0, 1)
    assert result.message == (
        "c1's put x = 7 was acknowledged at 10.000 ms and nothing overwrote it, yet c2 read "
        "x = None between 20.000 ms and 30.000 ms."
    )


def test_a_cas_that_failed_although_its_value_was_there():
    result = check(history(put(C1, "x", 7, 0, 10_000), cas(C2, "x", 7, 8, False, 20_000, 30_000)))
    assert result.message == (
        "c1's put x = 7 was acknowledged at 10.000 ms and nothing overwrote it, yet c2's cas "
        "x from 7 to 8 failed between 20.000 ms and 30.000 ms."
    )


def test_a_read_of_a_value_nobody_wrote():
    result = check(history(put(C1, "x", 1, 0, 10_000), get(C2, "x", 5, 20_000, 30_000)))
    assert (result.ok, result.ops) == (False, (1,))
    assert result.message == (
        "c2 read x = 5 between 20.000 ms and 30.000 ms, but nothing wrote 5 to x."
    )


def test_a_cas_that_succeeded_from_a_value_that_was_never_there():
    result = check(history(put(C1, "x", 1, 0, 10_000), cas(C2, "x", 5, 6, True, 20_000, 30_000)))
    assert result.message == (
        "c2's cas x from 5 to 6 succeeded between 20.000 ms and 30.000 ms, but nothing wrote "
        "5 to x."
    )


def test_a_value_only_a_failed_cas_would_have_written():
    result = check(
        history(
            put(C1, "x", 1, 0, 10_000),
            cas(C1, "x", 2, 8, False, 20_000, 30_000),
            get(C2, "x", 8, 40_000, 50_000),
        )
    )
    assert result.ops == (1, 2)
    assert result.message == (
        "c2 read x = 8 between 40.000 ms and 50.000 ms, but nothing wrote 8 to x: c1's cas x "
        "from 2 to 8 would have, and it reported failure at 30.000 ms."
    )


def test_without_a_simple_shape_the_message_says_how_far_an_order_gets():
    """c3 sees 1 and then 2, and c4 sees 1 again after that."""
    result = check(
        history(
            put(C1, "x", 1, 0, 100_000),
            put(C2, "x", 2, 0, 100_000),
            get(C3, "x", 1, 10_000, 20_000),
            get(C3, "x", 2, 30_000, 40_000),
            get(C4, "x", 1, 50_000, 60_000),
        )
    )
    assert (result.ok, result.ops) == (False, (1, 4))
    assert result.message == (
        "The first 2 of the 5 acknowledged operations on x to finish can be ordered, "
        "respecting real time and every result (one such order leaves x = 2), but no such "
        "order has room for the next one to finish: c4 read x = 1 between 50.000 ms and "
        "60.000 ms."
    )


def test_when_only_the_first_operation_fits_the_message_says_so():
    """x is None throughout, so the second cas should have succeeded."""
    result = check(
        history(
            cas(C1, "x", 2, 3, False, 0, 10_000),
            cas(C2, "x", None, 3, False, 20_000, 30_000),
        )
    )
    assert (result.ok, result.ops) == (False, (1,))
    assert result.message == (
        "The first of the 2 acknowledged operations on x to finish can be ordered, respecting "
        "real time and every result (one such order leaves x = None), but no such order has "
        "room for the next one to finish: c2's cas x from None to 3 failed between 20.000 ms "
        "and 30.000 ms."
    )


def test_when_not_even_the_first_operation_fits_the_message_says_so():
    result = check(history(cas(C1, "x", None, 1, False, 0, 10_000)))
    assert (result.ok, result.ops) == (False, (0,))
    assert result.message == (
        "No order of the operations on x that respects real time and every result has room "
        "for the acknowledged one that finished first: c1's cas x from None to 1 failed "
        "between 0.000 ms and 10.000 ms, and x starts as None."
    )


# ── Keys, budget, input ───────────────────────────────────────────────────


def test_keys_are_checked_apart_and_the_first_bad_key_is_reported():
    ops = history(
        put(C1, "x", 1, 0, 10_000),
        put(C1, "y", 1, 0, 10_000),
        put(C1, "z", 1, 0, 10_000),
        get(C2, "y", None, 20_000, 30_000),
        get(C2, "x", 1, 20_000, 30_000),
        get(C2, "z", 2, 20_000, 30_000),
    )
    result = check(ops)
    assert (result.ok, result.key, result.ops, result.checked) == (False, "y", (1, 3), 4)
    assert check(list(reversed(ops))).key == "z"


def concurrent_writes_read_last(key: str) -> list[tuple]:
    """Six writes in flight together, and a read that only one of their 720
    orders explains: the hard work of a search, in seven operations."""
    writes = [put(CLIENT_ID_BASE + i, key, i, 0, 100_000) for i in range(6)]
    return [*writes, get(C1, key, 0, 200_000, 300_000)]


def test_a_search_that_runs_out_of_budget_proves_nothing():
    ops = history(*concurrent_writes_read_last("x"))
    assert check(ops).ok
    result = check(ops, max_states=10)
    assert (result.ok, result.exhausted, result.key) == (True, True, "x")
    assert result.message == (
        "The search of key x stopped after 10 configurations, before it found an order of "
        "the operations or proved that none exists."
    )


def test_a_violation_proven_on_one_key_outranks_a_search_that_gave_up_on_another():
    lost = [put(C1, "y", 7, 0, 10_000), get(C2, "y", None, 20_000, 30_000)]
    result = check(history(*concurrent_writes_read_last("x"), *lost), max_states=10)
    assert (result.ok, result.exhausted, result.key) == (False, False, "y")


def test_rejects_what_the_model_does_not_know():
    with pytest.raises(ValueError, match="'incr'"):
        check(history((C1, "incr", "counter", None, 0, 10_000, OK, 1)))
    with pytest.raises(ValueError, match="'lost'"):
        check(history((C1, PUT, "x", 1, 0, 10_000, "lost", None)))
    with pytest.raises(ValueError, match="completion time"):
        check(history(put(C1, "x", 1, 0, None)))


# ── Agreement with brute force ────────────────────────────────────────────


def apply(data: dict[str, Any], op: Op) -> Any:
    """Run one operation on ``data`` as the store does, and return its result."""
    current = data.get(op.key)
    if op.kind == PUT:
        data[op.key] = op.arg
        return None
    if op.kind == GET:
        return current
    expected, new = op.arg
    if current != expected:
        return False
    data[op.key] = new
    return True


def random_history(rng: Rng) -> list[Op]:
    """Up to seven operations on one or two keys, with values that collide.

    Every operation takes effect at a random instant: an ok one within its
    interval, an info one at any later time or never, a failed one never. The
    results follow from those instants, so the history is linearizable, until
    half the time one result is changed, which usually makes it not.
    """
    ops: list[Op] = []
    instants: list[tuple[int, int]] = []
    for op_id in range(rng.randint(1, 7)):
        kind = rng.choice((PUT, GET, CAS))
        if kind == PUT:
            arg: Any = rng.randint(1, 3)
        elif kind == CAS:
            arg = (rng.choice((None, 1, 2, 3)), rng.randint(1, 3))
        else:
            arg = None
        start = rng.randint(0, 20)
        end: int | None = start + rng.randint(0, 10)
        outcome = rng.choice((OK, OK, OK, OK, INFO, INFO, FAIL))
        if outcome == OK:
            instants.append((rng.randint(start, end), op_id))
        elif outcome == INFO and rng.chance(0.5):
            instants.append((start + rng.randint(0, 30), op_id))
        if outcome == INFO and rng.chance(0.5):
            end = None
        key = "x" if rng.chance(0.8) else "y"
        ops.append(Op(op_id, C1 + rng.randint(0, 2), kind, key, arg, start, end, outcome))
    data: dict[str, Any] = {}
    for _, op_id in sorted(instants):
        result = apply(data, ops[op_id])
        if ops[op_id].outcome == OK:
            ops[op_id].result = result
    observers = [op for op in ops if op.outcome == OK and op.kind != PUT]
    if observers and rng.chance(0.5):
        op = rng.choice(observers)
        op.result = rng.choice((None, 1, 2, 3)) if op.kind == GET else not op.result
    return ops


def brute_force(ops: list[Op]) -> bool:
    """Linearizable, decided the slow way: every subset of the info operations,
    and every order of those and the ok ones."""
    done = [op for op in ops if op.outcome == OK]
    maybe = [op for op in ops if op.outcome == INFO]
    return any(
        explains(order)
        for size in range(len(maybe) + 1)
        for chosen in combinations(maybe, size)
        for order in permutations(done + list(chosen))
    )


def explains(order: tuple[Op, ...]) -> bool:
    """Whether operations taking effect in ``order`` fit real time and every result."""
    for position, op in enumerate(order):
        for later in order[position + 1 :]:
            if later.outcome == OK and later.complete_us < op.invoke_us:
                return False
    data: dict[str, Any] = {}
    return all(apply(data, op) == op.result or op.outcome == INFO for op in order)


def agree_with_brute_force(rng: Rng, count: int) -> None:
    disproved = 0
    for _ in range(count):
        ops = random_history(rng)
        result = check(ops)
        assert (result.ok, result.exhausted) == (brute_force(ops), False), ops
        if not result.ok:
            disproved += 1
            assert result.message
            assert set(result.ops) <= {op.id for op in ops if op.key == result.key}
    # Both verdicts are common, or the agreement would mean little.
    assert 0.15 < disproved / count < 0.85


def test_agrees_with_brute_force_on_small_random_histories():
    agree_with_brute_force(Rng(1, "brute force"), 300)


@pytest.mark.skipif(not os.environ.get("WORLDLINE_SOAK"), reason="soak test: set WORLDLINE_SOAK=1")
def test_agrees_with_brute_force_on_many_small_random_histories():
    agree_with_brute_force(Rng(2, "brute force"), 30_000)


def test_explanations_find_a_contradiction_only_where_there_is_one():
    """Every shape a message names is a proof on its own, so a linearizable
    history never shows one."""
    rng = Rng(3, "shapes")
    for _ in range(300):
        ops = random_history(rng)
        if brute_force(ops):
            for key in ("x", "y"):
                taken = [op for op in ops if op.key == key and op.outcome != FAIL]
                assert linearizability._recognise(key, taken) is None, ops


def furthest_by_brute_force(ops: list[Op]) -> int:
    """How far an order of the operations on one key gets, tried every way: the
    most ok operations, counted in order of completion, that one order places
    before the first one it leaves out."""
    ranked = sorted(
        (op for op in ops if op.outcome == OK),
        key=lambda op: (op.complete_us, op.invoke_us, op.id),
    )

    def furthest_from(placed: frozenset[int], data: dict[str, Any]) -> int:
        reached = next((k for k, op in enumerate(ranked) if op.id not in placed), len(ranked))
        for op in ops:
            if op.id in placed or any(
                other.outcome == OK and other.id not in placed and other.complete_us < op.invoke_us
                for other in ops
            ):
                continue
            after = dict(data)
            if apply(after, op) == op.result or op.outcome == INFO:
                reached = max(reached, furthest_from(placed | {op.id}, after))
        return reached

    return furthest_from(frozenset(), {})


def test_how_far_an_order_gets_is_exact():
    """How far an order gets is what the explanation of a violation reports.
    The search abandons configurations that strand an operation, and doing so
    must never hide an order that gets further."""
    rng = Rng(5, "how far")
    compared = 0
    for _ in range(300):
        ops = random_history(rng)
        for key in ("x", "y"):
            taken = [op for op in ops if op.key == key and op.outcome != FAIL]
            search = linearizability._Search(taken, 100_000)
            if search.run() is False:
                compared += 1
                assert search.furthest == furthest_by_brute_force(taken), ops
    assert compared > 50


# ── Speed ─────────────────────────────────────────────────────────────────


def register_history(rng: Rng, clients: int, per_client: int) -> list[Op]:
    """What the clients of a correct register see.

    Each client runs its operations on one key one after another, each lasting
    up to 6 ms, so operations of different clients overlap. Every write stores
    a new value, and a cas expects the value last planned to be written, as the
    Raft workload does. One operation in ten times out and takes effect up to
    three of its intervals later, or never; the rest take effect at a random
    instant of their intervals.
    """
    timeline = []
    for client in range(CLIENT_ID_BASE, CLIENT_ID_BASE + clients):
        now = rng.randint(0, 1_000)
        for _ in range(per_client):
            end = now + rng.randint(200, 6_000)
            timeline.append((now, end, client))
            now = end + rng.randint(0, 3_000)
    timeline.sort()
    ops: list[Op] = []
    instants: list[tuple[int, int]] = []
    planned = None
    for op_id, (start, end, client) in enumerate(timeline):
        roll = rng.random()
        if roll < 0.4:
            kind, arg = GET, None
        elif roll < 0.8:
            kind, arg = PUT, op_id
        else:
            kind, arg = CAS, (planned, op_id)
        if kind != GET:
            planned = op_id
        timed_out = rng.chance(0.1)
        ops.append(Op(op_id, client, kind, "x", arg, start, end, INFO if timed_out else OK))
        if not timed_out:
            instants.append((rng.randint(start, end), op_id))
        elif rng.chance(0.5):
            instants.append((start + rng.randint(0, 3 * (end - start)), op_id))
    data: dict[str, Any] = {}
    for _, op_id in sorted(instants):
        result = apply(data, ops[op_id])
        if ops[op_id].outcome == OK:
            ops[op_id].result = result
    return ops


def test_a_long_history_of_a_correct_register_checks_quickly():
    ops = register_history(Rng(4, "register"), clients=4, per_client=100)
    started = time.perf_counter()
    result = check(ops)
    elapsed = time.perf_counter() - started
    assert (result.ok, result.exhausted, result.checked) == (True, False, 400)
    assert result.explored < len(ops)
    assert elapsed < 1.0


def test_a_late_violation_in_a_long_history_is_proven_quickly():
    """Proving a violation means ruling out every order that might get past it.
    Near the end of a correct history, a read is made to return the value of a
    put overwritten long before, and then a value nobody wrote."""
    ops = register_history(Rng(4, "register"), clients=4, per_client=100)
    late = [op for op in ops if op.kind == GET and op.outcome == OK][-5]
    old = [
        op
        for op in ops
        if op.kind == PUT and op.outcome == OK and op.complete_us < late.invoke_us - 50_000
    ]
    for planted in (old[len(old) // 2].arg, -1):
        late.result = planted
        started = time.perf_counter()
        result = check(ops)
        elapsed = time.perf_counter() - started
        assert (result.ok, result.ops[-1]) == (False, late.id)
        assert result.explored < 2_000
        assert elapsed < 1.0
