"""SimLoop: virtual time, ordering, and compatibility with stock asyncio."""

from __future__ import annotations

import asyncio

import pytest

from worldline.loop import DEADLINE, IDLE, STEPS, STOPPED, SimLoop
from worldline.rng import Rng


def run(coro):
    loop = SimLoop()
    try:
        return loop.run_until_complete(coro), loop
    finally:
        loop.close()


def test_sleep_advances_virtual_time_without_waiting():
    async def main():
        await asyncio.sleep(3600)
        return asyncio.get_running_loop().time()

    result, loop = run(main())
    assert result == 3600.0
    assert loop.now_us == 3_600_000_000


def test_timers_fire_in_time_order_then_request_order():
    loop = SimLoop()
    fired: list[str] = []
    loop.call_later(0.2, fired.append, "late")
    loop.call_later(0.1, fired.append, "early-1")
    loop.call_later(0.1, fired.append, "early-2")
    loop.call_soon(fired.append, "now")
    assert loop.run_until(None) == IDLE
    assert fired == ["now", "early-1", "early-2", "late"]
    assert loop.now_us == 200_000


def test_at_one_instant_a_higher_rank_fires_first_however_late_it_was_requested():
    loop = SimLoop()
    fired: list[str] = []
    loop.call_at_us(1_000, fired.append, "rank 0, first")
    loop.call_at_us(1_000, fired.append, "rank 1, first", rank=1)
    loop.call_at_us(1_000, fired.append, "rank 0, second")
    loop.call_at_us(1_000, fired.append, "rank 2", rank=2)
    loop.call_at_us(1_000, fired.append, "rank 1, second", rank=1)
    loop.run_until(None)
    assert fired == ["rank 2", "rank 1, first", "rank 1, second", "rank 0, first", "rank 0, second"]


def test_run_until_stops_exactly_at_the_deadline():
    loop = SimLoop()
    fired: list[int] = []
    for ms in (10, 20, 30):
        loop.call_at_us(ms * 1000, fired.append, ms)
    assert loop.run_until(20_000) == DEADLINE
    assert fired == [10, 20]
    assert loop.now_us == 20_000
    assert loop.run_until(25_000) == DEADLINE
    assert fired == [10, 20] and loop.now_us == 25_000
    assert loop.run_until(None) == IDLE
    assert fired == [10, 20, 30]


def test_idle_run_still_reaches_the_deadline():
    loop = SimLoop()
    assert loop.run_until(5_000) == IDLE
    assert loop.now_us == 5_000


def test_cancelled_timer_never_fires():
    loop = SimLoop()
    fired: list[str] = []
    handle = loop.call_later(1, fired.append, "cancelled")
    loop.call_later(2, fired.append, "kept")
    handle.cancel()
    loop.run_until(None)
    assert fired == ["kept"]


def test_many_cancelled_timers_are_compacted():
    loop = SimLoop()
    handles = [loop.call_later(100 + i, lambda: None) for i in range(5000)]
    for handle in handles:
        handle.cancel()
    assert len(loop._timers) < 2500
    fired: list[int] = []
    loop.call_later(1, fired.append, 1)
    loop.run_until(None)
    assert fired == [1]


def test_stop_and_step_budget():
    loop = SimLoop()

    def spin():
        loop.call_soon(spin)

    loop.call_soon(spin)
    assert loop.run_until(None, max_steps=50) == STEPS
    assert loop.steps == 50
    loop.call_soon(loop.stop)
    assert loop.run_until(None, max_steps=10) == STOPPED


def test_wait_for_times_out_in_virtual_time():
    async def main():
        loop = asyncio.get_running_loop()
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.sleep(10), timeout=1.5)
        return loop.time()

    result, _ = run(main())
    assert result == 1.5


def test_timeout_context_manager():
    async def main():
        try:
            async with asyncio.timeout(0.25):
                await asyncio.sleep(99)
        except TimeoutError:
            return asyncio.get_running_loop().time()
        return None

    result, _ = run(main())
    assert result == 0.25


def test_queue_event_lock_and_gather():
    async def main():
        queue: asyncio.Queue[int] = asyncio.Queue()
        event = asyncio.Event()
        lock = asyncio.Lock()
        seen: list[int] = []

        async def producer():
            for i in range(5):
                await asyncio.sleep(0.01)
                await queue.put(i)
            event.set()

        async def consumer():
            while len(seen) < 5:
                item = await queue.get()
                async with lock:
                    seen.append(item)

        await asyncio.gather(producer(), consumer())
        await event.wait()
        return seen, asyncio.get_running_loop().time()

    (seen, now), _ = run(main())
    assert seen == [0, 1, 2, 3, 4]
    assert now == pytest.approx(0.05)


def test_task_group_and_cancellation():
    async def main():
        started: list[str] = []
        cancelled: list[str] = []

        async def worker(name: str):
            started.append(name)
            try:
                await asyncio.sleep(100)
            except asyncio.CancelledError:
                cancelled.append(name)
                raise

        async def boom():
            await asyncio.sleep(1)
            raise ValueError("boom")

        with pytest.raises(ExceptionGroup):
            async with asyncio.TaskGroup() as group:
                group.create_task(worker("a"))
                group.create_task(worker("b"))
                group.create_task(boom())
        return started, cancelled, asyncio.get_running_loop().time()

    (started, cancelled, now), _ = run(main())
    assert started == ["a", "b"]
    assert cancelled == ["a", "b"]
    assert now == 1.0


def test_tasks_hash_by_creation_order_so_sets_of_tasks_are_deterministic():
    async def main():
        loop = asyncio.get_running_loop()
        tasks = {loop.create_task(asyncio.sleep(0)) for _ in range(50)}
        order = [hash(task) for task in tasks]
        await asyncio.gather(*tasks)
        return order

    first, _ = run(main())
    second, _ = run(main())
    assert first == second and sorted(first) == list(range(2, 52))


def test_deadlock_is_reported_not_hung():
    async def main():
        await asyncio.get_running_loop().create_future()

    loop = SimLoop()
    with pytest.raises(RuntimeError, match="idle"):
        loop.run_until_complete(main())


def test_callback_errors_are_collected():
    loop = SimLoop()
    loop.call_soon(lambda: 1 / 0)
    loop.run_until(None)
    assert len(loop.errors) == 1
    assert isinstance(loop.errors[0]["exception"], ZeroDivisionError)


def test_real_io_is_not_available():
    loop = SimLoop()
    with pytest.raises(NotImplementedError):
        loop.run_in_executor(None, print)


def test_running_inside_another_loop_restores_it():
    async def inner():
        await asyncio.sleep(5)
        return "inner"

    async def outer():
        before = asyncio.get_running_loop()
        me = asyncio.current_task()
        value = SimLoop().run_until_complete(inner())
        assert asyncio.get_running_loop() is before
        assert asyncio.current_task() is me
        await asyncio.sleep(0)
        return value

    assert asyncio.run(outer()) == "inner"


def test_the_simulations_tasks_are_the_running_task_while_it_runs():
    # Since Python 3.14 a thread has one running task, not one per loop: the
    # task that starts a simulation has to step aside for the simulation's own.
    seen = []

    async def inner():
        seen.append(asyncio.current_task())
        await asyncio.sleep(1)
        seen.append(asyncio.current_task())

    async def outer():
        sim = SimLoop()
        sim.run_until_complete(inner())
        return asyncio.current_task(), sim

    me, sim = asyncio.run(outer())
    assert seen[0] is seen[1] and seen[0] is not me and seen[0].get_loop() is sim
    assert sim.errors == []


def test_a_simulation_that_fails_still_hands_the_thread_back():
    async def stuck():
        await asyncio.get_running_loop().create_future()

    async def outer():
        me = asyncio.current_task()
        with pytest.raises(RuntimeError, match="idle"):
            SimLoop().run_until_complete(stuck())
        assert asyncio.current_task() is me
        await asyncio.sleep(0)  # the outer loop can still step this task
        return "outer"

    assert asyncio.run(outer()) == "outer"


def test_running_from_a_plain_callback_of_another_loop():
    # No task is running when a callback starts the simulation, so there is
    # none to set aside and none to put back.
    async def inner():
        await asyncio.sleep(5)
        return "inner"

    async def outer():
        loop = asyncio.get_running_loop()
        done = loop.create_future()

        def start():
            try:
                done.set_result(SimLoop().run_until_complete(inner()))
            except Exception as exc:
                done.set_exception(exc)

        loop.call_soon(start)
        value = await done
        assert asyncio.get_running_loop() is loop
        return value

    assert asyncio.run(outer()) == "inner"


def test_a_simulation_can_run_inside_a_simulation():
    async def inner():
        await asyncio.sleep(2)
        return asyncio.get_running_loop().time()

    async def outer():
        await asyncio.sleep(1)
        inner_time = SimLoop().run_until_complete(inner())
        await asyncio.sleep(1)
        return inner_time, asyncio.get_running_loop().time()

    # Each loop keeps its own clock: two seconds pass in each.
    assert run(outer())[0] == (2.0, 2.0)


def _interleaving(seed: int | None) -> list[int]:
    loop = SimLoop(rng=None if seed is None else Rng(seed, "scheduler"))
    order: list[int] = []

    async def worker(i: int):
        for _ in range(3):
            await asyncio.sleep(0)
            order.append(i)

    async def main():
        await asyncio.gather(*(worker(i) for i in range(6)))

    loop.run_until_complete(main())
    loop.close()
    return order


def test_fifo_by_default_and_seeded_shuffle_on_request():
    fifo = _interleaving(None)
    assert fifo == [0, 1, 2, 3, 4, 5] * 3
    a, b, c = _interleaving(1), _interleaving(1), _interleaving(2)
    assert a == b  # same seed, same interleaving
    assert a != fifo and a != c  # and it does explore other orders
    assert sorted(a) == sorted(fifo)
