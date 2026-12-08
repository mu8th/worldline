# WorldLine

WorldLine runs a distributed system written with Python's asyncio inside one
thread, on a virtual clock, with a simulated network and disks that fail on a
schedule, so that every run is a pure function of one integer seed.

It exists because the bugs that matter in distributed systems hide behind a rare
combination of crashes, delays and partitions, and a test that finds one should
be able to show it again, cut it down to its cause, and replay it step by step.

Pure Python 3.11 or later, standard library only. The design notes are in
[docs/DESIGN.md](docs/DESIGN.md).

## See it find a bug

The smallest example is a counter. One server holds an integer, and three
clients add one to it by reading the value and writing back one more. This is
the server and the client, from
[worldline/systems/counter.py](worldline/systems/counter.py):

```python
class Server:
    """The whole service: one integer, changed by whichever message arrives next."""

    def __init__(self) -> None:
        self.counter = 0

    async def run(self, ctx: Context) -> None:
        while True:
            src, message = await ctx.recv()
            if isinstance(message, Write):
                self.counter = message.value
            elif isinstance(message, Increment):
                self.counter += 1
            ctx.send(src, Reply(self.counter))


async def read_then_write(ctx: Context) -> int:
    """Add one in two round trips. Another client's write can land between them."""
    ctx.send(SERVER, Read())
    _, reply = await ctx.recv()
    ctx.note(f"read {reply.value}, will write {reply.value + 1}")
    ctx.send(SERVER, Write(reply.value + 1))
    _, reply = await ctx.recv()
    return reply.value
```

Nothing crashes and no message is lost in this scenario. The seed decides only
on which ticks of a shared clock each client increments, and how long each
message takes. At the end of the run the scenario checks that the counter is not
behind the number of increments the clients saw acknowledged.

`explore` runs seeds from 0 until one fails:

```console
$ python -m worldline explore counter-lost-update
exploring counter-lost-update: seeds 0 to 999, until one fails
  seed 2 fails: lost-update: counter is 8 after 9 acknowledged increments

3 seeds in 3 ms (0.9 ms per run), 1 failed

VIOLATION  lost-update at 5,000 ms of seed 2
  counter is 8 after 9 acknowledged increments

  Every one of those increments was acknowledged, yet the counter is 1 behind: clients
  read the same value and each wrote back that value plus one.

  evidence, as the check recorded it (processes by id):
    counter  8
    acked    9

replay:  python -m worldline replay counter-lost-update --seed 2
shrink:  python -m worldline shrink counter-lost-update --seed 2 --out counter-lost-update-seed-2.json
```

`shrink` takes the failing plan apart and keeps only what the failure needs. Nine
increments become two, on different clients, on the same tick:

```console
$ python -m worldline shrink counter-lost-update --seed 2 --out counter-lost-update-seed-2.json
shrinking counter-lost-update seed 2
  ops          0 faults     5 ops      5,000 ms
  ops          0 faults     4 ops      5,000 ms
  ops          0 faults     2 ops      5,000 ms

                       BEFORE     AFTER
  faults                    0         0
  client operations         9         2
  virtual time       5,000 ms  5,000 ms
  8 runs in 3 ms

faults left: 0
client operations left: 2
  4,480.000 ms  c2  incr counter
  4,480.000 ms  c3  incr counter

VIOLATION  lost-update at 5,000 ms
  counter is 1 after 2 acknowledged increments

  Every one of those increments was acknowledged, yet the counter is 1 behind: clients
  read the same value and each wrote back that value plus one.

  evidence, as the check recorded it (processes by id):
    counter  1
    acked    2

plan written to counter-lost-update-seed-2.json
replay:  python -m worldline replay counter-lost-update --seed 2 --plan counter-lost-update-seed-2.json
```

`replay` prints the run as a timeline. Both clients read 0 before either write
arrives, and both write 1:

```console
$ python -m worldline replay counter-lost-update --seed 2 --plan counter-lost-update-seed-2.json
counter-lost-update seed 2 with the plan in counter-lost-update-seed-2.json: 0 faults, 2 client operations, 5,000 ms

       ms  who    what
4,480.000  c2     op 0 starts: incr counter
4,480.000  c3     op 1 starts: incr counter
4,482.307  c3     read 0, will write 1
4,483.189  c2     read 0, will write 1
4,486.485  c3     op 1 ok: incr counter returned 1
4,487.594  c2     op 0 ok: incr counter returned 1
5,000.000  check  VIOLATION lost-update: counter is 1 after 2 acknowledged increments

VIOLATION  lost-update at 5,000 ms
  counter is 1 after 2 acknowledged increments

  Every one of those increments was acknowledged, yet the counter is 1 behind: clients
  read the same value and each wrote back that value plus one.

  evidence, as the check recorded it (processes by id):
    counter  1
    acked    2
```

The fix sends one `Increment` message, so the server reads and writes in one
step. The scenario `counter-atomic` runs it on the same ticks:

```console
$ python -m worldline explore counter-atomic --seeds 2000
exploring counter-atomic: seeds 0 to 1,999, until one fails
    200 of 2,000 seeds  0 failed  131 ms
    400 of 2,000 seeds  0 failed  265 ms
    600 of 2,000 seeds  0 failed  402 ms
    800 of 2,000 seeds  0 failed  537 ms
  1,000 of 2,000 seeds  0 failed  666 ms
  1,200 of 2,000 seeds  0 failed  796 ms
  1,400 of 2,000 seeds  0 failed  935 ms
  1,600 of 2,000 seeds  0 failed  1.08 s
  1,800 of 2,000 seeds  0 failed  1.21 s
  2,000 of 2,000 seeds  0 failed  1.34 s

2,000 seeds in 1.34 s (0.7 ms per run), 0 failed
```

## The real target: Raft

[worldline/systems/raft](worldline/systems/raft) is a key-value store replicated
with Raft: leader election, log replication, the rule for committing entries of
earlier terms, and the client interaction of section 8 of the paper, with
exactly-once commands and reads that go through the log. A checker watches four
of the safety properties of Figure 3 while the run goes (election safety, log
matching, leader completeness, state machine safety). When the run ends, the
clients' history must be linearizable.

Six bugs are planted in it. Each is a one-line change at a place marked
`# BUG <id>:` in the code, switched on by `RaftConfig(bugs=...)`, and each has a
scenario named `raft-<id>` whose settings make the failure likely. A test runs
the same settings with the bug switched off and requires 200 seeds (2,000 in
the soak) to pass, so the settings do not manufacture the failure.

| Bug | What breaks | First failing seed | Plan before shrinking | After shrinking |
|---|---|---|---|---|
| `ack-before-fsync`: replies leave before the disk sync | A follower acknowledges an entry, crashes inside its fsync and comes back without it; a leader is elected without a committed entry | 2 | 13 faults, 80 operations | 5 faults, 7 operations |
| `commit-any-term`: entries of earlier terms committed by counting | The Figure 8 failure: an entry of an earlier term is committed, then a node with a later entry at that index wins and overwrites it | 4 | 44 faults, 80 operations | 6 faults, 15 operations |
| `vote-without-log-check`: votes granted without comparing logs | A node that missed committed entries wins an election | 0 | 21 faults, 40 operations | 3 faults, 9 operations |
| `truncate-on-append`: every AppendEntries truncates the log | A delayed older AppendEntries erases an entry the follower had acknowledged; a leader is elected without it | 10 | 11 faults, 40 operations | 1 fault, 6 operations |
| `stale-read`: a leader answers reads from local state | A deposed leader returns a value a newer write had replaced; only linearizability sees it | 5 | 15 faults, 40 operations | 3 faults, 5 operations |
| `no-dedup`: a retried command is applied twice | A retried compare-and-set is applied again, fails the second time, and its client is told it failed although it took effect; only linearizability sees it | 6 | 8 faults, 40 operations | 1 fault, 5 operations |

"First failing seed" counts from seed 0, so seed 2 is the third run. A plan's
size is its faults and its client operations. The shrunk plans are 1-minimal:
removing any one remaining fault or operation makes the failure go away or
change kind.

The correct implementation, scenario `raft` (5 nodes, 3 clients, 40 operations,
3 virtual seconds, crashes, partitions and bursts of message loss): 50,000
seeds, 0 violations, every history proven linearizable, at 190 runs per second
with 6 worker processes (48 per second in one process). Measured on a 6-core
Intel laptop CPU (Core i7-10850H) with Python 3.12 on Windows 11.

A shrunk Raft failure reads like a bug report. This is the end of
`python -m worldline shrink raft-truncate-on-append --seed 10`:

```console
                       BEFORE         AFTER
  faults                   11             1
  client operations        40             6
  virtual time       3,000 ms  1,015.775 ms
  71 runs in 508 ms

faults left: 1
    550.000 ms  partition n4 n5 | n1 n2 n3 for 371.8 ms
client operations left: 6
     24.054 ms  c3  put z = 1
    131.255 ms  c1  get z
    138.840 ms  c2  cas y 2 -> 5
    205.979 ms  c1  get y
    395.202 ms  c1  put z = 8
    551.064 ms  c3  get x

VIOLATION  leader-completeness at 965.775 ms
  n4 leads term 3 without the entry n2 committed at index 7

  n2 committed c3's get x of term 1 at index 7 while in term 1, at 569.423 ms. n4 won
  term 3 at 965.775 ms with a log of 6 entries that ends before that index. Its votes
  came from n4, n5, n3.

  evidence, as the check recorded it (processes by id):
    leader             3
    term               3
    index              7
    entry              c3's get x
    entry_term         1
    committed_by       1
    committed_in_term  1
    committed_us       569423
    elected_us         965775
    log_length         6
    held_term          null
    voters             [3, 4, 2]

save:    python -m worldline shrink raft-truncate-on-append --seed 10 --out raft-truncate-on-append-seed-10.json
replay:  python -m worldline replay raft-truncate-on-append --seed 10 --plan raft-truncate-on-append-seed-10.json
```

## How it works

```text
  seed ──> Scenario.plan(seed) ──> Plan: faults, client operations, duration, network
                                     │
                                     ▼
  World ── SimLoop: the asyncio event loop, on a virtual clock
    │      Network: delay, loss, duplication, partitions
    │      Disk per process: writes durable only after fsync
    │      Rng: named random streams, all derived from the seed
    │
    ├── processes (your code): each gets a Context, and nothing else
    │
    ├── Trace: every event ──> SHA-256 fingerprint
    ├── History: every client operation ──> linearizability checker
    └── Violation, or none

  explore: many seeds ──> shrink: smaller plans, same seed ──> replay
```

**Virtual time.** `SimLoop` is a real `asyncio.AbstractEventLoop`. Time is an
integer count of microseconds, and it moves only when no callback is ready: then
it jumps to the next timer. `asyncio.sleep(3600)` returns at once, an hour
later. Coroutines, tasks, `wait_for`, `timeout`, queues, locks and `TaskGroup`
work unchanged, and callbacks due at the same instant run in a fixed order, so
the same inputs run the same callbacks in the same order every time.

**Everything through Context.** Code under test is a coroutine that receives a
`Context`: `send`, `broadcast`, `recv`, `timer`, `sleep_us`, `now_us`, `disk`,
`rng` and `spawn`, and `note`, `role` and `emit` to write to the trace. That is
its only view of the outside. A crash cancels every task the
process owns and discards whatever its disk had not synced; after a crash the
old context can no longer act, so cleanup code in a cancelled task cannot send a
message on behalf of a dead process. A restart runs the main coroutine again on
the surviving disk.

**Faults as data.** A fault schedule is a list of `Fault(at_us, kind, args)`:
crash, restart, partition, isolate, heal, cut, mend, loss, latency. A target can
be `"leader"`, resolved when the fault fires. Every fault is safe in any state
(crashing a dead process does nothing), so any subset of a schedule is a valid
schedule. That is what lets the shrinker delete faults freely, and lets a plan
be saved as JSON, edited by hand and run again.

**Fingerprints.** Everything observable is appended to the trace as a tuple of
integers, strings, `None` and lists, and the trace is hashed as it grows. Two
runs with the same fingerprint executed the same steps in the same order. The
tests compare fingerprints across processes started with different
`PYTHONHASHSEED` values, which is how a stray dependency on hash order is
caught.

**Shrinking.** A failing plan is shrunk by delta debugging (Zeller's ddmin, in
the form that only removes): drop large chunks of the faults, then of the
client operations, halving the chunk down to single items, and keep each removal
after which the run still fails with the same kind of violation. The passes
repeat until a whole round changes nothing, which makes the result 1-minimal.
The seed stays fixed, so a smaller run is identical to the original up to the
first moment something removed would have acted.

**Linearizability.** The checker decides whether one order of the clients'
operations, consistent with real time, explains every result. It is the search
of Wing and Gong with Lowe's memoisation, checked key by key, the same approach
as Knossos and Porcupine. A timed-out operation may have taken effect at any
point after it was invoked, or never, and the checker allows all three. A
search that runs out of budget is reported as unproven, never as a violation.

## What determinism costs

Code under test has to follow a few rules. It reaches the network, the disk,
timers and randomness only through its `Context` (asyncio's own sleeps and
timeouts are fine: they run on virtual time). It never calls `time.time()`, the
`random` module, `uuid` or `os.urandom`, and never starts a thread or opens a
socket. It never iterates over a set or relies on the hash order of strings or
objects; it sorts first, or keeps a list or a dict. Messages and stored values
are immutable, because they are passed by reference. Trace events hold only
integers, strings, booleans, `None` and lists or tuples of those, never floats.

Four problems came up while building this, and each has a fix in the code.

**Set order and string hashing.** A set of strings iterates in an order that
depends on `PYTHONHASHSEED`, which is random for every new process. The same
three-key set `{"x", "y", "z"}` listed in six processes:

```text
PYTHONHASHSEED=0  ['y', 'x', 'z']
PYTHONHASHSEED=1  ['x', 'z', 'y']
PYTHONHASHSEED=2  ['y', 'z', 'x']
PYTHONHASHSEED=3  ['x', 'z', 'y']
PYTHONHASHSEED=4  ['y', 'x', 'z']
PYTHONHASHSEED=5  ['z', 'x', 'y']
```

A run that sends one message per element of such a set draws network delays in
a different order in every process, and a seed found on one machine does not
replay on another. The simulator keeps insertion-ordered dicts where it needs a
set it iterates (the tasks a crash cancels, the keys an fsync writes) and sorts
where order comes from outside (the members of a partition). Three test files
run a scenario in subprocesses with different hash seeds and require the same
fingerprint.

**TaskGroup cancels its children in set order.** In CPython 3.11 through 3.14,
`asyncio.TaskGroup` keeps its tasks in a set, and when one child fails it
cancels the others in the set's iteration order. A task's default hash comes
from its memory address. The same program, a group of eight sleeping workers
`a` to `h` and one that raises, run six times in one process:

```text
stock asyncio:  hbfdagce  dhfgeacb  dhfcegab  dhfbeacg  egacdfbh  habfcgde
SimLoop:        abcdefgh  abcdefgh  abcdefgh  abcdefgh  abcdefgh  abcdefgh
```

`SimLoop` creates every task as a `SimTask`, whose hash is its creation number.
The number has to be set before `asyncio.Task.__init__` runs, because asyncio
hashes the task during construction.

**Floating point that differs between platforms.** IEEE 754 makes addition,
multiplication, division and square root give the same bits everywhere, but
`log`, `exp` and the other transcendental functions come from the platform's
math library and may differ in the last bit. So randomness is drawn only from
`random.Random.random()`, whose sequence CPython guarantees for a given seed;
`randint`, `choice` and `shuffle` are rebuilt on it with integer arithmetic,
because the library's own versions carry no such guarantee. Fault times are
drawn as one chance per 10 ms slot instead of exponential gaps, which would need
a logarithm. Time is integer microseconds everywhere, and `loop.time()` is
derived from it only for asyncio's callers.

**Faults injected at the same instant as something else.** A `Session` steps a
run and accepts new faults as it goes, and it must produce exactly the trace of
a fresh run of its final plan. Timers due at the same microsecond fire in the
order they were requested. A fault in the plan is requested before the run
starts, so it fires before anything a process scheduled for that instant; the
same fault injected halfway through is requested last, and would fire after
them. Timers therefore carry a rank, and at one instant the plan's faults fire
first, then the world's own follow-ups (the restart a timed crash scheduled),
then the processes' timers. The middle rank was added while writing this
README: an injected crash due at the very microsecond of an earlier crash's
automatic restart fired after the restart in the session and before it in a
fresh run. `tests/test_scenario.py` now covers that case.

## Using it on your own code

A `Scenario` turns a seed into a run. It says what the clients do
(`workload`), which processes exist (`build`), and what must hold at the end
(`check`). This one is a store that acknowledges a write before it is durable.
Save it as `durable_writes.py` in the repository root and run
`python durable_writes.py`:

```python
from worldline.explore import explore
from worldline.faults import FaultProfile
from worldline.scenario import Scenario
from worldline.shrink import shrink


async def server(ctx):
    while True:
        client, (key, value) = await ctx.recv()
        ctx.disk.put(key, value)
        # The bug: the acknowledgement leaves before the write is durable.
        # The fix is one line here: await ctx.disk.fsync()
        ctx.send(client, key)


def client_running(ops):
    async def client(ctx):
        for at_us, _client, kind, key, value in ops:
            await ctx.sleep_us(max(0, at_us - ctx.now_us()))
            op = ctx.history.invoke(ctx.id, kind, key, value)
            ctx.send(0, (key, value))
            await ctx.recv()
            ctx.history.ok(op)

    return client


class DurableWrites(Scenario):
    name = "durable-writes"
    nodes = 1
    clients = 1
    duration_us = 1_000_000
    profile = FaultProfile(crash_rate=2.0, aim_at_leader=0.0)

    def workload(self, rng):
        return [(rng.randint(0, 900_000), 0, "put", f"k{i}", i) for i in range(10)]

    def build(self, world, plan):
        world.add_node(server)
        world.add_client(client_running(plan.ops))
        return world.procs[0].disk

    def check(self, world, disk):
        for op in world.history.ops:
            if op.outcome == "ok" and disk.get(op.key) != op.arg:
                world.fail("lost-write", f"{op.key} = {op.arg} was acknowledged, then lost")
                return


scenario = DurableWrites()
found = explore(scenario, range(1000))
failure = found.first_failure
print(f"seed {failure.seed} fails: {failure.title}")
smallest = shrink(scenario, failure.seed)
print(f"shrunk in {smallest.runs} runs to:")
for at_us, _client, kind, key, value in smallest.minimal.ops:
    print(f"  {at_us / 1000:g} ms  {kind} {key} = {value}")
for fault in smallest.minimal.faults:
    print(f"  {fault.at_us / 1000:g} ms  {fault.describe()}")
```

```console
$ python durable_writes.py
seed 0 fails: k3 = 3 was acknowledged, then lost
shrunk in 9 runs to:
  795.123 ms  put k7 = 7
  890 ms  crash n1 for 242.85 ms
```

Any acknowledged write followed by a crash shows the bug, so the shrunk plan
keeps one of each, not necessarily the write the first failure named. With
`await ctx.disk.fsync()` added before the acknowledgement, all 1,000 seeds pass.

For a test of plain asyncio code, `worldline.testing.simulate` runs an
`async def` test once per seed, each on a fresh `World`. The test receives the
world as its first argument; any further parameters are pytest fixtures as
usual. Save this under `tests/` and run it with `python -m pytest`:

```python
import asyncio

from worldline.testing import simulate


@simulate(seeds=50)
async def test_a_call_times_out_once_the_server_is_down(world):
    async def server(ctx):
        while True:
            sender, n = await ctx.recv()
            ctx.send(sender, n + 1)

    answers = []

    async def client(ctx):
        for n in range(4):
            ctx.send(0, n)
            try:
                _, reply = await asyncio.wait_for(ctx.recv(), timeout=0.1)
            except TimeoutError:
                reply = None
            answers.append(reply)
            await asyncio.sleep(1)

    world.add_node(server)
    world.add_client(client)
    world.at(2_500_000, world.crash, 0)  # 2.5 s of virtual time
    await asyncio.sleep(10)  # returns at once; the clock jumps
    assert answers == [1, 2, 3, None]
```

The ten seconds of virtual time cost almost no wall time: all 50 seeds run in
under a tenth of a second. When a seed fails, the assertion message names it, and
setting `WORLDLINE_SEED` to that number runs that seed alone.

## Limits

There are no real sockets, threads or subprocesses: code under test must be
written against `Context`, and an existing service that opens its own
connections needs an adapter. Handlers take no virtual time, so CPU cost and
slow nodes are not modelled. The disk loses unsynced writes on a crash and
nothing else: there are no torn writes, no corrupted sectors and no fsync that
lies. All processes read one exact clock; clocks do not drift, so a protocol
that relies on leases or clock bounds looks safer here than it is. Partitions
are symmetric. The Raft implementation has no membership changes, no log
compaction or snapshots, no pre-vote and no leadership transfer, client
sessions never expire, and clients do not crash. The linearizability checker
knows one model, a key-value register with put, get and compare-and-set.

## Related work

**FoundationDB** tests its database by running the whole cluster in one thread
under a deterministic simulator of network, disks and machines. WorldLine is that
idea applied to Python's asyncio, at the scale of a library.

**TigerBeetle's VOPR** runs TigerBeetle's replicated state machine under a
seeded simulator with injected faults. It is built for one system; WorldLine is
a general harness with a Raft store as its example.

**Jepsen** tests real deployments by injecting faults into real networks and
checking the recorded histories, with **Knossos** (Clojure) and **Porcupine**
(Go) as linearizability checkers. A Jepsen run cannot be replayed exactly;
WorldLine's runs can, and its checker uses the same search as those two.

**Antithesis** runs unmodified software deterministically inside a hypervisor.
WorldLine needs code written against `Context`, and in return needs nothing but
the Python standard library.

**turmoil** and **madsim** bring deterministic simulation to asynchronous Rust:
turmoil simulates hosts and the network for Tokio code, and madsim replaces the
runtime with a deterministic one. WorldLine does the same for asyncio by
replacing only the event loop.

**Trio's autojump clock** (`trio.testing.MockClock` with `autojump_threshold`)
jumps virtual time forward whenever every task is blocked. `SimLoop` jumps the
same way, and adds the network, disks, faults and seeded randomness.

## Development

The tests need pytest and the lint needs ruff:

```console
python -m pip install "pytest>=8.0" "ruff==0.16.6"
python -m pytest
WORLDLINE_SOAK=1 python -m pytest
ruff check .
```

The default suite runs 252 tests and skips the 14 soak tests; it takes about a
minute on the machine above. `WORLDLINE_SOAK=1` runs the soak tests too, with
thousands of seeds where the default runs hundreds; all 266 tests take about
12 minutes there.

CI runs the lint and the tests on Python 3.11, 3.12, 3.13 and 3.14, and the
soak on 3.12.

## License

MIT. See [LICENSE](LICENSE).
