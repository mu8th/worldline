# WorldLine design notes

These notes walk through the decisions behind WorldLine and the alternatives
that were set aside, for an engineer who wants to understand the code or extend
it. The README says what the project does; this says why it is built the way it
is. File names refer to the `worldline` package.

## The shape of a run

A run is a pure function of three inputs: a scenario, a seed and a plan. The
scenario (`scenario.py`) says which processes exist and what must hold. The
plan is plain data: a fault schedule, the client operations, a duration and the
network settings. `Scenario.plan(seed)` derives a plan from the seed, and
`Scenario.run(seed, plan)` runs any plan with any seed. Everything else is
built on that second form: exploring tries many seeds with the plans they
imply, shrinking keeps the seed and tries smaller plans, and a session edits
the plan while the run is in progress.

A `World` (`world.py`) owns one run: the event loop, the network, one disk per
process, the random streams, the trace and the client history. Nothing in it is
global, so two worlds can exist side by side in one process, and a run started
from inside a real asyncio program (a web handler, a notebook) pauses that
program's loop and restores it afterwards.

## The event loop

`SimLoop` (`loop.py`) subclasses `asyncio.AbstractEventLoop` and implements the
part that coroutines, tasks and futures are built on:

* `time`, `call_soon`, `call_soon_threadsafe` (the same operation: there is one
  thread), `call_later` and `call_at`;
* `create_future` and `create_task`;
* `run_forever`, `run_until_complete`, `stop`, `is_running`, `is_closed` and
  `close`;
* the exception handler methods, the debug flag, and no-op
  `shutdown_asyncgens` and `shutdown_default_executor`.

Two methods are its own: `call_at_us`, which schedules at an integer microsecond
with a rank (see the ordering rules), and `run_until(when_us, max_steps)`, which
runs up to an instant or a step budget and says why it stopped (`idle`,
`deadline`, `stopped`, `steps`). The world steps a run with `run_until`.

Everything else is left to the base class, which raises `NotImplementedError`:
sockets, servers, `getaddrinfo`, pipes and subprocesses, `add_reader` and
`add_writer`, signal handlers, `run_in_executor`, `sendfile` and TLS. Each of
these reaches the operating system, and the answer it gets depends on the
machine and the moment. A simulated process reaches the network and the disk
through its `Context` instead. The cost is that existing asyncio code that
opens its own connections must be adapted; the benefit is that a forgotten real
socket fails loudly instead of quietly making runs unrepeatable.

Time is an integer number of microseconds. `loop.time()` returns it as float
seconds because asyncio expects that, and `call_later` rounds a float delay to
the nearest microsecond. Integer time makes ordering exact: two events are at
the same instant or they are not, on every platform.

Tasks are `SimTask`, an `asyncio.Task` whose hash is its creation number rather
than its address. asyncio keeps tasks in sets (`TaskGroup`, `asyncio.wait`, the
weak set of all tasks), and a set iterates in hash order; with address hashes,
a `TaskGroup` whose child fails cancels the others in a different order from
one run to the next. The number is assigned before `Task.__init__` runs,
because asyncio hashes the task during construction.

A cancelled timer stays in the heap and is skipped when it reaches the top. A
workload that rearms a timeout on every message would grow the heap without
bound, so when more than 512 entries are cancelled and they are more than half
of the heap, the heap is rebuilt in place.

## The ordering rules

Determinism needs a total order on everything that happens, and these rules
give one:

1. Time first. The loop runs every ready callback before the clock moves, and
   then the clock jumps to the earliest timer.
2. At one instant, timers fire by rank, highest first: the faults of the plan,
   then the world's own callbacks (`World.at` and `World.after`, used for the
   follow-up of a timed fault, such as a restart), then everything processes
   scheduled (their timers, sleeps and message arrivals).
3. Within a rank, timers fire in the order they were requested. A sequence
   number breaks the tie, so the heap never compares two handles.
4. Ready callbacks run first in, first out, as asyncio promises.

`World(seed, interleave=True)` replaces rule 4 with a seeded choice among the
ready callbacks. That explores task interleavings that FIFO order never
produces, still from the seed. `worldline.testing.simulate(interleave=True)`
exposes it for tests of plain asyncio code, where the network is not the source
of variety.

The client history follows the same discipline from the other side: it keeps
times, not the order of two events within one microsecond, so the
linearizability checker treats a completion and an invocation at the same
instant as concurrent.

## Processes, crashes and restarts

`World.add_node` adds a server process (ids 0, 1, 2, ..., named n1, n2, ...)
and `World.add_client` a client (ids from 100, named c1, c2, ...). Booting a
process creates a `Context` for this incarnation and runs the process's main
coroutine as a task. Tasks started with `Context.spawn` belong to the same
incarnation.

A crash does what a power cut does. Every task of the process is cancelled, in
the order it was started; its memory is gone, because the next incarnation
starts from a fresh call of the main coroutine; its disk forgets every
unsynced write; its timers never fire; messages that arrive while it is down
are lost. The old context is marked dead, and from then on its methods do
nothing, or raise `CancelledError` where they would wait. That matters because
a cancelled task still runs its `finally` blocks, and those must not send a
message or write to the disk on behalf of a process that no longer exists.

A restart increments the incarnation and calls the main coroutine again with
the same disk. Each incarnation gets its own random stream
(`proc/<id>/<incarnation>`), so a restarted node does not replay the election
timeouts of its previous life.

An exception that escapes a process, or any task it spawned, is a violation of
kind `exception` with the traceback as its detail, and it stops the run. The
first violation is the only one kept: once one thing is broken, the rest tend
to follow from it.

The alternative of pausing a crashed process and resuming it later would model
a long garbage collection pause, not a crash. It is a fault worth adding, but it
answers a different question.

## The disk

Each process owns a `Disk` (`disk.py`) with two kinds of storage, which is
what a replicated log needs: a small key-value file (`put`, `get`) and named
append-only logs (`append`, `truncate`, `entries`). Every write is visible at
once to the process that made it, as if it sat in the page cache, and it
becomes durable only when a later `fsync` completes. `fsync` takes simulated
time, drawn from the disk's own random stream (0.3 to 1.5 ms by default). A
crash during that wait leaves nothing from this sync durable, because the copy
to the durable side happens when the wait ends.

Each log tracks how long a prefix the cached and durable copies share, so a
sync or a crash touches only what changed since the last one. `durable_entries`
and `durable_get` show what would survive a crash now; they are for checkers,
which must see the truth without changing it.

What is not modelled: torn or partial writes, corrupted sectors, an fsync that
reports success without syncing, a full disk, and read or write latency other
than the fsync. These are real failure modes, and the API leaves room for them,
but each one needs a decision about what a process can observe, and none of the
planted bugs needs them.

## The network

`Network.send` (`network.py`) decides the fate of each message from the
network's random stream: a delay uniform between the latency bounds, whether it
is dropped, whether it is duplicated, and the extra delay of the copy. It always
draws those four numbers, whatever the settings. Turning loss off while
shrinking therefore leaves every other draw where it was. Unequal delays reorder
messages, so reordering needs no setting of its own.

Partitions are symmetric. `partition(groups...)` splits the listed endpoints
into groups that cannot reach each other, and endpoints that are not listed,
usually the clients, can still reach everyone. That is the situation that
exposes a deposed leader still answering reads: the clients can reach it, the
other nodes cannot. Single links can be cut and mended as well. A message is
lost if its link is cut when it is sent, or when it would arrive, or if its
destination is down on arrival; each of those is a different fate in the trace.

Messages are passed by reference, as Python objects. Copying every message
would cost time on the hottest path, so messages must be immutable (frozen
dataclasses, tuples), as they would be after crossing a real wire.

All messages draw from one stream in send order. A consequence matters for
shrinking: removing one operation removes its messages, and every later message
then gets a different delay. One stream per link would keep more of a run
stable under removals, at the cost of a stream lookup per message; the shrinker
works well enough without it that it has not been done.

## Fault schedules

A fault is data: `Fault(at_us, kind, args)` (`faults.py`). The kinds are
crash, restart, partition, isolate, heal, cut, mend, loss and latency, and the
timed ones (crash with a down time, partition or loss with a duration) undo
themselves. A target is a process id or `"leader"`, resolved when the fault
fires: "crash whoever leads at 1.2 s" finds far more bugs than "crash n3 at
1.2 s", and it keeps its meaning while the schedule around it shrinks. A timed
partition heals only if no later partition replaced it, and a timed loss burst
ends only if no later setting replaced it; counters on the network tell them
apart.

The most important property is that every fault is safe to apply in any state.
Crashing a dead process does nothing, restarting a live one does nothing,
healing a healthy network does nothing. Any subset of a valid schedule is
therefore a valid schedule. Shrinking depends on it: it deletes faults
without knowing what they mean, and every candidate it builds can be run. A
saved plan can be edited by hand for the same reason. A design with paired
events (a "crash" that needs its own "restart" later) would make most subsets
invalid, and the shrinker would need to know which faults go together.

`generate` draws a schedule from a `FaultProfile` of rates per virtual second.
It walks the run in 10 ms slots and draws three chances per slot, one per fault
class, whatever the rates. Changing one rate then leaves the timing of the
other classes untouched, and no logarithm is needed, as exponential
inter-arrival times would require; `log` is a transcendental function, and its
last bit can differ between platforms.

## Sessions and the urgent-timer rule

`Scenario.open(seed, plan)` returns a `Session`: a run held open, which
`advance(until_us)` moves forward and `inject(fault)` gives a new fault in the
future. Injecting only edits the plan and schedules the fault. The contract is
that a session produces exactly the trace that `run(seed, session.plan)` would,
so a person who breaks a run by hand ends up with a plan that replays.

Ordering is what makes that contract hard. In a fresh run every fault of the
plan is scheduled before the run starts, so at its instant it fires before any
timer requested later. Injected halfway through, the same fault is requested
after everything already scheduled for its instant, and under plain request
order it would fire last. Two kinds of timer can be waiting there:

* timers the processes set (an election timeout, a message arrival), and
* follow-ups that earlier faults scheduled while the run was going (the restart
  of a timed crash, the end of a partition).

Ranks handle both (rule 2 above). Faults have the highest rank, so an injected
fault fires before both kinds, exactly where a fresh run fires it. Among faults
at one instant, the plan is kept in time order with a stable sort, so a fault
injected later goes after faults already planned for its instant, as it does in
the plan a fresh run reads.

The first version had two ranks, urgent and ordinary, with faults and
follow-ups both urgent. It handled the first kind and not the second: a crash
injected for the very microsecond at which an earlier timed crash restarts its
node fired after the restart in the session and before it in a fresh run, and
the two runs ended with the node in different states. The case was found while
writing these notes. `tests/test_scenario.py` covers it with
`test_an_injected_fault_goes_before_a_restart_due_at_the_same_instant`, and
`tests/test_loop.py` covers the rank order itself.

A session's result copies the trace. Closing a world runs the callbacks still
due at the instant the run stopped, and whatever they record must not join a
trace whose fingerprint has already been taken.

## The trace and the fingerprint

Every observable event is appended to the trace (`trace.py`) as a flat tuple,
`(time_us, kind, *fields)`, whose fields are integers, strings, booleans, `None`
and lists or tuples of those. The kernel emits messages and their fates,
crashes, restarts, partitions and network changes, client invocations and
completions, and violations; systems add roles, notes and their own kinds.
Arrivals are not logged: a message with no later `lost` event arrived when it
said it would.

The fingerprint is a SHA-256 of the events, updated as each one is added, from
`repr(event)`. The `repr` of those types is stable across CPython versions and
platforms, and it costs much less than a JSON encoding on the hottest path in
the simulator. Floats are kept out: a float in the trace would usually come
from arithmetic that is not exactly reproducible, and the rule is easier to
keep than to audit. Exploration runs thousands of seeds and needs only the
hash, so it turns event storage off.

Equal fingerprints mean the two runs took the same steps in the same order.
That makes determinism testable: the tests run scenarios in subprocesses with
different `PYTHONHASHSEED` values and require the same fingerprint, and they
check that a stepped session, a shrunk plan and a replay each reproduce the
fingerprint they should.

## The linearizability checker

`checkers/linearizability.py` decides whether a key-value history (put, get and
compare-and-set) is linearizable: whether one order of the operations,
consistent with real time, gives every operation the result it returned.

**Information operations.** An operation that completed `ok` took effect once,
somewhere between its invocation and its completion. One that ended `info` (the
client gave up waiting) may have taken effect at any moment after its
invocation, long after the client gave up included, or never. One that ended
`fail` never took effect and is ignored. Treating a timeout as a failure is the
classic way to report a correct system as broken; treating it as a success is
how real bugs get through. A timed-out get changes nothing and constrains
nothing, so it is dropped.

**The search.** Keys are independent (Herlihy and Wing call this locality), so
each key is checked on its own. For one key, a depth-first search builds the
order one operation at a time (Wing and Gong): an operation may come next if no
unplaced `ok` operation completed before it was invoked, and if, applied to the
current value, it gives the result it returned. A configuration is the set of
placed operations, as a bitmask, and the current value; two orders that reach
the same configuration have the same future, so no configuration is explored
twice (Lowe). Four rules keep the search small: operations that never change
the value are placed as soon as they fit, without branching; writes are tried
earliest completion first; an `info` write is tried only where some waiting
operation needs the value it writes, or where a failed compare-and-set is held
up by the current value; and a configuration that strands an
operation (the value it read can no longer be written) is abandoned as soon as
the search has got that far.

**Complexity and the budget.** Deciding linearizability is NP-complete in
general (Gibbons and Korach), and the number of configurations can grow
exponentially with the number of operations on one key that overlap in time.
`check(ops, max_states=1_000_000)` bounds the configurations explored per key.
A search that hits the bound returns `ok=True, exhausted=True`: unproven,
never reported as a violation. The Raft scenarios record such a run as
`exhausted` in their summary; none of the 50,000 seeds of `raft` in the README
needed it. On a `raft` run (40 operations on three keys) the check takes 0.19 ms on
average and explores 25 configurations, 33 at most over 200 seeds.

**The explanation.** The verdict comes from the search alone. When it is
negative, the history is scanned for the first operation whose result shows
the contradiction on its own (an impossible value, a lost write, a stale read),
and the message names it. When none does, the message says how far an order
gets and which operation no order gets past. That figure is exact, not just
what this search tried, and the module docstring explains why the pruning rules
keep it exact.

## The shrinker

`shrink(scenario, seed)` (`shrink.py`) takes a failing run and returns the
smallest plan it can find that still fails with the same kind of violation.
The kind is kept, not the title, because titles carry numbers (a log index, a
term) that shift as the plan shrinks. Four passes take turns:

* `duration`: end the run just after the violation (with a 50 ms margin) and
  drop everything scheduled later;
* `faults`: delta debugging over the fault schedule;
* `ops`: delta debugging over the client operations;
* `network`: turn off random loss, then random duplication.

Delta debugging here is Zeller's ddmin in the form that only removes: try to
drop the list in large chunks first, since most of a schedule is usually
irrelevant, and halve the chunk on the way down to single items. A removal that
still reproduces is kept.

The rounds repeat until one changes nothing. Removing one thing can make
another removable (with fewer operations around, a fault may stop mattering),
which is why one round is not enough. The last round has tried every single
removal against the final plan and kept none, so the result is 1-minimal:
removing any one remaining fault or operation makes the failure disappear or
change kind. That is a local minimum, not a promise of the smallest plan there
is. Runs are deterministic, so a candidate already seen not to reproduce is
never run twice, and `max_runs` and `time_budget_s` bound the search.

The seed is held fixed. A plan does not describe the whole run: the seed also
fixes every network delay, election timeout and fsync time. With the seed
fixed, a smaller run is identical to the original up to the first moment
something removed would have acted, so it is recognisably the same failure.
Changing the seed while shrinking would compare unrelated runs. The flip side
is that the smallest plan sometimes keeps an operation on another key: removing
it would remove its messages and shift every later delay, and the failure would
go with them.

How the search went on the first failing seed of each bug scenario, with the
default budget (runs include the first, unshrunk one; times are wall clock on
the machine in the performance section):

| Scenario | Seed | Faults | Operations | Duration | Runs | Time |
|---|---|---|---|---|---|---|
| `counter-lost-update` | 2 | 0 -> 0 | 9 -> 2 | 5,000 ms -> 5,000 ms | 8 | 3 ms |
| `raft-ack-before-fsync` | 2 | 13 -> 5 | 80 -> 7 | 3,000 ms -> 1,868 ms | 150 | 1.4 s |
| `raft-commit-any-term` | 4 | 44 -> 6 | 80 -> 15 | 6,000 ms -> 1,697 ms | 64 | 0.6 s |
| `raft-vote-without-log-check` | 0 | 21 -> 3 | 40 -> 9 | 3,000 ms -> 2,156 ms | 186 | 2.1 s |
| `raft-truncate-on-append` | 10 | 11 -> 1 | 40 -> 6 | 3,000 ms -> 1,016 ms | 71 | 0.5 s |
| `raft-stale-read` | 5 | 15 -> 3 | 40 -> 5 | 3,000 ms -> 3,000 ms | 161 | 2.0 s |
| `raft-no-dedup` | 6 | 8 -> 1 | 40 -> 5 | 3,000 ms -> 3,000 ms | 31 | 0.4 s |

The two linearizability failures keep their full duration: the check runs when
the run ends, so the violation is dated at the end and there is nothing to cut.

## The Raft implementation

`systems/raft` implements Figure 2 of the Raft paper as an actor
(`node.py`). A `RaftNode` is a loop over its inbox, and everything that can
happen to it arrives there as a message: RPCs from peers, client requests, and
its own timeouts, which `Context.timer` delivers the same way. Each message is
handled to completion before the next is looked at.

**Persist before send.** That loop is the one place where the durability rule
of Figure 2 lives. Handlers never send anything: they change state, write to
the disk's page cache and queue the messages they want sent. After each
handler the loop syncs the disk if anything is dirty, and only then releases
the messages. A vote or an acknowledgement therefore never leaves a node before
the state behind it would survive a crash. The disk sync is the only `await`
in the node besides `recv`, so it is also the only point at which the rest of
the world can interleave with a handler. A leader counts its own log toward a
majority only once that log is synced.

The rest follows the paper closely. A higher term in any message makes a node a
follower. The election timer restarts only when a vote is granted, so a
candidate that cannot win does not hold the others back. A new leader appends a
no-op of its own term, which settles which earlier entries are committed.
Reads go through the log like writes, so a deposed leader cannot answer them.
The state machine (`kv.py`) keeps, for each client, the last serial number it
applied and the result, so a retried command is applied once.

`checks.py` watches four properties of Figure 3 from the outside, through trace
events and the disks: election safety, log matching, leader completeness and
state machine safety. It looks only when an event could have broken one of
them (a new leader, a new commit), and compares the logs once more at the end.
Linearizability of the client history is checked after that.

Each planted bug is one line behind a switch, at a place marked `# BUG <id>:`,
and a test checks that there is exactly one such place per bug:

| Bug | Rule it breaks | Where | Caught by |
|---|---|---|---|
| `ack-before-fsync` | Figure 2: persistent state is on stable storage before responding to RPCs | `RaftNode.run` sends the queued messages before the sync | leader completeness |
| `commit-any-term` | 5.4.2: only entries of the current term are committed by counting replicas | `RaftNode._advance_commit` | leader completeness (the Figure 8 scenario) |
| `vote-without-log-check` | 5.4.1: deny a vote to a candidate whose log is less up to date | `RaftNode._log_is_current` | leader completeness |
| `truncate-on-append` | Figure 2, AppendEntries step 3: delete entries only on a conflict | `RaftNode._on_append_entries` | leader completeness |
| `stale-read` | Section 8: a leader must check it has not been deposed before answering a read | `RaftNode._on_client_request` | linearizability |
| `no-dedup` | Section 8: apply each client command once, answering repeats from the session table | `KvStore.apply` | linearizability |

The first four break a property of the logs, and the checker sees the moment a
leader is elected without an entry that was committed earlier. The last two
leave every log consistent; only the clients were misled, so only the
linearizability check sees them. `bugs.py` holds, for each bug, the rule, the
sequence of events that leads to the failure, and the fix.

What is not implemented: membership changes (section 6), log compaction and
snapshots (section 7), pre-vote and leadership transfer. Client sessions never
expire, and clients are assumed not to crash.

## Performance

Measured on a 6-core Intel i7-10850H laptop CPU, Python 3.12.10, Windows 11,
with the machine otherwise idle.

| Scenario | Virtual time | Wall time per run |
|---|---|---|
| `counter-lost-update` | 5 s | 0.78 ms |
| `raft-vote-without-log-check` | 3 s, or less when it fails early | 15.0 ms |
| `raft` | 3 s | 19.6 ms |
| `raft-live` | 60 s | 128 ms |

Times per run are the best of three passes over 300 seeds (10 for `raft-live`),
calling `Scenario.run` directly. Through `explore`, `raft` does 48 runs per
second in one process; with 6 worker processes it ran 50,000 seeds in 264 s,
190 runs per second. The default test suite takes about a minute.

A `raft` run averages 2,424 callbacks, 1,387 trace events and 996 messages.
Where its time goes, by self time under `cProfile` over 60 seeds:

| Where | Share |
|---|---|
| built-in functions and C methods | 22.4% |
| `loop.py` | 17.4% |
| `systems/raft/node.py` | 12.8% |
| `asyncio` | 10.9% |
| `world.py` | 10.6% |
| `network.py` | 7.3% |
| `disk.py` | 5.1% |
| `rng.py` | 3.8% |
| `systems/raft/checks.py` | 2.9% |
| `trace.py` | 2.0% |
| the rest of the Raft package | 3.3% |
| `checkers/linearizability.py` | 0.7% |
| everything else | 0.8% |

The kernel files account for a little under half, the Raft package for about a
fifth, and the final linearizability check for under 1%. Three small kernel
changes were measured at about 7% faster together, with unchanged
fingerprints: calling only the observers that want an event's kind, hashing the
trace lazily, and a plain loop in `Disk.dirty`. They have not been applied.

Exploration spreads seeds over worker processes, each a fresh interpreter
("spawn") on every platform. Forking starts faster on Linux, but a fork taken
while another thread holds a lock can leave a worker waiting forever: Python
warns about it, and a CI run on Linux passed every test and then never
exited. A worker is given the
scenario's module and name rather than the object, because pickling a scenario
breaks as soon as it holds a closure, and the worker must import the module
anyway. Seeds go out in batches sized to take about 20 ms, two batches per
worker in flight, so the round trip to a worker is negligible and an
exploration that is told to stop does not wait long. Summaries come back in
seed order whatever the number of workers.

## What I would build next

* **Per-process clocks with drift and skew.** Every process now reads one exact
  clock, so a protocol that relies on leases or clock bounds looks safer than
  it is. A `Context.now_us` with a per-process offset and rate, drawn from the
  seed, would make lease bugs findable.
* **Disk faults beyond the crash.** Torn appends, an fsync that reports success
  and loses the data, and slow disks, each as a fault kind with the same "safe
  in any state" property.
* **One random stream per link,** so that removing an operation while
  shrinking disturbs only the messages on the links it used.
* **Raft membership changes and snapshots,** with planted bugs of their own;
  joint consensus is where many real implementations have gone wrong.
* **Guided exploration.** Seeds are now tried in order. Keeping the seeds that
  reach new combinations of roles, terms and fault interleavings, and mutating
  their plans, would find rare failures in fewer runs.
* **A visualizer on the JSON API.** `api.py` already encodes runs, explorations
  and shrinks for a web page, and the package avoids anything that would stop
  it from running under Pyodide. The page itself is not part of this
  repository.
