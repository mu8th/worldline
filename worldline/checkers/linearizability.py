"""Linearizability of key-value histories.

A history is linearizable (Herlihy and Wing, 1990) if its operations can be
put in a single order that

* respects real time: an operation that completed before another was invoked
  comes first, and
* gives every operation the result it returned, when the operations are
  applied one by one, in that order, to a single copy of the data.

Every operation then appears to take effect at one instant between its
invocation and its completion, and no client can tell the replicated store
from one correct machine. :func:`check` decides this for histories of the store
in :mod:`worldline.systems.raft.kv`:

``put``, arg ``value``
    Stores ``value``. Returns ``None``.
``get``, arg ``None``
    Returns the value, or ``None`` if the key was never written.
``cas``, arg ``(expected, new)``
    If the value is ``expected`` (``None``: never written), stores ``new`` and
    returns ``True``. Otherwise changes nothing and returns ``False``.

An ``ok`` operation took effect exactly once, somewhere in its interval. An
``info`` operation may have taken effect at any moment after its invocation,
long after its client gave up included, or never: its completion time bounds
nothing. A ``fail`` operation never took effect and is ignored.

The search
----------
Keys are independent: a history is linearizable if and only if the history of
every key is (Herlihy and Wing call this locality). Each key is checked on its
own, which keeps every search small.

For one key, a depth-first search builds the order one operation at a time
(Wing and Gong, 1993). An operation may come next if no unplaced ``ok``
operation completed before it was invoked, and if, applied to the current
value, it returns what it returned in the history. Before means strictly
before: the history keeps times, not the order of two events in the same
microsecond, so a completion and an invocation at one instant count as
concurrent. The search succeeds once every ``ok`` operation is placed; ``info``
operations may be left out. The placed operations and the current value make a
configuration, and two orders that reach the same configuration have the same
future, so no configuration is explored twice (Lowe, 2017). Knossos and
Porcupine work the same way.

Four rules keep the search small:

* An operation that never changes the value (a ``get``, a failed ``cas``) is
  placed as soon as it fits, without branching: placing it later never makes
  possible anything that placing it now does not.
* The ``ok`` writes that may come next are tried earliest completion first. A
  system answers soon after an operation takes effect, so that is close to the
  order in which they took effect.
* An ``info`` write is tried only where an ``ok`` operation that may come next
  is waiting for the value it writes, directly or through a chain of ``info``
  cas operations, or where a failed ``cas`` is held up by the current value.
  Anywhere else the next write would overwrite its value before anything read
  it, and leaving it out does as well.
* An ``ok`` operation is stranded once the value it read (what a ``get``
  returned, what a successful ``cas`` expected) can no longer be written: the
  value has been overwritten, and no unplaced operation writes it. It is
  stranded from the start if no value gives its result, or if it read a value
  other than None that nothing writes before it completed. No order places a
  stranded operation, so none gets past it in order of completion: a
  configuration that strands one is abandoned as soon as the search has got
  that far. A wrong guess about which of two writes came first usually
  strands a later read at once; the guess is then abandoned as soon as one
  order from it reaches that read, instead of after every order of the writes
  before it.

A correct history is usually ordered at the first try. Proving a violation
takes longer: every configuration that might get past it has to be explored,
and their number grows quickly with the number of operations on one key that
overlap in time. ``max_states`` bounds that work.

How far an order gets
---------------------
How far an order gets is how many ``ok`` operations it places, counted in order
of completion up to the first one it does not place. The search keeps the
furthest it has got, and that is exact, not just what this search happened to
try: placing a ``get`` or a failed ``cas`` as soon as it fits, or leaving an
``info`` write out, never keeps an order from getting as far as it could, and
the fourth rule abandons only configurations that cannot get further than the
search already has. So when the search fails, some order places the first k
``ok`` operations to complete, and none places the first k + 1.

The explanation
---------------
The verdict comes from the search alone. When it is negative, the history of
the key is scanned in time order for the first operation whose result shows the
contradiction on its own:

* an impossible value: it saw a value that nothing wrote in time, or that only
  a ``cas`` reported as failed would have written;
* a lost write: an acknowledged write that it began after, with nothing able
  to overwrite it in between, and it found no value at all, or failed a
  ``cas`` that the write would have let succeed;
* a stale read: it saw a value that an acknowledged write had overwritten
  before it began (the None of a key nobody wrote included), and nothing wrote
  that value again.

If no operation shows one of these shapes, the message says how far an order
gets, and which operation no order gets past.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from ..history import FAIL, INFO, OK, Op
from ..world import CLIENT_ID_BASE

PUT = "put"
GET = "get"
CAS = "cas"

# Inside the search a value is a small int, and 0 is None: the value of a key
# nobody has written. What an operation does to the value is three such ints,
# ``need``, ``avoid`` and ``sets``, or these markers.
UNSET = 0
#: ``need`` of an operation that fits whatever the value is.
ANY = -1
#: ``need`` of an operation whose recorded result no value gives.
NEVER = -2
#: ``avoid`` of an operation that rules out no value.
NOTHING = -1
#: ``sets`` of an operation that leaves the value as it is.
KEEP = -1


@dataclass(frozen=True)
class LinearizabilityResult:
    """What :func:`check` found."""

    #: False only when a violation is proven.
    ok: bool
    #: The key that is not linearizable, or the first whose search gave up.
    key: Any = None
    #: The violation in plain words, or why the check gave up.
    message: str = ""
    #: ``Op.id`` of the operations in the contradiction, in ascending order.
    ops: tuple[int, ...] = ()
    #: Operations the verdict covers: all but the failed ones, on the keys checked.
    checked: int = 0
    #: Configurations the search explored, over all keys checked.
    explored: int = 0
    #: The search of some key ran out of budget. ``ok`` is True then, unproven.
    exhausted: bool = False


def check(ops: Sequence[Op], *, max_states: int = 1_000_000) -> LinearizabilityResult:
    """Decide whether the history ``ops`` is linearizable.

    Keys are checked one at a time, in the order they first appear in ``ops``,
    and the first one that is not linearizable is reported. The search of one
    key explores at most ``max_states`` configurations; if it would need more,
    the key counts as linearizable but unproven, and the result is
    ``exhausted`` unless another key is proven wrong.
    """
    by_key: dict[Any, list[Op]] = {}
    for op in ops:
        _validate(op)
        if op.outcome != FAIL:
            by_key.setdefault(op.key, []).append(op)
    checked = explored = 0
    unfinished: list[Any] = []
    for key, key_ops in by_key.items():
        checked += len(key_ops)
        search = _Search(key_ops, max_states)
        verdict = search.run()
        explored += search.explored
        if verdict is False:
            message, culprits = _explain(key, search)
            return LinearizabilityResult(False, key, message, culprits, checked, explored)
        if verdict is None:
            unfinished.append(key)
    if not unfinished:
        return LinearizabilityResult(True, checked=checked, explored=explored)
    message = (
        f"The search of key {unfinished[0]} stopped after {max_states:,} configurations, "
        f"before it found an order of the operations or proved that none exists."
    )
    return LinearizabilityResult(True, unfinished[0], message, (), checked, explored, True)


def _validate(op: Op) -> None:
    """Reject an operation the model cannot judge."""
    if op.kind not in (PUT, GET, CAS):
        raise ValueError(f"operation {op.id} has kind {op.kind!r}; the model knows put, get, cas")
    if op.outcome not in (OK, INFO, FAIL):
        raise ValueError(f"operation {op.id} has outcome {op.outcome!r}, not ok, info or fail")
    if op.outcome == OK and (op.complete_us is None or op.complete_us < op.invoke_us):
        raise ValueError(
            f"operation {op.id} is ok, so it needs a completion time no earlier than its "
            f"invocation at {op.invoke_us} us, and it has {op.complete_us}"
        )


# ── The search ────────────────────────────────────────────────────────────


@dataclass(slots=True)
class _Frame:
    """A configuration of the search, and the branches still to try from it."""

    #: Bit ``i`` is set when operation ``i`` is placed.
    mask: int
    #: The id of the value the placed operations leave.
    value: int
    #: Position in ``_Search.due_order`` of the first unplaced ok operation.
    due: int
    #: Position in ``_Search.due_order`` of the first stranded ok operation:
    #: ``due`` never gets past it. The length of the due order if none is.
    cap: int
    #: The writes worth placing next, in the order to try them.
    branch: list[int]
    #: The operation that left the value, or -1 if nothing has written it.
    writer: int
    #: How many operations of ``branch`` have been tried.
    tried: int = 0


class _Search:
    """The search for an order of one key's operations."""

    def __init__(self, ops: list[Op], max_states: int) -> None:
        #: The operations searched, by invocation time: operation ``i`` is
        #: ``ops[i]``. An info get changes nothing and constrains nothing, so
        #: it is left out.
        self.ops = sorted(
            (op for op in ops if op.outcome == OK or op.kind != GET),
            key=lambda op: (op.invoke_us, op.id),
        )
        ids: dict[Any, int] = {None: UNSET}

        def value_id(value: Any) -> int:
            return ids.setdefault(value, len(ids))

        effects = [_effect(op, value_id) for op in self.ops]
        self._need = [need for need, _, _ in effects]
        self._avoid = [avoid for _, avoid, _ in effects]
        self._sets = [sets for _, _, sets in effects]
        self._invoke = [op.invoke_us for op in self.ops]
        ok = [i for i, op in enumerate(self.ops) if op.outcome == OK]
        #: The ok operations, earliest completion first. Only operations invoked
        #: by the time the first unplaced one completed may come next.
        self.due_order = sorted(ok, key=lambda i: (self.ops[i].complete_us, i))
        self._deadlines = [self.ops[i].complete_us for i in self.due_order]
        self._rank = [0] * len(self.ops)
        for position, i in enumerate(self.due_order):
            self._rank[i] = position
        self._ok_bits = sum(1 << i for i in ok)
        self._info_bits = sum(1 << i for i, op in enumerate(self.ops) if op.outcome == INFO)
        #: Value id -> the operations that write that value.
        self._setters = [0] * len(ids)
        #: Value id -> the ok operations that read that value.
        self._readers = [0] * len(ids)
        for i, op in enumerate(self.ops):
            if self._sets[i] >= 0:
                self._setters[self._sets[i]] |= 1 << i
            if op.outcome == OK and self._need[i] >= 0:
                self._readers[self._need[i]] |= 1 << i
        self._value_bits = len(ids).bit_length()
        self._max_states = max_states
        self._seen: set[int] = set()
        #: How far, in ``due_order``, the furthest configuration explored gets.
        self.furthest = -1
        #: The first configuration explored that got that far.
        self.stuck: _Frame | None = None

    @property
    def explored(self) -> int:
        """How many configurations the search has explored."""
        return len(self._seen)

    def run(self) -> bool | None:
        """True if the operations can be ordered, False if they cannot, None if
        the search gave up first."""
        done = len(self.due_order)
        root_cap = next(
            (p for p, i in enumerate(self.due_order) if self._stranded_from_start(i)), done
        )
        stack: list[_Frame] = []
        frame: _Frame | None = self._reach(0, UNSET, 0, root_cap, writer=-1)
        while True:
            if frame is not None:
                key = frame.mask << self._value_bits | frame.value
                if key not in self._seen:
                    if len(self._seen) >= self._max_states:
                        return None
                    self._seen.add(key)
                    if frame.due == done:
                        return True
                    stack.append(frame)
                    if frame.due > self.furthest:
                        self.stuck, self.furthest = frame, frame.due
            # A configuration that cannot get further than the search already
            # has can neither succeed nor change the explanation.
            while stack and (
                stack[-1].tried == len(stack[-1].branch) or stack[-1].cap <= self.furthest
            ):
                stack.pop()
            if not stack:
                return False
            parent = stack[-1]
            i = parent.branch[parent.tried]
            parent.tried += 1
            mask = parent.mask | 1 << i
            cap = min(parent.cap, self._stranded_by_write(mask, parent.value, self._sets[i]))
            frame = None
            if cap > self.furthest:
                frame = self._reach(mask, self._sets[i], parent.due, cap, writer=i)

    def _stranded_from_start(self, i: int) -> bool:
        """Whether no order can place ok operation ``i``: no value gives its
        result, or it read a value that nothing writes before it completed
        (None, the value before any write, aside)."""
        need = self._need[i]
        if need == NEVER:
            return True
        if need in (ANY, UNSET):
            return False
        in_time = (1 << bisect_right(self._invoke, self.ops[i].complete_us)) - 1
        return not self._setters[need] & in_time & ~(1 << i)

    def _stranded_by_write(self, mask: int, old: int, new: int) -> int:
        """The position in ``due_order`` of the first ok operation that writing
        ``new`` over ``old`` strands, ``mask`` being the operations placed, the
        write included; the length of the due order if it strands none."""
        if old == new or self._setters[old] & ~mask:
            return len(self.due_order)
        waiting = self._readers[old] & ~mask
        return min((self._rank[i] for i in _bits(waiting)), default=len(self.due_order))

    def _reach(self, mask: int, value: int, due: int, cap: int, writer: int) -> _Frame:
        """The configuration in which the operations of ``mask`` are placed,
        ``writer`` last (-1 if none has written), leaving ``value``.

        Every ok operation that may come next, fits, and never writes (a get, a
        failed cas) is placed at once, and so on while placing one lets another
        come next. The writes worth placing after that are the frame's branch.
        """
        need, avoid, sets = self._need, self._avoid, self._sets
        order = self.due_order
        while True:
            while due < len(order) and mask >> order[due] & 1:
                due += 1
            if due == len(order):
                return _Frame(mask, value, due, cap, [], writer)
            window = ((1 << bisect_right(self._invoke, self._deadlines[due])) - 1) & ~mask
            writes: list[int] = []
            wanted: list[int] = []
            blocked = False
            reader = -1
            for i in _bits(window & self._ok_bits):
                if (need[i] == ANY or need[i] == value) and avoid[i] != value:
                    if sets[i] == KEEP:
                        reader = i
                        break
                    writes.append(i)
                elif need[i] >= 0:
                    wanted.append(need[i])
                elif avoid[i] == value:
                    blocked = True
            if reader < 0:
                writes.sort(key=self._rank.__getitem__)
                branch = writes + self._info_writes(window, value, wanted, blocked)
                return _Frame(mask, value, due, cap, branch, writer)
            mask |= 1 << reader

    def _info_writes(self, window: int, value: int, wanted: list[int], blocked: bool) -> list[int]:
        """The info writes worth placing next, by invocation time.

        An info write is worth placing if an ok operation that may come next is
        waiting for the value it writes, or for the value at the end of a chain
        of info cas operations that starts with it, each one needing the value
        the one before wrote. If a failed cas is held up by the current value,
        any info write that changes the value may be what explains the failure,
        so every one is worth placing.
        """
        need, sets = self._need, self._sets
        pending = window & self._info_bits
        if blocked:
            return [
                i
                for i in _bits(pending)
                if (need[i] == ANY or need[i] == value) and sets[i] != value
            ]
        found: list[int] = []
        visited: set[int] = set()
        while wanted:
            target = wanted.pop()
            if target in visited:
                continue
            visited.add(target)
            for i in _bits(self._setters[target] & pending):
                if need[i] == ANY or need[i] == value:
                    found.append(i)
                elif need[i] >= 0:
                    wanted.append(need[i])
        found.sort()
        return found


def _effect(op: Op, value_id: Callable[[Any], int]) -> tuple[int, int, int]:
    """``(need, avoid, sets)`` of one operation, with values turned into ids."""
    if op.kind == GET:
        return value_id(op.result), NOTHING, KEEP
    if op.kind == PUT:
        need = ANY if op.outcome == INFO or op.result is None else NEVER
        return need, NOTHING, value_id(op.arg)
    expected, new = op.arg
    if op.outcome == INFO or op.result is True:
        # An info cas is placed only where it succeeds: where it would fail it
        # changes nothing, and leaving it out does as well.
        return value_id(expected), NOTHING, value_id(new)
    if op.result is False:
        return ANY, value_id(expected), KEEP
    return NEVER, NOTHING, KEEP


def _bits(mask: int) -> Iterator[int]:
    """The positions of the set bits of ``mask``, lowest first."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


# ── The explanation ───────────────────────────────────────────────────────

#: A message and the ids of the operations it is about.
_Shape = tuple[str, tuple[int, ...]]

#: What :func:`_value_seen` returns for an operation whose result names no value.
_UNSEEN = object()


def _explain(key: Any, search: _Search) -> _Shape:
    """Why the operations on ``key`` cannot be ordered, and which ones show it."""
    return _recognise(key, search.ops) or _furthest_order(key, search)


def _recognise(key: Any, ops: list[Op]) -> _Shape | None:
    """The shape of the first operation in ``ops`` whose result shows on its
    own that the operations on ``key`` cannot be ordered, if there is one.

    ``ops`` are the operations on ``key`` that took or may have taken effect.
    Every shape is a proof, so in a linearizable history none is found.
    """
    for op in ops:
        if op.outcome == OK and op.kind != PUT:
            shape = (
                _impossible_value(key, op, ops)
                or _lost_write(key, op, ops)
                or _stale_read(key, op, ops)
            )
            if shape is not None:
                return shape
    return None


def _impossible_value(key: Any, op: Op, ops: list[Op]) -> _Shape | None:
    """``op`` saw a value that nothing could have written before it completed."""
    value = _value_seen(op)
    if value is _UNSEEN or value is None:
        return None
    writes = [w for w in ops if w is not op and _may_write(w) and _written(w) == value]
    if any(w.invoke_us <= op.complete_us for w in writes):
        return None
    if writes:
        first = writes[0]
        return (
            f"{_saw(key, op)}, but no write of {value!r} had begun by then: "
            f"{_named(key, first)} began at {_ms(first.invoke_us)}.",
            _ids(first, op),
        )
    failed = [c for c in ops if c.kind == CAS and c.result is False and c.arg[1] == value]
    if failed:
        cas = failed[0]
        return (
            f"{_saw(key, op)}, but nothing wrote {value!r} to {key}: {_named(key, cas)} "
            f"would have, and it reported failure at {_ms(cas.complete_us)}.",
            _ids(cas, op),
        )
    return f"{_saw(key, op)}, but nothing wrote {value!r} to {key}.", (op.id,)


def _stale_read(key: Any, op: Op, ops: list[Op]) -> _Shape | None:
    """``op`` saw a value that an acknowledged write had overwritten before
    ``op`` began, and that nothing wrote again after it. None, the value of a
    key nobody wrote, counts as written before every operation."""
    value = _value_seen(op)
    if value is _UNSEEN:
        return None
    writes = [
        w
        for w in ops
        if w is not op and _may_write(w) and _written(w) == value and w.invoke_us <= op.complete_us
    ]
    if any(w.outcome == INFO for w in writes):
        return None  # it may have been written at any time
    # The latest moment a write of the value can have taken effect: -1, before
    # every operation, if only the initial None had it.
    last = max((w.complete_us for w in writes), default=-1)
    overwrites = [
        w
        for w in ops
        if w.outcome == OK
        and _may_write(w)
        and _written(w) != value
        and last < w.invoke_us
        and w.complete_us < op.invoke_us
    ]
    if not overwrites:
        return None
    latest = max(overwrites, key=lambda w: w.complete_us)
    return (
        f"{_saw(key, op)}, but {_named(key, latest)} had been acknowledged at "
        f"{_ms(latest.complete_us)} and nothing wrote {value!r} after that.",
        _ids(latest, op),
    )


def _lost_write(key: Any, op: Op, ops: list[Op]) -> _Shape | None:
    """An acknowledged write that ``op`` began after, with nothing able to
    overwrite it in between, and that ``op`` missed: it found no value at all,
    or it is a cas that failed although the write left the value it expected."""
    writes = [w for w in ops if w is not op and _may_write(w) and w.invoke_us <= op.complete_us]
    seen = _value_seen(op)
    if seen is not _UNSEEN and any(_written(w) == seen for w in writes):
        return None  # it saw a value that a write stored: a stale read, if anything
    if not writes or any(w.outcome == INFO for w in writes):
        return None
    last = max(writes, key=lambda w: w.invoke_us)
    if last.complete_us >= op.invoke_us:
        return None
    if any(w.complete_us >= last.invoke_us for w in writes if w is not last):
        return None
    if not _contradicts(op, _written(last)):
        return None
    return (
        f"{_named(key, last)} was acknowledged at {_ms(last.complete_us)} and nothing "
        f"overwrote it, yet {_saw(key, op)}.",
        _ids(last, op),
    )


def _furthest_order(key: Any, search: _Search) -> _Shape:
    """How far an order of the operations on ``key`` gets, and the operation
    that no order gets past."""
    reached = search.furthest
    frame = search.stuck
    barrier = search.ops[search.due_order[reached]]
    writer = search.ops[frame.writer] if frame.writer >= 0 else None
    if reached == 0:
        message = (
            f"No order of the operations on {key} that respects real time and every result "
            f"has room for the acknowledged one that finished first: {_saw(key, barrier)}, "
            f"and {key} starts as None."
        )
    else:
        first = "The first" if reached == 1 else f"The first {reached}"
        value = None if writer is None else _written(writer)
        message = (
            f"{first} of the {len(search.due_order)} acknowledged operations on {key} to "
            f"finish can be ordered, respecting real time and every result (one such order "
            f"leaves {key} = {value!r}), but no such order has room for the next one to "
            f"finish: {_saw(key, barrier)}."
        )
    if writer is None:
        return message, (barrier.id,)
    return message, _ids(writer, barrier)


def _value_seen(op: Op) -> Any:
    """The value ``op`` found under its key, if its result says: what a get
    returned, or what a successful cas expected."""
    if op.kind == GET:
        return op.result
    if op.kind == CAS and op.result is True:
        return op.arg[0]
    return _UNSEEN


def _contradicts(op: Op, value: Any) -> bool:
    """Whether ``op`` cannot have returned what it did if the key held ``value``."""
    if op.kind == GET:
        return op.result != value
    if op.result is True:
        return op.arg[0] != value
    return op.result is False and op.arg[0] == value


def _may_write(op: Op) -> bool:
    """A put, or a cas that succeeded or may have: one that may have set the value."""
    return op.kind == PUT or (op.kind == CAS and op.result is not False)


def _written(op: Op) -> Any:
    """The value a put or a cas stores."""
    return op.arg if op.kind == PUT else op.arg[1]


def _named(key: Any, op: Op) -> str:
    """``c1's put x = 7``: who did what, without the result."""
    who = _client(op.client)
    if op.kind == PUT:
        return f"{who}'s put {key} = {op.arg!r}"
    if op.kind == CAS:
        expected, new = op.arg
        return f"{who}'s cas {key} from {expected!r} to {new!r}"
    return f"{who}'s get {key}"


def _result(op: Op) -> str:
    """``succeeded``, ``failed`` or ``returned 4``."""
    if op.kind == CAS and op.result is True:
        return "succeeded"
    if op.kind == CAS and op.result is False:
        return "failed"
    return f"returned {op.result!r}"


def _saw(key: Any, op: Op) -> str:
    """``c2 read x = 4 between 1204.512 ms and 1212.003 ms``: an ok operation,
    what it returned and when."""
    if op.kind == GET:
        did = f"{_client(op.client)} read {key} = {op.result!r}"
    else:
        did = f"{_named(key, op)} {_result(op)}"
    return f"{did} between {_ms(op.invoke_us)} and {_ms(op.complete_us)}"


def _client(client: int) -> str:
    """``c1`` for the first client a world adds (id 100), ``c2`` for the next."""
    if client >= CLIENT_ID_BASE:
        return f"c{client - CLIENT_ID_BASE + 1}"
    return f"client {client}"


def _ms(us: int) -> str:
    """A virtual time for a person, exact to the microsecond: ``1204.512 ms``."""
    return f"{us // 1000}.{us % 1000:03d} ms"


def _ids(*ops: Op) -> tuple[int, ...]:
    return tuple(sorted(op.id for op in ops))
