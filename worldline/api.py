"""The JSON API: what a web page asks of WorldLine, as plain functions.

The visualizer reaches WorldLine in one of two ways: over HTTP, through a web
server that imports this module, or directly, by running this same package in
the page under Pyodide (CPython compiled to WebAssembly). Either way it calls
the functions below. Each takes a request decoded from JSON and returns a dict
that :func:`json.dumps` accepts, and :func:`handle` puts all of them behind one
call that takes a string and returns one, the easiest thing to call from
JavaScript.

==============  ===========================================================
``scenarios``   every registered scenario, described for a menu
``run``         one run, encoded for the visualizer by :func:`encode_run`
``explore``     a range of seeds, a summary of each run
``shrink``      a failing plan, cut down to what the failure needs
``live``        a run with faults placed by hand, one window of time at a time
==============  ===========================================================

Every run happens in this process, one after another, which is all a browser
can do. A server that wants more throughput gives different workers different
seed ranges: seeds do not depend on each other.

Requests come from the internet, so every field is checked before anything
runs: its type, its range, and that no unknown field came with it. A request
that fails a check raises ``ValueError`` with a message for whoever sent it,
and :func:`handle` returns that message as ``{"error": ...}``. The limits below
bound what one request can cost. A plan sent with a request may last no longer
than the scenario's own runs, and every time in it falls within that span.
Seeds stay below 2**53, the largest integer a JavaScript number holds exactly,
so a seed survives the trip through a browser unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, NoReturn

from . import __version__, catalog
from . import scenario as registry
from .checkers import linearizability
from .explore import Exploration
from .explore import explore as explore_seeds
from .faults import schedule_from_json
from .history import Op
from .scenario import Plan, PlannedOp, RunResult, Scenario
from .shrink import ShrinkResult, ShrinkStep
from .shrink import shrink as shrink_plan
from .trace import SENT, Event
from .world import CLIENT, CLIENT_ID_BASE, NODE

#: Version of the encoded-run format. It changes when a field changes meaning.
FORMAT_VERSION = 1

#: The largest integer a JavaScript number holds exactly (``Number.MAX_SAFE_INTEGER``).
MAX_SAFE_INTEGER = 2**53 - 1
#: Seeds one explore request may run.
MAX_EXPLORE_COUNT = 500
#: Runs one shrink request may take, and how many it takes unless told otherwise.
MAX_SHRINK_RUNS = 2000
DEFAULT_SHRINK_RUNS = 400
#: The longest wall-clock budget a request may ask for.
MAX_TIME_BUDGET_MS = 10_000
#: The most faults and client operations a plan sent with a request may hold.
#: A plan the API handed out must be accepted back, so these stay well above
#: what any built-in scenario generates from a seed.
MAX_PLAN_FAULTS = 256
MAX_PLAN_OPS = 500
#: The most faults one live request may place by hand.
MAX_LIVE_FAULTS = 64
#: Keys and arguments of operations must be small: each is copied into the
#: trace, and every read returns one, so their size is multiplied. A string
#: holds at most ``MAX_TEXT`` characters, an array argument ``MAX_ITEMS`` values.
MAX_TEXT = 64
MAX_ITEMS = 8
#: The longest window of virtual time one live request may cover.
MAX_LIVE_WINDOW_US = 15_000_000
#: The longest request :func:`handle` reads. A valid request is far shorter.
MAX_PAYLOAD_CHARS = 1_000_000

#: The scenario :func:`live` steps through unless the request names another.
LIVE_SCENARIO = "raft-live"

#: The roles a leader-based system announces. They keep these indices in every
#: encoded run, so the visualizer can colour them; other roles follow them.
ROLE_NAMES = ("follower", "candidate", "leader")

#: Trace event kinds that go to the ``network`` array, as recorded.
_NETWORK_KINDS = frozenset({"partition", "heal", "cut", "mend", "netcfg"})


# ── Endpoints ─────────────────────────────────────────────────────────────


def scenarios(request: dict[str, Any] | None = None) -> dict[str, Any]:
    """The package version and every registered scenario (see :func:`catalog.describe`).

    ``request`` has no fields. It is accepted so that :func:`handle` can call
    every endpoint the same way.
    """
    _Fields({} if request is None else request, ())
    return {"version": __version__, "scenarios": catalog.describe()}


def run(request: dict[str, Any]) -> dict[str, Any]:
    """One run of a scenario, encoded by :func:`encode_run`.

    Fields: ``scenario`` and ``seed``; ``plan``, to run instead of the plan the
    seed implies; ``until_us``, to stop the run early; ``from_us``, to receive
    only what a client holding the run up to that time lacks; ``trace``, false
    to leave out the per-event arrays.
    """
    fields = _Fields(request, ("scenario", "seed", "plan", "until_us", "from_us", "trace"))
    scenario = _scenario(fields.get("scenario"))
    seed = fields.integer("seed", 0, MAX_SAFE_INTEGER)
    plan = _plan_or_none(fields.get("plan", None), scenario)
    until_us = fields.integer_or_none("until_us", 0, MAX_SAFE_INTEGER)
    from_us = fields.integer("from_us", 0, MAX_SAFE_INTEGER, default=0)
    include_trace = fields.boolean("trace", default=True)
    if until_us is not None and from_us > until_us:
        raise ValueError(f"from_us ({from_us:,}) is after until_us ({until_us:,})")
    result = scenario.run(seed, plan, keep_trace=include_trace, until_us=until_us)
    return encode_run(result, from_us=from_us, include_trace=include_trace)


def explore(request: dict[str, Any]) -> dict[str, Any]:
    """Run seeds ``seed_start`` to ``seed_start + count - 1`` in order and summarise each.

    ``stop_after`` ends the exploration at that many failing seeds, and
    ``time_budget_ms`` once that much wall time has passed; ``tried`` says how
    many seeds ran. ``first_failure`` is the first failing seed, or ``None``.
    """
    fields = _Fields(
        request, ("scenario", "seed_start", "count", "stop_after", "time_budget_ms")
    )
    scenario = _scenario(fields.get("scenario"))
    seed_start = fields.integer("seed_start", 0, MAX_SAFE_INTEGER)
    count = fields.integer("count", 1, MAX_EXPLORE_COUNT)
    if seed_start + count - 1 > MAX_SAFE_INTEGER:
        raise ValueError(
            f"the last seed, seed_start + count - 1, must be at most {MAX_SAFE_INTEGER:,}"
        )
    stop_after = fields.integer_or_none("stop_after", 1, MAX_EXPLORE_COUNT)
    budget_ms = fields.integer_or_none("time_budget_ms", 1, MAX_TIME_BUDGET_MS)
    found = explore_seeds(
        scenario,
        range(seed_start, seed_start + count),
        stop_after=stop_after,
        time_budget_s=_seconds(budget_ms),
        workers=1,
    )
    return encode_exploration(found, seed_start)


def encode_exploration(found: Exploration, seed_start: int) -> dict[str, Any]:
    """An exploration of the seeds from ``seed_start`` on, as :func:`explore` answers it."""
    first = found.first_failure
    return {
        "scenario": found.scenario,
        "seed_start": seed_start,
        "tried": len(found.runs),
        "elapsed_ms": round(found.elapsed_s * 1000, 3),
        "runs": [summary.to_json() for summary in found.runs],
        "first_failure": None if first is None else first.seed,
    }


def shrink(
    request: dict[str, Any], on_step: Callable[[dict[str, Any]], Any] | None = None
) -> dict[str, Any]:
    """Shrink a failing run to a plan that still fails the same way (see :mod:`worldline.shrink`).

    Fields: ``scenario`` and ``seed``; ``plan``, to shrink instead of the plan
    the seed implies; ``max_runs`` and ``time_budget_ms``, to bound the search.
    The response is :func:`encode_shrink`.

    ``on_step`` is called with every step, as a dict, while the search goes on.
    """
    fields = _Fields(request, ("scenario", "seed", "plan", "max_runs", "time_budget_ms"))
    scenario = _scenario(fields.get("scenario"))
    seed = fields.integer("seed", 0, MAX_SAFE_INTEGER)
    plan = _plan_or_none(fields.get("plan", None), scenario)
    max_runs = fields.integer("max_runs", 1, MAX_SHRINK_RUNS, default=DEFAULT_SHRINK_RUNS)
    budget_ms = fields.integer_or_none("time_budget_ms", 1, MAX_TIME_BUDGET_MS)

    def report(step: ShrinkStep) -> None:
        on_step(step.to_json())

    found = shrink_plan(
        scenario,
        seed,
        plan,
        max_runs=max_runs,
        time_budget_s=_seconds(budget_ms),
        on_step=None if on_step is None else report,
    )
    return encode_shrink(found)


def encode_shrink(found: ShrinkResult) -> dict[str, Any]:
    """A shrink as :func:`shrink` answers it: :meth:`ShrinkResult.to_json` and three more fields.

    ``fault_text`` and ``op_text`` describe the original plan's faults and
    operations, one line each, so that ``kept_faults`` and ``kept_ops`` can be
    shown as lines of the original; ``run`` is the minimal plan's run, encoded.
    """
    names = found.result.names
    return {
        **found.to_json(),
        "fault_text": [fault.describe(names) for fault in found.original.faults],
        "op_text": [_describe_op(op, names) for op in found.original.ops],
        "run": encode_run(found.result),
    }


def live(request: dict[str, Any]) -> dict[str, Any]:
    """A run with faults placed by hand, encoded from ``from_us`` to ``until_us``.

    The plan is the seed's own with its faults replaced by ``faults``, sorted
    by time (faults at the same instant keep their order). A window that
    reaches past the end of the run stops at the end. The run is replayed from
    the start for every request, so nothing is kept between requests.

    A client steps through a run by asking for one window after another, each
    ``from_us`` being the last ``until_us``, and merges what comes back as
    :func:`encode_run` describes. It places a fault by sending the list again
    with the fault added. A fault at or after ``from_us`` leaves the run before
    ``from_us`` as it was, so what the client holds stays valid.

    ``live`` is added to the encoding: the linearizability check of every
    operation invoked so far, as ``{checked_ops, linearizable, exhausted,
    message}``. An operation still waiting for its answer counts as one that
    may or may not take effect. ``linearizable`` is false only when the check
    proves a violation; ``exhausted`` means its search ran out of budget, and
    nothing was proven either way. The check models a key-value store (put,
    get and cas), so a scenario with other operations is refused.
    """
    fields = _Fields(request, ("scenario", "seed", "faults", "from_us", "until_us"))
    scenario = _scenario(fields.get("scenario", LIVE_SCENARIO))
    seed = fields.integer("seed", 0, MAX_SAFE_INTEGER)
    faults = fields.get("faults")
    _check_faults(faults, "faults", scenario, MAX_LIVE_FAULTS)
    from_us = fields.integer("from_us", 0, MAX_SAFE_INTEGER)
    until_us = fields.integer("until_us", 0, MAX_SAFE_INTEGER)
    if until_us < from_us:
        raise ValueError(f"until_us ({until_us:,}) is before from_us ({from_us:,})")
    if until_us - from_us > MAX_LIVE_WINDOW_US:
        raise ValueError(
            f"until_us is {until_us - from_us:,} us past from_us; "
            f"a window may span at most {MAX_LIVE_WINDOW_US:,} us"
        )
    schedule = sorted(schedule_from_json(faults), key=lambda fault: fault.at_us)
    plan = scenario.plan(seed).with_(faults=tuple(schedule))
    result = scenario.run(seed, plan, keep_trace=True, until_us=min(until_us, plan.duration_us))
    return {**encode_run(result, from_us=from_us), "live": _check_history(result.history)}


def _check_history(ops: list[Op]) -> dict[str, Any]:
    verdict = linearizability.check(ops)
    return {
        "checked_ops": verdict.checked,
        "linearizable": verdict.ok,
        "exhausted": verdict.exhausted,
        "message": verdict.message,
    }


def _seconds(ms: int | None) -> float | None:
    return None if ms is None else ms / 1000


def _describe_op(op: PlannedOp, names: dict[int, str]) -> str:
    """One line for a planned operation: ``c1 put x = 7``, ``c2 get x``, ``c1 cas x 7 -> 9``."""
    _at_us, client, kind, key, arg = op
    who = names.get(CLIENT_ID_BASE + client, f"client {client}")
    return f"{who} {describe_operation(kind, key, arg)}"


def describe_operation(kind: str, key: Any, arg: Any) -> str:
    """A client operation in words: ``put x = 7``, ``get x``, ``cas x 7 -> 9``."""
    if arg is None:
        return f"{kind} {key}"
    if isinstance(arg, (tuple, list)):
        return f"{kind} {key} {' -> '.join(str(value) for value in arg)}"
    return f"{kind} {key} = {arg}"


# ── One string in, one string out ─────────────────────────────────────────

#: Command name -> the endpoint that answers it.
_ENDPOINTS: dict[str, Callable[[Any], dict[str, Any]]] = {
    "scenarios": scenarios,
    "run": run,
    "explore": explore,
    "shrink": shrink,
    "live": live,
}


def handle(command: str, payload_json: str) -> str:
    """Answer one command: JSON in, JSON out.

    ``command`` names an endpoint (``"scenarios"``, ``"run"``, ``"explore"``,
    ``"shrink"`` or ``"live"``) and ``payload_json`` is its request. The answer
    is the endpoint's response, or ``{"error": message}``: a request that fails
    a check gets the check's message, and any other failure is reported as an
    internal error. Nothing is raised, so a caller in a browser never has to
    make sense of a Python traceback.
    """
    try:
        return _to_json(_answer(command, payload_json))
    except ValueError as exc:
        return _to_json({"error": str(exc)})
    except Exception as exc:
        return _to_json({"error": f"internal error: {type(exc).__name__}: {exc}"})


def _answer(command: Any, payload_json: Any) -> dict[str, Any]:
    endpoint = _ENDPOINTS.get(command) if isinstance(command, str) else None
    if endpoint is None:
        raise ValueError(f"unknown command {command!r} (known: {', '.join(_ENDPOINTS)})")
    return endpoint(_parse(payload_json))


def _parse(payload_json: Any) -> Any:
    """Decode a request, accepting standard JSON only."""
    if not isinstance(payload_json, str):
        raise ValueError(f"the payload must be a string of JSON, not {type(payload_json).__name__}")
    if len(payload_json) > MAX_PAYLOAD_CHARS:
        raise ValueError(
            f"the payload is {len(payload_json):,} characters long; "
            f"at most {MAX_PAYLOAD_CHARS:,} are read"
        )
    try:
        return json.loads(payload_json, parse_constant=_refuse_constant)
    except RecursionError:
        raise ValueError("the payload is not valid JSON: it is nested too deeply") from None
    except ValueError as exc:
        raise ValueError(f"the payload is not valid JSON: {exc}") from None


def _refuse_constant(name: str) -> NoReturn:
    # Python's decoder accepts NaN and Infinity, which JSON does not have.
    raise ValueError(f"{name} is not a JSON value")


def _to_json(response: dict[str, Any]) -> str:
    return json.dumps(response, separators=(",", ":"), allow_nan=False)


# ── The encoded run ───────────────────────────────────────────────────────


def encode_run(
    result: RunResult, *, from_us: int = 0, include_trace: bool = True
) -> dict[str, Any]:
    """A run as the visualizer reads it: its events in arrays of rows, one array per kind.

    Times are virtual microseconds, and process ids are those of ``procs``
    (nodes count from 0, clients from 100). Rows hold integers, strings,
    ``None``, booleans and lists of those, never a float.

    ``messages``   ``[id, send_us, arrive_us, src, dst, label, tag, fate]`` for
                   every message sent. ``label`` indexes ``labels``; ``tag`` is
                   the term the message carries, or -1. ``fate`` is 0 if the
                   message was not lost, 1 if it was dropped at random, 2 if a
                   partition cut it off (when it was sent or when it arrived)
                   and 3 if its destination was down when it arrived.
                   ``arrive_us`` is when it arrived or was due to arrive, and
                   -1 if it never left (fate 1, or 2 at send). A message of
                   fate 0 due after ``end_us`` was in flight when the run stopped.
    ``roles``      ``[t_us, pid, role, term]``. ``role`` indexes ``role_names``,
                   which starts with follower, candidate and leader.
    ``lifecycle``  ``[t_us, pid, up]``: ``up`` is 0 for a crash, 1 for a restart.
    ``network``    ``[t_us, kind, ...]`` for the trace events partition, heal,
                   cut, mend and netcfg, with their fields as
                   :mod:`worldline.trace` lists them.
    ``commits``    ``[t_us, pid, index, term]``, from the ``commit`` events a
                   replicated log emits (the Raft nodes do).
    ``votes``      ``[t_us, voter, candidate, term]``, from ``vote`` events.
    ``notes``      ``[t_us, pid, text]``
    ``ops``        ``[id, client, kind, key, arg, invoke_us, complete_us,
                   outcome, result]`` for every client operation
                   (:meth:`worldline.history.Op.to_json`); ``complete_us`` is
                   -1 for an operation that never completed.
    ``other``      ``[t_us, kind, ...fields]`` for every event of another kind,
                   as recorded.

    The rest: ``v`` (:data:`FORMAT_VERSION`), ``scenario``, ``seed``,
    ``fingerprint``, ``duration_us`` (the plan's), ``end_us`` (where the run
    stopped), ``procs`` (``{id, name, kind}`` in id order), ``violation``,
    ``plan``, ``fault_text`` (each fault of the plan in words), ``stats`` and
    ``summary``.

    ``from_us`` above 0 encodes only what a client that holds this run up to
    ``from_us`` lacks: the rows dated ``from_us`` or later, messages in flight
    at ``from_us`` (sent before it, due at or after it), and operations not
    complete at ``from_us``. The client merges in three steps. It keeps the
    rows it holds that are dated before ``from_us``, dating a message by when
    it was sent and an operation by when it was invoked. It replaces messages
    and operations that come back with an id it holds. It appends the rest.
    Everything outside the arrays is always complete. Indices into ``labels``
    and ``role_names`` stay valid across encodings of the run: both tables
    list values in order of first appearance in the whole trace, so a run that
    goes further only appends to them.

    With ``include_trace`` false the arrays and the two tables are left out,
    and ``result`` needs no trace. Otherwise it must come from a run made with
    ``keep_trace=True``.
    """
    encoded: dict[str, Any] = {
        "v": FORMAT_VERSION,
        "scenario": result.scenario,
        "seed": result.seed,
        "fingerprint": result.fingerprint,
        "duration_us": result.plan.duration_us,
        "end_us": result.stats["virtual_us"],
        "procs": [
            {"id": pid, "name": name, "kind": CLIENT if pid >= CLIENT_ID_BASE else NODE}
            for pid, name in sorted(result.names.items())
        ],
    }
    if include_trace:
        if result.trace is None or result.history is None:
            raise ValueError("encoding a run's events needs its trace: run it with keep_trace=True")
        encoded.update(_encode_events(result.trace, result.history, from_us))
    encoded["violation"] = None if result.violation is None else result.violation.to_json()
    encoded["plan"] = result.plan.to_json()
    encoded["fault_text"] = [fault.describe(result.names) for fault in result.plan.faults]
    encoded["stats"] = result.stats
    encoded["summary"] = result.summary
    return encoded


def _encode_events(trace: list[Event], history: list[Op], from_us: int) -> dict[str, Any]:
    """The per-event arrays and the tables they index into, in one pass over the trace."""
    labels: dict[str, int] = {}
    role_names = {role: index for index, role in enumerate(ROLE_NAMES)}
    messages: list[list[Any]] = []
    # Encoded messages that were put on the wire, by id. A "lost" event for
    # one of them, which comes later, sets its fate.
    on_wire: dict[int, list[Any]] = {}
    roles: list[list[Any]] = []
    lifecycle: list[list[Any]] = []
    network: list[list[Any]] = []
    commits: list[list[Any]] = []
    votes: list[list[Any]] = []
    notes: list[list[Any]] = []
    other: list[list[Any]] = []
    for event in trace:
        at_us = event[0]
        kind = event[1]
        if kind == "msg":
            _, _, mid, src, dst, label, tag, arrive_us, fate = event
            label_index = labels.get(label)
            if label_index is None:
                label_index = labels[label] = len(labels)
            if at_us >= from_us or arrive_us >= from_us:
                row = [mid, at_us, arrive_us, src, dst, label_index, tag, fate]
                messages.append(row)
                if fate == SENT:
                    on_wire[mid] = row
        elif kind == "lost":
            _, _, mid, reason = event
            row = on_wire.pop(mid, None)
            if row is not None:
                row[-1] = reason  # the fate column
        elif kind == "role":
            _, _, pid, role, term = event
            role_index = role_names.get(role)
            if role_index is None:
                role_index = role_names[role] = len(role_names)
            if at_us >= from_us:
                roles.append([at_us, pid, role_index, term])
        elif at_us < from_us or kind in ("invoke", "complete"):
            continue  # before the window, or an operation's: "ops" comes from the history
        elif kind == "commit":
            _, _, pid, index, term = event
            commits.append([at_us, pid, index, term])
        elif kind == "vote":
            _, _, voter, candidate, term = event
            votes.append([at_us, voter, candidate, term])
        elif kind == "note":
            _, _, pid, text = event
            notes.append([at_us, pid, text])
        elif kind in ("crash", "restart"):
            lifecycle.append([at_us, event[2], 0 if kind == "crash" else 1])
        elif kind in _NETWORK_KINDS:
            network.append(list(event))
        else:
            other.append(list(event))
    ops = [
        op.to_json()
        for op in history
        if op.invoke_us >= from_us or op.complete_us is None or op.complete_us >= from_us
    ]
    return {
        "labels": list(labels),
        "messages": messages,
        "role_names": list(role_names),
        "roles": roles,
        "lifecycle": lifecycle,
        "network": network,
        "commits": commits,
        "votes": votes,
        "notes": notes,
        "ops": ops,
        "other": other,
    }


# ── Checking requests ─────────────────────────────────────────────────────

#: Stands in for "no default": the field must be present.
_REQUIRED: Any = object()

#: What passes for a JSON array. A caller in Python may build a request with
#: tuples, which json.dumps writes as arrays.
_ARRAY = (list, tuple)

_JSON_TYPES = {
    type(None): "null",
    bool: "a boolean",
    int: "an integer",
    float: "a floating-point number",
    str: "a string",
    list: "an array",
    tuple: "an array",
    dict: "an object",
}


def _type_of(value: Any) -> str:
    """What a value is called in JSON, for error messages."""
    return _JSON_TYPES.get(type(value), type(value).__name__)


class _Fields:
    """The fields of one JSON object in a request, each checked as it is read."""

    def __init__(self, value: Any, known: tuple[str, ...], path: str = "") -> None:
        what = path or "the request"
        if not isinstance(value, dict):
            raise ValueError(f"{what} must be an object, not {_type_of(value)}")
        for name in value:
            if name not in known:
                expected = ", ".join(known) or "none"
                raise ValueError(f"{what} has an unknown field {name!r} (expected: {expected})")
        self._value = value
        self._prefix = f"{path}." if path else ""

    def get(self, name: str, default: Any = _REQUIRED) -> Any:
        """The field as sent, or ``default`` if it was left out."""
        if name in self._value:
            return self._value[name]
        if default is _REQUIRED:
            raise ValueError(f"{self._prefix}{name} is required")
        return default

    def integer(self, name: str, lo: int, hi: int, default: Any = _REQUIRED) -> int:
        return _integer(self.get(name, default), self._prefix + name, lo, hi)

    def integer_or_none(self, name: str, lo: int, hi: int) -> int | None:
        value = self.get(name, None)
        return None if value is None else _integer(value, self._prefix + name, lo, hi)

    def boolean(self, name: str, default: bool) -> bool:
        value = self.get(name, default)
        if not isinstance(value, bool):
            raise ValueError(f"{self._prefix}{name} must be true or false, not {_type_of(value)}")
        return value


def _integer(value: Any, name: str, lo: int, hi: int) -> int:
    """``value``, if it is an integer from ``lo`` to ``hi``."""
    # Not isinstance: bool is a subclass of int, and true must not pass for 1.
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, not {_type_of(value)}")
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be between {lo:,} and {hi:,}, not {value:,}")
    return value


def _scenario(name: Any) -> Scenario:
    if not isinstance(name, str):
        raise ValueError(f"scenario must be a string, not {_type_of(name)}")
    try:
        return registry.get(name)
    except KeyError:
        known = ", ".join(registry.names())
        raise ValueError(f"unknown scenario {name!r} (known: {known})") from None


def _plan_or_none(value: Any, scenario: Scenario) -> Plan | None:
    """A plan sent as JSON, checked against ``scenario`` and decoded; ``None`` if none was sent."""
    if value is None:
        return None
    fields = _Fields(value, ("faults", "ops", "duration_us", "net"), "plan")
    fields.integer("duration_us", 1, scenario.duration_us)
    _check_faults(fields.get("faults"), "plan.faults", scenario, MAX_PLAN_FAULTS)
    _check_ops(fields.get("ops"), scenario)
    _check_net(fields.get("net"), scenario)
    return Plan.from_json(value)


#: Fault kind -> how many arguments it needs, and whether a duration may follow
#: them. :mod:`worldline.faults` says what each argument is.
_FAULT_ARITY = {
    "crash": (1, True),
    "restart": (1, False),
    "partition": (1, True),
    "isolate": (1, True),
    "heal": (0, False),
    "cut": (2, True),
    "mend": (2, False),
    "loss": (1, True),
    "latency": (2, False),
}


def _check_faults(value: Any, path: str, scenario: Scenario, most: int) -> None:
    if not isinstance(value, _ARRAY):
        raise ValueError(f"{path} must be an array, not {_type_of(value)}")
    if len(value) > most:
        raise ValueError(f"{path} holds {len(value)} faults; at most {most} are allowed")
    for index, fault in enumerate(value):
        _check_fault(fault, f"{path}[{index}]", scenario)


def _check_fault(value: Any, path: str, scenario: Scenario) -> None:
    """A fault as :meth:`worldline.faults.Fault.to_json` writes it: ``[at_us, kind, *args]``."""
    if not isinstance(value, _ARRAY) or len(value) < 2:
        raise ValueError(f"{path} must be an array: [at_us, kind, arguments...]")
    at_us, kind, *args = value
    longest_us = scenario.duration_us
    _integer(at_us, f"{path} at_us", 0, longest_us)
    if not isinstance(kind, str) or kind not in _FAULT_ARITY:
        raise ValueError(f"{path} has an unknown kind {kind!r} (known: {', '.join(_FAULT_ARITY)})")
    needed, timed = _FAULT_ARITY[kind]
    if not needed <= len(args) <= needed + timed:
        takes = f"{needed} or {needed + 1}" if timed else str(needed)
        raise ValueError(f"{path} gives {kind} {len(args)} arguments; it takes {takes}")
    if kind in ("crash", "restart", "isolate"):
        _check_target(args[0], f"{path} target", scenario)
    elif kind == "partition":
        _check_groups(args[0], f"{path} groups", scenario)
    elif kind in ("cut", "mend"):
        _check_process(args[0], f"{path} first end", scenario)
        _check_process(args[1], f"{path} second end", scenario)
    elif kind == "loss":
        _integer(args[0], f"{path} ppm", 0, 1_000_000)
    elif kind == "latency":
        lo_us = _integer(args[0], f"{path} lo_us", 0, longest_us)
        _integer(args[1], f"{path} hi_us", lo_us, longest_us)
    if len(args) > needed:
        _integer(args[needed], f"{path} duration", 0, longest_us)


def _is_node(value: Any, scenario: Scenario) -> bool:
    return type(value) is int and 0 <= value < scenario.nodes


def _check_target(value: Any, name: str, scenario: Scenario) -> None:
    if value != "leader" and not _is_node(value, scenario):
        raise ValueError(
            f'{name} must be "leader" or a node id from 0 to {scenario.nodes - 1}, not {value!r}'
        )


def _check_process(value: Any, name: str, scenario: Scenario) -> None:
    is_client = type(value) is int and 0 <= value - CLIENT_ID_BASE < scenario.clients
    if not (is_client or _is_node(value, scenario)):
        last_client = CLIENT_ID_BASE + scenario.clients - 1
        raise ValueError(
            f"{name} must be a process id, a node from 0 to {scenario.nodes - 1} "
            f"or a client from {CLIENT_ID_BASE} to {last_client}, not {value!r}"
        )


def _check_groups(value: Any, name: str, scenario: Scenario) -> None:
    if not isinstance(value, _ARRAY) or not value:
        raise ValueError(f"{name} must be an array of groups, each an array of process ids")
    placed: list[int] = []
    for index, group in enumerate(value):
        if not isinstance(group, _ARRAY) or not group:
            raise ValueError(f"{name}[{index}] must be a non-empty array of process ids")
        for pid in group:
            _check_process(pid, f"a member of {name}[{index}]", scenario)
            if pid in placed:
                raise ValueError(f"{name} puts process {pid} in more than one group")
            placed.append(pid)


def _check_ops(value: Any, scenario: Scenario) -> None:
    if not isinstance(value, _ARRAY):
        raise ValueError(f"plan.ops must be an array, not {_type_of(value)}")
    if len(value) > MAX_PLAN_OPS:
        raise ValueError(
            f"plan.ops holds {len(value)} operations; at most {MAX_PLAN_OPS} are allowed"
        )
    for index, op in enumerate(value):
        path = f"plan.ops[{index}]"
        if not isinstance(op, _ARRAY) or len(op) != 5:
            raise ValueError(f"{path} must be an array: [at_us, client, kind, key, arg]")
        at_us, client, kind, key, arg = op
        _integer(at_us, f"{path} at_us", 0, scenario.duration_us)
        _integer(client, f"{path} client", 0, scenario.clients - 1)
        if not isinstance(kind, str) or not 0 < len(kind) <= MAX_TEXT:
            raise ValueError(f"{path} kind must be a string of 1 to {MAX_TEXT} characters")
        _check_value(key, f"{path} key")
        if isinstance(arg, _ARRAY):
            if len(arg) > MAX_ITEMS:
                raise ValueError(f"{path} arg holds {len(arg)} values; at most {MAX_ITEMS} fit")
            for item in arg:
                _check_value(item, f"{path} arg item")
        else:
            _check_value(arg, f"{path} arg")


def _check_value(value: Any, name: str) -> None:
    """A key or an argument: what a trace may hold (no floats), and small."""
    if isinstance(value, str):
        if len(value) > MAX_TEXT:
            raise ValueError(f"{name} is longer than {MAX_TEXT} characters")
    elif type(value) is int:
        _integer(value, name, -MAX_SAFE_INTEGER, MAX_SAFE_INTEGER)
    elif value is not None and not isinstance(value, bool):
        raise ValueError(
            f"{name} must be null, a boolean, an integer or a string, not {_type_of(value)}"
        )


def _check_net(value: Any, scenario: Scenario) -> None:
    fields = _Fields(value, ("latency_us", "drop_rate", "duplicate_rate"), "plan.net")
    latency = fields.get("latency_us")
    if not isinstance(latency, _ARRAY) or len(latency) != 2:
        raise ValueError("plan.net.latency_us must be an array: [lo_us, hi_us]")
    lo_us = _integer(latency[0], "plan.net.latency_us lo_us", 0, scenario.duration_us)
    _integer(latency[1], "plan.net.latency_us hi_us", lo_us, scenario.duration_us)
    for name in ("drop_rate", "duplicate_rate"):
        rate = fields.get(name)
        # Not isinstance: a boolean is not a rate. NaN fails the range test.
        if type(rate) not in (int, float) or not 0 <= rate <= 1:
            raise ValueError(f"plan.net.{name} must be a number from 0 to 1")
