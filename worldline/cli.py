"""The command line: find a failing seed, shrink it, and read what happened.

    worldline list
    worldline run SCENARIO --seed N [--until-ms N] [--trace FILE.json]
    worldline explore SCENARIO [--seeds N] [--from N] [--workers N] [--all]
    worldline shrink SCENARIO --seed N [--out PLAN.json]
    worldline replay SCENARIO --seed N [--plan PLAN.json] [--messages]

The commands follow the way a bug is chased. ``explore`` runs seeds until one
fails, then prints the commands that come next. ``shrink`` cuts the failing
plan down to the faults and client operations the failure needs, and can save
what is left. ``replay`` runs a seed again, with a saved plan if it is given
one, and prints the run as a timeline. A run is a pure function of the
scenario, the seed and the plan, so these commands print the same lines on
every machine, wall-clock timings aside.

With ``--json`` a command prints what the JSON API (:mod:`worldline.api`)
answers instead of text, on one line.

The exit status is meant for CI: 0 when nothing failed, 1 when a run ended in
a violation, 2 when the command could not be carried out as given (an unknown
scenario, a file that cannot be read, a seed that does not fail handed to
``shrink``). Output is plain ASCII, so it prints on any console.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

from . import api
from . import scenario as registry
from .explore import RunSummary, explore
from .scenario import Plan, RunResult, Scenario
from .shrink import ShrinkResult, ShrinkStep, shrink
from .trace import CUT, DEAD, DROPPED, SENT, Event
from .world import CLIENT_ID_BASE, Violation

#: Exit statuses.
PASSED = 0
FAILED = 1
USAGE = 2

#: The longest search ``shrink`` makes, in runs.
SHRINK_RUNS = 2_000

#: Lines of text are wrapped to this width.
WIDTH = 88

#: What stands in the "who" column of a timeline for lines no process wrote.
FAULT = "fault"
NETWORK = "net"
CHECK = "check"


class UsageError(Exception):
    """The command cannot be carried out as given. Its message says why."""


#: A command: given the parsed arguments, it prints and returns the exit status.
Handler = Callable[[argparse.Namespace], int]


def main(argv: Sequence[str] | None = None, prog: str = "worldline") -> int:
    """Run one command and return the exit status.

    ``prog`` is how the program was started; the commands printed for the
    reader to run next begin with it.
    """
    parser = _parser(prog)
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:  # --help, or a mistake argparse has already explained
        return USAGE if stop.code else PASSED
    try:
        return args.handler(args)
    except UsageError as error:
        print(f"{prog}: error: {error}", file=sys.stderr)
        return USAGE


def _parser(prog: str) -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--json", action="store_true", help="print the JSON API's answer instead of text"
    )
    parser = argparse.ArgumentParser(
        prog=prog, description="Deterministic simulation testing for asyncio services."
    )
    parser.set_defaults(prog=prog)
    commands = parser.add_subparsers(metavar="COMMAND", required=True)

    def command(name: str, handler: Handler, summary: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, parents=[common], help=summary, description=summary)
        sub.set_defaults(handler=handler)
        if name != "list":
            sub.add_argument("scenario", metavar="SCENARIO", help="a name from 'list'")
        return sub

    command("list", _list, "list the scenarios")

    run = command("run", _run, "run one seed and say how it ended")
    run.add_argument("--seed", type=_whole, required=True, metavar="N")
    run.add_argument("--until-ms", type=_whole, metavar="N", help="stop at this virtual time")
    run.add_argument(
        "--trace", metavar="FILE.json", help="write the whole run, as the visualizer reads it"
    )

    search = command("explore", _explore, "run seeds until one fails")
    search.add_argument("--seeds", type=_positive, default=1000, metavar="N",
                        help="how many seeds to run (default 1000)")
    search.add_argument("--from", type=_whole, default=0, metavar="N", dest="first_seed",
                        help="the first seed (default 0)")
    search.add_argument("--workers", type=_positive, default=1, metavar="N",
                        help="spread the runs over this many processes")
    search.add_argument("--all", action="store_true", dest="every",
                        help="run every seed instead of stopping at the first failure")

    cut = command("shrink", _shrink, "cut a failing run down to what the failure needs")
    cut.add_argument("--seed", type=_whole, required=True, metavar="N")
    cut.add_argument("--out", metavar="PLAN.json", help="save the minimal plan for replay")

    replay = command("replay", _replay, "print a run as a timeline")
    replay.add_argument("--seed", type=_whole, required=True, metavar="N")
    replay.add_argument("--plan", metavar="PLAN.json", help="a plan saved by shrink --out")
    replay.add_argument("--messages", action="store_true", help="show every message as well")
    return parser


def _whole(text: str) -> int:
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number")
    return int(text)


def _positive(text: str) -> int:
    value = _whole(text)
    if value == 0:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


# ── The commands ──────────────────────────────────────────────────────────


def _list(args: argparse.Namespace) -> int:
    listing = api.scenarios()
    if args.json:
        _print_json(listing)
        return PASSED
    rows = [
        (s["name"], s["nodes"], s["clients"], _span(s["duration_us"]), s["title"])
        for s in listing["scenarios"]
    ]
    _table(("SCENARIO", "NODES", "CLIENTS", "RUN", "TITLE"), rows, right=(1, 2, 3))
    return PASSED


def _run(args: argparse.Namespace) -> int:
    scenario = _scenario(args.scenario)
    until_us = None if args.until_ms is None else args.until_ms * 1000
    result = scenario.run(args.seed, keep_trace=args.trace is not None, until_us=until_us)
    if args.trace is not None:
        _write_json(args.trace, api.encode_run(result))
    if args.json:
        _print_json(api.encode_run(result, include_trace=False))
        return _status(result)
    _say(f"{scenario.name} seed {args.seed}: {_verdict(result)}")
    _say()
    _fields(_run_facts(result))
    if result.violation is not None:
        _print_violation(result.violation)
        _next_steps(args.prog, scenario.name, args.seed)
    if args.trace is not None:
        _say()
        _say(f"trace written to {args.trace}")
    return _status(result)


def _verdict(result: RunResult) -> str:
    if result.violation is not None:
        return f"FAILED ({result.violation.kind})"
    if result.stats["virtual_us"] < result.plan.duration_us:
        return "no violation so far (stopped early, so the final checks did not run)"
    return "passed"


def _run_facts(result: RunResult) -> list[tuple[str, Any]]:
    plan, stats = result.plan, result.stats
    return [
        ("plan", _plan_size(plan)),
        ("ran", f"{_span(stats['virtual_us'])} of {_span(plan.duration_us)}"),
        ("callbacks", f"{stats['steps']:,}"),
        ("events", f"{stats['events']:,}"),
        ("messages", f"{stats['messages']:,} sent, {stats['delivered']:,} delivered, "
                     f"{stats['lost']:,} lost"),
        ("fingerprint", result.fingerprint),
        *result.summary.items(),
    ]


def _explore(args: argparse.Namespace) -> int:
    scenario = _scenario(args.scenario)
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    stop_after = None if args.every else 1
    if args.json:
        found = explore(scenario, seeds, stop_after=stop_after, workers=args.workers)
        _print_json(api.encode_exploration(found, args.first_seed))
        return FAILED if found.failures else PASSED

    until = "every seed" if args.every else "until one fails"
    _say(f"exploring {scenario.name}: seeds {seeds[0]:,} to {seeds[-1]:,}, {until}")
    found = explore(
        scenario, seeds, stop_after=stop_after, workers=args.workers,
        on_result=_Progress(len(seeds)),
    )
    runs, failures = len(found.runs), found.failures
    where = f", {args.workers} worker processes" if found.parallel else ""
    _say()
    _say(f"{runs:,} seeds in {_wall(found.elapsed_s)} ({found.elapsed_s * 1000 / runs:.1f} ms "
         f"per run{where}), {len(failures):,} failed")
    if not failures:
        return PASSED
    if args.every:
        _say()
        kinds = Counter(run.kind for run in failures)
        _table(("FAILURES", "KIND"), [(n, kind) for kind, n in kinds.most_common()], right=(0,))
    first = failures[0].seed
    replayed = scenario.run(first)
    _print_violation(replayed.violation, f"seed {first}")
    _next_steps(args.prog, scenario.name, first)
    return FAILED


class _Progress:
    """Prints a line every tenth of the seeds, and one for every failure as it is found."""

    def __init__(self, total: int) -> None:
        self._every = max(1, total // 10)
        self._width = len(f"{total:,}")
        self._total = total
        self._seen = 0
        self._failed = 0
        self._started = time.perf_counter()

    def __call__(self, run: RunSummary) -> None:
        self._seen += 1
        if not run.ok:
            self._failed += 1
            _say(f"  seed {run.seed} fails: {run.kind}: {run.title}")
        elif self._seen % self._every == 0:
            elapsed = time.perf_counter() - self._started
            _say(f"  {self._seen:>{self._width},} of {self._total:,} seeds  "
                 f"{self._failed:,} failed  {_wall(elapsed)}")


def _shrink(args: argparse.Namespace) -> int:
    scenario = _scenario(args.scenario)
    if not args.json:
        _say(f"shrinking {scenario.name} seed {args.seed}")
    try:
        found = shrink(
            scenario, args.seed, max_runs=SHRINK_RUNS, on_step=None if args.json else _show_step
        )
    except ValueError as error:  # the seed does not fail: there is nothing to shrink
        raise UsageError(str(error)) from None
    if args.out is not None:
        _write_json(args.out, found.minimal.to_json())
    if args.json:
        _print_json(api.encode_shrink(found))
    else:
        _report_shrink(found, args)
    return FAILED


def _show_step(step: ShrinkStep) -> None:
    if step.reproduced:
        _say(f"  {step.phase:<8}  {step.faults_left:>4} faults  {step.ops_left:>4} ops  "
             f"{_span(step.duration_us):>12}")


def _report_shrink(found: ShrinkResult, args: argparse.Namespace) -> None:
    before, after, names = found.original, found.minimal, found.result.names
    _say()
    _table(
        ("", "BEFORE", "AFTER"),
        [
            ("faults", len(before.faults), len(after.faults)),
            ("client operations", len(before.ops), len(after.ops)),
            ("virtual time", _span(before.duration_us), _span(after.duration_us)),
        ],
        right=(1, 2),
        indent="  ",
    )
    _say(f"  {found.runs:,} runs in {_wall(found.elapsed_s)}")
    if found.runs >= SHRINK_RUNS:
        _say(f"  the search stopped at {SHRINK_RUNS:,} runs: the plan may not be minimal yet")

    width = len(_clock(after.duration_us))
    _say()
    _say(f"faults left: {len(after.faults)}")
    for fault in after.faults:
        _say(f"  {_clock(fault.at_us):>{width}} ms  {fault.describe(names)}")
    _say(f"client operations left: {len(after.ops)}")
    for at_us, client, kind, key, arg in after.ops:
        who = names.get(CLIENT_ID_BASE + client, f"client {client}")
        _say(f"  {_clock(at_us):>{width}} ms  {who}  {api.describe_operation(kind, key, arg)}")

    _print_violation(found.result.violation)
    _say()
    replay = f"{args.prog} replay {found.scenario} --seed {found.seed} --plan"
    if args.out is None:
        out = _plan_file(found.scenario, found.seed)
        _say(f"save:    {args.prog} shrink {found.scenario} --seed {found.seed} --out {out}")
        _say(f"replay:  {replay} {out}")
    else:
        _say(f"plan written to {args.out}")
        _say(f"replay:  {replay} {args.out}")


def _replay(args: argparse.Namespace) -> int:
    scenario = _scenario(args.scenario)
    plan = None if args.plan is None else _read_plan(args.plan)
    result = scenario.run(args.seed, plan, keep_trace=True)
    if args.json:
        _print_json(api.encode_run(result))
        return _status(result)
    source = "" if args.plan is None else f" with the plan in {args.plan}"
    _say(f"{scenario.name} seed {args.seed}{source}: {_plan_size(result.plan)}")
    _say()
    lines = list(_Timeline(result, args.messages).lines())
    time_width = len(_clock(max((at_us for at_us, _, _ in lines), default=0)))
    who_width = max(len(who) for who in (FAULT, CHECK, *result.names.values()))
    _say(f"{'ms':>{time_width}}  {'who':<{who_width}}  what")
    for at_us, who, what in lines:
        _say(f"{_clock(at_us):>{time_width}}  {who:<{who_width}}  {what}")
    if result.violation is None:
        _say()
        _say(f"passed: {_span(result.stats['virtual_us'])} without a violation")
    else:
        _print_violation(result.violation)
    return _status(result)


# ── The timeline ──────────────────────────────────────────────────────────


class _Timeline:
    """A run's trace as lines of ``(time_us, who, what)`` for a person to read.

    Shown: notes, changes of role, crashes and restarts, the faults of the
    plan, changes to the network, client operations and the violation; every
    message too, if asked. Events a system emits for its own checkers (Raft's
    ``vote`` and ``commit``) are left out: its notes say the same in words.
    """

    def __init__(self, result: RunResult, messages: bool) -> None:
        self._result = result
        self._names = result.names
        self._messages = messages
        #: The latest role and term each process announced.
        self._roles: dict[int, tuple[str, int]] = {}
        #: Operation id -> the client's name and the operation in words.
        self._ops: dict[int, tuple[str, str]] = {}
        #: Message id -> its sender, receiver and label.
        self._sent: dict[int, tuple[int, int, str]] = {}

    def lines(self) -> Iterator[tuple[int, str, str]]:
        result = self._result
        # A fault acts before anything else that happens at its instant.
        faults = deque(sorted(result.plan.faults, key=lambda fault: fault.at_us))
        for event in result.trace:
            while faults and faults[0].at_us <= event[0]:
                fault = faults.popleft()
                yield fault.at_us, FAULT, fault.describe(self._names)
            line = self._describe(event)
            if line is not None:
                yield event[0], *line
        for fault in faults:
            if fault.at_us <= result.stats["virtual_us"]:
                yield fault.at_us, FAULT, fault.describe(self._names)

    def _who(self, pid: int) -> str:
        return self._names.get(pid, f"process {pid}")

    def _describe(self, event: Event) -> tuple[str, str] | None:
        match event:
            case (_, "note", pid, text):
                return self._who(pid), text
            case (_, "role", pid, role, term):
                if self._roles.get(pid) == (role, term):
                    return None
                self._roles[pid] = (role, term)
                return self._who(pid), f"becomes {role} in term {term}"
            case (_, "crash", pid):
                return self._who(pid), "crashes"
            case (_, "restart", pid):
                return self._who(pid), "restarts"
            case (_, "partition", groups):
                sides = " | ".join(" ".join(self._who(pid) for pid in group) for group in groups)
                return NETWORK, f"partitioned: {sides}"
            case (_, "heal"):
                return NETWORK, "healed: every partition and cut link is gone"
            case (_, "cut", a, b):
                return NETWORK, f"link {self._who(a)} - {self._who(b)} cut"
            case (_, "mend", a, b):
                return NETWORK, f"link {self._who(a)} - {self._who(b)} restored"
            case (_, "netcfg", drop_ppm, lo_us, hi_us):
                return NETWORK, (f"drops {drop_ppm / 10_000:g}% of messages, "
                                 f"delays them {_span(lo_us)} to {_span(hi_us)}")
            case (_, "invoke", op_id, client, kind, key, arg):
                self._ops[op_id] = self._who(client), api.describe_operation(kind, key, arg)
                return self._who(client), f"op {op_id} starts: {self._ops[op_id][1]}"
            case (_, "complete", op_id, outcome, value):
                who, text = self._ops[op_id]
                returned = "" if value is None else f" returned {value}"
                return who, f"op {op_id} {outcome}: {text}{returned}"
            case (_, "violation", kind, title):
                return CHECK, f"VIOLATION {kind}: {title}"
            case (_, "msg", mid, src, dst, label, tag, arrive_us, fate) if self._messages:
                self._sent[mid] = (src, dst, label)
                term = "" if tag == -1 else f" (term {tag})"
                sends = f"sends #{mid} {label}{term} to {self._who(dst)}"
                if fate == SENT:
                    return self._who(src), f"{sends}, due at {_clock(arrive_us)}"
                why = "dropped at random" if fate == DROPPED else "blocked by a partition"
                return self._who(src), f"{sends}: {why}"
            case (_, "lost", mid, reason) if self._messages:
                src, dst, label = self._sent[mid]
                why = {CUT: "the link was cut on the way", DEAD: f"{self._who(dst)} was down"}
                return NETWORK, (f"#{mid} {label} {self._who(src)} -> {self._who(dst)} lost: "
                                 f"{why[reason]}")
        return None


# ── Reading and writing ───────────────────────────────────────────────────


def _scenario(name: str) -> Scenario:
    try:
        return registry.get(name)
    except KeyError as error:
        raise UsageError(error.args[0]) from None


def _read_plan(path: str) -> Plan:
    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
    except OSError as error:
        raise UsageError(f"cannot read {path}: {error.strerror}") from None
    except ValueError as error:
        raise UsageError(f"{path} is not JSON: {error}") from None
    try:
        return Plan.from_json(data)
    except (KeyError, TypeError, ValueError) as error:
        raise UsageError(
            f"{path} is not a plan as 'shrink --out' writes it ({type(error).__name__}: {error})"
        ) from None


def _write_json(path: str, data: dict[str, Any]) -> None:
    try:
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, separators=(",", ":"), allow_nan=False)
    except OSError as error:
        raise UsageError(f"cannot write {path}: {error.strerror}") from None


def _plan_file(scenario: str, seed: int) -> str:
    return f"{scenario}-seed-{seed}.json"


# ── Printing ──────────────────────────────────────────────────────────────


def _say(text: str = "") -> None:
    """Print one line, with anything outside ASCII escaped so that any console can show it."""
    print(text.encode("ascii", "backslashreplace").decode("ascii"))


def _print_json(data: dict[str, Any]) -> None:
    print(json.dumps(data, separators=(",", ":"), allow_nan=False))


def _status(result: RunResult) -> int:
    return PASSED if result.ok else FAILED


def _clock(us: int) -> str:
    """A virtual time in milliseconds, exact to the microsecond: ``1,234.567``."""
    return f"{us // 1000:,}.{us % 1000:03d}"


def _span(us: int) -> str:
    """A length of virtual time without trailing zeros: ``1,234.5 ms``."""
    return _clock(us).rstrip("0").rstrip(".") + " ms"


def _wall(seconds: float) -> str:
    """A wall-clock duration: ``840 ms`` under a second, ``12.34 s`` from there on."""
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.2f} s"


def _plan_size(plan: Plan) -> str:
    return (f"{len(plan.faults)} faults, {len(plan.ops)} client operations, "
            f"{_span(plan.duration_us)}")


def _table(
    header: Sequence[str],
    rows: Iterable[Sequence[Any]],
    right: Sequence[int] = (),
    indent: str = "",
) -> None:
    """Columns two spaces apart; those numbered in ``right`` are aligned right."""
    cells = [list(header), *([str(cell) for cell in row] for row in rows)]
    widths = [max(len(row[column]) for row in cells) for column in range(len(header))]
    for row in cells:
        padded = (
            cell.rjust(width) if column in right else cell.ljust(width)
            for column, (cell, width) in enumerate(zip(row, widths, strict=True))
        )
        _say((indent + "  ".join(padded)).rstrip())


def _fields(pairs: Iterable[tuple[str, Any]], indent: str = "  ") -> None:
    """``label  value`` lines with the values aligned; a long value wraps under itself."""
    pairs = [(label, _text(value)) for label, value in pairs]
    width = max(len(label) for label, _ in pairs)
    for label, text in pairs:
        prefix = f"{indent}{label:<{width}}  "
        lines = textwrap.wrap(text, WIDTH - len(prefix)) or [""]
        _say(prefix + lines[0])
        for line in lines[1:]:
            _say(" " * len(prefix) + line)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _print_violation(violation: Violation, where: str = "") -> None:
    """The violation in a block of its own: kind and time, title, detail and evidence."""
    at = f" at {_span(violation.at_us)}" + (f" of {where}" if where else "")
    _say()
    _say(f"VIOLATION  {violation.kind}{at}")
    _say(f"  {violation.title}")
    if violation.detail:
        _say()
        for paragraph in violation.detail.splitlines():
            for line in textwrap.wrap(paragraph, WIDTH - 2) or [""]:
                _say(f"  {line}")
    if violation.evidence:
        _say()
        _say("  evidence, as the check recorded it (processes by id):")
        _fields(violation.evidence.items(), indent="    ")


def _next_steps(prog: str, scenario: str, seed: int) -> None:
    _say()
    _say(f"replay:  {prog} replay {scenario} --seed {seed}")
    _say(f"shrink:  {prog} shrink {scenario} --seed {seed} --out {_plan_file(scenario, seed)}")
