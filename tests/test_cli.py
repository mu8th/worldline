"""The command line, through main(argv): what it prints, what it writes and how it exits."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from worldline import api
from worldline import scenario as registry
from worldline.cli import FAILED, PASSED, USAGE, main
from worldline.explore import explore
from worldline.scenario import Plan, Scenario
from worldline.systems.counter import LOST_UPDATE

#: The first seed of counter-lost-update that fails, and the first of the Raft
#: truncate-on-append bug (both found by exploring from seed 0).
LOST_UPDATE_SEED = 2
TRUNCATE_SEED = 10


@dataclass
class Outcome:
    status: int
    out: str
    err: str

    def json(self):
        return json.loads(self.out)


@pytest.fixture
def cli(capsys):
    def run(*argv: str) -> Outcome:
        status = main(list(argv))
        captured = capsys.readouterr()
        assert captured.out.isascii() and captured.err.isascii()
        return Outcome(status, captured.out, captured.err)

    return run


def without_timings(value):
    """``value`` with every wall-clock timing taken out, so that two explorations compare."""
    if isinstance(value, dict):
        return {k: without_timings(v) for k, v in value.items() if k != "elapsed_ms"}
    if isinstance(value, list):
        return [without_timings(item) for item in value]
    return value


def test_list_names_every_scenario(cli):
    listed = cli("list")
    assert listed.status == PASSED
    header, *rows = listed.out.splitlines()
    assert header.split() == ["SCENARIO", "NODES", "CLIENTS", "RUN", "TITLE"]
    assert [row.split()[0] for row in rows] == registry.names()
    assert "counter-lost-update              1        3   5,000 ms  Counter: read" in listed.out
    assert cli("list", "--json").json() == api.scenarios()


def test_run_reports_a_failing_seed_and_the_commands_that_come_next(cli):
    failed = cli("run", "counter-lost-update", "--seed", str(LOST_UPDATE_SEED))
    assert failed.status == FAILED
    lines = failed.out.splitlines()
    assert lines[0] == "counter-lost-update seed 2: FAILED (lost-update)"
    assert "  plan         0 faults, 9 client operations, 5,000 ms" in lines
    assert "VIOLATION  lost-update at 5,000 ms" in lines
    assert "  counter is 8 after 9 acknowledged increments" in lines
    assert lines[-2:] == [
        "replay:  worldline replay counter-lost-update --seed 2",
        "shrink:  worldline shrink counter-lost-update --seed 2 "
        "--out counter-lost-update-seed-2.json",
    ]

    passed = cli("run", "counter-lost-update", "--seed", "0")
    assert passed.status == PASSED and "seed 0: passed" in passed.out
    assert "VIOLATION" not in passed.out


def test_run_json_is_the_api_answer_and_trace_writes_the_whole_run(cli, tmp_path):
    trace = tmp_path / "run.json"
    answer = cli("run", "raft", "--seed", "4", "--json", "--trace", str(trace))
    assert answer.status == PASSED
    assert answer.json() == api.run({"scenario": "raft", "seed": 4, "trace": False})
    assert json.loads(trace.read_text()) == api.run({"scenario": "raft", "seed": 4})


def test_run_can_stop_early(cli):
    early = cli("run", "counter-lost-update", "--seed", "2", "--until-ms", "1000")
    assert early.status == PASSED
    assert "no violation so far (stopped early" in early.out
    assert "  ran          1,000 ms of 5,000 ms" in early.out


def test_explore_stops_at_the_first_failure_and_its_commands_work(cli, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the printed shrink command writes its plan here
    found = cli("explore", "counter-lost-update")
    assert found.status == FAILED
    lines = found.out.splitlines()
    assert lines[0] == "exploring counter-lost-update: seeds 0 to 999, until one fails"
    assert lines[1] == "  seed 2 fails: lost-update: counter is 8 after 9 acknowledged increments"
    assert lines[3].startswith("3 seeds in ") and lines[3].endswith(", 1 failed")
    assert "VIOLATION  lost-update at 5,000 ms of seed 2" in lines

    commands = {line.split(":")[0]: shlex.split(line.split(":", 1)[1]) for line in lines[-2:]}
    replayed = cli(*commands["replay"][1:])
    assert replayed.status == FAILED and "op 8 ok: incr counter returned 8" in replayed.out

    shrunk = cli(*commands["shrink"][1:])
    assert shrunk.status == FAILED
    assert "plan written to counter-lost-update-seed-2.json" in shrunk.out
    replay_minimal = shlex.split(shrunk.out.splitlines()[-1].split(":", 1)[1])
    minimal = cli(*replay_minimal[1:])
    assert minimal.status == FAILED
    assert "VIOLATION  lost-update at 5,000 ms" in minimal.out
    assert "  counter is 1 after 2 acknowledged increments" in minimal.out


def test_explore_without_a_failure_prints_progress_and_exits_zero(cli):
    clean = cli("explore", "counter-atomic", "--seeds", "50", "--from", "100")
    assert clean.status == PASSED
    lines = clean.out.splitlines()
    assert lines[0] == "exploring counter-atomic: seeds 100 to 149, until one fails"
    progress = [line.split()[:3] for line in lines[1:11]]
    assert progress == [[str(n), "of", "50"] for n in range(5, 51, 5)]
    assert lines[-1].endswith(", 0 failed")

    answer = cli("explore", "counter-atomic", "--seeds", "50", "--from", "100", "--json")
    request = {"scenario": "counter-atomic", "seed_start": 100, "count": 50, "stop_after": 1}
    assert without_timings(answer.json()) == without_timings(api.explore(request))


def test_explore_all_lists_every_failure_whatever_the_workers(cli):
    every = explore(LOST_UPDATE, range(40), stop_after=None)
    failing = [run.seed for run in every.failures]
    found = cli("explore", "counter-lost-update", "--seeds", "40", "--all", "--workers", "2")
    assert found.status == FAILED
    listed = [int(line.split()[1]) for line in found.out.splitlines() if " fails: " in line]
    assert listed == failing
    assert f", 2 worker processes), {len(failing)} failed" in found.out
    assert f"{len(failing):>8}  lost-update" in found.out.splitlines()  # under FAILURES  KIND
    assert f"VIOLATION  lost-update at 5,000 ms of seed {failing[0]}" in found.out

    answer = cli("explore", "counter-lost-update", "--seeds", "40", "--all", "--json")
    assert [run["seed"] for run in answer.json()["runs"]] == list(range(40))
    assert answer.json()["first_failure"] == failing[0]


def test_shrink_prints_the_minimal_schedule_and_its_json_is_the_api_answer(cli, tmp_path):
    out = tmp_path / "plan.json"
    shrunk = cli("shrink", "raft-truncate-on-append", "--seed", "10", "--out", str(out))
    assert shrunk.status == FAILED
    lines = shrunk.out.splitlines()
    assert lines[0] == "shrinking raft-truncate-on-append seed 10"
    assert lines[1] == "  duration     5 faults    23 ops  1,223.783 ms"  # each step that kept
    start = lines.index("                       BEFORE         AFTER")
    assert lines[start + 1:start + 4] == [
        "  faults                   11             1",
        "  client operations        40             6",
        "  virtual time       3,000 ms  1,015.775 ms",
    ]
    start = lines.index("faults left: 1")
    assert lines[start + 1] == "    550.000 ms  partition n4 n5 | n1 n2 n3 for 371.8 ms"
    assert lines[start + 2] == "client operations left: 6"
    assert all(" ms  c" in line for line in lines[start + 3:start + 9])  # "100.000 ms  c1  put x"
    assert "VIOLATION  leader-completeness" in shrunk.out

    plan = Plan.from_json(json.loads(out.read_text()))
    assert len(plan.faults) == 1 and len(plan.ops) == 6
    assert lines[-1] == (
        f"replay:  worldline replay raft-truncate-on-append --seed 10 --plan {out}"
    )

    answer = cli("shrink", "counter-lost-update", "--seed", "2", "--json")
    from_api = api.shrink({"scenario": "counter-lost-update", "seed": 2})
    assert answer.json()["minimal"] == from_api["minimal"]
    assert answer.json()["steps"] == from_api["steps"]
    assert answer.json()["run"] == from_api["run"]


def test_shrink_refuses_a_seed_that_does_not_fail(cli):
    refused = cli("shrink", "counter-atomic", "--seed", "0")
    assert refused.status == USAGE
    assert "counter-atomic seed 0 does not fail: there is nothing to shrink" in refused.err


def test_replay_prints_a_timeline_with_faults_roles_operations_and_the_violation(cli):
    replayed = cli("replay", "raft-truncate-on-append", "--seed", str(TRUNCATE_SEED))
    assert replayed.status == FAILED
    lines = replayed.out.splitlines()
    assert lines[0] == "raft-truncate-on-append seed 10: 11 faults, 40 client operations, 3,000 ms"
    assert lines[2] == "       ms  who    what"
    timeline = lines[3:lines.index("VIOLATION  leader-completeness at 1,173.783 ms") - 1]
    assert all(line[9:11] == "  " and line[16:18] == "  " for line in timeline)  # aligned
    assert timeline[0] == "    0.000  n1     becomes follower in term 0"
    for expected in (
        "  178.257  n2     becomes leader in term 1",
        "   24.054  c3     op 0 starts: put z = 1",
        "  214.677  c3     op 0 ok: put z = 1",
        "  214.639  c2     op 2 ok: cas y 2 -> 5 returned True",
        "  350.000  fault  isolate the leader for 107.133 ms",
        "  350.000  net    partitioned: n2 | n1 n3 n4 n5",
        "  170.560  n1     votes for n2 in term 1",
    ):
        assert expected in timeline
    assert timeline[-1] == (
        "1,173.783  check  VIOLATION leader-completeness: "
        "n3 leads term 6 without the entry n2 committed at index 17"
    )
    assert not any(" sends #" in line for line in timeline)


def test_replay_shows_every_message_when_asked(cli):
    replayed = cli("replay", "counter-lost-update", "--seed", "2", "--messages")
    assert "4,480.000  c2     sends #26 Read to n1, due at 4,482.379" in replayed.out.splitlines()
    assert replayed.out.count(" sends #") == 36


def test_replay_json_is_the_api_answer(cli):
    answer = cli("replay", "counter-lost-update", "--seed", "2", "--json")
    assert answer.status == FAILED
    assert answer.json() == api.run({"scenario": "counter-lost-update", "seed": 2})


class Unicode(Scenario):
    """A process that writes a note a code page might not have."""

    name = "test-cli-unicode"
    nodes = 1
    clients = 0
    duration_us = 1_000

    def build(self, world, plan):
        async def node(ctx):
            ctx.note("café → ok")

        world.add_node(node)


def test_output_is_ascii_whatever_the_run_says(cli, monkeypatch):
    monkeypatch.setitem(registry._REGISTRY, Unicode.name, Unicode())
    replayed = cli("replay", Unicode.name, "--seed", "0")  # the fixture checks it is ASCII
    assert "n1     caf\\xe9 \\u2192 ok" in replayed.out


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["run", "counter-lost-update"],
        ["run", "counter-lost-update", "--seed", "-1"],
        ["explore", "counter-lost-update", "--seeds", "0"],
        ["frobnicate"],
    ],
)
def test_argument_mistakes_exit_with_two(cli, argv):
    assert cli(*argv).status == USAGE


def test_what_cannot_be_carried_out_exits_with_two_and_says_why(cli, tmp_path):
    unknown = cli("run", "no-such-scenario", "--seed", "1")
    assert unknown.status == USAGE and unknown.out == ""
    assert unknown.err.startswith("worldline: error: unknown scenario 'no-such-scenario'")

    missing = cli("replay", "counter-lost-update", "--seed", "2", "--plan", str(tmp_path / "x"))
    assert missing.status == USAGE and "cannot read" in missing.err

    garbled = tmp_path / "garbled.json"
    garbled.write_text("{not json")
    assert "is not JSON" in cli("replay", "counter-lost-update", "--seed", "2",
                                "--plan", str(garbled)).err
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps({"faults": [], "ops": []}))
    assert "is not a plan as 'shrink --out' writes it" in cli(
        "replay", "counter-lost-update", "--seed", "2", "--plan", str(partial)
    ).err

    assert cli("run", "counter-lost-update", "--help").status == PASSED


def test_python_dash_m_worldline_runs_the_command_line():
    root = Path(__file__).resolve().parent.parent
    listed = subprocess.run(
        [sys.executable, "-m", "worldline", "replay", "counter-lost-update", "--seed", "1"],
        cwd=root, capture_output=True, text=True, check=False,
    )
    assert listed.returncode == PASSED
    assert listed.stdout.splitlines()[-1] == "passed: 5,000 ms without a violation"
