"""The scenarios that ship with WorldLine, described for a menu.

A scenario becomes available by name when the module that defines it is
imported, because that module passes it to :func:`worldline.scenario.register`.
This module imports every module that defines a built-in scenario, so importing
it is how the CLI and the JSON API find them all. :func:`describe` then lists
whatever is registered, in the order it was registered.

A scenario made to demonstrate one planted bug says which in a ``bug``
attribute (for the Raft scenarios, a :class:`worldline.systems.raft.bugs.Bug`),
and :func:`describe` passes the bug on: what the mistake is, the rule it
breaks, how the failure unfolds, and the fix.
"""

from __future__ import annotations

from typing import Any

from . import scenario as registry
from .scenario import Scenario

# Imported for what importing does: each of these modules registers its scenarios.
from .systems import counter  # noqa: F401
from .systems.raft import scenarios as raft_scenarios  # noqa: F401


def describe() -> list[dict[str, Any]]:
    """Every registered scenario, in registration order, as JSON-friendly dicts.

    Each has ``name``, ``title``, ``description``, ``nodes``, ``clients``,
    ``duration_us`` and ``bug``: the planted bug the scenario demonstrates, as
    ``{id, title, rule, story, fix}`` with ``story`` a list of events, or ``None``.
    """
    return [_describe(registry.get(name)) for name in registry.names()]


def _describe(scenario: Scenario) -> dict[str, Any]:
    bug = getattr(scenario, "bug", None)
    return {
        "name": scenario.name,
        "title": scenario.title,
        "description": scenario.description,
        "nodes": scenario.nodes,
        "clients": scenario.clients,
        "duration_us": scenario.duration_us,
        "bug": None if bug is None else _describe_bug(bug),
    }


def _describe_bug(bug: Any) -> dict[str, Any]:
    return {
        "id": bug.id,
        "title": bug.title,
        "rule": bug.rule,
        "story": list(bug.story),
        "fix": bug.fix,
    }
