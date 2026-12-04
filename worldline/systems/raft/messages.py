"""What crosses the network, and what is stored in the log.

Every type here is a frozen, slotted dataclass. A message is handed from one
simulated process to another by reference, and a log entry is shared between a
node's page cache, its durable log and the messages that replicate it, so none
of them may change once built.

The four RPC messages follow Figure 2 of the Raft paper, with two differences:

* The sender's id is not a field. The network gives the receiver the source of
  every message, so ``candidateId`` and ``leaderId`` would only repeat it.
* A reply does not say which request it answers. It carries the responder's
  term and, for AppendEntries, the log position it speaks about, and the
  receiver judges it on those alone. That is what makes a duplicated, delayed
  or reordered reply harmless.

Each class has a ``label``, the name it is shown under in a trace, and the RPC
messages carry the sender's ``term``. :meth:`worldline.network.Network.send`
records both for every message.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar


@dataclass(frozen=True, slots=True)
class ClientRequest:
    """A client command. The log stores these exactly as they arrived.

    ``(client_id, seq)`` identifies the command across retries: a client sends
    the same request again until it is answered, and the state machine uses the
    pair to apply it only once.
    """

    label: ClassVar[str] = "ClientRequest"
    client_id: int
    seq: int
    kind: str
    key: str
    arg: Any = None


@dataclass(frozen=True, slots=True)
class ClientReply:
    """The answer to the request with the same ``seq``.

    ``ok`` means the command was committed and applied, and ``result`` is what
    it returned. Otherwise the node is not the leader, and ``leader_hint`` is
    the node it believes is, if it knows of one.
    """

    label: ClassVar[str] = "ClientReply"
    seq: int
    ok: bool
    result: Any = None
    leader_hint: int | None = None


@dataclass(frozen=True, slots=True)
class Entry:
    """One log entry. ``command`` is ``None`` for the no-op a new leader appends."""

    term: int
    command: ClientRequest | None = None


@dataclass(frozen=True, slots=True)
class RequestVote:
    """A candidate asks for a vote in ``term`` (section 5.2)."""

    label: ClassVar[str] = "RequestVote"
    term: int
    #: Index and term of the candidate's last log entry, for the voter's
    #: up-to-date comparison (section 5.4.1).
    last_log_index: int
    last_log_term: int


@dataclass(frozen=True, slots=True)
class Vote:
    """The reply to RequestVote. ``term`` is the voter's current term."""

    label: ClassVar[str] = "Vote"
    term: int
    granted: bool


@dataclass(frozen=True, slots=True)
class AppendEntries:
    """A leader replicates entries, or just asserts its leadership (section 5.3)."""

    label: ClassVar[str] = "AppendEntries"
    term: int
    #: Index and term of the entry right before ``entries``. The follower
    #: accepts only if its own log holds that entry: the consistency check.
    prev_index: int
    prev_term: int
    entries: tuple[Entry, ...]
    #: The leader's commitIndex.
    leader_commit: int


@dataclass(frozen=True, slots=True)
class AppendReply:
    """The reply to AppendEntries. ``term`` is the follower's current term."""

    label: ClassVar[str] = "AppendReply"
    term: int
    success: bool
    #: Accepted: the last index at which the follower's log is now known to
    #: match the leader's. Rejected: the index the leader should send from next.
    index: int
