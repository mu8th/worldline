"""Deterministic random streams.

Every source of randomness in a simulation is an :class:`Rng` derived from the
run's seed and a stream name. Streams are independent: adding a draw in one
place (the network, say) never shifts the numbers another place (a node's
election timer) sees, which keeps a failing run recognisable while it is being
shrunk.

Only ``random.Random.random()`` is used underneath. CPython guarantees that
sequence for a given integer seed across versions and platforms; helpers such
as ``randrange`` and ``shuffle`` carry no such guarantee, so the few helpers a
simulation needs are built here from ``random()`` alone, with integer and
IEEE-754 arithmetic only. That is what lets a seed found in a browser tab
(CPython compiled to WebAssembly) replay bit for bit on a server.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import MutableSequence, Sequence
from typing import TypeVar

T = TypeVar("T")


def derive_seed(seed: int, name: str) -> int:
    """Map ``(seed, stream name)`` to a 64-bit seed, identically on every platform."""
    digest = hashlib.blake2b(f"{seed}/{name}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


class Rng:
    """One named stream of random numbers."""

    __slots__ = ("_seed", "_name", "random")

    def __init__(self, seed: int, name: str = "root") -> None:
        self._seed = seed
        self._name = name
        #: Next float in ``[0.0, 1.0)``.
        self.random = random.Random(derive_seed(seed, name)).random

    def __repr__(self) -> str:
        return f"Rng(seed={self._seed}, name={self._name!r})"

    def fork(self, name: str) -> Rng:
        """Return an independent stream. Forking never consumes from this one."""
        return Rng(self._seed, f"{self._name}/{name}")

    def chance(self, p: float) -> bool:
        """True with probability ``p``. Always consumes exactly one draw."""
        return self.random() < p

    def randint(self, lo: int, hi: int) -> int:
        """Uniform integer in ``[lo, hi]``. Always consumes exactly one draw."""
        x = self.random()
        if hi <= lo:
            return lo
        return lo + int(x * (hi - lo + 1))

    def choice(self, items: Sequence[T]) -> T:
        """Uniform pick from a non-empty sequence."""
        return items[int(self.random() * len(items))]

    def shuffle(self, items: MutableSequence[T]) -> None:
        """Fisher-Yates shuffle in place."""
        for i in range(len(items) - 1, 0, -1):
            j = int(self.random() * (i + 1))
            items[i], items[j] = items[j], items[i]

    def sample(self, items: Sequence[T], k: int) -> list[T]:
        """``k`` distinct items, in random order."""
        pool = list(items)
        k = max(0, min(k, len(pool)))
        for i in range(k):
            j = i + int(self.random() * (len(pool) - i))
            pool[i], pool[j] = pool[j], pool[i]
        return pool[:k]
