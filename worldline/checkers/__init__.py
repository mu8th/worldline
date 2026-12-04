"""Checkers that judge a run by what its clients saw.

:mod:`~worldline.checkers.linearizability` decides whether a key-value history
can be explained by a single correct copy of the data.
"""

from .linearizability import LinearizabilityResult, check

__all__ = ["LinearizabilityResult", "check"]
