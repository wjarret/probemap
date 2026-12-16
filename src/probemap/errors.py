"""Exception types for probemap.

Kept in their own module so ``io``, ``features`` and ``featurize`` can all
raise the same types without importing each other.
"""

from __future__ import annotations


class ProbemapError(Exception):
    """Base class for every error raised deliberately by probemap."""


class ParseError(ProbemapError):
    """A raw input file did not match the format its parser expected."""


class MissingInputError(ProbemapError):
    """A requested feature module needs an input that was not supplied.

    SPEC 4.3 requires that asking for ``ringcorr`` without RING-MaP data
    produces a clear, specific message naming the missing input -- not a
    bare ``KeyError`` from somewhere deep in the feature code.
    """


class UnknownModuleError(ProbemapError):
    """A feature module name is not in the registry."""
