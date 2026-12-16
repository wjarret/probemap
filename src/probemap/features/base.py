"""The feature-module contract.

SPEC 4 requires each feature module to be an independent, swappable unit that
a user can request in any subset. Every module therefore implements the same
tiny interface and knows nothing about the task (paired vs. binding-site) it
is ultimately used for -- task-specific choices live in the default module
*sets*, not in the modules themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class FeatureContext:
    """Inputs and options a module may draw on beyond the profile table.

    Attributes
    ----------
    rings:
        RingMapper correlation table, as returned by
        :func:`probemap.io.read_ringmapper_corrs`. Required by ``ringcorr``.
    second_condition:
        A second standard table for differential comparison. Required by
        ``diffreact`` (Task B; not implemented in this Task A milestone).
    options:
        Per-module keyword overrides, keyed by module name, e.g.
        ``{"seqcontext": {"window": 5}}``.
    """

    rings: pd.DataFrame | None = None
    second_condition: pd.DataFrame | None = None
    options: dict[str, dict[str, Any]] = field(default_factory=dict)

    def options_for(self, module_name: str) -> dict[str, Any]:
        return dict(self.options.get(module_name, {}))


class FeatureModule:
    """Base class for feature modules.

    Subclasses set :attr:`name` and implement :meth:`build`. ``build`` must
    return a DataFrame of numeric feature columns sharing ``table``'s index,
    with NaN left in place -- filling missing values is the caller's job
    (:mod:`probemap.featurize`), so that it can count and report them.
    """

    #: Registry key and column-name prefix.
    name: str = ""

    #: Human-readable one-liner used in CLI help and reports.
    description: str = ""

    def check_inputs(self, table: pd.DataFrame, context: FeatureContext) -> None:
        """Raise a clear error if a required input is absent. Optional override."""

    def build(self, table: pd.DataFrame, context: FeatureContext) -> pd.DataFrame:
        raise NotImplementedError

    def __call__(self, table: pd.DataFrame, context: FeatureContext) -> pd.DataFrame:
        self.check_inputs(table, context)
        features = self.build(table, context)
        if not features.index.equals(table.index):
            raise RuntimeError(
                f"Feature module {self.name!r} returned an index that does not match "
                "the input table; this is a bug in the module."
            )
        return features

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<FeatureModule {self.name!r}>"
