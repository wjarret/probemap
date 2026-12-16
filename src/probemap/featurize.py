"""``featurize()`` -- build a per-nucleotide feature table from raw profiles.

This is the single entry point described in SPEC 4:
``featurize(profiles, modules=[...])``. It runs each requested feature module
over the standard table, concatenates their columns, and -- importantly --
accounts for every missing value it fills.

Missing-value policy
--------------------
Missing values are filled with ``0.0`` and **reported back to the caller** in
a :class:`MissingValueReport`. This is an explicit placeholder, not a
considered imputation strategy, and the report says so loudly. Two hazards it
calls out:

* Reactivity ``0`` is not a neutral value. A low reactivity means "unreactive",
  which is evidence a nucleotide is **base-paired**. Filling missing reactivity
  with 0 therefore injects a fake "looks paired" signal at exactly the
  positions where the experiment told us nothing -- and in ShapeMapper2
  profiles those are concentrated in primer-binding regions at the RNA ends.
* ``ring_mean_partner_distance = 0`` is not a possible distance.

Library callers get a :class:`MissingValueReport` on the result and a
``UserWarning``; the CLI prints the report after it finishes writing output.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import pandas as pd

from . import features as feature_registry
from .features import FeatureContext

#: Columns carried through to the output for identification, not as features.
INDEX_COLUMNS = ["rna_id", "position", "nucleotide"]

DEFAULT_FILL_VALUE = 0.0


@dataclass
class MissingValueReport:
    """What ``featurize`` filled in, and where.

    Attributes
    ----------
    fill_value:
        The value written into every missing cell.
    n_rows:
        Number of nucleotides in the feature table.
    per_column:
        ``{column: number of filled cells}``, only for columns that had any.
    rows_affected:
        Number of nucleotides with at least one filled cell.
    unnormalizable_rnas:
        RNAs whose reactivity profile had no usable values, so no
        normalization factor could be computed.
    caveats:
        Plain-language warnings about what the filling may distort.
    """

    fill_value: float = DEFAULT_FILL_VALUE
    n_rows: int = 0
    per_column: dict[str, int] = field(default_factory=dict)
    rows_affected: int = 0
    unnormalizable_rnas: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    @property
    def total_filled(self) -> int:
        """Total number of individual cells that were filled."""
        return sum(self.per_column.values())

    @property
    def any_filled(self) -> bool:
        return self.total_filled > 0

    def format(self, max_columns: int = 12) -> str:
        """Render the report as readable multi-line text."""
        rule = "=" * 68
        lines = [rule, "MISSING-VALUE REPORT", rule]

        if not self.any_filled:
            lines.append("No missing values. Nothing was filled.")
        else:
            share = 100.0 * self.rows_affected / self.n_rows if self.n_rows else 0.0
            lines += [
                f"Filled {self.total_filled} missing cell(s) with "
                f"{self.fill_value!r}.",
                f"Affected {self.rows_affected} of {self.n_rows} nucleotides "
                f"({share:.1f}%).",
                "",
                "Per feature column:",
            ]
            ordered = sorted(self.per_column.items(), key=lambda kv: -kv[1])
            for column, count in ordered[:max_columns]:
                column_share = 100.0 * count / self.n_rows if self.n_rows else 0.0
                lines.append(f"  {column:<34} {count:>7}  ({column_share:.1f}%)")
            if len(ordered) > max_columns:
                lines.append(f"  ... and {len(ordered) - max_columns} more column(s)")

        if self.unnormalizable_rnas:
            lines += [
                "",
                "RNAs with no usable reactivity (left un-normalized): "
                + ", ".join(self.unnormalizable_rnas),
            ]

        if self.caveats:
            lines += ["", "WHAT THIS MAY DISTORT:"]
            lines += [f"  - {caveat}" for caveat in self.caveats]

        lines.append(rule)
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.format()


@dataclass
class FeatureTable:
    """The result of :func:`featurize`.

    Attributes
    ----------
    features:
        Numeric feature columns, one row per nucleotide.
    index:
        ``rna_id`` / ``position`` / ``nucleotide`` for those same rows.
    labels:
        Task labels, when they were supplied.
    report:
        The :class:`MissingValueReport`.
    modules:
        Which feature modules were run, in order.
    norm_factors:
        Per-RNA reactivity normalization factor, when ``reactivity`` ran.
    """

    features: pd.DataFrame
    index: pd.DataFrame
    report: MissingValueReport
    modules: list[str] = field(default_factory=list)
    labels: pd.Series | None = None
    norm_factors: dict[str, float] = field(default_factory=dict)

    def frame(self) -> pd.DataFrame:
        """Index columns, labels and features concatenated into one table."""
        parts = [self.index, self.features]
        if self.labels is not None:
            parts.insert(1, self.labels.to_frame())
        return pd.concat(parts, axis=1)

    def __len__(self) -> int:
        return len(self.features)


def featurize(
    profiles: pd.DataFrame,
    modules: list[str] | None = None,
    task: str | None = None,
    rings: pd.DataFrame | None = None,
    second_condition: pd.DataFrame | None = None,
    labels: pd.Series | None = None,
    options: dict[str, dict] | None = None,
    fill_value: float = DEFAULT_FILL_VALUE,
    warn: bool = True,
) -> FeatureTable:
    """Build a per-nucleotide feature table.

    Parameters
    ----------
    profiles:
        A standard per-nucleotide table from :mod:`probemap.io`.
    modules:
        Feature modules to run. Defaults to the default set for ``task``.
    task:
        ``'paired'`` (Task A) or ``'binding_site'`` (Task B); used only to pick
        the default module list when ``modules`` is not given.
    rings:
        RingMapper correlation table, required by the ``ringcorr`` module.
    second_condition:
        Second-condition profile, required by ``diffreact`` (Task B).
    labels:
        Optional per-nucleotide labels, carried through to the result.
    options:
        Per-module keyword overrides, e.g. ``{"seqcontext": {"window": 5}}``.
    fill_value:
        Value written into missing cells. Defaults to ``0.0``.
    warn:
        Emit a ``UserWarning`` when anything was filled.

    Returns
    -------
    FeatureTable
        Features, index columns, and the missing-value report.
    """
    if modules is None:
        if task is None:
            raise ValueError(
                "featurize() needs either an explicit `modules` list or a `task` "
                "to take the default module set from "
                f"({sorted(feature_registry.DEFAULT_MODULES)})."
            )
        modules = feature_registry.default_modules(task)

    missing_index_columns = [c for c in INDEX_COLUMNS if c not in profiles.columns]
    if missing_index_columns:
        raise ValueError(
            f"The profile table is missing required column(s) "
            f"{missing_index_columns}. Expected the standard schema "
            f"{INDEX_COLUMNS + ['reactivity', 'std_err']}; load it through "
            "probemap.io."
        )
    if profiles.empty:
        raise ValueError("The profile table is empty; there is nothing to featurize.")

    profiles = profiles.reset_index(drop=True)
    if labels is not None:
        labels = labels.reset_index(drop=True)
        if len(labels) != len(profiles):
            raise ValueError(
                f"Got {len(labels)} labels for {len(profiles)} nucleotides."
            )

    context = FeatureContext(
        rings=rings,
        second_condition=second_condition,
        options=options or {},
    )

    blocks: list[pd.DataFrame] = []
    norm_factors: dict[str, float] = {}
    for name in modules:
        module = feature_registry.get_module(name)
        block = module(profiles, context)
        if name == "reactivity":
            norm_factors = dict(block.attrs.get("norm_factors", {}))
        blocks.append(block)

    if not blocks:
        raise ValueError("No feature modules were requested.")

    features = pd.concat(blocks, axis=1)

    duplicate_columns = features.columns[features.columns.duplicated()].tolist()
    if duplicate_columns:
        raise ValueError(
            f"Feature modules produced duplicate column name(s): {duplicate_columns}."
        )

    report = _fill_missing(features, fill_value=fill_value)
    report.unnormalizable_rnas = sorted(
        rna for rna, factor in norm_factors.items() if not pd.notna(factor)
    )
    report.caveats = _build_caveats(report, fill_value)

    if warn and report.any_filled:
        warnings.warn(
            f"featurize() filled {report.total_filled} missing value(s) with "
            f"{fill_value!r} across {len(report.per_column)} column(s). "
            "Inspect result.report for the breakdown and caveats.",
            UserWarning,
            stacklevel=2,
        )

    return FeatureTable(
        features=features,
        index=profiles[INDEX_COLUMNS].copy(),
        report=report,
        modules=list(modules),
        labels=labels,
        norm_factors=norm_factors,
    )


def _fill_missing(features: pd.DataFrame, fill_value: float) -> MissingValueReport:
    """Fill NaNs in place and return an account of what was filled."""
    missing_mask = features.isna()
    per_column = {
        str(column): int(count)
        for column, count in missing_mask.sum().items()
        if count > 0
    }
    report = MissingValueReport(
        fill_value=fill_value,
        n_rows=len(features),
        per_column=per_column,
        rows_affected=int(missing_mask.any(axis=1).sum()),
    )
    if per_column:
        features.fillna(fill_value, inplace=True)
    return report


def _build_caveats(report: MissingValueReport, fill_value: float) -> list[str]:
    """Plain-language warnings about what this particular fill may distort."""
    if not report.any_filled or fill_value != 0.0:
        return []

    caveats = [
        "Filling with 0 is a placeholder, not an imputation strategy. It should "
        "be replaced before any result is reported as a finding.",
    ]
    if any(column.startswith("reactivity") for column in report.per_column):
        caveats.append(
            "reactivity_norm: 0 means 'unreactive', which is evidence of being "
            "BASE-PAIRED. Filling missing reactivity with 0 therefore plants a "
            "fake paired-looking signal at uninformative positions, which can "
            "flatter Task A scores. In ShapeMapper2 profiles these positions "
            "cluster in primer-binding regions at the RNA ends."
        )
    if "ring_mean_partner_distance" in report.per_column:
        caveats.append(
            "ring_mean_partner_distance: 0 is not a physically possible distance; "
            "it marks nucleotides with no correlated partners, which "
            "ring_degree=0 already records."
        )
    if "ring_max_z" in report.per_column:
        caveats.append(
            "ring_max_z: 0 is a defensible 'no correlation' encoding, but it is "
            "not distinguishable from a genuinely measured Z of 0."
        )
    return caveats
