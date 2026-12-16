"""Optional QC diagnostic: do reactivity distributions differ by batch? (SPEC 5.2)

Different chemical probing reagents interrogate RNA in different ways and
produce reactivity profiles on visibly different scales and shapes:

* **1M7** and other SHAPE acylators (NAI, NMIA) report 2'-OH flexibility at
  every nucleotide, but differ in half-life and in how hard they hit
  stacked-but-unpaired positions.
* **DMS** methylates only the Watson-Crick faces of **A** and **C**. A DMS
  profile is therefore structurally zero-ish at G and U, and its usable
  dynamic range lives on half the nucleotides.
* Even one reagent across two days, two operators or two sequencing runs can
  shift the mutation-rate background that reactivity is computed from.

That matters for machine learning. If reagent identity happens to correlate
with the label -- say the DMS samples are mostly the well-studied, heavily
paired RNAs and the 1M7 samples are mostly the riboswitches -- then a model
trained on pooled data can score well by learning *which reagent was used*
rather than any structural biology. The scores look fine; the model does not
generalize to a new reagent. This diagnostic exists to catch that confound
**before** training, not to explain a disappointing test score afterwards.

:func:`check_batch_effects` compares the per-nucleotide reactivity
distribution of each batch against every other with a two-sample
Kolmogorov-Smirnov test, corrects the pairwise p-values for multiplicity, and
returns a :class:`BatchEffectReport` whose ``format()`` renders a
warning-style verdict in the same style as
:class:`probemap.featurize.MissingValueReport`.

Scope
-----
Per SPEC 5.2 this is an **optional, standalone** helper. It is deliberately
not imported by :func:`probemap.featurize.featurize`, by ``train``, or by any
other required code path -- nothing here runs unless a user calls it. It has
no side effects on the table it is handed.

Dependencies
------------
``scipy.stats.ks_2samp`` is used when SciPy is importable, but SciPy is *not*
a declared dependency of probemap, so the module falls back to an equivalent
KS statistic computed from sorted ECDFs with NumPy plus the asymptotic
Kolmogorov p-value. The report records which path ran in ``ks_backend``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from .errors import MissingInputError, ProbemapError

#: Columns that are part of the standard table rather than batch metadata.
#: Used only to make the "which column did you mean?" error message useful.
_STANDARD_COLUMNS = ("rna_id", "position", "nucleotide", "reactivity", "std_err")

#: Multiple-comparison corrections offered for the pairwise KS p-values.
CORRECTION_METHODS = ("holm", "bh", "none")

#: Backends for the two-sample KS test.
KS_BACKENDS = ("auto", "scipy", "numpy")

#: Pragmatic grading of the KS statistic D (the largest gap between two
#: ECDFs, so it is already a scale-free effect size in [0, 1]). These are
#: rules of thumb for reading a QC report, not published cut-offs.
EFFECT_THRESHOLDS = {"weak": 0.10, "moderate": 0.20, "strong": 0.33}

#: Below this many usable values a group is summarized but not tested.
DEFAULT_MIN_GROUP_SIZE = 20

#: KS D below this is reported as negligible even when p is tiny. With tens of
#: thousands of nucleotides, p-values are significant for differences far too
#: small to confound a model.
DEFAULT_MIN_EFFECT = EFFECT_THRESHOLDS["weak"]


# --------------------------------------------------------------------------
# Two-sample Kolmogorov-Smirnov test
# --------------------------------------------------------------------------

def _kolmogorov_sf(lam: float) -> float:
    """Survival function of the Kolmogorov distribution.

    ``Q(lam) = 2 * sum_{j>=1} (-1)^(j-1) * exp(-2 * j^2 * lam^2)``, evaluated
    with the convergence test from Press et al., *Numerical Recipes* 14.3.
    The alternating series converges slowly for small ``lam``; as there
    ``Q -> 1``, failure to converge returns ``1.0``.

    Parameters
    ----------
    lam:
        The scaled KS statistic.

    Returns
    -------
    float
        Asymptotic two-sided p-value in ``[0, 1]``.
    """
    if not np.isfinite(lam) or lam <= 0:
        return 1.0
    a2 = -2.0 * lam * lam
    total = 0.0
    sign = 2.0
    previous = 0.0
    for j in range(1, 101):
        term = sign * np.exp(a2 * j * j)
        total += term
        if abs(term) <= 1e-3 * previous or abs(term) <= 1e-8 * abs(total):
            return float(min(1.0, max(0.0, total)))
        sign = -sign
        previous = abs(term)
    return 1.0


def ks_2samp_numpy(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sample KS statistic and asymptotic p-value, NumPy only.

    The statistic is the largest absolute gap between the two empirical CDFs,
    evaluated at every observed value::

        D = max_x | F_a(x) - F_b(x) |

    The p-value uses the asymptotic Kolmogorov distribution with the
    Stephens small-sample correction ``(sqrt(ne) + 0.12 + 0.11/sqrt(ne)) * D``.
    It agrees with :func:`scipy.stats.ks_2samp` to a few decimal places for
    samples of the size this diagnostic sees; SciPy's exact method, used for
    small samples, is slightly more accurate there.

    Parameters
    ----------
    a, b:
        One-dimensional arrays of finite values.

    Returns
    -------
    tuple of (float, float)
        ``(statistic, p_value)``.
    """
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    n_a, n_b = a.size, b.size
    if n_a == 0 or n_b == 0:
        return float("nan"), float("nan")

    pooled = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, pooled, side="right") / n_a
    cdf_b = np.searchsorted(b, pooled, side="right") / n_b
    statistic = float(np.max(np.abs(cdf_a - cdf_b)))

    effective_n = np.sqrt(n_a * n_b / (n_a + n_b))
    scaled = (effective_n + 0.12 + 0.11 / effective_n) * statistic
    return statistic, _kolmogorov_sf(scaled)


def _ks_2samp(
    a: np.ndarray,
    b: np.ndarray,
    backend: str,
) -> tuple[float, float, str]:
    """Run the KS test through SciPy when available, else through NumPy.

    Returns ``(statistic, p_value, backend_used)``.
    """
    if backend in ("auto", "scipy"):
        try:
            from scipy.stats import ks_2samp  # noqa: PLC0415 (optional dependency)
        except ImportError:
            if backend == "scipy":
                raise ProbemapError(
                    "backend='scipy' was requested but SciPy is not installed. "
                    "SciPy is an optional dependency of probemap: install it "
                    "(`pip install scipy`) or use backend='numpy', which "
                    "computes the same KS statistic from sorted ECDFs and an "
                    "asymptotic p-value."
                ) from None
        else:
            result = ks_2samp(a, b)
            return float(result.statistic), float(result.pvalue), "scipy"

    statistic, p_value = ks_2samp_numpy(a, b)
    return statistic, p_value, "numpy"


# --------------------------------------------------------------------------
# Multiple-comparison correction
# --------------------------------------------------------------------------

def adjust_pvalues(pvalues: list[float], method: str = "holm") -> list[float]:
    """Correct a family of p-values for multiple comparisons.

    Parameters
    ----------
    pvalues:
        Raw p-values, in any order. The returned list keeps that order.
    method:
        ``'holm'``
            Holm-Bonferroni step-down. Controls the family-wise error rate:
            the probability of raising *even one* false batch-effect alarm.
        ``'bh'``
            Benjamini-Hochberg step-up. Controls the false discovery rate,
            which is the more sensible target when many groups make many
            pairs.
        ``'none'``
            Returned unchanged.

    Returns
    -------
    list of float
        Adjusted p-values, each clipped to ``[0, 1]`` and made monotone in
        the raw p-value, as both procedures require.
    """
    if method not in CORRECTION_METHODS:
        raise ProbemapError(
            f"Unknown multiple-comparison correction {method!r}. "
            f"Available: {sorted(CORRECTION_METHODS)}."
        )

    values = np.asarray(pvalues, dtype=float)
    n_tests = values.size
    if n_tests == 0 or method == "none":
        return [float(v) for v in values]

    adjusted = np.empty(n_tests, dtype=float)
    if method == "holm":
        order = np.argsort(values, kind="stable")
        weights = n_tests - np.arange(n_tests)
        stepped = np.maximum.accumulate(weights * values[order])
        adjusted[order] = stepped
    else:  # "bh"
        order = np.argsort(values, kind="stable")[::-1]
        ranks = np.arange(n_tests, 0, -1)
        stepped = np.minimum.accumulate(n_tests / ranks * values[order])
        adjusted[order] = stepped

    return [float(v) for v in np.clip(adjusted, 0.0, 1.0)]


# --------------------------------------------------------------------------
# Result objects
# --------------------------------------------------------------------------

@dataclass
class GroupSummary:
    """Plain distributional summary of one batch.

    Attributes
    ----------
    group:
        The value of the grouping column, as a string.
    n_rows:
        Nucleotides assigned to this group.
    n_usable:
        Finite reactivity values, i.e. what the KS test actually saw.
    n_missing:
        Non-finite values (NaN or inf). These are **excluded** from the test
        rather than filled, and reported here instead.
    n_rnas:
        Distinct ``rna_id`` values in the group, when the table has them.
    mean, median, std, q1, q3, minimum, maximum:
        Summary statistics of the usable values; ``std`` is the sample
        standard deviation (``ddof=1``).
    tested:
        Whether the group had enough usable values to be tested.
    skip_reason:
        Why it was not tested, when it was not.
    """

    group: str
    n_rows: int = 0
    n_usable: int = 0
    n_missing: int = 0
    n_rnas: int = 0
    mean: float = float("nan")
    median: float = float("nan")
    std: float = float("nan")
    q1: float = float("nan")
    q3: float = float("nan")
    minimum: float = float("nan")
    maximum: float = float("nan")
    tested: bool = True
    skip_reason: str = ""

    @property
    def missing_fraction(self) -> float:
        """Share of this group's rows with no usable reactivity."""
        return self.n_missing / self.n_rows if self.n_rows else float("nan")


@dataclass
class PairwiseKSTest:
    """One two-sample KS comparison between two batches.

    Attributes
    ----------
    group_a, group_b:
        The two batches compared.
    n_a, n_b:
        Usable values in each.
    statistic:
        KS ``D``: the largest gap between the two ECDFs, in ``[0, 1]``. This
        doubles as the effect size and is the number to read first.
    p_value:
        Raw two-sided p-value.
    p_adjusted:
        p-value after the family-wise correction.
    flagged:
        ``p_adjusted < alpha`` **and** ``statistic >= min_effect``.
    """

    group_a: str
    group_b: str
    n_a: int
    n_b: int
    statistic: float
    p_value: float
    p_adjusted: float = float("nan")
    flagged: bool = False

    @property
    def magnitude(self) -> str:
        """Grade of ``statistic``: negligible / weak / moderate / strong."""
        return _grade(self.statistic)


@dataclass
class BatchEffectReport:
    """Verdict of :func:`check_batch_effects`.

    Attributes
    ----------
    by:
        Name of the grouping (batch metadata) column.
    value_column:
        Column whose distribution was compared, normally ``'reactivity'``.
    groups:
        One :class:`GroupSummary` per batch, including untested ones.
    tests:
        One :class:`PairwiseKSTest` per pair of testable batches.
    alpha:
        Significance level applied to the adjusted p-values.
    correction:
        Multiple-comparison correction used.
    min_effect:
        KS ``D`` below which a significant difference is called negligible.
    ks_backend:
        ``'scipy'`` or ``'numpy'`` -- which KS implementation ran.
    n_rows:
        Rows in the table handed in.
    n_ungrouped:
        Rows dropped because the grouping column was null there.
    shared_rnas:
        RNAs that appear in every tested batch. An empty set means batch is
        confounded with RNA identity.
    caveats:
        Plain-language warnings about how to read this report.
    """

    by: str
    value_column: str = "reactivity"
    groups: list[GroupSummary] = field(default_factory=list)
    tests: list[PairwiseKSTest] = field(default_factory=list)
    alpha: float = 0.05
    correction: str = "holm"
    min_effect: float = DEFAULT_MIN_EFFECT
    ks_backend: str = "numpy"
    n_rows: int = 0
    n_ungrouped: int = 0
    shared_rnas: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    # -- verdict ---------------------------------------------------------

    @property
    def flagged_tests(self) -> list[PairwiseKSTest]:
        """Pairs that are both significant and large enough to matter."""
        return [test for test in self.tests if test.flagged]

    @property
    def has_batch_effect(self) -> bool:
        """Whether any pair of batches was flagged. The headline answer."""
        return bool(self.flagged_tests)

    @property
    def max_statistic(self) -> float:
        """Largest KS ``D`` over all pairs tested."""
        if not self.tests:
            return float("nan")
        return max(test.statistic for test in self.tests)

    @property
    def worst_pair(self) -> PairwiseKSTest | None:
        """The pair with the largest KS ``D``, or ``None`` if nothing ran."""
        if not self.tests:
            return None
        return max(self.tests, key=lambda test: test.statistic)

    @property
    def verdict(self) -> str:
        """One of ``none``, ``negligible``, ``weak``, ``moderate``, ``strong``.

        ``'negligible'`` means the batches differ significantly but by too
        little to confound a model -- the usual outcome of running a KS test
        on tens of thousands of nucleotides.
        """
        flagged = self.flagged_tests
        if flagged:
            return _grade(max(test.statistic for test in flagged))
        if any(test.p_adjusted < self.alpha for test in self.tests):
            return "negligible"
        return "none"

    def verdict_line(self) -> str:
        """The verdict as one readable sentence."""
        if self.verdict == "none":
            return (
                f"VERDICT: no evidence of a batch effect across {self.by!r} "
                f"({len(self.tests)} pair(s) tested, none significant at "
                f"alpha={self.alpha:g})."
            )
        worst = self.worst_pair
        if worst is None:  # defensive: a non-"none" verdict implies a test ran
            return f"VERDICT: no pair of {self.by!r} groups could be compared."
        if self.verdict == "negligible":
            return (
                f"VERDICT: NEGLIGIBLE -- {self.by!r} groups differ significantly "
                f"but by too little to matter (largest KS D={self.max_statistic:.3f}, "
                f"below the min_effect={self.min_effect:g} cut-off). Large n makes "
                "tiny differences significant."
            )
        n_flagged = len(self.flagged_tests)
        return (
            f"VERDICT: {self.verdict.upper()} evidence of a batch effect across "
            f"{self.by!r} -- {n_flagged} of {len(self.tests)} pair(s) flagged. "
            f"Largest: {worst.group_a!r} vs {worst.group_b!r}, "
            f"KS D={worst.statistic:.3f}, adjusted p={worst.p_adjusted:.3g}."
        )

    # -- tabular views ---------------------------------------------------

    def group_frame(self) -> pd.DataFrame:
        """Per-group summaries as a DataFrame, one row per batch."""
        return pd.DataFrame(
            [
                {
                    "group": g.group,
                    "n_rows": g.n_rows,
                    "n_usable": g.n_usable,
                    "n_missing": g.n_missing,
                    "missing_fraction": g.missing_fraction,
                    "n_rnas": g.n_rnas,
                    "mean": g.mean,
                    "median": g.median,
                    "std": g.std,
                    "q1": g.q1,
                    "q3": g.q3,
                    "min": g.minimum,
                    "max": g.maximum,
                    "tested": g.tested,
                }
                for g in self.groups
            ]
        )

    def test_frame(self) -> pd.DataFrame:
        """Pairwise KS results as a DataFrame, one row per pair."""
        return pd.DataFrame(
            [
                {
                    "group_a": t.group_a,
                    "group_b": t.group_b,
                    "n_a": t.n_a,
                    "n_b": t.n_b,
                    "ks_statistic": t.statistic,
                    "p_value": t.p_value,
                    "p_adjusted": t.p_adjusted,
                    "flagged": t.flagged,
                    "magnitude": t.magnitude,
                }
                for t in self.tests
            ]
        )

    # -- rendering -------------------------------------------------------

    def format(self, max_groups: int = 12, max_tests: int = 15) -> str:
        """Render the report as readable multi-line text.

        Parameters
        ----------
        max_groups:
            Most group rows to print before truncating.
        max_tests:
            Most pairwise rows to print before truncating. Flagged pairs and
            the largest effects are printed first, so truncation never hides
            the finding.
        """
        rule = "=" * 68
        lines = [rule, f"BATCH-EFFECT QC REPORT -- grouping by {self.by!r}", rule]
        lines.append(self.verdict_line())
        lines.append("")

        lines.append(
            f"{len(self.groups)} group(s) over {self.n_rows} nucleotide(s); "
            f"compared column {self.value_column!r}."
        )
        if self.n_ungrouped:
            lines.append(
                f"{self.n_ungrouped} row(s) had no {self.by!r} value and were "
                "left out."
            )

        lines += [
            "",
            "PER-GROUP DISTRIBUTION (non-finite values excluded, not filled):",
        ]
        header = (
            f"  {'group':<14}{'n':>8}{'usable':>9}{'missing':>9}"
            f"{'mean':>9}{'median':>9}{'std':>9}{'Q1':>9}{'Q3':>9}{'RNAs':>6}"
        )
        lines += [header, "  " + "-" * (len(header) - 2)]
        for summary in self.groups[:max_groups]:
            lines.append(
                f"  {_clip(summary.group, 13):<14}{summary.n_rows:>8}"
                f"{summary.n_usable:>9}{_percent(summary.missing_fraction):>9}"
                f"{_number(summary.mean):>9}{_number(summary.median):>9}"
                f"{_number(summary.std):>9}{_number(summary.q1):>9}"
                f"{_number(summary.q3):>9}{summary.n_rnas:>6}"
            )
        if len(self.groups) > max_groups:
            lines.append(f"  ... and {len(self.groups) - max_groups} more group(s)")

        untested = [g for g in self.groups if not g.tested]
        if untested:
            lines += ["", "NOT TESTED:"]
            lines += [f"  - {g.group}: {g.skip_reason}" for g in untested]

        correction_label = {
            "holm": "Holm-Bonferroni",
            "bh": "Benjamini-Hochberg",
            "none": "uncorrected",
        }[self.correction]
        lines += [
            "",
            f"PAIRWISE TWO-SAMPLE KS TESTS ({correction_label}, alpha="
            f"{self.alpha:g}, backend={self.ks_backend}):",
        ]
        if not self.tests:
            lines.append("  (no pair had two testable groups)")
        else:
            ordered = sorted(
                self.tests, key=lambda t: (not t.flagged, -t.statistic)
            )
            for test in ordered[:max_tests]:
                mark = "FLAG" if test.flagged else "ok  "
                lines.append(
                    f"  {mark} {_clip(test.group_a, 13):<14} vs "
                    f"{_clip(test.group_b, 13):<14} D={test.statistic:>6.3f}  "
                    f"p={test.p_value:>9.3g}  p_adj={test.p_adjusted:>9.3g}  "
                    f"({test.magnitude})"
                )
            if len(ordered) > max_tests:
                lines.append(f"  ... and {len(ordered) - max_tests} more pair(s)")
            lines.append(
                "  D is the largest gap between the two ECDFs: 0 = identical, "
                "1 = disjoint."
            )

        if self.caveats:
            lines += ["", "HOW TO READ THIS:"]
            lines += [f"  - {caveat}" for caveat in self.caveats]

        lines.append(rule)
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.format()


# --------------------------------------------------------------------------
# The diagnostic itself
# --------------------------------------------------------------------------

def check_batch_effects(
    table: pd.DataFrame,
    by: str = "reagent",
    value_column: str = "reactivity",
    alpha: float = 0.05,
    correction: str = "holm",
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    min_effect: float = DEFAULT_MIN_EFFECT,
    backend: str = "auto",
    warn: bool = True,
) -> BatchEffectReport:
    """Check whether reactivity distributions differ across batches (SPEC 5.2).

    An optional, standalone diagnostic. Nothing in probemap calls it: run it
    yourself on a pooled training table before you train, to find out whether
    reagent or batch identity is a confound a model could learn instead of
    the biology.

    Each batch's reactivity distribution is compared against every other
    batch's with a two-sample Kolmogorov-Smirnov test -- a non-parametric,
    whole-distribution comparison, which is what is wanted here since
    reagents differ in spread and shape, not only in mean. The pairwise
    p-values are then corrected for multiplicity, since ``k`` groups make
    ``k(k-1)/2`` comparisons.

    Parameters
    ----------
    table:
        A standard per-nucleotide table (:mod:`probemap.io`): ``rna_id``,
        ``position``, ``nucleotide``, ``reactivity``, ``std_err``, plus the
        optional metadata column named by ``by``. The table is not modified.
    by:
        Name of the batch metadata column, e.g. ``'reagent'`` holding
        ``1M7`` / ``NAI`` / ``DMS``. Any column works: ``'run_date'``,
        ``'operator'``, ``'lab'``.
    value_column:
        Column whose distribution is compared. Defaults to ``'reactivity'``.
        Pass ``'reactivity_norm'`` to ask the complementary question --
        whether normalization removed the effect.
    alpha:
        Significance level applied to the **adjusted** p-values.
    correction:
        ``'holm'`` (default, family-wise error rate), ``'bh'`` (false
        discovery rate) or ``'none'``. See :func:`adjust_pvalues`.
    min_group_size:
        Minimum usable values for a group to be tested. Smaller groups are
        summarized and reported as not tested.
    min_effect:
        A significant pair is flagged only when its KS ``D`` reaches this.
        Guards against the large-``n`` trap where a difference far too small
        to confound a model still has a p-value of 1e-20.
    backend:
        ``'auto'`` (SciPy if importable, else NumPy), ``'scipy'`` or
        ``'numpy'``.
    warn:
        Emit a ``UserWarning`` when a batch effect is flagged, matching the
        convention of :func:`probemap.featurize.featurize`.

    Returns
    -------
    BatchEffectReport
        Per-group summaries, pairwise tests, and a verdict. Print it
        (``print(report)``) for the warning-style text report.

    Raises
    ------
    MissingInputError
        ``by`` or ``value_column`` is not a column of ``table``.
    ProbemapError
        The table is empty, fewer than two groups are present, or fewer than
        two groups have enough usable values to test.

    Notes
    -----
    Non-finite reactivity is **excluded** from the tests, never filled: a
    fill value would pile probability mass at one point and distort exactly
    the distributions being compared. The missing fraction is reported per
    group instead, because differential dropout between batches is itself a
    batch effect -- and one the KS test cannot see.

    Examples
    --------
    >>> report = check_batch_effects(profiles, by="reagent")  # doctest: +SKIP
    >>> report.has_batch_effect                               # doctest: +SKIP
    True
    >>> print(report)                                         # doctest: +SKIP
    """
    if not isinstance(table, pd.DataFrame):
        raise ProbemapError(
            f"check_batch_effects() needs a pandas DataFrame, got "
            f"{type(table).__name__}."
        )
    if table.empty:
        raise ProbemapError(
            "The table is empty; there is nothing to check for batch effects."
        )
    if correction not in CORRECTION_METHODS:
        raise ProbemapError(
            f"Unknown multiple-comparison correction {correction!r}. "
            f"Available: {sorted(CORRECTION_METHODS)}."
        )
    if backend not in KS_BACKENDS:
        raise ProbemapError(
            f"Unknown KS backend {backend!r}. Available: {sorted(KS_BACKENDS)}."
        )
    if not 0.0 < alpha < 1.0:
        raise ProbemapError(f"alpha must be in (0, 1), got {alpha!r}.")

    if by not in table.columns:
        candidates = [c for c in table.columns if c not in _STANDARD_COLUMNS]
        hint = (
            f"Candidate metadata column(s) in this table: {candidates}."
            if candidates
            else "This table carries no metadata columns beyond the standard "
            "schema -- record the reagent per sample when you ingest it "
            "(SPEC 5.2), e.g. profiles['reagent'] = '1M7'."
        )
        raise MissingInputError(
            f"check_batch_effects(by={by!r}) needs a {by!r} column, which this "
            f"table does not have. {hint}"
        )
    if value_column not in table.columns:
        raise MissingInputError(
            f"check_batch_effects(value_column={value_column!r}) needs a "
            f"{value_column!r} column, which this table does not have. "
            f"Found: {list(table.columns)}."
        )

    n_rows = len(table)
    group_values = table[by]
    ungrouped_mask = group_values.isna()
    n_ungrouped = int(ungrouped_mask.sum())
    frame = table.loc[~ungrouped_mask, :]

    if frame.empty:
        raise ProbemapError(
            f"Every row has a null {by!r}, so no batches could be formed."
        )

    values = pd.to_numeric(frame[value_column], errors="coerce").to_numpy(dtype=float)
    keys = frame[by].astype(str)
    has_rna_id = "rna_id" in frame.columns
    rna_ids = frame["rna_id"].astype(str) if has_rna_id else None

    names = sorted(keys.unique())
    if len(names) < 2:
        raise ProbemapError(
            f"Column {by!r} has only {len(names)} distinct value "
            f"({names}), so there is nothing to compare. A batch-effect check "
            "needs at least 2 groups."
        )

    summaries: list[GroupSummary] = []
    usable: dict[str, np.ndarray] = {}
    rnas_per_group: dict[str, set[str]] = {}

    for name in names:
        mask = (keys == name).to_numpy()
        group_values_array = values[mask]
        finite = group_values_array[np.isfinite(group_values_array)]
        group_rnas = (
            set(rna_ids[mask].unique()) if rna_ids is not None else set()
        )
        rnas_per_group[name] = group_rnas

        summary = GroupSummary(
            group=name,
            n_rows=int(group_values_array.size),
            n_usable=int(finite.size),
            n_missing=int(group_values_array.size - finite.size),
            n_rnas=len(group_rnas),
        )
        if finite.size:
            q1, median, q3 = np.percentile(finite, [25, 50, 75])
            summary.mean = float(finite.mean())
            summary.median = float(median)
            summary.std = float(finite.std(ddof=1)) if finite.size > 1 else float("nan")
            summary.q1 = float(q1)
            summary.q3 = float(q3)
            summary.minimum = float(finite.min())
            summary.maximum = float(finite.max())
        if finite.size < min_group_size:
            summary.tested = False
            summary.skip_reason = (
                f"only {finite.size} usable value(s) of {summary.n_rows} row(s); "
                f"min_group_size={min_group_size}"
            )
        else:
            usable[name] = finite
        summaries.append(summary)

    if len(usable) < 2:
        detail = "; ".join(
            f"{s.group}: {s.skip_reason or f'{s.n_usable} usable'}"
            for s in summaries
        )
        raise ProbemapError(
            f"Fewer than 2 groups in {by!r} have at least {min_group_size} "
            f"usable {value_column!r} values, so no comparison is possible "
            f"({detail}). Lower min_group_size if these groups really are that "
            "small, but a KS test on a handful of nucleotides says little."
        )

    tests: list[PairwiseKSTest] = []
    backend_used = "numpy"
    for name_a, name_b in combinations(sorted(usable), 2):
        statistic, p_value, backend_used = _ks_2samp(
            usable[name_a], usable[name_b], backend
        )
        tests.append(
            PairwiseKSTest(
                group_a=name_a,
                group_b=name_b,
                n_a=int(usable[name_a].size),
                n_b=int(usable[name_b].size),
                statistic=statistic,
                p_value=p_value,
            )
        )

    for test, adjusted in zip(
        tests, adjust_pvalues([t.p_value for t in tests], method=correction)
    ):
        test.p_adjusted = adjusted
        test.flagged = bool(adjusted < alpha and test.statistic >= min_effect)

    tested_names = sorted(usable)
    shared = set.intersection(*(rnas_per_group[n] for n in tested_names)) if (
        rna_ids is not None
    ) else set()

    report = BatchEffectReport(
        by=by,
        value_column=value_column,
        groups=summaries,
        tests=tests,
        alpha=alpha,
        correction=correction,
        min_effect=min_effect,
        ks_backend=backend_used,
        n_rows=n_rows,
        n_ungrouped=n_ungrouped,
        shared_rnas=sorted(shared),
    )
    report.caveats = _build_caveats(report, rna_ids is not None)

    if warn and report.has_batch_effect:
        warnings.warn(
            f"check_batch_effects(): {report.verdict} batch effect across "
            f"{by!r} (largest KS D={report.max_statistic:.3f}). Pooling these "
            "batches for training risks a model that learns the batch. "
            "Inspect the report for the breakdown.",
            UserWarning,
            stacklevel=2,
        )
    return report


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _grade(statistic: float) -> str:
    """Grade a KS statistic as negligible / weak / moderate / strong."""
    if not np.isfinite(statistic):
        return "unknown"
    if statistic >= EFFECT_THRESHOLDS["strong"]:
        return "strong"
    if statistic >= EFFECT_THRESHOLDS["moderate"]:
        return "moderate"
    if statistic >= EFFECT_THRESHOLDS["weak"]:
        return "weak"
    return "negligible"


def _number(value: float) -> str:
    """Format a summary statistic for the text report."""
    return "    n/a" if not np.isfinite(value) else f"{value:.3f}"


def _percent(fraction: float) -> str:
    """Format a fraction as a percentage for the text report."""
    return "  n/a" if not np.isfinite(fraction) else f"{100.0 * fraction:.1f}%"


def _clip(text: str, width: int) -> str:
    """Truncate a group name so the table columns stay aligned."""
    return text if len(text) <= width else text[: width - 1] + "~"


def _build_caveats(report: BatchEffectReport, has_rna_id: bool) -> list[str]:
    """Plain-language notes on how to read this particular report."""
    caveats = [
        "KS p-values assume independent draws. Neighbouring nucleotides in one "
        "RNA are correlated, so the p-values are anti-conservative (too small). "
        "Read D, the effect size, as the primary evidence and the p-value as a "
        "secondary check.",
    ]

    total_usable = sum(summary.n_usable for summary in report.groups)
    if total_usable >= 5000:
        caveats.append(
            f"With {total_usable} usable values, almost any difference is "
            f"'significant'. That is why a pair is flagged only at "
            f"D >= {report.min_effect:g}."
        )

    nucleotide_sensitive = any(
        "dms" in summary.group.lower() for summary in report.groups
    )
    if nucleotide_sensitive:
        caveats.append(
            "A DMS group is present. DMS modifies only A and C, so part of any "
            "difference against a SHAPE reagent is base composition, not "
            "experimental batch. Re-run per nucleotide to separate the two, "
            "e.g. check_batch_effects(table[table.nucleotide == 'A'], "
            f"by={report.by!r})."
        )

    if has_rna_id and not report.shared_rnas:
        caveats.append(
            "No RNA appears in every tested group, so batch is confounded with "
            "RNA identity: a flagged difference may be a difference between "
            "RNAs rather than between batches. A shared RNA probed under both "
            "conditions would separate them."
        )

    missing = {
        summary.group: summary.missing_fraction
        for summary in report.groups
        if np.isfinite(summary.missing_fraction)
    }
    if missing and (max(missing.values()) - min(missing.values())) >= 0.10:
        worst = max(missing, key=lambda g: missing[g])
        best = min(missing, key=lambda g: missing[g])
        caveats.append(
            f"Missing-value rates differ sharply between groups "
            f"({worst}: {100 * missing[worst]:.1f}% vs {best}: "
            f"{100 * missing[best]:.1f}%). Differential dropout is itself a "
            "batch effect, and the KS test cannot see it because non-finite "
            "values are excluded."
        )

    if report.has_batch_effect:
        caveats.append(
            "If this batch variable also correlates with your label, a trained "
            "model can score well by learning the batch. Cross-tabulate label "
            f"against {report.by!r} before training; consider training within "
            "one batch, holding out a whole batch as the test set, or dropping "
            "the confounded samples."
        )
    return caveats
