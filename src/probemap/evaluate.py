"""``evaluate()`` -- grouped cross-validation with AUROC and AUPRC (SPEC 6.3).

Why the grouping is the whole point
-----------------------------------
Chemical-probing data is per nucleotide, but the *unit of independence* is the
RNA. Neighbouring nucleotides share a helix, a normalization factor, a probing
experiment and a reference structure. Split at random by nucleotide and a
model can memorize one RNA's structure from half its positions and be graded
on the other half -- the score then measures recall of RNAs it has already
seen, not prediction of new ones.

So every split here is grouped by ``rna_id``: an RNA is wholly in train or
wholly in test, never both. SPEC 6.3 requires it, and :func:`evaluate`
re-checks it per fold and raises if it is ever violated. The check is cheap
and the failure it guards against is silent, which is exactly the trade that
makes an assertion worth keeping in production code. The proof is also kept on
the result, in :attr:`FoldResult.test_groups` and
:attr:`EvaluationReport.leakage_checked`.

One consequence is a hard constraint on data: **a single-RNA dataset cannot be
cross-validated this way at all.** ``data/example/rnasep`` is one 325-nt RNA,
so it has exactly one group; use it for sanity checks and for ``ringcorr``,
and use the 22-RNA ``data/example/weeks_set`` for anything that reports a
score.

What ``evaluate`` accepts
-------------------------
The first argument is anything satisfying :class:`probemap.train.Predictor` --
``fit`` / ``predict_proba`` / ``clone_unfitted``. That covers:

* a :class:`~probemap.train.TrainedModel` from either backend,
* the :class:`~probemap.baseline.ReactivityThresholdBaseline`, which learns
  nothing and whose ``fit`` is a no-op, so it goes through the identical path
  rather than a parallel one (SPEC 6.4), and
* a future ``ensemble()`` result (SPEC 6.2), which is why the signature takes
  a predictor object rather than a backend name or an estimator class.

Cross-validation refits a *clone* per fold. Passing an already-fitted model is
fine and normal: its recipe is reused, its fitted state is not.

Measured-vs-filled reporting
----------------------------
``featurize`` fills missing values with ``0.0``, and for reactivity ``0`` is
not neutral -- it reads as "unreactive", i.e. evidence of being base-paired.
Any score computed over all nucleotides therefore includes positions where the
experiment said nothing and the pipeline inserted a paired-looking number.
``subsets=`` takes named row masks so the same run reports metrics over all
nucleotides *and* over only genuinely measured ones; :func:`measured_mask`
builds that mask from the source table before ``featurize`` touches it.

Parallelism (SPEC 8)
--------------------
``n_jobs`` parallelizes **cross-validation folds across threads**
(:class:`concurrent.futures.ThreadPoolExecutor`). Threads, not processes,
because: the feature table is shared read-only instead of pickled to every
worker; it behaves the same on Windows, macOS and Linux without a
``__main__`` guard, which matters because SPEC 8 explicitly wants these calls
to work in a Jupyter session on an HPC allocation, where process pools are
fragile; and the actual work -- scikit-learn's Cython/OpenMP fitting -- runs
with the GIL released, so threads do give real speedup.

The two knobs multiply: ``evaluate(n_jobs=5)`` over models built with
``train(n_jobs=8)`` can ask for 40 cores. Set ``train(n_jobs=...)`` to
``cores // evaluate_n_jobs``, or leave it ``None`` on a laptop.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from .errors import ProbemapError
from .featurize import FeatureTable

#: Default number of grouped folds. Five is a compromise: enough folds that
#: per-fold spread is informative, few enough that each test fold holds
#: several RNAs rather than one.
DEFAULT_N_SPLITS = 5

#: Column holding the grouping key. SPEC 6.3 fixes this to the RNA.
GROUP_COLUMN = "rna_id"


# --------------------------------------------------------------------------
# The measured / filled mask
# --------------------------------------------------------------------------

def measured_mask(
    profiles: pd.DataFrame,
    column: str = "reactivity",
) -> pd.Series:
    """Which nucleotides had a genuinely measured value, before any filling.

    This must be taken from the **source** table, not from the featurized one.
    ``featurize`` replaces NaN with ``0.0`` and its
    :class:`~probemap.featurize.MissingValueReport` records *how many* cells
    each column lost, not *which rows* -- so once featurization has run, a
    filled ``0.0`` and a measured ``0.0`` are indistinguishable.

    Parameters
    ----------
    profiles:
        The standard per-nucleotide table from :mod:`probemap.io`, exactly as
        it was handed to ``featurize``.
    column:
        Column to test for missingness. ``"reactivity"`` is the one that
        matters: a filled ``0`` there is read by any model as "unreactive",
        which is evidence of being base-paired.

    Returns
    -------
    pandas.Series
        Boolean, True where the value was measured. Index is reset to match
        the row order ``featurize`` produces.

    Examples
    --------
    ::

        profiles = probemap.read_shape_dot_pair(shape, dot)
        measured = measured_mask(profiles)          # BEFORE featurize
        table = probemap.featurize(profiles, modules=[...], labels=labels)
        report = evaluate(model, table, subsets={"measured": measured})
    """
    if column not in profiles.columns:
        raise ProbemapError(
            f"The profile table has no {column!r} column, so the "
            f"measured-vs-filled mask cannot be built from it. Columns: "
            f"{list(profiles.columns)}."
        )
    mask = profiles[column].notna()
    return mask.reset_index(drop=True).rename(f"{column}_measured")


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

@dataclass
class MetricSet:
    """AUROC and AUPRC over one set of rows, with the context to read them.

    Attributes
    ----------
    n:
        Rows scored.
    n_positive, n_negative:
        Class counts among those rows.
    prevalence:
        Positive rate. **This is the chance level for AUPRC** -- an AUPRC of
        0.60 is excellent at 10% prevalence and worthless at 60%, so it is
        carried alongside the metric rather than left to the reader.
    auroc, auprc:
        ``nan`` when undefined, with ``note`` saying why.
    """

    n: int = 0
    n_positive: int = 0
    n_negative: int = 0
    auroc: float = float("nan")
    auprc: float = float("nan")
    note: str = ""

    @property
    def prevalence(self) -> float:
        return self.n_positive / self.n if self.n else float("nan")

    @property
    def defined(self) -> bool:
        return not math.isnan(self.auroc)


def binary_metrics(y_true: np.ndarray, scores: np.ndarray) -> MetricSet:
    """AUROC and average precision for one set of rows.

    AUPRC is scikit-learn's ``average_precision_score``, the step-wise sum
    ``sum((R_n - R_{n-1}) * P_n)``, rather than a trapezoidal interpolation of
    the PR curve -- interpolating between PR points is optimistically biased
    because precision is not linear in recall between thresholds.

    Both metrics are rank-based, so any monotone transform of the scores gives
    the same answer. That is what lets the threshold baseline, which emits a
    squashed reactivity rather than a calibrated probability, be compared
    directly against a trained model.
    """
    from sklearn.metrics import (  # noqa: PLC0415
        average_precision_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    n_positive = int(y_true.sum())
    result = MetricSet(
        n=len(y_true),
        n_positive=n_positive,
        n_negative=len(y_true) - n_positive,
    )
    if result.n == 0:
        result.note = "no rows"
        return result
    if n_positive == 0 or n_positive == result.n:
        result.note = (
            f"only one class present ({n_positive}/{result.n} positive); "
            "AUROC and AUPRC are undefined"
        )
        return result
    if not np.all(np.isfinite(scores)):
        bad = int((~np.isfinite(scores)).sum())
        raise ProbemapError(
            f"{bad} of {len(scores)} predicted scores are NaN or infinite, so "
            "the metrics would be meaningless. This usually means the model "
            "saw a feature column it could not handle."
        )
    result.auroc = float(roc_auc_score(y_true, scores))
    result.auprc = float(average_precision_score(y_true, scores))
    return result


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------

@dataclass
class FoldResult:
    """One cross-validation fold.

    ``train_groups`` / ``test_groups`` are kept, not just counted, because
    they are the evidence that the split was grouped correctly -- a reader can
    confirm the two lists are disjoint without rerunning anything.
    """

    fold: int
    n_train: int
    n_test: int
    train_groups: list[str] = field(default_factory=list)
    test_groups: list[str] = field(default_factory=list)
    metrics: dict[str, MetricSet] = field(default_factory=dict)

    @property
    def overlap(self) -> list[str]:
        """RNAs present on both sides. Always empty, by construction."""
        return sorted(set(self.train_groups) & set(self.test_groups))

    def metric(self, subset: str = "all") -> MetricSet:
        return self.metrics[subset]


@dataclass
class EvaluationReport:
    """What :func:`evaluate` returns.

    Attributes
    ----------
    folds:
        Per-fold results, in split order.
    subsets:
        Metric slices computed, always starting with ``"all"``.
    oof:
        Out-of-fold predictions for every row: ``rna_id``, ``fold``, ``y_true``
        and ``score``. Every row is predicted exactly once, by a model that
        never saw its RNA.
    pooled:
        Metrics over all of ``oof`` at once, per subset.
    model_description, splitter, group_column, n_splits:
        Provenance for the numbers.
    leakage_checked:
        True once every fold has been verified to have disjoint train/test
        RNAs.
    """

    folds: list[FoldResult] = field(default_factory=list)
    subsets: list[str] = field(default_factory=lambda: ["all"])
    oof: pd.DataFrame | None = None
    pooled: dict[str, MetricSet] = field(default_factory=dict)
    model_description: str = ""
    splitter: str = ""
    group_column: str = GROUP_COLUMN
    n_splits: int = 0
    n_groups: int = 0
    leakage_checked: bool = False
    n_jobs: int = 1

    # -- summaries ---------------------------------------------------------

    def values(self, metric: str = "auroc", subset: str = "all") -> np.ndarray:
        """Per-fold values of one metric, with undefined folds dropped."""
        out = [
            getattr(fold.metrics[subset], metric)
            for fold in self.folds
            if subset in fold.metrics
        ]
        array = np.asarray(out, dtype=float)
        return array[np.isfinite(array)]

    def mean(self, metric: str = "auroc", subset: str = "all") -> float:
        values = self.values(metric, subset)
        return float(values.mean()) if values.size else float("nan")

    def std(self, metric: str = "auroc", subset: str = "all") -> float:
        """Sample standard deviation (ddof=1) across folds."""
        values = self.values(metric, subset)
        return float(values.std(ddof=1)) if values.size > 1 else float("nan")

    def spread(self, metric: str = "auroc", subset: str = "all") -> tuple:
        """``(min, max)`` across folds."""
        values = self.values(metric, subset)
        if not values.size:
            return (float("nan"), float("nan"))
        return (float(values.min()), float(values.max()))

    @property
    def auroc(self) -> float:
        """Mean AUROC over all nucleotides -- the headline number."""
        return self.mean("auroc", "all")

    @property
    def auprc(self) -> float:
        return self.mean("auprc", "all")

    def summary(self) -> pd.DataFrame:
        """One row per subset: mean, sd, min and max of both metrics."""
        rows = []
        for subset in self.subsets:
            rows.append(
                {
                    "subset": subset,
                    "n_pooled": self.pooled[subset].n if subset in self.pooled else 0,
                    "prevalence": (
                        self.pooled[subset].prevalence
                        if subset in self.pooled
                        else float("nan")
                    ),
                    "auroc_mean": self.mean("auroc", subset),
                    "auroc_sd": self.std("auroc", subset),
                    "auroc_min": self.spread("auroc", subset)[0],
                    "auroc_max": self.spread("auroc", subset)[1],
                    "auprc_mean": self.mean("auprc", subset),
                    "auprc_sd": self.std("auprc", subset),
                    "auprc_min": self.spread("auprc", subset)[0],
                    "auprc_max": self.spread("auprc", subset)[1],
                    "auroc_pooled": (
                        self.pooled[subset].auroc
                        if subset in self.pooled
                        else float("nan")
                    ),
                    "auprc_pooled": (
                        self.pooled[subset].auprc
                        if subset in self.pooled
                        else float("nan")
                    ),
                }
            )
        return pd.DataFrame(rows)

    def fold_table(self, subset: str = "all") -> pd.DataFrame:
        """Per-fold metrics as a DataFrame, for inspecting the spread."""
        rows = []
        for fold in self.folds:
            metric = fold.metrics.get(subset, MetricSet())
            rows.append(
                {
                    "fold": fold.fold,
                    "n_train": fold.n_train,
                    "n_test": metric.n,
                    "test_rnas": len(fold.test_groups),
                    "prevalence": metric.prevalence,
                    "auroc": metric.auroc,
                    "auprc": metric.auprc,
                    "note": metric.note,
                }
            )
        return pd.DataFrame(rows)

    # -- rendering ---------------------------------------------------------

    def format(self, max_groups: int = 6) -> str:
        """Render as readable multi-line text, in the style of the other reports."""
        rule = "=" * 72
        lines = [rule, "EVALUATION REPORT", rule]
        lines += [
            f"Model      : {self.model_description}",
            f"CV         : {self.splitter}, {self.n_splits} fold(s), "
            f"grouped by {self.group_column!r} over {self.n_groups} RNA(s)",
            f"Fold n_jobs: {self.n_jobs} (thread pool)",
            f"Leakage    : {'VERIFIED disjoint per fold' if self.leakage_checked else 'NOT CHECKED'}",
            "",
        ]

        for subset in self.subsets:
            pooled = self.pooled.get(subset, MetricSet())
            label = "all nucleotides" if subset == "all" else subset
            lines.append(f"[{label}]  n={pooled.n}  prevalence={pooled.prevalence:.4f}")
            for metric in ("auroc", "auprc"):
                mean = self.mean(metric, subset)
                sd = self.std(metric, subset)
                low, high = self.spread(metric, subset)
                chance = 0.5 if metric == "auroc" else pooled.prevalence
                lines.append(
                    f"  {metric.upper():<6} mean {mean:.4f}  sd {sd:.4f}  "
                    f"range [{low:.4f}, {high:.4f}]  "
                    f"pooled {getattr(pooled, metric):.4f}  (chance {chance:.4f})"
                )
            lines.append("")

        lines.append("Per fold (all nucleotides):")
        lines.append(
            f"  {'fold':>4} {'n_test':>7} {'RNAs':>5} {'prev':>6} "
            f"{'AUROC':>7} {'AUPRC':>7}  test RNAs"
        )
        for fold in self.folds:
            metric = fold.metrics.get("all", MetricSet())
            names = fold.test_groups[:max_groups]
            more = (
                f" (+{len(fold.test_groups) - max_groups})"
                if len(fold.test_groups) > max_groups
                else ""
            )
            lines.append(
                f"  {fold.fold:>4} {metric.n:>7} {len(fold.test_groups):>5} "
                f"{metric.prevalence:>6.3f} {metric.auroc:>7.4f} "
                f"{metric.auprc:>7.4f}  {', '.join(names)}{more}"
            )
            if metric.note:
                lines.append(f"       note: {metric.note}")

        lines += [
            "",
            "AUPRC is read against prevalence, not against 0.5.",
            "Pooled = one metric over all out-of-fold predictions at once; it "
            "weights",
            "  large RNAs more than the fold mean does, and mixes folds whose "
            "models are",
            "  calibrated differently. Report both.",
            rule,
        ]
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.format()


# --------------------------------------------------------------------------
# Plumbing
# --------------------------------------------------------------------------

def _resolve_data(
    data: pd.DataFrame | FeatureTable,
    labels: Any,
    groups: Any,
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Pull features, labels and group keys out of whatever was passed."""
    if isinstance(data, FeatureTable):
        frame = data.features
        if labels is None:
            labels = data.labels
            if labels is None:
                raise ProbemapError(
                    "This FeatureTable carries no labels, so there is nothing "
                    "to score against. Pass labels= to evaluate(), or "
                    "featurize(..., labels=...)."
                )
        if groups is None:
            if GROUP_COLUMN not in data.index.columns:
                raise ProbemapError(  # pragma: no cover - featurize guarantees it
                    f"The FeatureTable index has no {GROUP_COLUMN!r} column."
                )
            groups = data.index[GROUP_COLUMN]
    else:
        frame = data
        if labels is None:
            raise ProbemapError("evaluate() needs labels= when `data` is a DataFrame.")
        if groups is None:
            if GROUP_COLUMN in frame.columns:
                groups = frame[GROUP_COLUMN]
            else:
                raise ProbemapError(
                    "evaluate() needs groups= -- the RNA each nucleotide came "
                    "from. SPEC 6.3 requires cross-validation split by RNA, "
                    "and probemap will not fall back to an ungrouped split: a "
                    "random per-nucleotide split lets a model see half of an "
                    "RNA in training and be graded on the other half, which "
                    "inflates every score."
                )
        if GROUP_COLUMN in frame.columns:
            # `rna_id` names the RNA a nucleotide came from. It is an
            # identifier, never a feature, and a FeatureTable keeps it in
            # `.index` rather than `.features` for exactly that reason. The
            # DataFrame path has to match, or the column reaches the model:
            # a bare sklearn estimator then dies on `could not convert string
            # to float`, and -- worse, because it is silent -- a numeric RNA
            # id becomes a column encoding RNA identity, which is the leak
            # grouped cross-validation exists to prevent. Dropped whether or
            # not the group keys were taken from it; an explicit `groups=`
            # does not make the column a feature.
            frame = frame.drop(columns=[GROUP_COLUMN])

    frame = frame.reset_index(drop=True)
    y = np.asarray(
        labels.to_numpy() if isinstance(labels, pd.Series) else labels
    )
    if y.dtype == bool:
        y = y.astype(int)
    y = y.astype(int)
    group_series = pd.Series(
        np.asarray(groups.to_numpy() if isinstance(groups, pd.Series) else groups)
    ).reset_index(drop=True)

    if not (len(frame) == len(y) == len(group_series)):
        raise ProbemapError(
            f"features ({len(frame)}), labels ({len(y)}) and groups "
            f"({len(group_series)}) must all have the same length."
        )
    return frame, y, group_series


def _resolve_subsets(
    subsets: dict[str, Any] | None,
    n_rows: int,
) -> dict[str, np.ndarray]:
    """Normalize the named row masks, always including ``"all"`` first."""
    resolved: dict[str, np.ndarray] = {"all": np.ones(n_rows, dtype=bool)}
    for name, mask in (subsets or {}).items():
        if name == "all":
            raise ProbemapError("'all' is reserved; name the subset something else.")
        array = np.asarray(
            mask.to_numpy() if isinstance(mask, pd.Series) else mask
        )
        if array.dtype != bool:
            array = array.astype(bool)
        if array.shape != (n_rows,):
            raise ProbemapError(
                f"subset {name!r} has {array.shape} entries but the data has "
                f"{n_rows} rows. Masks must line up row for row -- build them "
                "from the source profile table, which featurize() keeps in "
                "the same order."
            )
        resolved[name] = array
    return resolved


def _make_splitter(
    cv: Any,
    n_splits: int,
    stratified: bool,
    shuffle: bool,
    random_state: int | None,
    n_groups: int,
) -> Any:
    """Build the grouped splitter, or validate a caller-supplied one."""
    if cv is not None:
        # `str` has a .split method, so a bare `hasattr(cv, "split")` would
        # wave `cv="five"` straight through to the grouping check below and
        # report the wrong problem.
        if isinstance(cv, str) or not all(
            callable(getattr(cv, attr, None)) for attr in ("split", "get_n_splits")
        ):
            raise ProbemapError(
                f"cv={cv!r} is not a scikit-learn splitter. Pass one with "
                "`.split(X, y, groups)` and `.get_n_splits()`, e.g. "
                "LeaveOneGroupOut(), or leave cv=None and set n_splits."
            )
        name = type(cv).__name__
        if "Group" not in name:
            raise ProbemapError(
                f"cv={name} does not group by RNA. SPEC 6.3 requires grouped "
                "cross-validation; use GroupKFold, StratifiedGroupKFold or "
                "LeaveOneGroupOut. If you really want an ungrouped split, you "
                "are measuring something else and probemap will not label it "
                "an AUROC for new RNAs."
            )
        return cv

    if n_groups < 2:
        raise ProbemapError(
            f"Grouped cross-validation needs at least 2 RNAs; this dataset has "
            f"{n_groups}. A single-RNA dataset (e.g. data/example/rnasep, one "
            "325-nt RNA) cannot be split by RNA at all -- there is no second "
            "group to hold out. Use a multi-RNA dataset such as "
            "data/example/weeks_set (22 RNAs) for any reported score."
        )
    if n_splits > n_groups:
        raise ProbemapError(
            f"n_splits={n_splits} exceeds the {n_groups} RNA(s) available. At "
            f"most {n_groups} grouped folds are possible "
            f"(n_splits={n_groups} is leave-one-RNA-out)."
        )

    from sklearn.model_selection import (  # noqa: PLC0415
        GroupKFold,
        StratifiedGroupKFold,
    )

    if stratified:
        return StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=shuffle,
            random_state=random_state if shuffle else None,
        )
    try:
        return GroupKFold(
            n_splits=n_splits,
            shuffle=shuffle,
            random_state=random_state if shuffle else None,
        )
    except TypeError:  # pragma: no cover - scikit-learn < 1.6
        return GroupKFold(n_splits=n_splits)


def _unfitted_copy(model: Any) -> Any:
    """A fresh, unfitted copy of ``model`` for one fold."""
    if hasattr(model, "clone_unfitted"):
        return model.clone_unfitted()
    if hasattr(model, "get_params"):
        from sklearn.base import clone  # noqa: PLC0415

        return clone(model)
    raise ProbemapError(
        f"{type(model).__name__} cannot be refit per fold: it has neither "
        "clone_unfitted() nor the scikit-learn get_params() interface. Give "
        "it a clone_unfitted() returning an unfitted copy, or call "
        "evaluate(..., refit=False) to score the model as already fitted "
        "(which is only honest if it was fitted on data disjoint from this)."
    )


def positive_scores(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Positive-class scores from any predictor, as a 1-D array.

    Handles the three shapes a predictor may return: a two-column
    ``predict_proba`` (the usual case -- the positive column is located via
    ``classes_`` rather than assumed to be the last one), a one-dimensional
    score, or a ``decision_function``.
    """
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if isinstance(proba, pd.DataFrame):
            proba = proba.to_numpy()
        proba = np.asarray(proba, dtype=float)
        if proba.ndim == 1:
            return proba
        if proba.shape[1] == 1:
            return proba[:, 0]
        classes = getattr(model, "classes_", None)
        if classes is not None:
            classes = np.asarray(classes)
            matches = np.flatnonzero(classes == 1)
            if matches.size == 1:
                return proba[:, int(matches[0])]
        return proba[:, -1]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float).ravel()
    raise ProbemapError(
        f"{type(model).__name__} has neither predict_proba nor "
        "decision_function, so it cannot be scored."
    )


def _check_no_leakage(
    fold: int,
    group_series: pd.Series,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[list[str], list[str]]:
    """Verify the fold is grouped correctly. Raise if it is not.

    This is the one invariant SPEC 6.3 calls non-negotiable, and a violation
    would not show up as an error -- only as a suspiciously good score. So it
    is checked on every fold at every call, not behind a debug flag.
    """
    train_groups = set(group_series.iloc[train_idx].unique().tolist())
    test_groups = set(group_series.iloc[test_idx].unique().tolist())
    overlap = sorted(train_groups & test_groups)
    if overlap:
        raise ProbemapError(
            f"Fold {fold}: {len(overlap)} RNA(s) appear in BOTH the training "
            f"and test sets: {overlap[:5]}. Cross-validation must be grouped "
            "by rna_id (SPEC 6.3) -- nucleotides from one RNA sharing a split "
            "leak structure across the train/test boundary and inflate every "
            "metric. This is a bug in the splitter, not a data problem."
        )
    shared = np.intersect1d(train_idx, test_idx)
    if shared.size:
        raise ProbemapError(
            f"Fold {fold}: {shared.size} row(s) are in both train and test."
        )
    return sorted(train_groups), sorted(test_groups)


# --------------------------------------------------------------------------
# evaluate()
# --------------------------------------------------------------------------

def evaluate(
    model_or_ensemble: Any,
    data: pd.DataFrame | FeatureTable,
    *,
    labels: Any = None,
    groups: Any = None,
    subsets: dict[str, Any] | None = None,
    n_splits: int = DEFAULT_N_SPLITS,
    cv: Any = None,
    stratified: bool = True,
    shuffle: bool = True,
    random_state: int | None = 0,
    n_jobs: int = 1,
    refit: bool = True,
    progress: Callable[[str], None] | None = None,
) -> EvaluationReport:
    """Cross-validate a predictor, grouped by RNA, reporting AUROC and AUPRC.

    Parameters
    ----------
    model_or_ensemble:
        Any :class:`probemap.train.Predictor`: a
        :class:`~probemap.train.TrainedModel`, a
        :class:`~probemap.baseline.ReactivityThresholdBaseline`, or an
        ``ensemble()`` result. Already-fitted models are fine -- only the
        recipe is reused and each fold refits a clone.
    data:
        A :class:`~probemap.featurize.FeatureTable` (which supplies labels and
        ``rna_id`` groups), or a feature ``DataFrame`` plus explicit
        ``labels=`` and ``groups=``.
    labels, groups:
        Overrides for the ``FeatureTable``'s own. ``groups`` must be the RNA
        identity per nucleotide; there is no ungrouped fallback.
    subsets:
        ``{name: boolean mask}``, evaluated alongside the full set. The
        intended use is ``{"measured": measured_mask(profiles)}`` so a run
        reports the score over all nucleotides and over only those whose
        reactivity was actually measured rather than filled with ``0.0``.
    n_splits:
        Grouped folds. ``n_splits == number of RNAs`` is leave-one-RNA-out.
    cv:
        A scikit-learn splitter to use instead, e.g. ``LeaveOneGroupOut()``.
        It must be a grouped splitter; an ungrouped one is refused.
    stratified:
        Use ``StratifiedGroupKFold`` (balances class rates across folds while
        keeping RNAs intact) rather than plain ``GroupKFold``.
    shuffle, random_state:
        Fold assignment control, so a reported number can be reproduced.
    n_jobs:
        Folds fitted concurrently, in **threads** (see the module docstring).
    refit:
        ``True`` cross-validates properly. ``False`` scores the model exactly
        as passed, without refitting, and is only meaningful when the model
        was fitted on data disjoint from ``data``.
    progress:
        Optional callback invoked with a short status string per fold.

    Returns
    -------
    EvaluationReport
        Per-fold and pooled metrics, plus out-of-fold predictions.

    Raises
    ------
    ProbemapError
        If grouping information is missing, if fewer than two RNAs are
        available, or -- the important one -- if any fold is found with an RNA
        on both sides of the split.
    """
    frame, y, group_series = _resolve_data(data, labels, groups)
    masks = _resolve_subsets(subsets, len(frame))
    n_groups = int(group_series.nunique())

    if len(set(y.tolist())) < 2:
        raise ProbemapError(
            "Every label is the same class, so AUROC and AUPRC are undefined."
        )

    splitter = _make_splitter(
        cv, n_splits, stratified, shuffle, random_state, n_groups
    )

    description = (
        model_or_ensemble.describe()
        if hasattr(model_or_ensemble, "describe")
        else type(model_or_ensemble).__name__
    )

    splits = list(splitter.split(frame, y, groups=group_series))
    checked = [
        _check_no_leakage(i, group_series, np.asarray(tr), np.asarray(te))
        for i, (tr, te) in enumerate(splits, start=1)
    ]

    def run_fold(args) -> tuple[FoldResult, np.ndarray, np.ndarray]:
        index, (train_idx, test_idx), (train_groups, test_groups) = args
        train_idx = np.asarray(train_idx)
        test_idx = np.asarray(test_idx)

        if refit:
            fold_model = _unfitted_copy(model_or_ensemble)
            fold_model.fit(frame.iloc[train_idx], y[train_idx])
        else:
            fold_model = model_or_ensemble

        scores = np.asarray(
            positive_scores(fold_model, frame.iloc[test_idx]), dtype=float
        )
        if scores.shape != test_idx.shape:
            raise ProbemapError(
                f"Fold {index}: the model returned {scores.shape} scores for "
                f"{test_idx.shape} test rows."
            )

        result = FoldResult(
            fold=index,
            n_train=len(train_idx),
            n_test=len(test_idx),
            train_groups=train_groups,
            test_groups=test_groups,
        )
        for name, mask in masks.items():
            keep = mask[test_idx]
            result.metrics[name] = binary_metrics(y[test_idx][keep], scores[keep])
        if progress is not None:
            progress(
                f"fold {index}/{len(splits)}: "
                f"AUROC={result.metrics['all'].auroc:.4f}"
            )
        return result, test_idx, scores

    work = list(zip(range(1, len(splits) + 1), splits, checked))
    if n_jobs and n_jobs > 1 and len(work) > 1:
        with ThreadPoolExecutor(max_workers=min(n_jobs, len(work))) as pool:
            outputs = list(pool.map(run_fold, work))
    else:
        outputs = [run_fold(item) for item in work]

    folds = [out[0] for out in outputs]

    oof_scores = np.full(len(frame), np.nan)
    oof_fold = np.full(len(frame), -1, dtype=int)
    for result, test_idx, scores in outputs:
        oof_scores[test_idx] = scores
        oof_fold[test_idx] = result.fold

    oof = pd.DataFrame(
        {
            GROUP_COLUMN: group_series.to_numpy(),
            "fold": oof_fold,
            "y_true": y,
            "score": oof_scores,
        }
    )
    predicted = oof_fold >= 0
    pooled: dict[str, MetricSet] = {}
    for name, mask in masks.items():
        keep = mask & predicted
        pooled[name] = binary_metrics(y[keep], oof_scores[keep])

    return EvaluationReport(
        folds=folds,
        subsets=list(masks),
        oof=oof,
        pooled=pooled,
        model_description=description,
        splitter=type(splitter).__name__,
        n_splits=len(splits),
        n_groups=n_groups,
        leakage_checked=True,
        n_jobs=int(n_jobs or 1),
    )


def compare(
    reports: dict[str, EvaluationReport],
    subset: str = "all",
) -> pd.DataFrame:
    """Side-by-side table of several :func:`evaluate` runs.

    SPEC 9.3 requires every reported model score to appear next to the
    threshold baseline on the same split, so the comparison is a first-class
    output rather than something a reader assembles by hand.
    """
    rows = []
    for name, report in reports.items():
        pooled = report.pooled.get(subset, MetricSet())
        rows.append(
            {
                "model": name,
                "subset": subset,
                "n": pooled.n,
                "prevalence": pooled.prevalence,
                "auroc_mean": report.mean("auroc", subset),
                "auroc_sd": report.std("auroc", subset),
                "auroc_min": report.spread("auroc", subset)[0],
                "auroc_max": report.spread("auroc", subset)[1],
                "auroc_pooled": pooled.auroc,
                "auprc_mean": report.mean("auprc", subset),
                "auprc_sd": report.std("auprc", subset),
                "auprc_pooled": pooled.auprc,
            }
        )
    return pd.DataFrame(rows)


def groups_overlap_table(report: EvaluationReport) -> pd.DataFrame:
    """Per-fold proof that no RNA sits on both sides of a split.

    Returns ``n_train_rnas``, ``n_test_rnas`` and ``n_overlapping`` -- the last
    column is the claim, and it is zero in every row of a valid report.
    """
    sequence: Sequence[FoldResult] = report.folds
    return pd.DataFrame(
        [
            {
                "fold": fold.fold,
                "n_train_rnas": len(fold.train_groups),
                "n_test_rnas": len(fold.test_groups),
                "n_overlapping": len(fold.overlap),
                "test_rnas": ", ".join(fold.test_groups),
            }
            for fold in sequence
        ]
    )


__all__ = [
    "DEFAULT_N_SPLITS",
    "GROUP_COLUMN",
    "EvaluationReport",
    "FoldResult",
    "MetricSet",
    "binary_metrics",
    "compare",
    "evaluate",
    "groups_overlap_table",
    "measured_mask",
    "positive_scores",
]
