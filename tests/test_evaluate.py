"""Unit tests for ``evaluate()`` -- grouped cross-validation (SPEC 6.3).

Grouping by ``rna_id`` is the single correctness property this package rests
on, so most of this file is about it, and about proving the checks that enforce
it can actually fail.

**Leak-freedom is asserted from observed behaviour.** ``SpyPredictor`` records
the exact rows -- and therefore the exact RNAs -- of every ``fit`` and every
``predict`` it is handed. Reading the source and agreeing with it would pass
for a harness that had stopped grouping; watching what the model is shown does
not.

**``_check_no_leakage()`` is shown to fire, not merely to exist.**
``LeakingGroupSplitter`` wraps a genuine grouped splitter and corrupts one
chosen fold. The check must raise, must name the fold it found, must do so for
a corruption on *any* fold rather than only the first, and must do so *before*
the model is fitted -- all four are separate tests, because a check that ran
only on fold 1, or only after a 20-minute fit, would still pass a test that
merely asserted "it raises".

Note that the gate on a caller-supplied ``cv=`` is a class-name test
(``"Group" in type(cv).__name__``), which a determined caller can defeat.
That is exactly why the per-fold check exists downstream of it, and why these
tests exercise the check itself rather than stopping at the gate.

**The metrics are checked against re-derivations that do not import
scikit-learn.** ``helpers.rank_auc`` is the Mann-Whitney AUC written from the
definition; ``reference_average_precision`` below is the step-wise sum from the
definition. Comparing ``binary_metrics`` against ``roc_auc_score`` would only
prove it calls the function it calls.

**Why these tolerances.** The pinned numbers are means over 5 grouped folds of
11,070 nucleotides. ``METRIC_TOLERANCE = 0.015`` is well under the smallest
difference the suite has to be able to see (mixed 0.8482 vs reactivity-only
0.7773, a gap of 0.071) and far smaller than any plausible regression --
dropping the grouping, selecting the wrong columns or flipping the label
polarity each move these numbers by 0.05 or more.

It has to be that wide because the default splitter shuffles. Measured on this
dataset, ``StratifiedGroupKFold(5, shuffle=True, random_state=0)`` lays the 22
RNAs out differently under scikit-learn 1.7.2 and 1.10.0, and that alone moves
the means by up to 0.010 (seqcontext 0.7753 -> 0.7653, mixed 0.8482 -> 0.8388)
and the 5-fold standard deviations by up to 0.016 (seqcontext 0.0281 ->
0.0443). The model is identical; only which RNAs share a fold changed. Hence
``SD_TOLERANCE`` is looser still: a standard deviation over five folds is a
five-sample statistic about the partition as much as about the model.

A number produced with ``shuffle=True`` therefore pins scikit-learn's RNG as
much as this package. ``test_the_pinned_numbers_hold_exactly_on_a_fixed_split``
is the one that actually pins the model: it uses ``GroupKFold``, which does not
shuffle, and those values agree to six decimal places across the same two
dependency sets (to ~1e-3 for the fitted models, which is the estimator's own
solver drift). Prevalence is not a model output, so it is pinned exactly,
against a count re-derived from the raw dot-bracket file.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    LeaveOneGroupOut,
    ShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
)

import helpers
from probemap.errors import ProbemapError
from probemap.evaluate import (
    DEFAULT_N_SPLITS,
    GROUP_COLUMN,
    EvaluationReport,
    FoldResult,
    MetricSet,
    binary_metrics,
    compare,
    evaluate,
    groups_overlap_table,
    measured_mask,
    positive_scores,
)
from probemap.featurize import featurize
from probemap.labels import paired_labels_from_table
from probemap.train import train

#: See the module docstring for why this is 0.01.
METRIC_TOLERANCE = 0.015

#: Looser than METRIC_TOLERANCE on purpose: a standard deviation over five
#: folds moves with the partition, and the partition moves between
#: scikit-learn versions. Measured drift on this dataset is 0.016.
SD_TOLERANCE = 0.02

#: For the fixed, unshuffled split, where there is no partition drift to
#: absorb and the only remaining movement is the estimator's solver.
FIXED_SPLIT_TOLERANCE = 0.002

#: Measured on ``data/example/weeks_set``: 22 RNAs, 11,070 nt, prevalence
#: 0.5924, ``StratifiedGroupKFold(5, shuffle=True, random_state=0)``,
#: ``HistGradientBoostingClassifier`` at its defaults with ``random_state=0``.
PINNED = {
    "reactivity": {"auroc": 0.7773, "auroc_sd": 0.0244, "auprc": 0.8015},
    "seqcontext": {"auroc": 0.7753, "auroc_sd": 0.0281, "auprc": 0.8135},
    "mixed": {"auroc": 0.8482, "auroc_sd": 0.0305, "auprc": 0.8786},
}

#: AUPRC chance level on this dataset. Not 0.5.
PREVALENCE = 0.5924


# ---------------------------------------------------------------------------
# Reference metrics, re-derived from their definitions
# ---------------------------------------------------------------------------


def reference_average_precision(scores, labels) -> float:
    """``sum((R_n - R_{n-1}) * P_n)`` over distinct score thresholds.

    Transcribed from the definition of average precision rather than imported
    from scikit-learn, so that the agreement test has two independent sides.
    Ties are handled the way a precision-recall curve handles them: every row
    sharing a score crosses the threshold together.
    """
    pairs = sorted(zip(list(scores), list(labels)), key=lambda pair: -pair[0])
    positives = sum(label for _, label in pairs)
    if positives == 0:
        return float("nan")
    true_positive = false_positive = 0
    previous_recall = 0.0
    total = 0.0
    index = 0
    while index < len(pairs):
        stop = index
        while stop < len(pairs) and pairs[stop][0] == pairs[index][0]:
            true_positive += pairs[stop][1]
            false_positive += 1 - pairs[stop][1]
            stop += 1
        recall = true_positive / positives
        precision = true_positive / (true_positive + false_positive)
        total += (recall - previous_recall) * precision
        previous_recall = recall
        index = stop
    return total


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class SpyPredictor:
    """Scores one column, and records the exact rows of every call.

    The trace is a list of ``("fit"|"predict", frozenset_of_row_positions)``
    shared by every clone, so one run of ``evaluate`` leaves a complete record
    of what each fold's model was shown and what it was asked about.
    """

    def __init__(self, column: str = "reactivity_norm", trace: list | None = None):
        self.column = column
        self.trace = [] if trace is None else trace
        self.classes_ = np.array([0, 1])
        self.fit_rows: frozenset = frozenset()
        self.n_fit_calls = 0

    def fit(self, X, y=None):
        self.fit_rows = frozenset(int(row) for row in np.asarray(X.index))
        self.n_fit_calls += 1
        self.trace.append(("fit", self.fit_rows))
        return self

    def predict_proba(self, X):
        rows = frozenset(int(row) for row in np.asarray(X.index))
        self.trace.append(("predict", rows, self.fit_rows))
        values = pd.to_numeric(X[self.column], errors="coerce").to_numpy(float)
        values = np.nan_to_num(values, nan=0.0)
        positive = 1.0 / (1.0 + np.exp(values))
        return np.column_stack([1.0 - positive, positive])

    def clone_unfitted(self):
        return SpyPredictor(self.column, self.trace)


class RnaMemorizer:
    """Predicts an RNA's training paired-rate; 0.5 for an RNA it never saw.

    Worthless out-of-group by construction and strong within-group, which is
    what makes it a detector for a split that is not grouped: see
    ``test_a_per_rna_memorizer_scores_exactly_chance_under_grouped_cv``.
    """

    def __init__(self):
        self.classes_ = np.array([0, 1])
        self.memory: dict[int, float] = {}

    def fit(self, X, y):
        keys = np.asarray(X["rna_index"])
        self.memory = (
            pd.Series(np.asarray(y, dtype=float)).groupby(keys).mean().to_dict()
        )
        return self

    def predict_proba(self, X):
        positive = np.array(
            [float(self.memory.get(int(key), 0.5)) for key in X["rna_index"]]
        )
        return np.column_stack([1.0 - positive, positive])

    def clone_unfitted(self):
        return RnaMemorizer()


class ConstantScorer:
    def __init__(self, value=0.7):
        self.value = float(value)
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        positive = np.full(len(X), self.value)
        return np.column_stack([1.0 - positive, positive])

    def clone_unfitted(self):
        return ConstantScorer(self.value)


class ReversedClasses(ConstantScorer):
    """``classes_ = [1, 0]``, so the positive column is column 0."""

    def __init__(self, value=0.7):
        super().__init__(value)
        self.classes_ = np.array([1, 0])

    def predict_proba(self, X):
        positive = np.full(len(X), self.value)
        return np.column_stack([positive, 1.0 - positive])

    def clone_unfitted(self):
        return ReversedClasses(self.value)


class DecisionOnly:
    """No ``predict_proba`` at all, only ``decision_function``."""

    def fit(self, X, y=None):
        return self

    def decision_function(self, X):
        return -pd.to_numeric(X["reactivity_norm"], errors="coerce").to_numpy(float)

    def clone_unfitted(self):
        return DecisionOnly()


class Unscoreable:
    def fit(self, X, y=None):
        return self

    def clone_unfitted(self):
        return Unscoreable()


class Uncloneable:
    classes_ = np.array([0, 1])

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        positive = np.full(len(X), 0.5)
        return np.column_stack([1.0 - positive, positive])


class WrongLengthScorer(ConstantScorer):
    def predict_proba(self, X):
        positive = np.full(max(len(X) - 1, 1), self.value)
        return np.column_stack([1.0 - positive, positive])

    def clone_unfitted(self):
        return WrongLengthScorer(self.value)


class LeakingGroupSplitter:
    """A grouped splitter with one fold deliberately corrupted.

    The class name contains ``Group`` so it passes ``evaluate``'s gate on
    ``cv=``; the point is to get past that gate and reach the per-fold check.
    """

    def __init__(self, n_splits: int = 3, leak_on: int = 1, n_leaked: int = 4):
        self.inner = GroupKFold(n_splits=n_splits)
        self.leak_on = leak_on
        self.n_leaked = n_leaked

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.inner.get_n_splits(X, y, groups)

    def split(self, X, y=None, groups=None):
        for fold, (train_idx, test_idx) in enumerate(
            self.inner.split(X, y, groups), start=1
        ):
            if fold == self.leak_on:
                train_idx = np.concatenate([train_idx, test_idx[: self.n_leaked]])
            yield train_idx, test_idx


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sim_features(request):
    """The six simulated RNAs, featurized once. Small and fast."""
    table = request.getfixturevalue("sim_table")
    labels = paired_labels_from_table(table)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return featurize(
            table,
            modules=["reactivity", "seqcontext"],
            labels=labels,
            warn=False,
        )


@pytest.fixture(scope="module")
def weeks_features(request):
    """The real 22-RNA set, featurized once -- the numbers are pinned on it."""
    table = request.getfixturevalue("weeks_table")
    labels = paired_labels_from_table(table)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return featurize(
            table,
            modules=["reactivity", "seqcontext"],
            labels=labels,
            warn=False,
        )


@pytest.fixture(scope="module")
def weeks_reports(weeks_features):
    """Three models cross-validated on the real set, plus one parallel repeat.

    Module-scoped and built once: these four runs are the slowest thing in the
    file, and every pinned number below is read off them.
    """
    def recipe(modules):
        return train(
            weeks_features, task="paired", modules=modules, backend="sklearn",
            fit=False,
        )

    reports = {
        name: evaluate(recipe(modules), weeks_features, n_splits=5, random_state=0)
        for name, modules in (
            ("reactivity", ["reactivity"]),
            ("seqcontext", ["seqcontext"]),
            ("mixed", ["reactivity", "seqcontext"]),
        )
    }
    reports["mixed_threads"] = evaluate(
        recipe(["reactivity", "seqcontext"]),
        weeks_features,
        n_splits=5,
        random_state=0,
        n_jobs=3,
    )
    return reports


@pytest.fixture(scope="module")
def raw_prevalence(request) -> float:
    """Paired fraction re-derived from ``weeks_set.dot``, without probemap."""
    root = request.getfixturevalue("repo_root")
    path = root / "data" / "example" / "weeks_set" / "weeks_set.dot"
    records = helpers.read_dot_raw(path)
    flags = [
        flag
        for _, (_, structure) in records.items()
        for flag in helpers.paired_flags(structure)
    ]
    return sum(flags) / len(flags)


def leaky_dataset(n_per_rna: int = 120, seed: int = 0):
    """Six RNAs with different paired rates and pure-noise features.

    Nothing in the feature columns predicts the label; the *RNA identity*
    does. A grouped split therefore makes the dataset unlearnable, and an
    ungrouped one makes it easy -- which is the contrast the anti-leak tests
    turn into pass/fail.
    """
    rng = np.random.default_rng(seed)
    rates = {
        "rna_a": 0.08,
        "rna_b": 0.25,
        "rna_c": 0.45,
        "rna_d": 0.55,
        "rna_e": 0.78,
        "rna_f": 0.93,
    }
    features, labels, groups = [], [], []
    for name, rate in rates.items():
        drawn = (rng.random(n_per_rna) < rate).astype(int)
        labels.extend(drawn.tolist())
        groups.extend([name] * n_per_rna)
        features.extend(rng.normal(size=(n_per_rna, 2)).tolist())
    frame = pd.DataFrame(features, columns=["noise_a", "noise_b"])
    group_series = pd.Series(groups, name=GROUP_COLUMN)
    frame["rna_index"] = pd.factorize(group_series)[0]
    return frame, np.asarray(labels), group_series


# ---------------------------------------------------------------------------
# Grouped cross-validation: no RNA on both sides, observed from the model
# ---------------------------------------------------------------------------


def test_no_fold_ever_fits_and_predicts_the_same_row(sim_features):
    trace: list = []
    evaluate(SpyPredictor(trace=trace), sim_features, n_splits=3, random_state=0)

    predictions = [event for event in trace if event[0] == "predict"]
    assert len(predictions) == 3
    for _, predicted, fitted in predictions:
        assert fitted, "the fold model was never fitted"
        assert not (predicted & fitted)


def test_no_fold_ever_fits_and_predicts_the_same_rna(sim_features):
    """Disjoint rows would still leak if the split were per nucleotide."""
    rna_of_row = sim_features.index[GROUP_COLUMN].to_numpy()
    trace: list = []
    evaluate(SpyPredictor(trace=trace), sim_features, n_splits=3, random_state=0)

    checked = 0
    for event in trace:
        if event[0] != "predict":
            continue
        _, predicted, fitted = event
        predicted_rnas = {rna_of_row[row] for row in predicted}
        fitted_rnas = {rna_of_row[row] for row in fitted}
        assert not (predicted_rnas & fitted_rnas), (
            f"a fold model was fitted on {sorted(fitted_rnas)} and then asked "
            f"about {sorted(predicted_rnas)}"
        )
        checked += 1
    assert checked == 3


def test_every_row_is_predicted_exactly_once_by_a_model_that_never_saw_it(
    sim_features,
):
    trace: list = []
    report = evaluate(
        SpyPredictor(trace=trace), sim_features, n_splits=3, random_state=0
    )
    predicted = [event[1] for event in trace if event[0] == "predict"]

    union: set = set()
    for rows in predicted:
        assert not (union & rows)
        union |= rows
    assert union == set(range(len(sim_features)))
    assert report.oof["fold"].min() >= 1
    assert sorted(report.oof["fold"].unique()) == [1, 2, 3]
    assert report.oof["score"].notna().all()


def test_a_per_rna_memorizer_scores_exactly_chance_under_grouped_cv():
    """The anti-test: the same model is strong on an ungrouped split.

    ``RnaMemorizer`` learns each RNA's paired rate and nothing else. Under a
    grouped split every test RNA is new, so it can only emit 0.5 and must land
    exactly on chance. The second half of this test re-splits the same data
    per nucleotide and scores it with a Mann-Whitney AUC written from the
    definition -- if that did not come back well above chance, the first half
    would be vacuous.
    """
    frame, labels, groups = leaky_dataset()

    grouped = evaluate(
        RnaMemorizer(), frame, labels=labels, groups=groups, n_splits=3,
        random_state=0,
    )
    assert grouped.auroc == pytest.approx(0.5, abs=1e-12)
    assert grouped.pooled["all"].auroc == pytest.approx(0.5, abs=1e-12)

    scores = np.full(len(labels), np.nan)
    for train_idx, test_idx in KFold(5, shuffle=True, random_state=0).split(frame):
        fold = RnaMemorizer().fit(frame.iloc[train_idx], labels[train_idx])
        scores[test_idx] = fold.predict_proba(frame.iloc[test_idx])[:, 1]
    ungrouped = helpers.rank_auc(scores.tolist(), labels.tolist())
    assert ungrouped > 0.70, "the anti-test stopped being able to fail"


def test_the_report_keeps_the_evidence_that_the_split_was_grouped(sim_features):
    report = evaluate(SpyPredictor(), sim_features, n_splits=3, random_state=0)
    assert report.leakage_checked is True
    assert all(fold.overlap == [] for fold in report.folds)

    overlaps = groups_overlap_table(report)
    assert list(overlaps.columns) == [
        "fold",
        "n_train_rnas",
        "n_test_rnas",
        "n_overlapping",
        "test_rnas",
    ]
    assert int(overlaps["n_overlapping"].sum()) == 0
    assert (overlaps["n_train_rnas"] + overlaps["n_test_rnas"] == 6).all()


def test_the_test_groups_of_the_folds_partition_the_rnas(sim_features):
    report = evaluate(SpyPredictor(), sim_features, n_splits=3, random_state=0)
    seen = [rna for fold in report.folds for rna in fold.test_groups]
    assert sorted(seen) == sorted(sim_features.index[GROUP_COLUMN].unique())
    assert report.n_groups == 6
    assert report.group_column == "rna_id"


# ---------------------------------------------------------------------------
# _check_no_leakage() -- shown to fire
# ---------------------------------------------------------------------------


def test_a_leaked_rna_is_caught_and_the_fold_is_named(sim_features):
    with pytest.raises(ProbemapError) as excinfo:
        evaluate(
            SpyPredictor(), sim_features, cv=LeakingGroupSplitter(leak_on=1)
        )
    message = str(excinfo.value)
    assert "Fold 1" in message
    assert "BOTH the training and test sets" in message
    assert "SPEC 6.3" in message


@pytest.mark.parametrize("leak_on", [1, 2, 3])
def test_the_check_runs_on_every_fold_not_only_the_first(sim_features, leak_on):
    """Named on the RNA check specifically, not merely on the fold number.

    ``_check_no_leakage`` makes two claims per fold -- no shared RNA, and no
    shared row -- and both messages begin ``Fold n:``. Matching only on the
    fold number would therefore still pass if the RNA check were restricted to
    the first fold and the row check caught the corruption instead, which is a
    different (and weaker) guarantee than the one SPEC 6.3 asks for.
    """
    with pytest.raises(ProbemapError) as excinfo:
        evaluate(
            SpyPredictor(), sim_features, cv=LeakingGroupSplitter(leak_on=leak_on)
        )
    message = str(excinfo.value)
    assert f"Fold {leak_on}:" in message
    assert "appear in BOTH the training and test sets" in message


def test_the_check_runs_before_anything_is_fitted(sim_features):
    """A check that ran after the fits would still pass a "it raises" test."""
    spy = SpyPredictor()
    trace: list = []
    spy.trace = trace
    with pytest.raises(ProbemapError, match="BOTH"):
        evaluate(spy, sim_features, cv=LeakingGroupSplitter(leak_on=3))
    assert trace == []
    assert spy.n_fit_calls == 0


def test_the_check_is_not_behind_a_flag(sim_features):
    """There is deliberately no way to ask ``evaluate`` to skip it."""
    with pytest.raises(TypeError):
        evaluate(
            SpyPredictor(), sim_features, n_splits=3, check_leakage=False
        )
    with pytest.raises(ProbemapError, match="BOTH"):
        evaluate(SpyPredictor(), sim_features, cv=LeakingGroupSplitter(leak_on=2))


def test_a_clean_grouped_splitter_passes_the_same_check(sim_features):
    """The corrupting wrapper is the only difference between this and above."""
    report = evaluate(SpyPredictor(), sim_features, cv=GroupKFold(n_splits=3))
    assert report.leakage_checked
    assert report.splitter == "GroupKFold"
    assert int(groups_overlap_table(report)["n_overlapping"].sum()) == 0


# ---------------------------------------------------------------------------
# Ungrouped splitters are refused
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "splitter",
    [KFold(5), KFold(n_splits=3, shuffle=True, random_state=0), StratifiedKFold(3),
     ShuffleSplit(n_splits=2, random_state=0)],
    ids=["kfold5", "kfold3-shuffled", "stratified", "shufflesplit"],
)
def test_an_ungrouped_splitter_is_refused_not_silently_accepted(
    sim_features, splitter
):
    with pytest.raises(ProbemapError) as excinfo:
        evaluate(SpyPredictor(), sim_features, cv=splitter)
    message = str(excinfo.value)
    assert "does not group by RNA" in message
    assert "SPEC 6.3" in message
    assert "GroupKFold" in message


def test_the_refusal_happens_before_any_fitting(sim_features):
    spy = SpyPredictor()
    with pytest.raises(ProbemapError, match="does not group"):
        evaluate(spy, sim_features, cv=KFold(5))
    assert spy.n_fit_calls == 0


@pytest.mark.parametrize("cv", ["five", 5.0, object()], ids=["str", "float", "object"])
def test_something_that_is_not_a_splitter_is_reported_as_such(sim_features, cv):
    """``str`` has a ``.split``; a bare ``hasattr`` would misreport it."""
    with pytest.raises(ProbemapError, match="not a scikit-learn splitter"):
        evaluate(SpyPredictor(), sim_features, cv=cv)


@pytest.mark.parametrize(
    "splitter", [GroupKFold(3), StratifiedGroupKFold(n_splits=3), LeaveOneGroupOut()]
)
def test_grouped_splitters_are_accepted(sim_features, splitter):
    report = evaluate(SpyPredictor(), sim_features, cv=splitter)
    assert report.leakage_checked
    assert report.splitter == type(splitter).__name__


def test_leave_one_rna_out_holds_out_exactly_one_rna_per_fold(sim_features):
    report = evaluate(SpyPredictor(), sim_features, cv=LeaveOneGroupOut())
    assert report.n_splits == 6
    assert [len(fold.test_groups) for fold in report.folds] == [1] * 6
    assert [len(fold.train_groups) for fold in report.folds] == [5] * 6


def test_the_default_splitter_is_stratified_and_grouped(sim_features):
    report = evaluate(SpyPredictor(), sim_features, n_splits=3, random_state=0)
    assert report.splitter == "StratifiedGroupKFold"
    assert DEFAULT_N_SPLITS == 5


def test_stratification_can_be_turned_off_but_grouping_cannot(sim_features):
    report = evaluate(
        SpyPredictor(), sim_features, n_splits=3, stratified=False, random_state=0
    )
    assert report.splitter == "GroupKFold"
    assert report.leakage_checked


# ---------------------------------------------------------------------------
# Grouping information must exist
# ---------------------------------------------------------------------------


def test_a_dataframe_with_no_groups_is_refused_rather_than_split_at_random(
    sim_features,
):
    with pytest.raises(ProbemapError) as excinfo:
        evaluate(
            SpyPredictor(),
            sim_features.features,
            labels=sim_features.labels,
        )
    message = str(excinfo.value)
    assert "needs groups=" in message
    assert "will not fall back to an ungrouped split" in message


def test_a_dataframe_carrying_rna_id_supplies_its_own_groups(sim_features):
    frame = sim_features.features.copy()
    frame[GROUP_COLUMN] = sim_features.index[GROUP_COLUMN].to_numpy()
    report = evaluate(
        SpyPredictor(), frame, labels=sim_features.labels, n_splits=3,
        random_state=0,
    )
    assert report.n_groups == 6
    assert report.leakage_checked


def test_a_dataframe_without_labels_is_refused(sim_features):
    with pytest.raises(ProbemapError, match="needs labels="):
        evaluate(SpyPredictor(), sim_features.features)


def test_a_featuretable_without_labels_is_refused(sim_table):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unlabelled = featurize(sim_table, modules=["reactivity"], warn=False)
    with pytest.raises(ProbemapError, match="carries no labels"):
        evaluate(SpyPredictor(), unlabelled)


def test_a_single_rna_cannot_be_cross_validated_at_all(sim_features):
    """``data/example/rnasep`` is one RNA; the message says so."""
    only = (sim_features.index[GROUP_COLUMN] == "sim_D").to_numpy()
    with pytest.raises(ProbemapError, match="at least 2 RNAs") as excinfo:
        evaluate(
            SpyPredictor(),
            sim_features.features[only],
            labels=sim_features.labels[only],
            groups=sim_features.index[GROUP_COLUMN][only],
        )
    assert "rnasep" in str(excinfo.value)


def test_more_folds_than_rnas_is_refused_with_the_maximum(sim_features):
    with pytest.raises(ProbemapError, match="exceeds the 6 RNA") as excinfo:
        evaluate(SpyPredictor(), sim_features, n_splits=9)
    assert "leave-one-RNA-out" in str(excinfo.value)


def test_mismatched_lengths_are_refused(sim_features):
    with pytest.raises(ProbemapError, match="must all have the same length"):
        evaluate(
            SpyPredictor(),
            sim_features.features,
            labels=sim_features.labels.iloc[:-2],
            groups=sim_features.index[GROUP_COLUMN],
        )


def test_single_class_labels_are_refused(sim_features):
    with pytest.raises(ProbemapError, match="same class"):
        evaluate(
            SpyPredictor(),
            sim_features.features,
            labels=np.ones(len(sim_features), dtype=int),
            groups=sim_features.index[GROUP_COLUMN],
        )


# ---------------------------------------------------------------------------
# Metrics, against re-derivations that do not use scikit-learn
# ---------------------------------------------------------------------------


def test_auroc_matches_a_mann_whitney_auc_written_from_the_definition():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 300)
    scores = np.clip(0.5 + 0.3 * (2 * labels - 1) + rng.normal(0, 0.3, 300), 0, 1)
    metrics = binary_metrics(labels, scores)
    assert metrics.auroc == pytest.approx(
        helpers.rank_auc(scores.tolist(), labels.tolist()), abs=1e-12
    )


def test_auroc_handles_ties_the_way_the_rank_definition_does():
    labels = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.5, 0.5, 0.5, 0.9, 0.1, 0.5])
    metrics = binary_metrics(labels, scores)
    assert metrics.auroc == pytest.approx(
        helpers.rank_auc(scores.tolist(), labels.tolist()), abs=1e-12
    )


def test_auprc_matches_the_step_wise_sum_written_from_the_definition():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 400)
    scores = np.clip(0.5 + 0.25 * (2 * labels - 1) + rng.normal(0, 0.4, 400), 0, 1)
    metrics = binary_metrics(labels, scores)
    assert metrics.auprc == pytest.approx(
        reference_average_precision(scores, labels), abs=1e-12
    )


def test_perfect_and_inverted_rankings_sit_at_one_and_zero():
    labels = np.array([0, 0, 1, 1])
    assert binary_metrics(labels, np.array([0.1, 0.2, 0.8, 0.9])).auroc == 1.0
    assert binary_metrics(labels, np.array([0.9, 0.8, 0.2, 0.1])).auroc == 0.0


def test_a_constant_score_gives_chance_auroc_and_prevalence_auprc():
    labels = np.array([0, 1, 1, 1, 0, 1, 1, 0])
    metrics = binary_metrics(labels, np.full(8, 0.3))
    assert metrics.auroc == pytest.approx(0.5)
    assert metrics.auprc == pytest.approx(metrics.prevalence)


def test_the_metrics_are_rank_based_so_a_monotone_rescale_changes_nothing():
    """What lets a squashed threshold score be compared with a probability."""
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 2, 200)
    scores = rng.random(200)
    plain = binary_metrics(labels, scores)
    squashed = binary_metrics(labels, 1.0 / (1.0 + np.exp(-(scores - 0.5) / 0.1)))
    assert squashed.auroc == pytest.approx(plain.auroc, abs=1e-12)
    assert squashed.auprc == pytest.approx(plain.auprc, abs=1e-12)


def test_prevalence_is_the_positive_rate_and_counts_both_classes():
    labels = np.array([1, 1, 1, 0])
    metrics = binary_metrics(labels, np.array([0.9, 0.8, 0.7, 0.1]))
    assert metrics.n == 4
    assert metrics.n_positive == 3
    assert metrics.n_negative == 1
    assert metrics.prevalence == pytest.approx(0.75)
    assert metrics.defined is True


def test_one_class_leaves_the_metrics_undefined_and_says_why():
    metrics = binary_metrics(np.ones(5, dtype=int), np.linspace(0, 1, 5))
    assert np.isnan(metrics.auroc)
    assert np.isnan(metrics.auprc)
    assert metrics.defined is False
    assert "only one class present" in metrics.note


def test_no_rows_is_reported_rather_than_divided_by_zero():
    metrics = binary_metrics(np.array([], dtype=int), np.array([]))
    assert metrics.note == "no rows"
    assert np.isnan(metrics.prevalence)


def test_non_finite_scores_are_refused_rather_than_scored():
    with pytest.raises(ProbemapError, match="NaN or infinite"):
        binary_metrics(np.array([0, 1, 0]), np.array([0.1, np.nan, 0.3]))
    with pytest.raises(ProbemapError, match="1 of 3"):
        binary_metrics(np.array([0, 1, 0]), np.array([0.1, np.inf, 0.3]))


# ---------------------------------------------------------------------------
# AUPRC is read against prevalence, not against 0.5
# ---------------------------------------------------------------------------


def test_the_real_prevalence_is_the_one_re_derived_from_the_dot_file(
    weeks_reports, raw_prevalence
):
    pooled = weeks_reports["mixed"].pooled["all"]
    assert raw_prevalence == pytest.approx(PREVALENCE, abs=5e-5)
    assert pooled.prevalence == pytest.approx(raw_prevalence, abs=1e-12)
    assert pooled.n == 11070
    assert pooled.n_positive == 6558


def test_the_chance_level_for_auprc_is_reported_and_is_not_one_half(
    weeks_reports, raw_prevalence
):
    rendered = weeks_reports["mixed"].format()
    assert f"prevalence={raw_prevalence:.4f}" in rendered
    assert f"(chance {raw_prevalence:.4f})" in rendered
    assert "(chance 0.5000)" in rendered
    assert "AUPRC is read against prevalence, not against 0.5." in rendered
    assert "(chance 0.5924)" in rendered


def test_the_summary_table_carries_prevalence_next_to_auprc(weeks_reports):
    summary = weeks_reports["mixed"].summary()
    assert summary.loc[0, "subset"] == "all"
    assert summary.loc[0, "prevalence"] == pytest.approx(PREVALENCE, abs=5e-5)
    assert set(["prevalence", "auprc_mean", "auprc_pooled"]) <= set(summary.columns)


def test_a_model_is_only_credited_for_auprc_above_prevalence(weeks_reports):
    pooled = weeks_reports["mixed"].pooled["all"]
    assert pooled.auprc > pooled.prevalence
    assert weeks_reports["mixed"].auprc > PREVALENCE


# ---------------------------------------------------------------------------
# The pinned numbers (SPEC 6.3, measured on data/example/weeks_set)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["reactivity", "seqcontext", "mixed"])
def test_the_measured_auroc_still_holds(weeks_reports, name):
    report = weeks_reports[name]
    assert report.auroc == pytest.approx(
        PINNED[name]["auroc"], abs=METRIC_TOLERANCE
    )
    assert report.std("auroc") == pytest.approx(
        PINNED[name]["auroc_sd"], abs=SD_TOLERANCE
    )


@pytest.mark.parametrize("name", ["reactivity", "seqcontext", "mixed"])
def test_the_measured_auprc_still_holds(weeks_reports, name):
    assert weeks_reports[name].auprc == pytest.approx(
        PINNED[name]["auprc"], abs=METRIC_TOLERANCE
    )


def test_mixed_training_beats_either_module_alone(weeks_reports):
    """SPEC 6.1's claim about this dataset, and the gap it rests on."""
    mixed = weeks_reports["mixed"].auroc
    assert mixed - weeks_reports["reactivity"].auroc > 0.05
    assert mixed - weeks_reports["seqcontext"].auroc > 0.05


def test_every_fold_of_the_pinned_run_is_defined_and_grouped(weeks_reports):
    report = weeks_reports["mixed"]
    assert report.n_splits == 5
    assert report.n_groups == 22
    assert report.values("auroc").size == 5
    assert int(groups_overlap_table(report)["n_overlapping"].sum()) == 0
    assert sum(len(fold.test_groups) for fold in report.folds) == 22


def test_the_pooled_metric_is_reported_alongside_the_fold_mean(weeks_reports):
    """They differ -- pooling weights large RNAs more -- so both are kept."""
    report = weeks_reports["mixed"]
    assert report.pooled["all"].auroc == pytest.approx(0.8408, abs=METRIC_TOLERANCE)
    assert report.pooled["all"].auroc != report.auroc


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def small_recipe(table):
    """An unfitted model small enough that a run can be repeated cheaply.

    Determinism is a property of the harness -- the splitter, the per-fold
    clone and the thread pool -- not of how many boosting iterations run, so
    these repeats use a deliberately tiny estimator. The full-size numbers are
    pinned above on the real dataset.
    """
    return train(
        table,
        modules=["reactivity", "seqcontext"],
        backend="sklearn",
        fit=False,
        estimator_params={"max_iter": 20},
    )


def test_two_identical_runs_are_bit_identical(sim_features):
    recipe = small_recipe(sim_features)
    first = evaluate(recipe, sim_features, n_splits=3, random_state=0)
    second = evaluate(recipe, sim_features, n_splits=3, random_state=0)
    assert np.array_equal(
        first.oof["score"].to_numpy(), second.oof["score"].to_numpy()
    )
    assert first.auroc == second.auroc
    assert first.auprc == second.auprc


@pytest.mark.parametrize("n_jobs", [2, 4])
def test_fold_parallelism_does_not_change_a_single_number(sim_features, n_jobs):
    recipe = small_recipe(sim_features)
    serial = evaluate(recipe, sim_features, n_splits=3, random_state=0)
    parallel = evaluate(
        recipe, sim_features, n_splits=3, random_state=0, n_jobs=n_jobs
    )
    assert np.array_equal(
        serial.oof["score"].to_numpy(), parallel.oof["score"].to_numpy()
    )
    assert [fold.fold for fold in parallel.folds] == [1, 2, 3]
    assert parallel.n_jobs == n_jobs


def test_the_real_run_is_bit_identical_across_n_jobs(weeks_reports):
    """The claim as it was measured: the 22-RNA set, five folds, threads."""
    serial = weeks_reports["mixed"]
    threaded = weeks_reports["mixed_threads"]
    assert np.array_equal(
        serial.oof["score"].to_numpy(), threaded.oof["score"].to_numpy()
    )
    assert serial.auroc == threaded.auroc
    assert serial.auprc == threaded.auprc
    assert [f.test_groups for f in serial.folds] == [
        f.test_groups for f in threaded.folds
    ]


def test_a_different_seed_reaches_different_folds(weeks_features):
    """Otherwise ``random_state`` would be decoration, not control.

    On the real 22-RNA set, not the six simulated ones. With six groups in
    three folds there are few partitions to choose between and
    ``StratifiedGroupKFold`` shuffles only within its own ordering, so every
    seed lands on the same layout under scikit-learn 1.10 -- the test would
    fail while measuring the splitter's degrees of freedom rather than
    whether the seed is wired up. Twenty-two groups in five folds give ten
    distinct partitions over ten seeds on both 1.7.2 and 1.10.0.
    """
    one = evaluate(SpyPredictor(), weeks_features, n_splits=5, random_state=0)
    two = evaluate(SpyPredictor(), weeks_features, n_splits=5, random_state=7)
    assert [fold.test_groups for fold in one.folds] != [
        fold.test_groups for fold in two.folds
    ]


# ---------------------------------------------------------------------------
# Subsets and the measured-vs-filled mask
# ---------------------------------------------------------------------------


def test_the_measured_mask_marks_exactly_the_rows_that_were_not_filled(
    request, weeks_features
):
    """Re-derived from the raw ``.shape`` file, not from the featurized table."""
    table = request.getfixturevalue("weeks_table")
    root = request.getfixturevalue("repo_root")
    raw = helpers.read_shape_raw(
        root / "data" / "example" / "weeks_set" / "weeks_set.shape"
    )
    tokens = [token for _, values in raw.items() for token in values]
    # ``value != value`` is the NaN test, written without importing numpy's
    # view of what the file says.
    raw_missing = sum(1 for value in helpers.as_float(tokens) if value != value)

    mask = measured_mask(table)
    assert len(mask) == len(tokens)
    assert raw_missing == 380
    assert int((~mask).sum()) == raw_missing
    assert int((~mask).sum()) == weeks_features.report.per_column["reactivity_norm"]


def test_the_measured_mask_needs_the_source_table_not_the_features(weeks_features):
    with pytest.raises(ProbemapError, match="no 'reactivity' column"):
        measured_mask(weeks_features.features)


def test_a_named_subset_is_scored_alongside_the_whole_set(sim_features):
    mask = sim_features.features["reactivity_norm"] != 0.0
    report = evaluate(
        SpyPredictor(), sim_features, n_splits=3, random_state=0,
        subsets={"measured": mask},
    )
    assert report.subsets == ["all", "measured"]
    assert report.pooled["measured"].n == int(mask.sum())
    assert report.pooled["measured"].n < report.pooled["all"].n
    assert np.isfinite(report.mean("auroc", "measured"))
    assert len(report.summary()) == 2


def test_the_all_subset_name_is_reserved(sim_features):
    with pytest.raises(ProbemapError, match="'all' is reserved"):
        evaluate(
            SpyPredictor(), sim_features, n_splits=3,
            subsets={"all": np.ones(len(sim_features), dtype=bool)},
        )


def test_a_subset_mask_of_the_wrong_length_is_refused(sim_features):
    with pytest.raises(ProbemapError, match="Masks must line up"):
        evaluate(
            SpyPredictor(), sim_features, n_splits=3,
            subsets={"measured": np.ones(10, dtype=bool)},
        )


def test_a_subset_mask_may_be_given_as_integers(sim_features):
    mask = (sim_features.features["reactivity_norm"] != 0.0).astype(int)
    report = evaluate(
        SpyPredictor(), sim_features, n_splits=3, random_state=0,
        subsets={"measured": mask.to_numpy()},
    )
    assert report.pooled["measured"].n == int(mask.sum())


# ---------------------------------------------------------------------------
# Scoring any predictor
# ---------------------------------------------------------------------------


def test_the_positive_column_is_found_through_classes_not_assumed_last():
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    assert positive_scores(ConstantScorer(0.7), frame) == pytest.approx([0.7] * 3)
    assert positive_scores(ReversedClasses(0.7), frame) == pytest.approx([0.7] * 3)


def test_a_one_dimensional_score_is_taken_as_given():
    class OneDimensional:
        def predict_proba(self, X):
            return np.linspace(0.0, 1.0, len(X))

    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    assert positive_scores(OneDimensional(), frame) == pytest.approx([0.0, 0.5, 1.0])


def test_a_decision_function_is_used_when_there_is_no_predict_proba(sim_features):
    report = evaluate(DecisionOnly(), sim_features, n_splits=3, random_state=0)
    assert np.isfinite(report.auroc)
    assert report.auroc > 0.5


def test_a_model_that_cannot_be_scored_at_all_is_refused(sim_features):
    with pytest.raises(ProbemapError, match="neither predict_proba"):
        evaluate(Unscoreable(), sim_features, n_splits=3)


def test_a_model_that_cannot_be_cloned_is_refused_with_the_fix(sim_features):
    with pytest.raises(ProbemapError, match="cannot be refit per fold") as excinfo:
        evaluate(Uncloneable(), sim_features, n_splits=3)
    assert "refit=False" in str(excinfo.value)


def test_a_plain_scikit_learn_estimator_is_cloned_through_get_params(sim_features):
    tree = pytest.importorskip("sklearn.tree")
    report = evaluate(
        tree.DecisionTreeClassifier(max_depth=2, random_state=0),
        sim_features,
        n_splits=3,
        random_state=0,
    )
    assert np.isfinite(report.auroc)
    assert report.model_description == "DecisionTreeClassifier"


def test_a_model_returning_the_wrong_number_of_scores_is_caught(sim_features):
    with pytest.raises(ProbemapError, match="scores for"):
        evaluate(WrongLengthScorer(), sim_features, n_splits=3)


def test_refit_false_scores_the_model_exactly_as_handed_over(sim_features):
    spy = SpyPredictor()
    spy.fit(sim_features.features, sim_features.labels)
    before = spy.n_fit_calls
    report = evaluate(spy, sim_features, n_splits=3, random_state=0, refit=False)
    assert spy.n_fit_calls == before
    assert np.isfinite(report.auroc)


def test_the_progress_callback_fires_once_per_fold(sim_features):
    seen: list[str] = []
    evaluate(
        SpyPredictor(), sim_features, n_splits=3, random_state=0,
        progress=seen.append,
    )
    assert len(seen) == 3
    assert all("AUROC=" in line for line in seen)


def test_a_model_without_describe_is_named_by_its_type(sim_features):
    report = evaluate(ConstantScorer(), sim_features, n_splits=3, random_state=0)
    assert report.model_description == "ConstantScorer"


def test_a_model_with_describe_supplies_the_description(sim_features):
    model = train(
        sim_features, modules=["reactivity"], backend="sklearn", fit=False,
    )
    report = evaluate(model, sim_features, n_splits=3, random_state=0)
    assert report.model_description == model.describe()
    assert "[independent]" in report.model_description


# ---------------------------------------------------------------------------
# Aggregation and reporting
# ---------------------------------------------------------------------------


def test_the_fold_standard_deviation_is_the_sample_one(weeks_reports):
    report = weeks_reports["mixed"]
    values = report.values("auroc")
    assert report.std("auroc") == pytest.approx(float(values.std(ddof=1)))
    assert report.std("auroc") != pytest.approx(float(values.std(ddof=0)))
    assert report.mean("auroc") == pytest.approx(float(values.mean()))
    assert report.spread("auroc") == (
        pytest.approx(float(values.min())),
        pytest.approx(float(values.max())),
    )


def test_undefined_folds_are_dropped_from_the_mean_not_counted_as_zero():
    """A one-class fold must not drag the average towards nothing."""
    rng = np.random.default_rng(3)
    groups, labels, values = [], [], []
    for name, rate in (("a", 0.4), ("b", 0.6), ("c", 0.5), ("d", 1.0)):
        drawn = (rng.random(50) < rate).astype(int)
        labels.extend(drawn.tolist())
        groups.extend([name] * 50)
        values.extend((drawn + rng.normal(0, 0.3, 50)).tolist())
    frame = pd.DataFrame({"reactivity_norm": values})
    report = evaluate(
        SpyPredictor(), frame, labels=np.asarray(labels),
        groups=pd.Series(groups), cv=LeaveOneGroupOut(),
    )
    undefined = [f for f in report.folds if not f.metrics["all"].defined]
    assert len(undefined) == 1
    assert "only one class present" in undefined[0].metrics["all"].note
    assert report.values("auroc").size == 3
    assert np.isfinite(report.auroc)


def test_the_auroc_property_is_the_mean_over_all_nucleotides(sim_features):
    report = evaluate(SpyPredictor(), sim_features, n_splits=3, random_state=0)
    assert report.auroc == report.mean("auroc", "all")
    assert report.auprc == report.mean("auprc", "all")


def test_the_fold_table_has_one_row_per_fold(weeks_reports):
    table = weeks_reports["mixed"].fold_table()
    assert len(table) == 5
    assert table["fold"].tolist() == [1, 2, 3, 4, 5]
    assert table["test_rnas"].sum() == 22
    assert table["n_test"].sum() == 11070


def test_the_report_states_whether_leakage_was_checked(weeks_reports):
    rendered = weeks_reports["mixed"].format()
    assert "Leakage    : VERIFIED disjoint per fold" in rendered
    assert "grouped by 'rna_id' over 22 RNA(s)" in rendered
    assert "StratifiedGroupKFold, 5 fold(s)" in rendered


def test_an_unchecked_report_says_so():
    """The rendering must not claim a check that never ran."""
    blank = EvaluationReport(folds=[FoldResult(fold=1, n_train=0, n_test=0)])
    blank.pooled["all"] = MetricSet()
    assert "Leakage    : NOT CHECKED" in blank.format()


def test_compare_puts_the_models_side_by_side_on_the_same_split(weeks_reports):
    table = compare(
        {name: weeks_reports[name] for name in ("reactivity", "seqcontext", "mixed")}
    )
    assert table["model"].tolist() == ["reactivity", "seqcontext", "mixed"]
    assert (table["n"] == 11070).all()
    assert table["prevalence"].round(4).tolist() == [PREVALENCE] * 3
    best = table.loc[table["auroc_mean"].idxmax(), "model"]
    assert best == "mixed"


def test_compare_reports_an_absent_subset_as_empty(weeks_reports):
    table = compare({"mixed": weeks_reports["mixed"]}, subset="measured")
    assert table.loc[0, "n"] == 0
    assert np.isnan(table.loc[0, "prevalence"])


# ---------------------------------------------------------------------------
# `rna_id` is an identifier, never a feature
#
# A FeatureTable keeps `rna_id` in `.index`, out of `.features`. The plain
# DataFrame path used to leave it in the design matrix, which broke a bare
# sklearn estimator on a string id and -- silently, which is worse -- turned a
# numeric id into a column encoding RNA identity. Both are pinned here.
# ---------------------------------------------------------------------------


def _noise_frame(n=600, n_rnas=6, seed=0):
    """Pure-noise features plus an RNA id whose base rate rises with the id.

    Nothing in `f1`-`f3` predicts `y`, so any AUROC movement when `rna_id`
    joins the columns is RNA identity leaking in, not signal.
    """
    rng = np.random.default_rng(seed)
    per = n // n_rnas
    rna_num = np.repeat(np.arange(n_rnas), per)
    rates = np.linspace(0.15, 0.85, n_rnas)
    y = (rng.random(n) < rates[rna_num]).astype(int)
    frame = pd.DataFrame(
        rng.normal(size=(n, 3)), columns=["f1", "f2", "f3"]
    )
    return frame, y, rna_num


def test_a_string_rna_id_column_does_not_reach_a_bare_sklearn_estimator():
    """It used to raise sklearn's `could not convert string to float`."""
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    signal = rng.normal(size=600)
    frame = pd.DataFrame({"x": signal})
    frame[GROUP_COLUMN] = np.repeat([f"sim_{c}" for c in "ABCDEF"], 100)
    y = (signal + rng.normal(0, 0.8, 600) > 0).astype(int)

    report = evaluate(LogisticRegression(max_iter=200), frame, labels=y)
    assert report.mean("auroc") > 0.7


def test_a_numeric_rna_id_column_cannot_become_a_feature():
    """The silent half of the same bug: identity as a usable column."""
    from sklearn.linear_model import LogisticRegression

    frame, y, rna_num = _noise_frame()
    in_frame = frame.copy()
    in_frame[GROUP_COLUMN] = rna_num

    with_column = evaluate(LogisticRegression(max_iter=200), in_frame, labels=y)
    passed_separately = evaluate(
        LogisticRegression(max_iter=200), frame, labels=y, groups=rna_num.astype(str)
    )
    assert with_column.mean("auroc") == pytest.approx(
        passed_separately.mean("auroc"), abs=1e-12
    )


def test_an_explicit_groups_argument_does_not_make_rna_id_a_feature():
    """Dropping it must not depend on where the group keys came from."""
    from sklearn.linear_model import LogisticRegression

    frame, y, rna_num = _noise_frame(seed=1)
    in_frame = frame.copy()
    in_frame[GROUP_COLUMN] = rna_num

    both = evaluate(
        LogisticRegression(max_iter=200),
        in_frame,
        labels=y,
        groups=rna_num.astype(str),
    )
    neither = evaluate(
        LogisticRegression(max_iter=200), frame, labels=y, groups=rna_num.astype(str)
    )
    assert both.mean("auroc") == pytest.approx(neither.mean("auroc"), abs=1e-12)


def test_dropping_rna_id_does_not_disturb_the_grouping():
    """The column is still read for the split before it is dropped."""
    frame, y, rna_num = _noise_frame(seed=2)
    in_frame = frame.copy()
    in_frame[GROUP_COLUMN] = np.array([f"rna{i}" for i in rna_num])

    report = evaluate(
        train(
            in_frame,
            labels=y,
            columns=["f1", "f2", "f3"],
            backend="sklearn",
            fit=False,
        ),
        in_frame,
        labels=y,
    )
    assert report.n_splits == DEFAULT_N_SPLITS
    assert report.leakage_checked


# ---------------------------------------------------------------------------
# The same numbers on a split that does not move
#
# Everything pinned above goes through StratifiedGroupKFold(shuffle=True),
# whose layout of the 22 RNAs differs between scikit-learn 1.7.2 and 1.10.0 --
# enough on its own to move a mean by 0.010 and a 5-fold sd by 0.016, with the
# model untouched. These run on GroupKFold, which does not shuffle, so the
# numbers are reproducible across versions and can be pinned an order of
# magnitude tighter. This is the test that pins the model rather than the
# splitter's RNG.
# ---------------------------------------------------------------------------

#: Measured under ``GroupKFold(n_splits=5)``. Agreed to 6 dp between
#: scikit-learn 1.7.2 and 1.10.0 for the baseline and seqcontext; the two
#: fitted models differ in the 4th decimal, which is the solver, not the split.
PINNED_FIXED_SPLIT = {
    "reactivity": 0.7753,
    "seqcontext": 0.7669,
    "mixed": 0.8426,
}


@pytest.fixture(scope="module")
def weeks_reports_fixed_split(weeks_features):
    """The same three models, evaluated on an unshuffled grouped split."""
    return {
        name: evaluate(
            train(
                weeks_features, task="paired", modules=modules,
                backend="sklearn", fit=False,
            ),
            weeks_features,
            cv=GroupKFold(n_splits=5),
        )
        for name, modules in (
            ("reactivity", ["reactivity"]),
            ("seqcontext", ["seqcontext"]),
            ("mixed", ["reactivity", "seqcontext"]),
        )
    }


@pytest.mark.parametrize("name", ["reactivity", "seqcontext", "mixed"])
def test_the_pinned_numbers_hold_exactly_on_a_fixed_split(
    weeks_reports_fixed_split, name
):
    assert weeks_reports_fixed_split[name].auroc == pytest.approx(
        PINNED_FIXED_SPLIT[name], abs=FIXED_SPLIT_TOLERANCE
    )


def test_the_mixed_gap_survives_the_fixed_split(weeks_reports_fixed_split):
    """The conclusion must not depend on which RNAs happened to share a fold.

    Mixed training beats either module alone by ~0.07 under the shuffled
    default and ~0.07 here. A result that held only under one partition would
    be a property of the split.
    """
    mixed = weeks_reports_fixed_split["mixed"].auroc
    assert mixed - weeks_reports_fixed_split["reactivity"].auroc > 0.05
    assert mixed - weeks_reports_fixed_split["seqcontext"].auroc > 0.05


def test_the_fixed_split_is_still_grouped_and_leak_checked(
    weeks_reports_fixed_split,
):
    """GroupKFold is accepted by the `cv=` gate and still checked per fold."""
    report = weeks_reports_fixed_split["mixed"]
    assert report.leakage_checked
    assert report.n_groups == 22
    assert int(groups_overlap_table(report)["n_overlapping"].sum()) == 0
