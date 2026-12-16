"""Unit tests for ``ensemble()`` -- weighted probability averaging (SPEC 6.2).

Three things here are load-bearing, and the rest of the file is scaffolding
around them.

**The arithmetic is checked against probabilities this module computes
itself**, by calling each member directly and averaging with NumPy. Asking
the ensemble for its own members' probabilities and then averaging them with
the ensemble's own weights would agree with any bug that lives in the
combination step.

**The optimizer is checked against brute force.** ``fit_simplex_weights``
minimizes a constrained objective by projected gradient; the tests re-derive
the same minimum with an exhaustive grid over the simplex (and, when SciPy is
installed, with SLSQP), so a wrong gradient or a broken projection cannot pass
by agreeing with itself.

**The absence of leakage is checked by a spy, not by inspection.** The
weight-fitting path refits members on inner folds, and the claim that no
weight is ever informed by a row the member trained on is the whole
justification for the feature. ``SpyPredictor`` records the exact rows -- and
hence the exact RNAs -- of every ``fit`` and every ``predict`` it is given, so
the disjointness is asserted from observed behaviour rather than from reading
the implementation.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from probemap.baseline import ReactivityThresholdBaseline
from probemap.ensemble import (
    DEFAULT_INNER_SPLITS,
    METHODS,
    WEIGHT_LOSSES,
    WeightedAverageEnsemble,
    WeightFit,
    ensemble,
    fit_simplex_weights,
    project_onto_simplex,
)
from probemap.errors import ProbemapError
from probemap.evaluate import evaluate, groups_overlap_table
from probemap.featurize import featurize
from probemap.labels import paired_labels_from_table
from probemap.train import train


# ---------------------------------------------------------------------------
# Fixtures: the six simulated RNAs, featurized once
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sim_featurized(request):
    """``(FeatureTable, labels, groups)`` for the simulated set.

    Module-scoped because every test below reuses it and featurizing is pure.
    """
    table_fixture = request.getfixturevalue("sim_table")
    labels = paired_labels_from_table(table_fixture)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        features = featurize(
            table_fixture,
            modules=["reactivity", "seqcontext"],
            labels=labels,
            warn=False,
        )
    return features, labels, features.index["rna_id"]


def quick_model(table, modules):
    """A small, fast gradient-boosted model on one module set."""
    return train(
        table,
        task="paired",
        modules=modules,
        backend="sklearn",
        estimator_params={"max_iter": 25},
    )


@pytest.fixture(scope="module")
def module_models(sim_featurized):
    """One model on ``reactivity`` alone and one on ``seqcontext`` alone.

    Module-scoped, so a test that accidentally mutated them would be visible
    as a later failure. ``test_fit_does_not_mutate_the_models_it_was_given``
    asserts that it never happens.
    """
    table, _, _ = sim_featurized
    return quick_model(table, ["reactivity"]), quick_model(table, ["seqcontext"])


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class ConstantPredictor:
    """Returns the same probability for every row. Makes averages exact."""

    def __init__(self, value: float, modules=("constant",)):
        self.value = float(value)
        self.classes_ = np.array([0, 1])
        self.modules = list(modules)
        self.is_fitted = True
        self.n_fit_calls = 0

    def fit(self, X, y=None):
        self.n_fit_calls += 1
        self.is_fitted = True
        return self

    def predict_proba(self, X):
        positive = np.full(len(X), self.value)
        return np.column_stack([1.0 - positive, positive])

    def clone_unfitted(self):
        clone = ConstantPredictor(self.value, self.modules)
        clone.is_fitted = True
        return clone


class ColumnPredictor:
    """Scores a single column, squashed into ``(0, 1)``.

    Deterministic and dependency-free, so the arithmetic tests do not depend
    on a learner's behaviour. ``fit`` only records what it was shown.
    """

    def __init__(
        self,
        column: str,
        invert: bool = False,
        trace: list | None = None,
        center: float | None = None,
    ):
        self.column = column
        self.invert = invert
        # Where to centre the logistic squash. None means "the median of
        # whatever batch I am handed", which is NOT comparable across folds:
        # each fold gets a different centre, so pooling out-of-fold
        # probabilities mixes differently-calibrated scores and depresses the
        # pooled AUROC. Pass an explicit centre whenever a test pools
        # predictions across folds.
        self.center = center
        self.trace = [] if trace is None else trace
        self.classes_ = np.array([0, 1])
        self.is_fitted = False
        self.fit_rows: np.ndarray | None = None

    def fit(self, X, y=None):
        self.fit_rows = np.asarray(X.index)
        self.is_fitted = True
        self.trace.append(("fit", id(self), set(self.fit_rows.tolist())))
        return self

    def predict_proba(self, X):
        self.trace.append(
            (
                "predict",
                id(self),
                set(np.asarray(X.index).tolist()),
                None if self.fit_rows is None else set(self.fit_rows.tolist()),
            )
        )
        values = pd.to_numeric(X[self.column], errors="coerce").to_numpy(float)
        values = np.nan_to_num(values, nan=0.0)
        centre = np.median(values) if self.center is None else self.center
        positive = 1.0 / (1.0 + np.exp(-(values - centre)))
        if self.invert:
            positive = 1.0 - positive
        return np.column_stack([1.0 - positive, positive])

    def clone_unfitted(self):
        return ColumnPredictor(self.column, self.invert, self.trace, self.center)


class OracleOnRows:
    """Predicts the label exactly, for rows it saw while fitting; 0.5 elsewhere.

    A model that is perfect in-sample and useless out-of-sample. If weights
    were fitted on in-sample predictions this one would take all the weight;
    out-of-fold it is worth nothing. That contrast is what
    ``test_weight_fitting_does_not_reward_an_in_sample_memorizer`` turns into
    a pass/fail.
    """

    def __init__(self, trace: list | None = None):
        self.classes_ = np.array([0, 1])
        self.memory: dict[int, int] = {}
        self.is_fitted = False
        self.trace = [] if trace is None else trace

    def fit(self, X, y):
        self.memory = dict(zip(np.asarray(X.index).tolist(), np.asarray(y).tolist()))
        self.is_fitted = True
        return self

    def predict_proba(self, X):
        positive = np.array(
            [float(self.memory.get(int(row), 0.5)) for row in np.asarray(X.index)]
        )
        positive = np.clip(positive, 0.02, 0.98)
        return np.column_stack([1.0 - positive, positive])

    def clone_unfitted(self):
        return OracleOnRows(self.trace)


class WrongLengthPredictor(ConstantPredictor):
    def predict_proba(self, X):
        positive = np.full(max(len(X) - 1, 1), self.value)
        return np.column_stack([1.0 - positive, positive])


class OutOfRangePredictor(ConstantPredictor):
    def predict_proba(self, X):
        return np.column_stack([np.zeros(len(X)), np.full(len(X), 4.2)])


class NoCloneePredictor:
    classes_ = np.array([0, 1])

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        positive = np.full(len(X), 0.5)
        return np.column_stack([1.0 - positive, positive])


def member_positive(model, frame) -> np.ndarray:
    """A member's positive-class probability, computed without the ensemble."""
    proba = np.asarray(model.predict_proba(frame), dtype=float)
    return proba[:, 1]


# ---------------------------------------------------------------------------
# The simplex projection
# ---------------------------------------------------------------------------


def test_projection_leaves_a_point_of_the_simplex_alone():
    point = np.array([0.2, 0.3, 0.5])
    assert project_onto_simplex(point) == pytest.approx(point)


def test_projection_clips_negatives_and_renormalizes():
    projected = project_onto_simplex(np.array([-5.0, 1.0, 2.0]))
    assert np.all(projected >= 0)
    assert projected.sum() == pytest.approx(1.0)
    assert projected[0] == pytest.approx(0.0)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_projection_is_the_nearest_point_of_the_simplex(seed):
    """Checked against a dense grid, not against the algorithm's own logic."""
    rng = np.random.default_rng(seed)
    vector = rng.normal(scale=2.0, size=3)
    projected = project_onto_simplex(vector)

    step = 0.01
    best, best_distance = None, np.inf
    for a in np.arange(0.0, 1.0 + step / 2, step):
        for b in np.arange(0.0, 1.0 - a + step / 2, step):
            candidate = np.array([a, b, 1.0 - a - b])
            distance = float(np.sum((candidate - vector) ** 2))
            if distance < best_distance:
                best, best_distance = candidate, distance
    assert float(np.sum((projected - vector) ** 2)) <= best_distance + 1e-6
    assert projected == pytest.approx(best, abs=step)


def test_projection_rejects_non_finite_input():
    with pytest.raises(ProbemapError, match="NaN or infinity"):
        project_onto_simplex(np.array([np.nan, 1.0]))


# ---------------------------------------------------------------------------
# The weight optimizer
# ---------------------------------------------------------------------------


def synthetic_probabilities(seed: int = 0, n: int = 400):
    """``(P, y)`` where column 0 is informative and column 1 is noise."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    good = np.clip(0.5 + 0.35 * (y * 2 - 1) + rng.normal(0, 0.08, n), 0.01, 0.99)
    noise = np.clip(rng.uniform(0.2, 0.8, n), 0.01, 0.99)
    return np.column_stack([good, noise]), y


def brute_force_simplex(P, y, loss, step=0.005):
    """Lowest objective over a dense grid of two-model weightings."""
    best, best_value = None, np.inf
    for a in np.arange(0.0, 1.0 + step / 2, step):
        w = np.array([a, 1.0 - a])
        mixed = P @ w
        if loss == "squared":
            value = float(np.mean((mixed - y) ** 2))
        else:
            p = np.clip(mixed, 1e-12, 1 - 1e-12)
            value = -float(np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))
        if value < best_value:
            best, best_value = w, value
    return best, best_value


@pytest.mark.parametrize("loss", WEIGHT_LOSSES)
def test_fitted_weights_are_non_negative_and_sum_to_one(loss):
    P, y = synthetic_probabilities()
    weights, info = fit_simplex_weights(P, y, loss=loss)
    assert np.all(weights >= 0.0)
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-12)
    assert info["converged"]


@pytest.mark.parametrize("loss", WEIGHT_LOSSES)
def test_optimizer_matches_a_brute_force_search_over_the_simplex(loss):
    P, y = synthetic_probabilities()
    weights, info = fit_simplex_weights(P, y, loss=loss)
    grid_weights, grid_value = brute_force_simplex(P, y, loss)
    assert info["objective"] <= grid_value + 1e-6
    assert weights == pytest.approx(grid_weights, abs=0.01)


@pytest.mark.parametrize("loss", WEIGHT_LOSSES)
def test_optimizer_matches_scipy_slsqp(loss):
    """An independent constrained solver, when SciPy happens to be installed.

    SciPy is deliberately *not* a probemap dependency (``qc`` imports it
    lazily for the same reason), so this cross-check skips rather than
    forcing an install.
    """
    optimize = pytest.importorskip("scipy.optimize")
    P, y = synthetic_probabilities(seed=3)

    def objective(w):
        mixed = P @ w
        if loss == "squared":
            return float(np.mean((mixed - y) ** 2))
        p = np.clip(mixed, 1e-12, 1 - 1e-12)
        return -float(np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))

    reference = optimize.minimize(
        objective,
        np.array([0.5, 0.5]),
        method="SLSQP",
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
    )
    weights, _ = fit_simplex_weights(P, y, loss=loss)
    assert weights == pytest.approx(reference.x, abs=0.01)


def test_optimizer_matches_brute_force_with_three_models():
    """Three models, so the simplex is a triangle rather than a segment.

    Column 2 is a near-constant "intercept" column, which drives the
    *unconstrained* least-squares solution far outside the simplex (one
    coefficient around -6). An optimizer that minimized freely and projected
    once at the end would land somewhere else; the constrained minimum is
    what this compares against.
    """
    rng = np.random.default_rng(11)
    n = 500
    y = rng.integers(0, 2, n).astype(float)
    strong = np.clip(0.5 + 0.30 * (2 * y - 1) + rng.normal(0, 0.05, n), 0.01, 0.99)
    weak = np.clip(0.5 + 0.06 * (2 * y - 1) + rng.normal(0, 0.02, n), 0.01, 0.99)
    flat = np.full(n, 0.5) + rng.normal(0, 0.001, n)
    P = np.column_stack([strong, weak, flat])

    unconstrained = np.linalg.solve(P.T @ P, P.T @ y)
    assert unconstrained.min() < -1.0, "the test case stopped being a hard one"

    step = 0.01
    best, best_value = None, np.inf
    for a in np.arange(0.0, 1.0 + step / 2, step):
        for b in np.arange(0.0, 1.0 - a + step / 2, step):
            w = np.array([a, b, 1.0 - a - b])
            value = float(np.mean((P @ w - y) ** 2))
            if value < best_value:
                best, best_value = w, value

    weights, info = fit_simplex_weights(P, y, loss="squared")
    assert np.all(weights >= 0.0)
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-12)
    assert info["objective"] <= best_value + 1e-6
    assert weights == pytest.approx(best, abs=2 * step)


def test_fitting_concentrates_weight_on_the_informative_model():
    P, y = synthetic_probabilities()
    weights, _ = fit_simplex_weights(P, y, loss="squared")
    assert weights[0] > 0.9
    assert weights[1] < 0.1


def test_fitting_drops_a_useless_model_to_exactly_zero():
    """The simplex constraint makes sparsity possible, not just small weights."""
    P, y = synthetic_probabilities()
    P = np.column_stack([P[:, 0], np.full(len(y), 0.5)])
    weights, _ = fit_simplex_weights(P, y, loss="squared")
    assert weights[1] == pytest.approx(0.0, abs=1e-9)


def test_fitting_is_deterministic():
    P, y = synthetic_probabilities(seed=7)
    first, _ = fit_simplex_weights(P, y)
    second, _ = fit_simplex_weights(P, y)
    assert first == pytest.approx(second, abs=0.0)


def test_unknown_weight_loss_is_refused_by_name():
    P, y = synthetic_probabilities()
    with pytest.raises(ProbemapError, match="Unknown weight_loss"):
        fit_simplex_weights(P, y, loss="hinge")


def test_optimizer_rejects_a_mismatched_label_count():
    P, y = synthetic_probabilities()
    with pytest.raises(ProbemapError, match="labels for"):
        fit_simplex_weights(P, y[:-5])


# ---------------------------------------------------------------------------
# Uniform and explicit weights: the arithmetic
# ---------------------------------------------------------------------------


def test_uniform_is_the_default_and_the_weights_are_equal():
    combined = ensemble([ConstantPredictor(0.2), ConstantPredictor(0.8)])
    assert combined.method == "weighted_average"
    assert combined.weight_mode == "uniform"
    assert combined.weights_ == pytest.approx([0.5, 0.5])


def test_uniform_average_of_constants_is_their_mean():
    combined = ensemble([ConstantPredictor(0.2), ConstantPredictor(0.9)])
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    proba = combined.predict_proba(frame)
    assert proba.shape == (3, 2)
    assert proba[:, 1] == pytest.approx([0.55, 0.55, 0.55])
    assert proba.sum(axis=1) == pytest.approx([1.0, 1.0, 1.0])


def test_three_members_average_in_thirds():
    combined = ensemble(
        [ConstantPredictor(0.0), ConstantPredictor(0.3), ConstantPredictor(0.9)]
    )
    frame = pd.DataFrame({"x": [0.0, 1.0]})
    assert combined.weights_ == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    assert combined.predict_proba(frame)[:, 1] == pytest.approx([0.4, 0.4])


def test_explicit_weights_are_normalized_and_actually_used():
    combined = ensemble(
        [ConstantPredictor(0.2), ConstantPredictor(0.6)], weights=[1.0, 3.0]
    )
    assert combined.weight_mode == "explicit"
    assert combined.weights_ == pytest.approx([0.25, 0.75])
    frame = pd.DataFrame({"x": [0.0, 1.0]})
    expected = 0.25 * 0.2 + 0.75 * 0.6
    assert combined.predict_proba(frame)[:, 1] == pytest.approx([expected, expected])


def test_a_zero_weight_removes_a_member_entirely():
    combined = ensemble(
        [ConstantPredictor(0.1), ConstantPredictor(0.9)], weights=[0.0, 1.0]
    )
    frame = pd.DataFrame({"x": [0.0]})
    assert combined.predict_proba(frame)[:, 1] == pytest.approx([0.9])


def test_weighted_average_matches_an_independent_recomputation(
    sim_featurized, module_models
):
    """The real models, averaged by NumPy rather than by the ensemble."""
    table, _, _ = sim_featurized
    reactivity, sequence = module_models
    combined = ensemble([reactivity, sequence], weights=[0.3, 0.7])

    expected = 0.3 * member_positive(reactivity, table.features) + 0.7 * (
        member_positive(sequence, table.features)
    )
    assert combined.predict_proba(table.features)[:, 1] == pytest.approx(expected)


def test_members_may_consume_different_feature_columns(
    sim_featurized, module_models
):
    """SPEC 6.2's whole point: independent per-module models, combined."""
    table, _, _ = sim_featurized
    reactivity, sequence = module_models
    assert set(reactivity.columns).isdisjoint(sequence.columns)
    assert reactivity.modules == ["reactivity"]
    assert sequence.modules == ["seqcontext"]

    combined = ensemble([reactivity, sequence])
    assert combined.modules == ["reactivity", "seqcontext"]
    positive = combined.predict_proba(table.features)[:, 1]
    assert positive.shape == (len(table.features),)
    assert np.all((positive >= 0) & (positive <= 1))


def test_predict_uses_a_half_cutoff_on_the_averaged_probability():
    low = ensemble([ConstantPredictor(0.1), ConstantPredictor(0.2)])
    high = ensemble([ConstantPredictor(0.7), ConstantPredictor(0.9)])
    frame = pd.DataFrame({"x": [0.0, 1.0]})
    assert list(low.predict(frame)) == [0, 0]
    assert list(high.predict(frame)) == [1, 1]


def test_an_ensemble_of_a_model_with_itself_predicts_like_the_model(
    sim_featurized, module_models
):
    table, _, _ = sim_featurized
    reactivity, _ = module_models
    twin = ensemble([reactivity, reactivity.clone_unfitted().fit(table, table.labels)])
    assert twin.predict_proba(table.features)[:, 1] == pytest.approx(
        member_positive(reactivity, table.features)
    )


def test_feature_table_and_dataframe_are_interchangeable(
    sim_featurized, module_models
):
    table, _, _ = sim_featurized
    combined = ensemble(list(module_models))
    assert combined.predict_proba(table)[:, 1] == pytest.approx(
        combined.predict_proba(table.features)[:, 1]
    )


# ---------------------------------------------------------------------------
# Fitted weights
# ---------------------------------------------------------------------------


def test_fitted_weights_land_on_the_simplex(sim_featurized, module_models):
    table, labels, groups = sim_featurized
    combined = ensemble(
        list(module_models), weights="fitted", groups=groups, n_splits=3
    )
    assert combined.weights_ is None
    combined.fit(table.features, labels)

    weights = combined.weights_
    assert weights is not None
    assert np.all(weights >= 0.0)
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-12)
    assert isinstance(combined.weight_fit_, WeightFit)
    assert combined.weight_fit_.converged


def test_fitted_weights_beat_uniform_on_their_own_objective(
    sim_featurized, module_models
):
    """The optimizer must at least not lose to its own starting point."""
    table, labels, groups = sim_featurized
    combined = ensemble(
        list(module_models), weights="fitted", groups=groups, n_splits=3
    ).fit(table.features, labels)
    fit = combined.weight_fit_
    assert fit.objective <= fit.uniform_objective + 1e-12


def test_fitted_weights_favour_the_stronger_member(sim_featurized):
    """A model that predicts the labels outranks one that predicts noise."""
    table, labels, groups = sim_featurized
    frame = table.features.copy()
    frame["signal"] = np.where(labels.to_numpy(), 3.0, -3.0)
    frame["junk"] = np.random.default_rng(0).normal(size=len(frame))

    combined = ensemble(
        [ColumnPredictor("signal"), ColumnPredictor("junk")],
        weights="fitted",
        groups=groups,
        n_splits=3,
    ).fit(frame, labels)

    assert combined.weights_[0] > combined.weights_[1]
    assert combined.weight_fit_.oof_auroc[0] > combined.weight_fit_.oof_auroc[1]


def test_the_weight_fit_records_its_own_provenance(sim_featurized, module_models):
    table, labels, groups = sim_featurized
    combined = ensemble(
        list(module_models), weights="fitted", groups=groups, n_splits=3
    ).fit(table.features, labels)
    fit = combined.weight_fit_

    assert fit.n_inner_overlaps == 0
    assert fit.n_inner_splits == 3
    assert fit.n_rows == len(table.features)
    assert fit.n_groups == groups.nunique()
    flattened = [rna for fold in fit.inner_test_groups for rna in fold]
    assert sorted(flattened) == sorted(groups.unique())  # a partition
    assert len(fit.table()) == 2
    assert "grouped by 'rna_id'" in fit.format()


def test_weight_loss_choices_both_run(sim_featurized, module_models):
    table, labels, groups = sim_featurized
    for loss in WEIGHT_LOSSES:
        combined = ensemble(
            list(module_models),
            weights="fitted",
            weight_loss=loss,
            groups=groups,
            n_splits=3,
        ).fit(table.features, labels)
        assert combined.weight_fit_.loss == loss
        assert float(combined.weights_.sum()) == pytest.approx(1.0)


def test_weight_log_collects_every_fit_including_those_inside_evaluate(
    sim_featurized, module_models
):
    table, labels, groups = sim_featurized
    log: list = []
    combined = ensemble(
        list(module_models),
        weights="fitted",
        groups=groups,
        n_splits=3,
        weight_log=log,
    )
    evaluate(combined, table, n_splits=3, random_state=0)
    assert len(log) == 3
    assert all(entry.n_inner_overlaps == 0 for entry in log)
    assert all(entry.n_rows < len(table.features) for entry in log)


# ---------------------------------------------------------------------------
# The leakage claims -- the reason the feature is allowed to exist
# ---------------------------------------------------------------------------


def test_weight_fitting_never_predicts_a_row_it_trained_on(sim_featurized):
    """Observed from the members, by row position, not read off the source."""
    table, labels, groups = sim_featurized
    trace: list = []
    combined = ensemble(
        [
            ColumnPredictor("reactivity_norm", trace=trace),
            ColumnPredictor("seq_+0_A", trace=trace),
        ],
        weights="fitted",
        groups=groups,
        n_splits=3,
    )
    combined.fit(table.features, labels)

    predictions = [event for event in trace if event[0] == "predict"]
    assert predictions, "the members were never asked to predict"
    checked = 0
    for _, _, predicted_rows, fitted_rows in predictions:
        if fitted_rows is None:
            continue
        assert not (predicted_rows & fitted_rows)
        checked += 1
    assert checked >= 2 * 3  # two members x three inner folds


def test_weight_fitting_never_predicts_an_rna_it_trained_on(sim_featurized):
    """Disjoint *rows* would still leak if the split were per nucleotide."""
    table, labels, groups = sim_featurized
    rna_of_row = groups.to_numpy()
    trace: list = []
    combined = ensemble(
        [
            ColumnPredictor("reactivity_norm", trace=trace),
            ColumnPredictor("seq_+0_A", trace=trace),
        ],
        weights="fitted",
        groups=groups,
        n_splits=3,
    )
    combined.fit(table.features, labels)

    checked = 0
    for event in trace:
        if event[0] != "predict" or event[3] is None:
            continue
        predicted_rnas = {rna_of_row[row] for row in event[2]}
        fitted_rnas = {rna_of_row[row] for row in event[3]}
        assert not (predicted_rnas & fitted_rnas), (
            f"a member was fitted on {sorted(fitted_rnas)} and then asked "
            f"about {sorted(predicted_rnas)}"
        )
        checked += 1
    assert checked >= 6


def test_weight_fitting_does_not_reward_an_in_sample_memorizer(sim_featurized):
    """The test that would go red if the weights were fitted in-sample.

    ``OracleOnRows`` reproduces the labels perfectly for rows it has seen and
    says 0.5 for everything else. Fit the weights on in-sample predictions and
    it is a perfect model and takes all the weight; fit them out-of-fold, as
    SPEC 6.2 requires, and it is worth nothing.
    """
    table, labels, groups = sim_featurized
    frame = table.features.copy()
    frame["signal"] = np.where(labels.to_numpy(), 1.5, -1.5)

    combined = ensemble(
        # center=0.0: `signal` is +/-1.5, so a per-batch median flips sign with
        # each fold's prevalence, making the pooled out-of-fold AUROC depend on
        # how the splitter happens to assign RNAs. That changed between
        # scikit-learn 1.7 and 1.10 and broke this test on CI while it passed
        # locally. A fixed centre measures the member, not the splitter.
        [OracleOnRows(), ColumnPredictor("signal", center=0.0)],
        weights="fitted",
        groups=groups,
        n_splits=3,
        names=["memorizer", "honest"],
    ).fit(frame, labels)

    assert combined.weight_fit_.oof_auroc[0] == pytest.approx(0.5, abs=0.02)
    assert combined.weight_fit_.oof_auroc[1] > 0.9
    assert combined.weights_[0] < 0.1
    assert combined.weights_[1] > 0.9


def test_an_outer_fold_never_shows_the_ensemble_its_test_rnas(sim_featurized):
    """``evaluate`` + weight fitting together: still nothing from the test fold."""
    table, labels, groups = sim_featurized
    rna_of_row = groups.to_numpy()
    trace: list = []
    combined = ensemble(
        [
            ColumnPredictor("reactivity_norm", trace=trace),
            ColumnPredictor("seq_+0_A", trace=trace),
        ],
        weights="fitted",
        groups=groups,
        n_splits=3,
    )
    report = evaluate(combined, table, n_splits=3, random_state=0)

    fitted_rnas = {
        rna_of_row[row]
        for event in trace
        if event[0] == "fit"
        for row in event[2]
    }
    assert fitted_rnas  # something was fitted at all
    for fold in report.folds:
        assert not fold.overlap
    assert report.leakage_checked


def test_clone_unfitted_does_not_carry_fitted_weights(
    sim_featurized, module_models
):
    """Carrying them would hand every fold weights that saw its test RNAs."""
    table, labels, groups = sim_featurized
    combined = ensemble(
        list(module_models), weights="fitted", groups=groups, n_splits=3
    ).fit(table.features, labels)
    assert combined.weights_ is not None

    clone = combined.clone_unfitted()
    assert clone.weights_ is None
    assert clone.weight_fit_ is None
    assert clone.models_ is None
    with pytest.raises(ProbemapError, match="has not been fitted yet"):
        clone.predict_proba(table.features)


def test_clone_unfitted_keeps_uniform_and_explicit_weights():
    combined = ensemble(
        [ConstantPredictor(0.2), ConstantPredictor(0.8)], weights=[1.0, 3.0]
    )
    clone = combined.clone_unfitted()
    assert clone.weights_ == pytest.approx([0.25, 0.75])
    assert ensemble(
        [ConstantPredictor(0.2), ConstantPredictor(0.8)]
    ).clone_unfitted().weights_ == pytest.approx([0.5, 0.5])


def test_fit_does_not_mutate_the_models_it_was_given(sim_featurized, module_models):
    """Cross-validating an ensemble must not refit the caller's models."""
    table, labels, _ = sim_featurized
    reactivity, sequence = module_models
    before = (reactivity.n_train, sequence.n_train)
    reference = member_positive(reactivity, table.features).copy()

    combined = ensemble([reactivity, sequence])
    combined.fit(table.features.iloc[:300], labels.iloc[:300])

    assert (reactivity.n_train, sequence.n_train) == before
    assert combined.models[0] is reactivity
    assert combined.models_[0] is not reactivity
    assert member_positive(reactivity, table.features) == pytest.approx(reference)


# ---------------------------------------------------------------------------
# Pass-through evaluate(): the SPEC 6.3 requirement
# ---------------------------------------------------------------------------


def test_evaluate_takes_an_ensemble_with_a_single_models_signature(
    sim_featurized, module_models
):
    table, _, _ = sim_featurized
    reactivity, sequence = module_models
    combined = ensemble([reactivity, sequence])

    single = evaluate(reactivity, table, n_splits=3, random_state=0)
    joint = evaluate(combined, table, n_splits=3, random_state=0)

    assert len(joint.folds) == len(single.folds) == 3
    assert joint.leakage_checked
    assert int(groups_overlap_table(joint).n_overlapping.sum()) == 0
    assert np.isfinite(joint.auroc)
    assert "ensemble/weighted_average" in joint.model_description


def test_evaluate_works_for_fitted_weights_too(sim_featurized, module_models):
    table, _, groups = sim_featurized
    combined = ensemble(
        list(module_models), weights="fitted", groups=groups, n_splits=3
    )
    report = evaluate(combined, table, n_splits=3, random_state=0)
    assert np.isfinite(report.auroc)
    assert int(groups_overlap_table(report).n_overlapping.sum()) == 0
    # evaluate fits clones, so the object handed in keeps no weights.
    assert combined.weights_ is None


def test_an_ensemble_of_two_identical_models_scores_like_one_of_them(
    sim_featurized, module_models
):
    """Averaging a model with a copy of itself is the identity, by construction."""
    table, _, _ = sim_featurized
    reactivity, _ = module_models
    twin = ensemble([reactivity, reactivity.clone_unfitted()])

    single = evaluate(reactivity, table, n_splits=3, random_state=0)
    paired = evaluate(twin, table, n_splits=3, random_state=0)
    assert paired.auroc == pytest.approx(single.auroc, abs=1e-12)
    assert paired.auprc == pytest.approx(single.auprc, abs=1e-12)


def test_the_baseline_can_be_an_ensemble_member(sim_featurized, module_models):
    """SPEC 6.4's no-learning rule goes through the ensemble unchanged."""
    table, _, _ = sim_featurized
    reactivity, sequence = module_models
    combined = ensemble([ReactivityThresholdBaseline(), reactivity, sequence])
    report = evaluate(combined, table, n_splits=3, random_state=0)
    assert np.isfinite(report.auroc)
    assert len(combined) == 3


def test_subsets_still_work_through_an_ensemble(sim_featurized, module_models):
    table, _, _ = sim_featurized
    mask = table.features["reactivity_norm"] != 0.0
    report = evaluate(
        ensemble(list(module_models)),
        table,
        n_splits=3,
        random_state=0,
        subsets={"measured": mask},
    )
    assert report.subsets == ["all", "measured"]
    assert np.isfinite(report.mean("auroc", "measured"))


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_empty_model_list_is_refused():
    with pytest.raises(ProbemapError, match="needs models to combine"):
        ensemble([])


def test_a_single_model_is_refused_with_a_reason():
    with pytest.raises(ProbemapError, match="not an ensemble"):
        ensemble([ConstantPredictor(0.5)])


def test_a_member_without_predict_proba_is_refused():
    class Useless:
        def fit(self, X, y=None):
            return self

    with pytest.raises(ProbemapError, match="predict_proba"):
        ensemble([ConstantPredictor(0.5), Useless()])


def test_a_member_that_cannot_be_cloned_is_refused_when_fitting():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    combined = ensemble([ConstantPredictor(0.5), NoCloneePredictor()])
    with pytest.raises(ProbemapError, match="cannot be refit"):
        combined.fit(frame, [0, 1, 0, 1])


def test_stacking_is_refused_by_name_and_says_why():
    with pytest.raises(ProbemapError) as excinfo:
        ensemble([ConstantPredictor(0.2), ConstantPredictor(0.8)], method="stacking")
    message = str(excinfo.value)
    assert "out of scope" in message
    assert "weights='fitted'" in message


def test_an_unknown_method_lists_the_legal_one():
    with pytest.raises(ProbemapError, match="Unknown ensemble method"):
        ensemble([ConstantPredictor(0.2), ConstantPredictor(0.8)], method="voting")
    assert METHODS == ("weighted_average",)


def test_negative_weights_are_refused():
    with pytest.raises(ProbemapError, match="negative"):
        ensemble(
            [ConstantPredictor(0.2), ConstantPredictor(0.8)], weights=[-0.5, 1.5]
        )


def test_weights_must_line_up_with_the_models():
    with pytest.raises(ProbemapError, match="weight"):
        ensemble(
            [ConstantPredictor(0.2), ConstantPredictor(0.8)], weights=[0.2, 0.3, 0.5]
        )


def test_all_zero_weights_are_refused():
    with pytest.raises(ProbemapError, match="All weights are zero"):
        ensemble([ConstantPredictor(0.2), ConstantPredictor(0.8)], weights=[0, 0])


def test_an_unknown_weights_keyword_is_refused():
    with pytest.raises(ProbemapError, match="Unknown weights"):
        ensemble([ConstantPredictor(0.2), ConstantPredictor(0.8)], weights="best")


def test_fitted_weights_without_groups_is_refused():
    with pytest.raises(ProbemapError, match="needs groups="):
        ensemble(
            [ConstantPredictor(0.2), ConstantPredictor(0.8)], weights="fitted"
        )


def test_predicting_before_the_weights_are_fitted_is_refused(sim_featurized):
    table, _, groups = sim_featurized
    combined = ensemble(
        [ConstantPredictor(0.2), ConstantPredictor(0.8)],
        weights="fitted",
        groups=groups,
    )
    with pytest.raises(ProbemapError, match="has not been fitted yet"):
        combined.predict_proba(table.features)


def test_a_member_returning_the_wrong_number_of_rows_is_caught():
    combined = ensemble([ConstantPredictor(0.5), WrongLengthPredictor(0.5)])
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    with pytest.raises(ProbemapError, match="scores for"):
        combined.predict_proba(frame)


def test_a_member_returning_non_probabilities_is_caught():
    combined = ensemble([ConstantPredictor(0.5), OutOfRangePredictor(0.5)])
    frame = pd.DataFrame({"x": [1.0, 2.0]})
    with pytest.raises(ProbemapError, match="not probabilities"):
        combined.predict_proba(frame)


def test_an_unfitted_member_is_named_in_the_error(sim_featurized, module_models):
    table, _, _ = sim_featurized
    reactivity, sequence = module_models
    combined = ensemble([reactivity, sequence.clone_unfitted()])
    with pytest.raises(ProbemapError, match="has not been fitted"):
        combined.predict_proba(table.features)


def test_mismatched_label_count_is_caught(sim_featurized, module_models):
    table, labels, _ = sim_featurized
    combined = ensemble(list(module_models))
    with pytest.raises(ProbemapError, match="labels for"):
        combined.fit(table.features, labels.iloc[:-3])


def test_single_class_labels_are_refused(sim_featurized, module_models):
    table, _, _ = sim_featurized
    combined = ensemble(list(module_models))
    with pytest.raises(ProbemapError, match="same class"):
        combined.fit(table.features, np.ones(len(table.features), dtype=int))


def test_groups_shorter_than_the_data_is_caught(sim_featurized, module_models):
    table, labels, groups = sim_featurized
    combined = ensemble(
        list(module_models), weights="fitted", groups=groups.iloc[:50], n_splits=3
    )
    with pytest.raises(ProbemapError, match="groups= has only"):
        combined.fit(table.features, labels)


def test_a_duplicated_row_index_is_caught(sim_featurized, module_models):
    table, labels, groups = sim_featurized
    frame = table.features.iloc[:100].copy()
    frame.index = [0] * 100
    combined = ensemble(
        list(module_models), weights="fitted", groups=groups, n_splits=3
    )
    with pytest.raises(ProbemapError, match="repeats a value"):
        combined.fit(frame, labels.iloc[:100])


def test_a_non_integer_row_index_is_caught(sim_featurized, module_models):
    table, labels, groups = sim_featurized
    frame = table.features.iloc[:100].copy()
    frame.index = [f"row{i}" for i in range(100)]
    combined = ensemble(
        list(module_models), weights="fitted", groups=groups, n_splits=3
    )
    with pytest.raises(ProbemapError, match="rather than integer positions"):
        combined.fit(frame, labels.iloc[:100])


def test_groups_with_missing_values_are_refused():
    with pytest.raises(ProbemapError, match="missing value"):
        ensemble(
            [ConstantPredictor(0.2), ConstantPredictor(0.8)],
            weights="fitted",
            groups=pd.Series(["a", None, "b"]),
        )


def test_one_inner_fold_is_not_a_cross_validation():
    with pytest.raises(ProbemapError, match="not a cross-validation"):
        ensemble(
            [ConstantPredictor(0.2), ConstantPredictor(0.8)],
            weights="fitted",
            groups=pd.Series(["a", "b"]),
            n_splits=1,
        )


def test_a_single_rna_cannot_support_fitted_weights(sim_featurized, module_models):
    """Mirrors ``evaluate``'s refusal: one group cannot be split by group."""
    table, labels, groups = sim_featurized
    only = groups == groups.iloc[0]
    frame = table.features[only.to_numpy()]
    combined = ensemble(
        list(module_models), weights="fitted", groups=groups, n_splits=3
    )
    with pytest.raises(ProbemapError, match="at least 2 RNAs"):
        combined.fit(frame, labels[only.to_numpy()])


def test_names_must_line_up_with_the_models():
    with pytest.raises(ProbemapError, match="names for"):
        ensemble(
            [ConstantPredictor(0.2), ConstantPredictor(0.8)], names=["only one"]
        )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def test_describe_names_the_method_the_weights_and_the_modules(module_models):
    combined = ensemble(list(module_models), names=["reactivity", "sequence"])
    description = combined.describe()
    assert "ensemble/weighted_average" in description
    assert "2 members" in description
    assert "uniform(0.500, 0.500)" in description
    assert "reactivity" in description and "seqcontext" in description


def test_weight_table_lists_one_row_per_member(module_models):
    table = ensemble(list(module_models)).weight_table()
    assert list(table.columns) == ["member", "weight", "modules"]
    assert len(table) == 2
    assert table["weight"].sum() == pytest.approx(1.0)


def test_format_mentions_the_weight_fit_once_there_is_one(
    sim_featurized, module_models
):
    table, labels, groups = sim_featurized
    combined = ensemble(
        list(module_models), weights="fitted", groups=groups, n_splits=3
    ).fit(table.features, labels)
    rendered = combined.format()
    assert "ENSEMBLE" in rendered
    assert "ENSEMBLE WEIGHT FIT" in rendered
    assert "Leakage    : 0" in rendered


def test_mode_is_the_third_of_the_three_arrangements(module_models):
    assert ensemble(list(module_models)).mode == "ensemble"
    assert module_models[0].mode == "independent"


def test_default_inner_splits_match_evaluate():
    from probemap.evaluate import DEFAULT_N_SPLITS

    assert DEFAULT_INNER_SPLITS == DEFAULT_N_SPLITS


def test_the_public_factory_returns_the_documented_class():
    combined = ensemble([ConstantPredictor(0.2), ConstantPredictor(0.8)])
    assert isinstance(combined, WeightedAverageEnsemble)
    assert combined.classes_.tolist() == [0, 1]


def test_an_ensemble_of_fitted_models_can_predict_without_being_fit(
    module_models,
):
    """``is_fitted`` asks "can this predict now", not "was fit() called"."""
    combined = ensemble(list(module_models))
    assert combined.is_fitted is True
    assert combined.was_fit is False


def test_an_ensemble_awaiting_fitted_weights_is_not_ready(sim_featurized):
    _, _, groups = sim_featurized
    combined = ensemble(
        [ConstantPredictor(0.2), ConstantPredictor(0.8)],
        weights="fitted",
        groups=groups,
    )
    assert combined.is_fitted is False


def test_nested_ensembles_are_just_another_member(sim_featurized, module_models):
    """An ensemble satisfies the member interface, so it can be one."""
    table, _, _ = sim_featurized
    inner = ensemble(list(module_models))
    outer = ensemble([inner, ReactivityThresholdBaseline()])
    positive = outer.predict_proba(table.features)[:, 1]
    expected = 0.5 * inner.predict_proba(table.features)[:, 1] + 0.5 * (
        member_positive(ReactivityThresholdBaseline(), table.features)
    )
    assert positive == pytest.approx(expected)


def test_weights_are_a_partition_of_one_for_every_member_count():
    for count in (2, 3, 5):
        combined = ensemble([ConstantPredictor(0.5) for _ in range(count)])
        assert float(np.sum(combined.weights_)) == pytest.approx(1.0)
        assert len(set(np.round(combined.weights_, 12))) == 1
