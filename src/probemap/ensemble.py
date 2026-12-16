"""``ensemble()`` -- weighted averaging of separately-trained models (SPEC 6.2).

What this is, and the one thing it is not
-----------------------------------------
SPEC 6.1 defines three ways to use several feature modules:

* *independent* -- one :func:`~probemap.train.train` call, one module;
* *mixed* -- one ``train`` call, several modules concatenated;
* *ensemble* -- several ``train`` calls, combined here.

This module is the third. It takes already-trained per-module models and
averages their **predicted probabilities** with non-negative weights that sum
to one. That is the entire MVP.

**Stacking is out of scope** -- SPEC 6.2 says so explicitly, and the line is
worth stating precisely because the two are easy to confuse. Fitting weights
over per-model *out-of-fold probabilities* is weighted averaging with a
learned mixing coefficient, and is what SPEC 6.2 asks for. Training a
meta-learner on the raw *feature columns*, or on probabilities plus features,
or with per-row gating, is stacking and is not implemented. The only thing
``w`` ever sees here is a ``(n_rows, n_models)`` matrix of probabilities.

Three weightings
----------------
``weights=`` takes one of:

* ``"uniform"`` (the default) -- every model counts equally;
* a sequence of numbers -- fixed weights you chose, normalized to sum to one;
* ``"fitted"`` -- weights estimated from data, as described next.

Why fitted weights must be out-of-fold, and grouped
---------------------------------------------------
A fitted weight says "how much should I trust this model on RNAs it has not
seen". Estimating it from predictions the models made on their *own training
rows* answers a different question -- how well each model memorized -- and
whichever model overfits hardest wins the weight. The ensemble then looks
better than it is, for exactly the reason this package reports a threshold
baseline everywhere: an inflated number that nobody can see is inflated.

So :meth:`WeightedAverageEnsemble.fit` never fits weights on in-sample
predictions. It runs its own **inner grouped cross-validation** over the rows
it was given, collects each model's out-of-fold probability for every row, and
solves for ``w`` on that matrix. Only then are the member models refit on all
of those rows.

The inner split is grouped by ``rna_id``, like every other split in this
package (SPEC 6.3) and for the same reason: nucleotides from one RNA share a
helix, a normalization factor and a reference structure, so a per-nucleotide
split would let a model be graded on the other half of an RNA it had just
learned. The grouping is re-checked on every inner fold and recorded on
:class:`WeightFit`, so a reader can confirm it without rerunning anything.

Because :func:`probemap.evaluate.evaluate` hands ``fit`` only a feature matrix
and labels, the ensemble has to be *told* the RNA of each row up front --
``ensemble(..., groups=table.index["rna_id"])``. See
:meth:`WeightedAverageEnsemble.resolve_groups` for how a per-fold slice is
mapped back onto that series, and for the error raised when it cannot be.

The optimizer, and why this one
-------------------------------
Both losses are minimized over the probability simplex ``{w >= 0, sum w = 1}``
by **projected gradient descent with an exact Euclidean projection onto the
simplex** (Duchi et al. 2008) and a backtracking proximal-gradient step.

The constraint set is the requirement, not a detail: weights must be
non-negative (a negative weight means "predict the opposite of this model",
which is not averaging) and sum to one (so the output is still a probability
and the weights read as shares). Projected gradient enforces both *exactly at
every iterate*, which is why it is used in preference to the obvious
alternative -- running :func:`scipy.optimize.nnls` and dividing by the sum.
That alternative solves an unconstrained-scale problem and then moves the
answer, so what it returns is not the minimizer of the problem that was
posed. It would also add SciPy, which this package keeps optional.

Both objectives are convex in ``w`` (``P @ w`` is linear, and squared error and
log loss are convex in their argument), so the projected gradient converges to
a global optimum; ``tests/test_ensemble.py`` checks it against a brute-force
grid.

* ``weight_loss="squared"`` (default) -- constrained least squares,
  ``min ||P w - y||^2 / n``. The SPEC's first suggestion, scale-free and with
  no sensitivity to near-0/1 probabilities.
* ``weight_loss="logistic"`` -- ``min`` mean log loss of ``P @ w``. The SPEC's
  second suggestion. Punishes a confident wrong model harder, and therefore
  cares about calibration, which leads to the caveat below.

A caveat about averaging probabilities
--------------------------------------
Weighted averaging assumes the numbers being averaged are on a common scale.
A gradient-boosted model's ``predict_proba`` is roughly calibrated; the
:class:`~probemap.baseline.ReactivityThresholdBaseline`'s is a logistic squash
of a distance from a cutoff and is *not* calibrated at all -- it is monotone
in reactivity, which is all AUROC and AUPRC need, but its 0.8 does not mean
what a model's 0.8 means. Averaging the two is still well-defined and still
ranks sensibly, but a weight fitted against log loss will partly be paying for
miscalibration rather than for skill. Prefer ``weight_loss="squared"`` when a
member is uncalibrated, and read a weight as "share of the average", never as
"probability this model is right".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from .errors import ProbemapError
from .evaluate import GROUP_COLUMN, binary_metrics, positive_scores
from .featurize import FeatureTable

#: Combination rules implemented. SPEC 6.2 asks for exactly one for the MVP.
METHODS = ("weighted_average",)

#: Names that mean "stacking". Caught by name so the refusal can say *why*
#: rather than listing legal values and leaving the reader to guess.
_STACKING_ALIASES = (
    "stacking",
    "stack",
    "stacked",
    "blending",
    "blend",
    "meta",
    "meta_learner",
    "metalearner",
    "super_learner",
)

#: Losses available for ``weights="fitted"``.
WEIGHT_LOSSES = ("squared", "logistic")

#: Inner grouped folds used to produce out-of-fold probabilities for weight
#: fitting. Matches :data:`probemap.evaluate.DEFAULT_N_SPLITS`.
DEFAULT_INNER_SPLITS = 5

#: Probabilities are clipped into this range before a log is taken.
_LOG_EPS = 1e-12


# --------------------------------------------------------------------------
# The simplex
# --------------------------------------------------------------------------

def project_onto_simplex(vector: np.ndarray) -> np.ndarray:
    """Euclidean projection of ``vector`` onto ``{w >= 0, sum(w) == 1}``.

    The exact O(k log k) algorithm of Duchi, Shalev-Shwartz, Singer and
    Chandra (2008), "Efficient projections onto the l1-ball for learning in
    high dimensions": sort descending, find the largest prefix whose
    water-filling level keeps every member positive, subtract that level and
    clip. Exact, not iterative, so the returned point satisfies both
    constraints to floating-point precision.

    Parameters
    ----------
    vector:
        Any real vector, length >= 1.

    Returns
    -------
    numpy.ndarray
        The closest point of the simplex, in the same order.
    """
    v = np.asarray(vector, dtype=float).ravel()
    if v.size == 0:
        raise ProbemapError("Cannot project an empty vector onto the simplex.")
    if not np.all(np.isfinite(v)):
        raise ProbemapError(
            "The weight update contained NaN or infinity, so it cannot be "
            "projected onto the simplex. This usually means a member model "
            "emitted non-finite probabilities."
        )
    if v.size == 1:
        return np.ones(1)
    ordered = np.sort(v)[::-1]
    cumulative = np.cumsum(ordered)
    counts = np.arange(1, v.size + 1)
    positive = ordered - (cumulative - 1.0) / counts > 0
    rho = int(np.flatnonzero(positive)[-1])
    theta = (cumulative[rho] - 1.0) / float(rho + 1)
    projected = np.maximum(v - theta, 0.0)
    total = projected.sum()
    if total <= 0:  # pragma: no cover - unreachable for finite input
        return np.full(v.size, 1.0 / v.size)
    return projected / total


# --------------------------------------------------------------------------
# Objectives, both convex in w
# --------------------------------------------------------------------------

def _squared_objective(
    P: np.ndarray, y: np.ndarray, w: np.ndarray
) -> tuple[float, np.ndarray]:
    """``||P w - y||^2 / n`` and its gradient. Constrained least squares."""
    residual = P @ w - y
    value = float(residual @ residual) / len(y)
    gradient = (2.0 / len(y)) * (P.T @ residual)
    return value, gradient


def _logistic_objective(
    P: np.ndarray, y: np.ndarray, w: np.ndarray
) -> tuple[float, np.ndarray]:
    """Mean log loss of ``P @ w`` and its gradient.

    This is logistic *regression on the probability scale* with the simplex
    constraint, not a logistic model on logits: the mixed probability is
    ``P @ w`` directly, so the fitted ``w`` is still a set of averaging
    shares. Probabilities are clipped away from 0 and 1 before the log, which
    also bounds the gradient.
    """
    p = np.clip(P @ w, _LOG_EPS, 1.0 - _LOG_EPS)
    value = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p)))
    per_row = (p - y) / (p * (1.0 - p)) / len(y)
    return value, P.T @ per_row


_OBJECTIVES: dict[str, Callable[..., tuple[float, np.ndarray]]] = {
    "squared": _squared_objective,
    "logistic": _logistic_objective,
}


@dataclass
class WeightFit:
    """Everything about one weight-fitting run, including its provenance.

    The audit fields are not decoration. ``n_inner_overlaps`` is the claim
    that the out-of-fold probabilities were produced by a grouped split and is
    zero in any valid fit; ``oof_auroc`` lets a reader see which model the
    weights were reacting to; ``converged`` says whether the reported weights
    are the optimizer's answer or where it ran out of iterations.

    Attributes
    ----------
    weights:
        The fitted weights, non-negative and summing to 1.
    loss:
        ``"squared"`` or ``"logistic"``.
    objective:
        Final value of that loss.
    uniform_objective:
        The same loss at uniform weights -- the thing fitting has to beat.
    n_iter, converged:
        Optimizer state.
    n_rows, n_groups, n_inner_splits:
        Size of the out-of-fold matrix the weights were fitted on.
    n_inner_overlaps:
        RNAs appearing in both sides of any inner fold. **Zero**, by
        construction and by check.
    inner_test_groups:
        The RNAs held out by each inner fold, kept as evidence.
    oof_auroc:
        Each member's own AUROC over the out-of-fold matrix.
    """

    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    loss: str = "squared"
    objective: float = float("nan")
    uniform_objective: float = float("nan")
    n_iter: int = 0
    converged: bool = False
    n_rows: int = 0
    n_groups: int = 0
    n_inner_splits: int = 0
    n_inner_overlaps: int = 0
    inner_test_groups: list[list[str]] = field(default_factory=list)
    oof_auroc: list[float] = field(default_factory=list)
    member_names: list[str] = field(default_factory=list)

    def table(self) -> pd.DataFrame:
        """One row per member: name, fitted weight, and its own OOF AUROC."""
        return pd.DataFrame(
            {
                "member": self.member_names,
                "weight": list(self.weights),
                "oof_auroc": self.oof_auroc,
            }
        )

    def format(self) -> str:
        """Readable multi-line summary, in the style of the other reports."""
        rule = "-" * 68
        lines = [rule, "ENSEMBLE WEIGHT FIT", rule]
        lines += [
            f"Loss       : {self.loss} (minimized over the probability simplex)",
            f"Objective  : {self.objective:.6f}  (uniform weights: "
            f"{self.uniform_objective:.6f})",
            f"Optimizer  : projected gradient, {self.n_iter} iteration(s), "
            f"{'converged' if self.converged else 'STOPPED AT LIMIT'}",
            f"Fitted on  : {self.n_rows} out-of-fold rows from "
            f"{self.n_inner_splits} inner fold(s) grouped by {GROUP_COLUMN!r} "
            f"over {self.n_groups} RNA(s)",
            f"Leakage    : {self.n_inner_overlaps} RNA(s) on both sides of an "
            "inner fold (must be 0)",
            "",
        ]
        for name, weight, auroc in zip(
            self.member_names, self.weights, self.oof_auroc
        ):
            lines.append(f"  {weight:6.4f}  (oof AUROC {auroc:.4f})  {name}")
        lines.append(rule)
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.format()


def fit_simplex_weights(
    probabilities: np.ndarray,
    labels: np.ndarray,
    loss: str = "squared",
    *,
    max_iter: int = 500,
    tol: float = 1e-12,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Minimize ``loss`` over ``{w >= 0, sum w = 1}`` by projected gradient.

    Parameters
    ----------
    probabilities:
        ``(n_rows, n_models)`` matrix. For an honest fit these must be
        **out-of-fold** probabilities; this function cannot tell, which is why
        the caller that builds them --
        :meth:`WeightedAverageEnsemble.out_of_fold_probabilities` -- is the
        one that enforces it.
    labels:
        Binary 0/1 labels, one per row.
    loss:
        ``"squared"`` or ``"logistic"``; see the module docstring.
    max_iter, tol:
        Iteration cap and the step/objective change below which the search
        stops.

    Returns
    -------
    (numpy.ndarray, dict)
        The weights, and ``{"objective", "uniform_objective", "n_iter",
        "converged"}``.

    Notes
    -----
    Starts from uniform weights, so if the search makes no progress the answer
    degrades to the documented default rather than to something arbitrary.
    Each accepted step satisfies the proximal-gradient sufficient-decrease
    condition, so the objective is monotone non-increasing.
    """
    if loss not in _OBJECTIVES:
        raise ProbemapError(
            f"Unknown weight_loss {loss!r}. Available: {list(WEIGHT_LOSSES)} "
            "('squared' is constrained least squares, 'logistic' minimizes "
            "log loss; SPEC 6.2 suggests either)."
        )
    P = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=float)
    if P.ndim != 2:
        raise ProbemapError(
            f"The probability matrix must be 2-D (n_rows, n_models); got "
            f"shape {P.shape}."
        )
    if len(y) != P.shape[0]:
        raise ProbemapError(
            f"Got {len(y)} labels for {P.shape[0]} rows of probabilities."
        )
    if not np.all(np.isfinite(P)):
        raise ProbemapError(
            "The out-of-fold probability matrix contains NaN or infinity, so "
            "weights cannot be fitted from it."
        )

    objective = _OBJECTIVES[loss]
    n_models = P.shape[1]
    w = np.full(n_models, 1.0 / n_models)
    value, gradient = objective(P, y, w)
    uniform_value = value

    step = 1.0
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        accepted = False
        candidate = w
        new_value = value
        new_gradient = gradient
        for _ in range(60):
            candidate = project_onto_simplex(w - step * gradient)
            new_value, new_gradient = objective(P, y, candidate)
            shift = candidate - w
            # Proximal-gradient sufficient decrease: the quadratic model of
            # the objective at `w` with curvature 1/step must dominate.
            bound = (
                value
                + gradient @ shift
                + 0.5 / step * float(shift @ shift)
                + 1e-15
            )
            if new_value <= bound:
                accepted = True
                break
            step *= 0.5
        if not accepted:  # pragma: no cover - step underflowed; w is optimal
            converged = True
            break
        moved = float(np.linalg.norm(candidate - w))
        improvement = value - new_value
        w, value, gradient = candidate, new_value, new_gradient
        if moved <= tol or abs(improvement) <= tol:
            converged = True
            break
        step *= 2.0

    # No final projection. Every accepted iterate is already the output of
    # project_onto_simplex, and the starting point is uniform, so `w` is
    # feasible by construction. A tidying projection here would be harmless
    # on correct code and would quietly repair an optimizer that had stopped
    # enforcing the constraint -- i.e. it would hide the one bug the
    # constraint tests exist to catch.
    return w, {
        "objective": float(value),
        "uniform_objective": float(uniform_value),
        "n_iter": int(iterations),
        "converged": bool(converged),
    }


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _frame_of(X: pd.DataFrame | FeatureTable) -> pd.DataFrame:
    """Accept a ``FeatureTable`` or a plain feature ``DataFrame``."""
    frame = X.features if isinstance(X, FeatureTable) else X
    if not isinstance(frame, pd.DataFrame):
        raise ProbemapError(
            f"An ensemble predicts on a FeatureTable or a DataFrame, not "
            f"{type(X).__name__}."
        )
    return frame


def _binary_labels(y: Any, n_rows: int) -> np.ndarray:
    """Coerce labels to 0/1 and check they line up with the rows."""
    if y is None:
        raise ProbemapError(
            "ensemble.fit() needs labels: the member models are refit on "
            "them, and fitted weights are estimated from them."
        )
    array = np.asarray(y.to_numpy() if isinstance(y, pd.Series) else y)
    if array.dtype == bool:
        array = array.astype(int)
    if array.ndim != 1:
        raise ProbemapError(
            f"Labels must be one-dimensional; got shape {array.shape}."
        )
    if len(array) != n_rows:
        raise ProbemapError(
            f"Got {len(array)} labels for {n_rows} nucleotides. They must "
            "line up row for row."
        )
    array = array.astype(int)
    unique = set(np.unique(array).tolist())
    if not unique <= {0, 1}:
        raise ProbemapError(
            f"Both probemap tasks are binary (SPEC 3), so labels must be 0/1 "
            f"or False/True; found {sorted(unique)[:8]}."
        )
    if len(unique) < 2:
        raise ProbemapError(
            "Every label handed to the ensemble is the same class, so neither "
            "the member models nor the weights have anything to learn."
        )
    return array


def _unfitted_member(model: Any, position: int, total: int) -> Any:
    """A fresh, unfitted copy of one member."""
    if hasattr(model, "clone_unfitted"):
        return model.clone_unfitted()
    if hasattr(model, "get_params"):
        from sklearn.base import clone  # noqa: PLC0415

        return clone(model)
    raise ProbemapError(
        f"Ensemble member {position + 1} of {total} "
        f"({type(model).__name__}) cannot be refit, because it has neither "
        "clone_unfitted() nor the scikit-learn get_params() interface. Every "
        "member must be refittable: evaluate() refits the whole ensemble on "
        "each fold's training RNAs, and weight fitting refits each member on "
        "each inner fold. Give it a clone_unfitted() returning an unfitted "
        "copy."
    )


def _member_is_unfitted(model: Any) -> bool:
    """True only when a member *definitely* has not been fitted."""
    backend = getattr(model, "backend", None)
    if backend is not None and hasattr(backend, "is_fitted"):
        return not bool(backend.is_fitted)
    if hasattr(model, "is_fitted"):
        return not bool(model.is_fitted)
    return False


def _describe_member(model: Any, position: int) -> str:
    """A short label for one member, for reports and error messages."""
    if callable(getattr(model, "describe", None)):
        return str(model.describe())
    modules = getattr(model, "modules", None)
    if modules:
        return f"{type(model).__name__} modules={list(modules)}"
    return f"{type(model).__name__} #{position + 1}"


# --------------------------------------------------------------------------
# The ensemble
# --------------------------------------------------------------------------

class WeightedAverageEnsemble:
    """Several trained models, combined as a weighted average of probabilities.

    Implements :class:`probemap.train.Predictor` -- ``fit`` /
    ``predict_proba`` / ``clone_unfitted`` -- so
    :func:`probemap.evaluate.evaluate` cross-validates it through the
    **identical call** it uses for a single :func:`~probemap.train.train`
    output or for the threshold baseline (SPEC 6.3). Nothing in ``evaluate``
    knows this class exists.

    Build one with :func:`ensemble` rather than calling this constructor.

    Attributes
    ----------
    models:
        The members as supplied. Never mutated: :meth:`fit` fits *clones* and
        keeps them in ``models_``, so cross-validating an ensemble does not
        quietly refit the caller's models on a fold's worth of data.
    models_:
        The members actually used by :meth:`predict_proba`. ``None`` until
        :meth:`fit` runs, at which point predictions use the clones.
    weights_:
        The weights in force. ``None`` for ``weights="fitted"`` before
        :meth:`fit`, which is the one state in which predicting is refused.
    weight_fit_:
        The :class:`WeightFit` from the most recent fitting run, or ``None``.
    was_fit:
        Whether :meth:`fit` has been called on *this* object. Distinct from
        :attr:`is_fitted`, which asks whether it can predict.
    """

    def __init__(
        self,
        models: Sequence[Any],
        method: str = "weighted_average",
        *,
        weights: Any = "uniform",
        weight_loss: str = "squared",
        groups: Any = None,
        n_splits: int = DEFAULT_INNER_SPLITS,
        stratified: bool = True,
        shuffle: bool = True,
        random_state: int | None = 0,
        task: str | None = None,
        names: Sequence[str] | None = None,
        weight_log: list | None = None,
        max_iter: int = 500,
    ) -> None:
        self.models = list(models)
        self.method = _check_method(method)
        self.weight_loss = _check_weight_loss(weight_loss)
        self.n_splits = int(n_splits)
        self.stratified = bool(stratified)
        self.shuffle = bool(shuffle)
        self.random_state = random_state
        self.task = task
        self.max_iter = int(max_iter)
        self.weight_log = weight_log

        _check_members(self.models)
        self.names = _check_names(names, self.models)
        self.groups = _as_group_series(groups)

        self.weight_mode, self.weights_config = _check_weights(
            weights, len(self.models)
        )
        if self.weight_mode == "fitted" and self.groups is None:
            raise ProbemapError(
                "weights='fitted' needs groups= -- the RNA each row came "
                "from. Weights are fitted on out-of-fold probabilities from "
                "an inner cross-validation, and SPEC 6.3 requires every split "
                "in this package to be grouped by "
                f"{GROUP_COLUMN!r}; probemap will not fall back to an "
                "ungrouped split, because weights fitted on a per-nucleotide "
                "split are fitted on half-memorized RNAs. Pass "
                f"groups=table.index[{GROUP_COLUMN!r}], aligned row for row "
                "with the data you will evaluate on."
            )
        if self.n_splits < 2:
            raise ProbemapError(
                f"n_splits={self.n_splits} is not a cross-validation. The "
                "inner split that produces out-of-fold probabilities for "
                "weight fitting needs at least 2 folds."
            )

        self.classes_ = np.array([0, 1])
        self.models_: list[Any] | None = None
        self.weights_: np.ndarray | None = (
            None if self.weight_mode == "fitted" else self.weights_config
        )
        self.weight_fit_: WeightFit | None = None
        self.was_fit = False
        self.n_train = 0

    @property
    def is_fitted(self) -> bool:
        """Whether this ensemble can predict *now*.

        Deliberately not "has ``fit`` been called". An ensemble assembled from
        models that :func:`~probemap.train.train` already fitted, with uniform
        or explicit weights, is ready to predict without ``fit`` ever running
        -- that is the ordinary way to use it. The two things that would stop
        it are no weights (``weights="fitted"``, not yet fitted) and a member
        that is itself unfitted. ``was_fit`` records the other question.

        A nested ensemble is a member like any other, so this is what makes
        ``ensemble([ensemble([a, b]), c])`` work.
        """
        if self.weights_ is None:
            return False
        members = self.models_ if self.models_ is not None else self.models
        return not any(_member_is_unfitted(model) for model in members)

    # -- the Predictor interface ------------------------------------------

    def fit(self, X: pd.DataFrame | FeatureTable, y: Any = None):
        """Fit the ensemble on ``X`` / ``y`` and return ``self``.

        In order:

        1. If ``weights="fitted"``, run an inner cross-validation **grouped by
           rna_id over these rows only**, collect each member's out-of-fold
           probabilities, and solve for the weights on that matrix.
        2. Refit a clone of every member on all of ``X`` / ``y``.

        Step 1 strictly precedes step 2 and uses its own clones, so no weight
        is ever estimated from a prediction a model made about a row it was
        trained on. Nothing outside ``X`` is touched, which is what makes this
        safe to call from inside :func:`probemap.evaluate.evaluate`: a fold's
        test RNAs are invisible here.

        The caller's own model objects are not modified.
        """
        frame = _frame_of(X)
        labels = _binary_labels(y, len(frame))

        if self.weight_mode == "fitted":
            groups = self.resolve_groups(frame)
            self.weight_fit_ = self._fit_weights(frame, labels, groups)
            self.weights_ = self.weight_fit_.weights
            if self.weight_log is not None:
                self.weight_log.append(self.weight_fit_)
        else:
            self.weights_ = self.weights_config

        fitted: list[Any] = []
        for position, model in enumerate(self.models):
            member = _unfitted_member(model, position, len(self.models))
            member.fit(frame, labels)
            fitted.append(member)
        self.models_ = fitted
        self.was_fit = True
        self.n_train = len(frame)
        return self

    def predict_proba(self, X: pd.DataFrame | FeatureTable) -> np.ndarray:
        """``(n_samples, 2)`` probabilities, column 1 = positive class."""
        positive = self.average_probability(X)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: pd.DataFrame | FeatureTable) -> np.ndarray:
        """Hard class labels at a 0.5 probability cutoff."""
        return (self.average_probability(X) >= 0.5).astype(int)

    def clone_unfitted(self) -> WeightedAverageEnsemble:
        """An unfitted copy carrying the same recipe.

        Every member is cloned unfitted, and -- the part that matters --
        **fitted weights are not carried over**. A clone of an ensemble whose
        weights were fitted on the whole dataset starts with no weights and
        refits them from its own fold's rows. Copying them instead would hand
        every cross-validation fold a weight vector that had already seen that
        fold's test RNAs, which is precisely the leak this module exists to
        avoid.
        """
        weights: Any
        if self.weight_mode == "fitted":
            weights = "fitted"
        elif self.weight_mode == "uniform":
            weights = "uniform"
        else:
            weights = np.array(self.weights_config, dtype=float)
        return WeightedAverageEnsemble(
            models=[
                _unfitted_member(model, position, len(self.models))
                for position, model in enumerate(self.models)
            ],
            method=self.method,
            weights=weights,
            weight_loss=self.weight_loss,
            groups=self.groups,
            n_splits=self.n_splits,
            stratified=self.stratified,
            shuffle=self.shuffle,
            random_state=self.random_state,
            task=self.task,
            names=list(self.names),
            weight_log=self.weight_log,
            max_iter=self.max_iter,
        )

    # -- combination -------------------------------------------------------

    def member_probabilities(
        self, X: pd.DataFrame | FeatureTable
    ) -> np.ndarray:
        """``(n_rows, n_models)`` positive-class probabilities, one column each.

        Each member selects its own feature columns out of ``X``
        (:meth:`probemap.train.TrainedModel.predict_proba` does the
        reselection), which is what lets a model trained on ``["reactivity"]``
        and one trained on ``["seqcontext"]`` be combined even though they
        consume disjoint columns: hand the ensemble the full table and every
        member takes the part it was trained on.
        """
        frame = _frame_of(X)
        members = self.models_ if self.models_ is not None else self.models
        columns = []
        for position, model in enumerate(members):
            name = self.names[position]
            if _member_is_unfitted(model):
                raise ProbemapError(
                    f"Ensemble member {position + 1} of {len(members)} "
                    f"({name}) has not been fitted, so it cannot contribute a "
                    "probability. Either pass models returned by train() "
                    "(which are fitted), or call ensemble.fit(X, y) -- "
                    "evaluate() does that for you on every fold."
                )
            scores = np.asarray(positive_scores(model, frame), dtype=float)
            if scores.shape != (len(frame),):
                raise ProbemapError(
                    f"Ensemble member {position + 1} of {len(members)} "
                    f"({name}) returned {scores.shape} scores for "
                    f"{len(frame)} rows. Every member must predict on the "
                    "same rows, in the same order, for a row-wise average to "
                    "mean anything."
                )
            if not np.all(np.isfinite(scores)):
                bad = int((~np.isfinite(scores)).sum())
                raise ProbemapError(
                    f"Ensemble member {position + 1} ({name}) returned {bad} "
                    f"non-finite score(s) out of {len(scores)}."
                )
            if scores.min() < -1e-9 or scores.max() > 1 + 1e-9:
                raise ProbemapError(
                    f"Ensemble member {position + 1} ({name}) returned scores "
                    f"in [{scores.min():.4g}, {scores.max():.4g}], which are "
                    "not probabilities. SPEC 6.2 averages predicted "
                    "*probabilities*; a member exposing only a "
                    "decision_function has no common scale with the others "
                    "and must be wrapped in a calibrator first."
                )
            columns.append(np.clip(scores, 0.0, 1.0))
        return np.column_stack(columns)

    def average_probability(self, X: pd.DataFrame | FeatureTable) -> np.ndarray:
        """The weighted average probability of the positive class, 1-D.

        Deliberately *not* called ``decision_values``, which on the
        threshold baseline means a signed distance from a cutoff. This is
        a probability in ``[0, 1]``, which is why :meth:`predict` compares
        it against 0.5 rather than against 0.
        """
        weights = self.effective_weights()
        return self.member_probabilities(X) @ weights

    def effective_weights(self) -> np.ndarray:
        """The weights in force, or an explanation of why there are none."""
        if self.weights_ is None:
            raise ProbemapError(
                "This ensemble was built with weights='fitted' and has not "
                "been fitted yet, so it has no weights to average with. Call "
                "ensemble.fit(features, labels) once to fit them on "
                "out-of-fold probabilities, or hand the ensemble to "
                "evaluate(), which fits it per fold. Use weights='uniform' "
                "if you want to predict without fitting anything."
            )
        return self.weights_

    # -- weight fitting ----------------------------------------------------

    def resolve_groups(self, frame: pd.DataFrame) -> np.ndarray:
        """The RNA of each row of ``frame``, for the inner grouped split.

        ``evaluate`` hands :meth:`fit` a positional slice of the full feature
        table -- ``frame.reset_index(drop=True).iloc[train_idx]`` -- and no
        group column, because a ``FeatureTable`` keeps ``rna_id`` out of its
        feature block. Two ways back to the RNA, in order:

        1. ``frame`` carries an ``rna_id`` column (the plain-DataFrame path
           through ``evaluate``). Use it.
        2. ``frame.index`` holds the row's position in the table ``groups=``
           was taken from, which is exactly what ``.iloc`` preserves. Look the
           groups up by position.

        Raises
        ------
        ProbemapError
            If the index cannot be a positional reference into ``groups`` --
            a non-integer index, duplicate positions, or positions past the
            end. That is a real misalignment, and silently guessing would fit
            the weights on the wrong RNAs.
        """
        if GROUP_COLUMN in frame.columns:
            return np.asarray(frame[GROUP_COLUMN])
        if self.groups is None:  # pragma: no cover - construction forbids it
            raise ProbemapError("This ensemble has no groups= to split on.")

        available = len(self.groups)
        positions = np.asarray(frame.index)
        if positions.dtype.kind not in "iu":
            raise ProbemapError(
                "Cannot tell which RNA each row belongs to. The table has no "
                f"{GROUP_COLUMN!r} column, and its index is "
                f"{positions.dtype} rather than integer positions into the "
                f"groups= series. Pass the features exactly as featurize() "
                "produced them (a default 0..n-1 index), or add an "
                f"{GROUP_COLUMN!r} column."
            )
        if len(positions) > available:
            raise ProbemapError(
                f"{len(positions)} rows were handed to the ensemble but "
                f"groups= has only {available} entries. groups= must cover "
                "the whole featurized table, row for row -- "
                f"groups=table.index[{GROUP_COLUMN!r}] -- not just the subset "
                "being fitted."
            )
        if np.unique(positions).size != positions.size:
            raise ProbemapError(
                "The feature table's index repeats a value, so a row cannot "
                "be matched to its RNA. Reset the index before fitting "
                "(features.reset_index(drop=True)) and pass groups= in that "
                "same order."
            )
        if positions.min() < 0 or positions.max() >= available:
            raise ProbemapError(
                f"Row index runs to {positions.max()} but groups= has "
                f"{available} entries, so at least one row cannot be matched "
                "to an RNA. groups= must line up with the full feature table "
                "that evaluate() was given, in its original row order."
            )
        return self.groups.to_numpy()[positions]

    def out_of_fold_probabilities(
        self,
        frame: pd.DataFrame,
        labels: np.ndarray,
        groups: np.ndarray,
    ) -> tuple[np.ndarray, list[list[str]], int, int]:
        """Each member's probability for every row, from a model that did not
        train on that row's RNA.

        Returns ``(matrix, test_groups_per_fold, n_overlaps, n_splits)``.
        Every row is predicted exactly once, by members refit on the other
        folds only, so the matrix handed to :func:`fit_simplex_weights` is
        out-of-fold by construction rather than by convention.
        """
        group_series = pd.Series(np.asarray(groups)).reset_index(drop=True)
        n_groups = int(group_series.nunique())
        if n_groups < 2:
            raise ProbemapError(
                f"Fitting ensemble weights needs out-of-fold probabilities, "
                f"which need at least 2 RNAs to split between; these rows "
                f"come from {n_groups}. Use weights='uniform' on a "
                "single-RNA dataset, or evaluate on a multi-RNA set such as "
                "data/example/weeks_set (22 RNAs)."
            )
        n_splits = min(self.n_splits, n_groups)

        from sklearn.model_selection import (  # noqa: PLC0415
            GroupKFold,
            StratifiedGroupKFold,
        )

        if self.stratified:
            splitter: Any = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=self.shuffle,
                random_state=self.random_state if self.shuffle else None,
            )
        else:
            try:
                splitter = GroupKFold(
                    n_splits=n_splits,
                    shuffle=self.shuffle,
                    random_state=self.random_state if self.shuffle else None,
                )
            except TypeError:  # pragma: no cover - scikit-learn < 1.6
                splitter = GroupKFold(n_splits=n_splits)

        matrix = np.full((len(frame), len(self.models)), np.nan)
        test_groups: list[list[str]] = []
        overlaps = 0

        for fold, (train_idx, test_idx) in enumerate(
            splitter.split(frame, labels, groups=group_series), start=1
        ):
            train_rnas = set(group_series.iloc[train_idx].unique().tolist())
            test_rnas = set(group_series.iloc[test_idx].unique().tolist())
            shared = sorted(train_rnas & test_rnas)
            overlaps += len(shared)
            if shared:  # pragma: no cover - the splitter guarantees otherwise
                raise ProbemapError(
                    f"Inner weight-fitting fold {fold}: {len(shared)} RNA(s) "
                    f"are in both halves ({shared[:5]}). Weights fitted on "
                    "that matrix would be fitted on half-memorized RNAs."
                )
            test_groups.append(sorted(test_rnas))

            fold_labels = labels[train_idx]
            if len(set(fold_labels.tolist())) < 2:
                raise ProbemapError(
                    f"Inner weight-fitting fold {fold} has a single label "
                    "class in its training half, so the member models cannot "
                    "be refit on it. This usually means the RNAs are strongly "
                    "class-imbalanced; try a smaller n_splits on ensemble()."
                )

            train_frame = frame.iloc[train_idx]
            test_frame = frame.iloc[test_idx]
            for position, model in enumerate(self.models):
                member = _unfitted_member(model, position, len(self.models))
                member.fit(train_frame, fold_labels)
                scores = np.asarray(
                    positive_scores(member, test_frame), dtype=float
                )
                if scores.shape != (len(test_idx),):
                    raise ProbemapError(
                        f"Inner fold {fold}: member {position + 1} "
                        f"({self.names[position]}) returned {scores.shape} "
                        f"scores for {len(test_idx)} rows."
                    )
                matrix[test_idx, position] = scores

        unpredicted = int(np.isnan(matrix).any(axis=1).sum())
        if unpredicted:  # pragma: no cover - every row is in exactly one fold
            raise ProbemapError(
                f"{unpredicted} row(s) got no out-of-fold probability, so the "
                "weight fit would be on an incomplete matrix."
            )
        return matrix, test_groups, overlaps, n_splits

    def _fit_weights(
        self,
        frame: pd.DataFrame,
        labels: np.ndarray,
        groups: np.ndarray,
    ) -> WeightFit:
        matrix, test_groups, overlaps, n_splits = (
            self.out_of_fold_probabilities(frame, labels, groups)
        )
        weights, info = fit_simplex_weights(
            matrix,
            labels,
            loss=self.weight_loss,
            max_iter=self.max_iter,
        )
        return WeightFit(
            weights=weights,
            loss=self.weight_loss,
            objective=info["objective"],
            uniform_objective=info["uniform_objective"],
            n_iter=info["n_iter"],
            converged=info["converged"],
            n_rows=len(frame),
            n_groups=int(pd.Series(groups).nunique()),
            n_inner_splits=n_splits,
            n_inner_overlaps=overlaps,
            inner_test_groups=test_groups,
            oof_auroc=[
                binary_metrics(labels, matrix[:, position]).auroc
                for position in range(matrix.shape[1])
            ],
            member_names=list(self.names),
        )

    # -- reporting ---------------------------------------------------------

    @property
    def modules(self) -> list[str]:
        """Union of the members' feature modules, in first-seen order."""
        seen: list[str] = []
        for model in self.models:
            for module in getattr(model, "modules", []) or []:
                if module not in seen:
                    seen.append(module)
        return seen

    @property
    def mode(self) -> str:
        """``"ensemble"`` -- the third of SPEC 6.1's three arrangements."""
        return "ensemble"

    def weight_table(self) -> pd.DataFrame:
        """One row per member: name, weight, and the member's own modules."""
        weights = (
            self.weights_
            if self.weights_ is not None
            else np.full(len(self.models), np.nan)
        )
        return pd.DataFrame(
            {
                "member": list(self.names),
                "weight": list(weights),
                "modules": [
                    list(getattr(model, "modules", []) or [])
                    for model in self.models
                ],
            }
        )

    def describe(self) -> str:
        """One-line description, used in evaluation reports."""
        if self.weights_ is None:
            shown = f"{self.weight_mode} (not yet fitted)"
        else:
            rendered = ", ".join(f"{value:.3f}" for value in self.weights_)
            shown = f"{self.weight_mode}({rendered})"
        return (
            f"ensemble/{self.method} [{len(self.models)} members] "
            f"weights={shown} modules={self.modules}"
        )

    def format(self) -> str:
        """Readable multi-line summary, including the weight fit if there is one."""
        rule = "=" * 72
        lines = [rule, "ENSEMBLE", rule, self.describe(), ""]
        for name, weight in zip(
            self.names,
            self.weights_
            if self.weights_ is not None
            else [float("nan")] * len(self.names),
        ):
            lines.append(f"  {weight:6.4f}  {name}")
        if self.weight_fit_ is not None:
            lines += ["", self.weight_fit_.format()]
        lines.append(rule)
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.models)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<WeightedAverageEnsemble {self.describe()}>"


# --------------------------------------------------------------------------
# Argument checking
# --------------------------------------------------------------------------

def _check_method(method: Any) -> str:
    if not isinstance(method, str):
        raise ProbemapError(
            f"method must be a string; got {type(method).__name__}."
        )
    key = method.strip().lower()
    if key in METHODS:
        return key
    if key in _STACKING_ALIASES:
        raise ProbemapError(
            f"method={method!r} is stacking, which probemap does not "
            "implement. SPEC 6.2 puts it explicitly out of scope for the MVP: "
            "the ensemble is a weighted average of predicted probabilities "
            "and nothing else, so that the combination logic stays simple "
            "and testable. Use method='weighted_average' with "
            "weights='fitted' if what you want is for the ensemble to favour "
            "the stronger modules -- that fits one weight per model over "
            "out-of-fold probabilities, which is permitted and is the "
            "intended answer."
        )
    raise ProbemapError(
        f"Unknown ensemble method {method!r}. Available: {list(METHODS)}. "
        "SPEC 6.2 implements weighted averaging only for the MVP."
    )


def _check_weight_loss(loss: Any) -> str:
    if not isinstance(loss, str) or loss.strip().lower() not in WEIGHT_LOSSES:
        raise ProbemapError(
            f"Unknown weight_loss {loss!r}. Available: {list(WEIGHT_LOSSES)} "
            "-- 'squared' is the constrained least squares of SPEC 6.2, "
            "'logistic' minimizes log loss over the same simplex."
        )
    return loss.strip().lower()


def _check_members(models: list[Any]) -> None:
    if not models:
        raise ProbemapError(
            "ensemble() needs models to combine and was given none. Pass the "
            "results of two or more train() calls, e.g. "
            "ensemble([train(table, modules=['reactivity'], "
            "backend='sklearn'), train(table, modules=['seqcontext'], "
            "backend='sklearn')])."
        )
    if len(models) == 1:
        raise ProbemapError(
            "ensemble() was given a single model, which is not an ensemble: "
            "any weighting of one model is that model, and averaging would "
            "only hide it behind a wrapper. Pass two or more models (SPEC "
            "6.2 combines several separately-trained per-module models), or "
            "evaluate the model directly -- evaluate() takes a TrainedModel "
            "through the same call."
        )
    for position, model in enumerate(models):
        missing = [
            name
            for name in ("fit", "predict_proba")
            if not callable(getattr(model, name, None))
        ]
        if missing:
            raise ProbemapError(
                f"Ensemble member {position + 1} of {len(models)} "
                f"({type(model).__name__}) is missing {missing}. Members must "
                "satisfy probemap.train.Predictor -- fit, predict_proba and "
                "clone_unfitted -- which a train() result, the reactivity "
                "threshold baseline, and another ensemble all do."
            )


def _check_names(
    names: Sequence[str] | None, models: list[Any]
) -> list[str]:
    if names is None:
        return [
            _describe_member(model, position)
            for position, model in enumerate(models)
        ]
    labels = [str(name) for name in names]
    if len(labels) != len(models):
        raise ProbemapError(
            f"Got {len(labels)} names for {len(models)} models. names= "
            "labels the members in reports, one per model, in order."
        )
    return labels


def _check_weights(weights: Any, n_models: int) -> tuple[str, np.ndarray | None]:
    """Return ``(mode, resolved_weights)``; ``None`` weights mean "fit later"."""
    if weights is None:
        weights = "uniform"
    if isinstance(weights, str):
        key = weights.strip().lower()
        if key == "uniform":
            return "uniform", np.full(n_models, 1.0 / n_models)
        if key in ("fitted", "fit", "learned"):
            return "fitted", None
        raise ProbemapError(
            f"Unknown weights={weights!r}. Use 'uniform' (the default, SPEC "
            "6.2), 'fitted' (estimated from out-of-fold probabilities), or a "
            f"sequence of {n_models} non-negative numbers."
        )

    array = np.asarray(weights, dtype=float).ravel()
    if array.size != n_models:
        raise ProbemapError(
            f"Got {array.size} weight(s) for {n_models} model(s). Explicit "
            "weights must line up with the models, one per model, in the "
            "order they were passed to ensemble()."
        )
    if not np.all(np.isfinite(array)):
        raise ProbemapError("Weights must all be finite numbers.")
    if np.any(array < 0):
        negative = [
            position for position, value in enumerate(array) if value < 0
        ]
        raise ProbemapError(
            f"Weight(s) at position(s) {negative} are negative. SPEC 6.2 "
            "requires non-negative weights summing to 1: a negative weight "
            "means 'predict the opposite of this model', which is no longer "
            "an average. Drop the model instead."
        )
    total = float(array.sum())
    if total <= 0:
        raise ProbemapError(
            "All weights are zero, so every model would be ignored and the "
            "ensemble would predict nothing."
        )
    return "explicit", array / total


# --------------------------------------------------------------------------
# ensemble()
# --------------------------------------------------------------------------

def ensemble(
    models: Sequence[Any],
    method: str = "weighted_average",
    *,
    weights: Any = "uniform",
    weight_loss: str = "squared",
    groups: Any = None,
    n_splits: int = DEFAULT_INNER_SPLITS,
    stratified: bool = True,
    shuffle: bool = True,
    random_state: int | None = 0,
    task: str | None = None,
    names: Sequence[str] | None = None,
    weight_log: list | None = None,
    max_iter: int = 500,
) -> WeightedAverageEnsemble:
    """Combine separately-trained models by weighted probability averaging.

    SPEC 6.2. The result satisfies :class:`probemap.train.Predictor`, so it
    goes through :func:`probemap.evaluate.evaluate` with the **same call
    signature as a single model** -- that is the requirement, and it is why
    nothing in ``evaluate`` had to change to support this.

    Parameters
    ----------
    models:
        Two or more fitted predictors: :func:`~probemap.train.train` results
        (each with its own ``modules`` list), the
        :class:`~probemap.baseline.ReactivityThresholdBaseline`, or anything
        else implementing ``fit`` / ``predict_proba`` / ``clone_unfitted``.
        Members may consume **different feature columns** -- each reselects
        the columns it was trained on -- which is how a ``["reactivity"]``
        model and a ``["seqcontext"]`` model are combined.
    method:
        ``"weighted_average"``, the only rule in the MVP. ``"stacking"`` is
        refused by name, with an explanation (SPEC 6.2).
    weights:
        ``"uniform"`` (default), a sequence of non-negative numbers
        (normalized to sum to 1), or ``"fitted"`` to estimate them from
        out-of-fold probabilities. ``"fitted"`` requires ``groups``.
    weight_loss:
        ``"squared"`` (constrained least squares, the default) or
        ``"logistic"``. Only used when ``weights="fitted"``.
    groups:
        The ``rna_id`` of every row of the feature table this ensemble will be
        fitted or evaluated on, in that table's row order --
        ``table.index["rna_id"]``. Required for ``weights="fitted"``: the
        inner split that produces out-of-fold probabilities is grouped by RNA,
        never by nucleotide.
    n_splits, stratified, shuffle, random_state:
        The inner grouped split used for weight fitting. Defaults mirror
        :func:`probemap.evaluate.evaluate`.
    task:
        ``"paired"`` or ``"binding_site"``, recorded for reporting.
    names:
        Labels for the members in reports. Defaults to each member's
        ``describe()``.
    weight_log:
        An optional list. When given, every weight fit -- including the ones
        that happen inside each cross-validation fold, on clones -- appends
        its :class:`WeightFit` to it. This is the supported way to see what
        weights ``evaluate`` actually learned per fold, since it fits clones
        rather than the object you passed in.
    max_iter:
        Iteration cap for the weight optimizer.

    Returns
    -------
    WeightedAverageEnsemble

    Raises
    ------
    ProbemapError
        For an empty or single-model list, a member missing the predictor
        interface, weights that are negative or do not line up with the
        models, ``weights="fitted"`` without ``groups``, a stacking request,
        or (at predict time) an unfitted member or unfitted weights.

    Examples
    --------
    Two independent per-module models, averaged uniformly, then with weights
    fitted on out-of-fold probabilities::

        reactivity = train(table, task="paired", modules=["reactivity"],
                           backend="sklearn")
        sequence = train(table, task="paired", modules=["seqcontext"],
                         backend="sklearn")

        flat = ensemble([reactivity, sequence])
        print(evaluate(flat, table).format())

        tuned = ensemble([reactivity, sequence], weights="fitted",
                         groups=table.index["rna_id"])
        report = evaluate(tuned, table)          # same call signature
        print(tuned.fit(table.features, table.labels).weight_fit_)
    """
    return WeightedAverageEnsemble(
        models,
        method,
        weights=weights,
        weight_loss=weight_loss,
        groups=groups,
        n_splits=n_splits,
        stratified=stratified,
        shuffle=shuffle,
        random_state=random_state,
        task=task,
        names=names,
        weight_log=weight_log,
        max_iter=max_iter,
    )


def _as_group_series(groups: Any) -> pd.Series | None:
    """Normalize ``groups=`` to a positionally-indexed Series, or ``None``."""
    if groups is None:
        return None
    if isinstance(groups, pd.Series):
        series = groups.reset_index(drop=True)
    else:
        series = pd.Series(np.asarray(groups)).reset_index(drop=True)
    if series.empty:
        raise ProbemapError(
            "groups= is empty. It must give the RNA of every row of the "
            "feature table, in that table's row order."
        )
    if series.isna().any():
        raise ProbemapError(
            f"groups= contains {int(series.isna().sum())} missing value(s). "
            "Every nucleotide must belong to a named RNA for a grouped split "
            "to be possible."
        )
    return series


__all__ = [
    "DEFAULT_INNER_SPLITS",
    "METHODS",
    "WEIGHT_LOSSES",
    "WeightFit",
    "WeightedAverageEnsemble",
    "ensemble",
    "fit_simplex_weights",
    "project_onto_simplex",
]
