"""The reactivity-threshold baseline (SPEC 6.4) -- a classifier that learns nothing.

Why a trivial rule is a required deliverable
--------------------------------------------
SPEC 9.3 makes this a correctness check, not a courtesy. A per-nucleotide
AUROC of 0.75 sounds like a model until you learn that thresholding the raw
reactivity gets 0.74 -- at which point almost all of the apparent skill is a
restatement of the single input feature, and the 28 one-hot sequence columns,
the gradient boosting and the cross-validation harness have bought nearly
nothing. The baseline is what makes a reported number interpretable, so every
example that prints a model score prints this one on the same split.

It also exercises the evaluation path end to end. Because it implements the
same :class:`probemap.train.Predictor` interface as a trained model -- with a
``fit`` that genuinely does nothing -- it goes through the *identical*
:func:`probemap.evaluate.evaluate` call rather than a parallel code path. A
bug in the harness that flattered models would flatter the baseline too, and
show up as a baseline that is implausibly good.

The sign, which is easy to get backwards
----------------------------------------
For **Task A** the direction is fixed by the chemistry. SHAPE and DMS reagents
modify flexible, unconstrained nucleotides; a base-paired nucleotide is held
in a helix and reacts *less*. So:

    low reactivity  ->  unreactive  ->  constrained  ->  BASE-PAIRED (positive)

The score for the positive class is therefore a **decreasing** function of
reactivity -- effectively the negated normalized reactivity. Get it backwards
and AUROC comes out near ``1 - x`` instead of ``x``, which for a genuinely
weak signal looks merely disappointing rather than obviously wrong.

Guard against that with :func:`check_direction`, which inspects an evaluation
report and says so. It does **not** flip the sign for you: an AUROC below 0.5
is information, and silently negating scores until the number looks right is
how a sign error becomes permanent.

For **Task B** the direction is not a given -- protein binding can protect a
site (lower reactivity) or expose it -- so ``direction`` is an explicit
argument with no universally correct value, and the default is the Task A one.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from .errors import ProbemapError
from .featurize import FeatureTable

#: Reactivity columns to look for, in order of preference.
#: ``reactivity_norm`` is what the ``reactivity`` feature module emits;
#: ``reactivity`` is the raw column on a standard :mod:`probemap.io` table.
REACTIVITY_COLUMN_CANDIDATES = ("reactivity_norm", "reactivity")

#: Default cutoff on *normalized* reactivity. The SHAPE-MaP convention
#: (Smola et al. 2015) reads <0.4 as low, 0.4-0.85 as medium and >0.85 as
#: high, so 0.4 is the conventional "unreactive, probably paired" line. It is
#: a convention, not a fitted value -- which is the point of a baseline.
DEFAULT_THRESHOLD = 0.4

#: Direction of the rule. ``"low_is_positive"`` is Task A.
DIRECTIONS = ("low_is_positive", "high_is_positive")


class ReactivityThresholdBaseline:
    """Predict the positive class from a reactivity cutoff alone (SPEC 6.4).

    Implements :class:`probemap.train.Predictor`, so it is evaluated by
    :func:`probemap.evaluate.evaluate` exactly like a trained model.

    Parameters
    ----------
    threshold:
        Cutoff on normalized reactivity. Defaults to
        :data:`DEFAULT_THRESHOLD`. Because AUROC and AUPRC are rank-based,
        the threshold does not change either metric -- it only sets where
        :meth:`predict` puts the hard boundary, and where the emitted
        probability crosses 0.5. Scores are a monotone function of reactivity
        regardless.
    column:
        Reactivity column. ``None`` auto-detects from
        :data:`REACTIVITY_COLUMN_CANDIDATES`.
    direction:
        ``"low_is_positive"`` (Task A: unreactive means base-paired) or
        ``"high_is_positive"``. No default is correct for Task B; see the
        module docstring.
    scale:
        Softness of the logistic squashing used to turn a distance from the
        threshold into a probability. Affects only the numeric values of
        :meth:`predict_proba`, never the ranking, and so never AUROC or
        AUPRC.
    task:
        Recorded for reporting.

    Examples
    --------
    ::

        baseline = ReactivityThresholdBaseline()
        report = evaluate(baseline, table, subsets={"measured": measured})
        print(check_direction(report))
    """

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        column: str | None = None,
        direction: str = "low_is_positive",
        scale: float = 0.25,
        task: str = "paired",
    ) -> None:
        if direction not in DIRECTIONS:
            raise ProbemapError(
                f"Unknown direction {direction!r}. Use one of {list(DIRECTIONS)}. "
                "For Task A it is 'low_is_positive': an unreactive nucleotide "
                "is evidence of base pairing."
            )
        if scale <= 0:
            raise ProbemapError(f"scale must be positive; got {scale!r}.")
        self.threshold = float(threshold)
        self.column = column
        self.direction = direction
        self.scale = float(scale)
        self.task = task
        self.classes_ = np.array([0, 1])
        #: Rows the no-op :meth:`fit` was shown. Kept for reporting only --
        #: nothing derived from the training data influences a prediction.
        self.n_seen = 0

    # -- the Predictor interface ------------------------------------------

    def fit(self, X: pd.DataFrame | FeatureTable, y: Any = None):
        """Do nothing, on purpose, and return ``self``.

        The baseline has no parameters to estimate: that is the whole claim
        being tested. ``fit`` exists so the baseline satisfies the same
        interface as a trained model and can be cross-validated through the
        same :func:`~probemap.evaluate.evaluate` call. It validates that the
        reactivity column is present -- better to fail here than to fail on
        the first fold's predictions -- and records the row count. Neither the
        training rows nor ``y`` influence any later prediction, so the
        cross-validated score and the whole-dataset score are identical by
        construction.
        """
        frame = X.features if isinstance(X, FeatureTable) else X
        self.resolve_column(frame)
        self.n_seen = len(frame)
        return self

    def decision_values(self, X: pd.DataFrame | FeatureTable) -> np.ndarray:
        """Signed distance past the threshold, positive = positive class.

        For ``"low_is_positive"`` this is ``threshold - reactivity``: large
        and positive for an unreactive (paired-looking) nucleotide.
        """
        frame = X.features if isinstance(X, FeatureTable) else X
        column = self.resolve_column(frame)
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            bad = int((~np.isfinite(values)).sum())
            raise ProbemapError(
                f"{bad} of {len(values)} values in {column!r} are NaN or "
                "infinite, so the threshold rule has nothing to compare. A "
                "FeatureTable from featurize() has already been filled; if "
                "you are passing a raw profile table, fill or drop the "
                "missing reactivities first."
            )
        if self.direction == "low_is_positive":
            return self.threshold - values
        return values - self.threshold

    def predict_proba(self, X: pd.DataFrame | FeatureTable) -> np.ndarray:
        """``(n_samples, 2)`` probabilities, column 1 = positive class.

        A logistic squash of :meth:`decision_values`, so the output is a
        genuine number in ``(0, 1)`` that is exactly 0.5 at the threshold.
        It is *not* calibrated -- nothing was fitted -- but it is monotone in
        reactivity, which is all AUROC and AUPRC use.
        """
        positive = _sigmoid(self.decision_values(X) / self.scale)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: pd.DataFrame | FeatureTable) -> np.ndarray:
        """Hard calls: positive when reactivity is on the positive side of the cutoff."""
        return (self.decision_values(X) >= 0).astype(int)

    def clone_unfitted(self) -> ReactivityThresholdBaseline:
        """A fresh copy. Identical to this one, since nothing is ever fitted."""
        return ReactivityThresholdBaseline(
            threshold=self.threshold,
            column=self.column,
            direction=self.direction,
            scale=self.scale,
            task=self.task,
        )

    # -- helpers -----------------------------------------------------------

    def resolve_column(self, frame: pd.DataFrame) -> str:
        """Find the reactivity column, or explain what was looked for."""
        if self.column is not None:
            if self.column not in frame.columns:
                raise ProbemapError(
                    f"Column {self.column!r} is not in the table. Available: "
                    f"{list(frame.columns)[:10]}..."
                )
            return self.column
        for candidate in REACTIVITY_COLUMN_CANDIDATES:
            if candidate in frame.columns:
                return candidate
        raise ProbemapError(
            "The reactivity-threshold baseline needs a reactivity column and "
            f"found none of {list(REACTIVITY_COLUMN_CANDIDATES)} in the table "
            f"(it has {list(frame.columns)[:10]}...). Featurize with the "
            "'reactivity' module, or pass column=."
        )

    @property
    def modules(self) -> list[str]:
        """For interface parity with :class:`~probemap.train.TrainedModel`."""
        return ["reactivity"]

    def describe(self) -> str:
        """One-line description, used in evaluation reports."""
        comparison = "<=" if self.direction == "low_is_positive" else ">="
        column = self.column or "/".join(REACTIVITY_COLUMN_CANDIDATES[:1])
        return (
            f"baseline/threshold [no learning] positive when {column} "
            f"{comparison} {self.threshold:g} ({self.direction})"
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<ReactivityThresholdBaseline {self.describe()}>"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    out = np.empty_like(x, dtype=float)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def _direction_from_description(description: Any) -> str | None:
    """Recover the rule's direction from a report's model description.

    :meth:`ReactivityThresholdBaseline.describe` ends with the direction in
    parentheses, so the verdict can name the real polarity instead of
    assuming one. Returns ``None`` when the description is missing or came
    from some other model -- better to say nothing about direction than to
    assert the wrong one.
    """
    if not isinstance(description, str):
        return None
    for direction in DIRECTIONS:
        if f"({direction})" in description:
            return direction
    return None


def check_direction(
    report: Any,
    subset: str = "all",
    warn: bool = True,
) -> str:
    """Verify the baseline points the right way, and say so in words.

    A threshold baseline that scores **below 0.5** is not a weak baseline --
    it is a baseline with the sign inverted, and inverting it would give
    ``1 - auroc``, i.e. a *good* score. That is a loud signal that either the
    ``direction`` argument or the label polarity is wrong.

    This function reports the problem. It deliberately does not fix it:
    silently negating scores until the number looks right turns a one-line
    sign bug into a permanent, invisible one, and the same flip would be
    wrong for a dataset where the chemistry genuinely runs the other way.

    Parameters
    ----------
    report:
        An :class:`~probemap.evaluate.EvaluationReport`.
    subset:
        Which metric slice to check.
    warn:
        Emit a ``UserWarning`` as well as returning the verdict.

    Returns
    -------
    str
        A human-readable verdict.
    """
    auroc = report.mean("auroc", subset)
    pooled = report.pooled.get(subset)
    pooled_auroc = pooled.auroc if pooled is not None else float("nan")

    if not np.isfinite(auroc):
        return "Baseline AUROC is undefined; nothing to check."

    margin = auroc - 0.5
    if auroc < 0.5:
        message = (
            f"BASELINE DIRECTION LOOKS WRONG. Mean AUROC is {auroc:.4f} "
            f"(pooled {pooled_auroc:.4f}), which is {abs(margin):.4f} BELOW "
            "chance. A threshold rule cannot be reliably worse than a coin "
            f"flip by accident -- flipping it would give about "
            f"{1 - auroc:.4f}. Check `direction=` and the label polarity "
            "(for Task A, low reactivity means BASE-PAIRED, so the positive "
            "score must decrease with reactivity). This has NOT been "
            "corrected automatically."
        )
        if warn:
            warnings.warn(message, UserWarning, stacklevel=2)
        return message

    if margin < 0.02:
        message = (
            f"Baseline AUROC is {auroc:.4f} (pooled {pooled_auroc:.4f}) -- "
            "essentially chance. The direction is not inverted, but "
            "reactivity alone carries almost no signal on this data; treat "
            "any model that barely beats it with suspicion."
        )
        if warn:
            warnings.warn(message, UserWarning, stacklevel=2)
        return message

    # The polarity clause must come from the rule itself, not from the AUROC.
    # An above-chance score says nothing about which tail was called positive,
    # so reporting "low reactivity is the positive class" unconditionally
    # states the opposite of the truth for a high_is_positive baseline -- the
    # correct setting for a Task B run where binding exposes a site.
    direction = _direction_from_description(getattr(report, "model_description", None))
    if direction == "low_is_positive":
        polarity = (
            " Low reactivity is being scored as the positive class, as Task A "
            "chemistry requires."
        )
    elif direction == "high_is_positive":
        polarity = (
            " HIGH reactivity is being scored as the positive class "
            "(direction='high_is_positive'). That is a modelling choice, not "
            "a chemistry constraint -- confirm it is the one you meant."
        )
    else:
        polarity = ""

    return (
        f"Baseline direction OK: mean AUROC {auroc:.4f} (pooled "
        f"{pooled_auroc:.4f}), {margin:.4f} above chance.{polarity}"
    )


__all__ = [
    "DEFAULT_THRESHOLD",
    "DIRECTIONS",
    "REACTIVITY_COLUMN_CANDIDATES",
    "ReactivityThresholdBaseline",
    "check_direction",
]
