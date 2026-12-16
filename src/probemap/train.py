"""``train()`` -- fit one model on a chosen set of feature modules (SPEC 6.1).

What "independent", "mixed" and "ensemble" mean here
----------------------------------------------------
SPEC 6.1 asks for one entry point, not three. The distinction lives entirely
in the ``modules`` argument:

* ``modules=["reactivity"]`` -- *independent* training on a single module.
* ``modules=["reactivity", "seqcontext"]`` -- *mixed* training on the two
  modules' concatenated columns, inside one model.

Both are the same :func:`train` call with a different list. *Ensemble* is not
handled here at all: it is several :func:`train` calls combined afterwards by
``ensemble()`` (SPEC 6.2, not yet implemented).

Backends
--------
Two backends sit behind a deliberately small interface -- ``fit`` and
``predict_proba``, plus ``clone_unfitted`` so cross-validation can refit a
fresh copy per fold. :mod:`probemap.evaluate` talks only to that interface and
never learns which backend produced a model, which is what lets the
reactivity-threshold baseline (:mod:`probemap.baseline`, no learning at all)
and a future ensemble go down the identical evaluation path.

* ``backend="sklearn"`` -- :class:`~sklearn.ensemble.HistGradientBoostingClassifier`
  by default, :class:`~sklearn.ensemble.RandomForestClassifier` on request.
  Laptop-friendly, no GPU, already a hard dependency.
* ``backend="autogluon"`` -- an **optional extra**. AutoGluon is imported
  lazily inside the backend (the pattern :mod:`probemap.qc` uses for SciPy) so
  that importing :mod:`probemap` never pays for it, and a missing install
  produces an actionable message rather than a bare ``ModuleNotFoundError``.

``backend`` has **no default**. Which model family produced a number is part
of the result, so guessing one silently would be a reporting error, not a
convenience. Omitting it raises :class:`~probemap.errors.ProbemapError` naming
the choices; see :data:`REQUIRED`.

Parallelism (SPEC 8)
--------------------
``n_jobs`` here controls parallelism *inside one model fit*:

* ``RandomForestClassifier`` takes it directly as ``n_jobs`` (joblib threads).
* ``HistGradientBoostingClassifier`` has no ``n_jobs``; it parallelizes with
  OpenMP. We bound it with ``threadpoolctl`` when that package is importable
  (it ships with scikit-learn), and otherwise leave it to ``OMP_NUM_THREADS``.
  :attr:`TrainedModel.n_jobs_applied` records which happened.

Cross-validation *fold* parallelism is a separate knob and lives on
:func:`probemap.evaluate.evaluate`, which uses a **thread** pool. See that
module for why threads and not processes.
"""

from __future__ import annotations

import contextlib
import inspect
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from .errors import ProbemapError
from .featurize import FeatureTable

#: Tasks SPEC 3 defines. ``train`` is otherwise task-agnostic: ``task`` is
#: recorded on the result and used for error messages, never to branch on.
TASKS = ("paired", "binding_site")

#: Column-name prefix each feature module writes, used to pick a module's
#: columns back out of a concatenated feature table. Modules not listed here
#: (a user's own :class:`~probemap.features.FeatureModule`, or ``diffreact``
#: once it lands) fall back to ``"<name>_"`` and, failing that, raise -- pass
#: ``columns=`` explicitly in that case.
MODULE_COLUMN_PREFIXES: dict[str, tuple[str, ...]] = {
    "reactivity": ("reactivity_",),
    "seqcontext": ("seq_",),
    "ringcorr": ("ring_",),
    "diffreact": ("diff", "delta"),
}


class _Required:
    """Sentinel for an argument that has no default but must be reported well.

    Making ``backend`` positional-only-required would raise ``TypeError:
    train() missing 1 required positional argument``, which does not say what
    the legal values are. This sentinel keeps "no default" true -- no backend
    is ever chosen for the caller -- while letting :func:`train` raise a
    message that names the options.
    """

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<required>"

    def __bool__(self) -> bool:
        return False


#: See :class:`_Required`. ``backend=REQUIRED`` means "not supplied".
REQUIRED = _Required()


@runtime_checkable
class Predictor(Protocol):
    """The whole interface :mod:`probemap.evaluate` depends on.

    Anything implementing it can be cross-validated: a :class:`TrainedModel`
    from either backend, the
    :class:`~probemap.baseline.ReactivityThresholdBaseline`, or a future
    ``ensemble()`` result.

    Methods
    -------
    fit(X, y)
        Learn from a training fold and return ``self``. May be a no-op for a
        model that does not learn.
    predict_proba(X)
        Return an ``(n_samples, 2)`` array of class probabilities, column
        order matching ``classes_`` (i.e. column 1 is the positive class).
    clone_unfitted()
        Return an unfitted copy carrying the same configuration. This is what
        makes honest cross-validation possible: each fold refits from scratch
        instead of reusing a model that has already seen the test rows.
    """

    classes_: np.ndarray

    def fit(self, X: pd.DataFrame, y: Any) -> Any: ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...

    def clone_unfitted(self) -> Any: ...


# --------------------------------------------------------------------------
# Thread control
# --------------------------------------------------------------------------

@contextlib.contextmanager
def _limit_threads(n_jobs: int | None):
    """Bound native (OpenMP/BLAS) thread pools to ``n_jobs`` while fitting.

    ``threadpoolctl`` is a scikit-learn dependency, so in practice it is always
    importable, but it is not a declared dependency of *probemap*. It is
    therefore imported lazily and its absence is not an error -- the fit simply
    runs with whatever ``OMP_NUM_THREADS`` says. Yields ``True`` when the limit
    was actually applied.
    """
    if n_jobs is None or n_jobs <= 0:
        yield False
        return
    try:
        from threadpoolctl import threadpool_limits  # noqa: PLC0415
    except ImportError:
        yield False
        return
    with threadpool_limits(limits=int(n_jobs)):
        yield True


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------

class ModelBackend:
    """Base class for the two training backends.

    Subclasses implement :meth:`fit`, :meth:`predict_proba` and
    :meth:`clone_unfitted`. ``classes_`` is always ``[0, 1]`` so that callers
    never have to guess which column of ``predict_proba`` is the positive
    class.
    """

    #: Registry key, e.g. ``"sklearn"``.
    name: str = ""

    def __init__(self, **options: Any) -> None:
        self.options = dict(options)
        self.classes_ = np.array([0, 1])
        self.is_fitted = False
        #: Whether ``n_jobs`` reached the estimator rather than only the
        #: surrounding native thread pools.
        self.n_jobs_applied = False

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> ModelBackend:
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def clone_unfitted(self) -> ModelBackend:
        return type(self)(**self.options)

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise ProbemapError(
                f"This {self.name!r} model has not been fitted yet. Call "
                "train(...) to get a fitted model, or fit() the backend "
                "directly before asking for probabilities."
            )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        state = "fitted" if self.is_fitted else "unfitted"
        return f"<{type(self).__name__} {self.name!r} {state}>"


def _build_sklearn_estimator(
    estimator: str | Any,
    n_jobs: int | None,
    random_state: int | None,
    estimator_params: dict[str, Any],
) -> tuple[Any, bool]:
    """Instantiate the sklearn estimator. Returns ``(estimator, took_n_jobs)``."""
    from sklearn.ensemble import (  # noqa: PLC0415
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )

    if not isinstance(estimator, str):
        # A caller-supplied estimator instance. Respect it as given; only
        # forward n_jobs if it advertises the parameter.
        took_n_jobs = False
        if n_jobs is not None and hasattr(estimator, "get_params"):
            if "n_jobs" in estimator.get_params():
                estimator.set_params(n_jobs=n_jobs)
                took_n_jobs = True
        if estimator_params:
            estimator.set_params(**estimator_params)
        return estimator, took_n_jobs

    key = estimator.lower()
    if key in ("hist_gb", "histgradientboosting", "hgb"):
        params: dict[str, Any] = {"random_state": random_state}
        params.update(estimator_params)
        # No n_jobs on this estimator; it uses OpenMP (see _limit_threads).
        return HistGradientBoostingClassifier(**params), False
    if key in ("random_forest", "randomforest", "rf"):
        params = {"random_state": random_state, "n_estimators": 300}
        if n_jobs is not None:
            params["n_jobs"] = n_jobs
        params.update(estimator_params)
        return RandomForestClassifier(**params), "n_jobs" in params

    raise ProbemapError(
        f"Unknown sklearn estimator {estimator!r}. Known names: "
        "'hist_gb' (HistGradientBoostingClassifier, the default) and "
        "'random_forest' (RandomForestClassifier). You may also pass a "
        "scikit-learn classifier instance directly."
    )


class SklearnBackend(ModelBackend):
    """scikit-learn backend (SPEC 6.1): gradient boosting or a random forest.

    ``HistGradientBoostingClassifier`` is the default. Besides being fast and
    GPU-free, it accepts ``NaN`` natively -- which matters for this package
    specifically, because ``featurize`` currently fills missing reactivity with
    ``0.0`` and ``0`` reads as "paired". A future non-filling path can hand
    this estimator the NaNs unchanged.
    """

    name = "sklearn"

    def __init__(
        self,
        estimator: str | Any = "hist_gb",
        n_jobs: int | None = None,
        random_state: int | None = 0,
        estimator_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            estimator=estimator,
            n_jobs=n_jobs,
            random_state=random_state,
            estimator_params=dict(estimator_params or {}),
        )
        self.estimator: Any | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> SklearnBackend:
        estimator, took_n_jobs = _build_sklearn_estimator(
            self.options["estimator"],
            self.options["n_jobs"],
            self.options["random_state"],
            self.options["estimator_params"],
        )
        self.n_jobs_applied = took_n_jobs
        with _limit_threads(self.options["n_jobs"]) as limited:
            self.threads_limited = limited
            estimator.fit(X, y)
        self.estimator = estimator
        self.classes_ = np.asarray(estimator.classes_)
        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        assert self.estimator is not None
        return np.asarray(self.estimator.predict_proba(X), dtype=float)

    def clone_unfitted(self) -> SklearnBackend:
        estimator = self.options["estimator"]
        if not isinstance(estimator, str):
            from sklearn.base import clone  # noqa: PLC0415

            estimator = clone(estimator)
        return SklearnBackend(
            estimator=estimator,
            n_jobs=self.options["n_jobs"],
            random_state=self.options["random_state"],
            estimator_params=dict(self.options["estimator_params"]),
        )


def _sanitize_columns(columns: list[str]) -> dict[str, str]:
    """Map feature names to ones AutoGluon's tree backends tolerate.

    LightGBM (one of AutoGluon's default models) rejects feature names
    containing characters it cannot put in JSON, and ``seqcontext`` emits
    ``seq_-3_A`` / ``seq_+3_A``. Naively stripping punctuation would collapse
    those two onto the same name, so ``-`` and ``+`` become ``m`` and ``p``
    before anything else is replaced, and any residual collision is broken
    with a numeric suffix.
    """
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for column in columns:
        safe = column.replace("-", "m").replace("+", "p")
        safe = re.sub(r"[^0-9a-zA-Z_]", "_", safe)
        if not safe or safe[0].isdigit():
            safe = f"f_{safe}"
        candidate, suffix = safe, 2
        while candidate in used:
            candidate = f"{safe}__{suffix}"
            suffix += 1
        used.add(candidate)
        mapping[column] = candidate
    return mapping


class AutoGluonBackend(ModelBackend):
    """AutoGluon backend (SPEC 6.1) -- an optional extra, imported lazily.

    AutoGluon is a large install (it pulls in torch and friends), so it is not
    a dependency of *probemap*; it lives behind the ``autogluon`` extra.
    Following the lazy-import convention of :mod:`probemap.qc`, nothing is
    imported until :meth:`fit` runs, and the import error is rewritten into an
    instruction the user can act on.

    ``TabularPredictor`` writes its models to disk. A temporary directory is
    created per fit unless ``path=`` is given; it is intentionally *not*
    deleted automatically, since AutoGluon reloads models from it lazily and
    removing it would break :meth:`predict_proba`. Call :meth:`cleanup` when
    finished, or pass an explicit ``path``.
    """

    name = "autogluon"

    def __init__(
        self,
        label: str = "__probemap_label__",
        time_limit: int | None = 60,
        presets: str | None = "medium_quality",
        path: str | None = None,
        eval_metric: str = "roc_auc",
        verbosity: int = 0,
        n_jobs: int | None = None,
        fit_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            label=label,
            time_limit=time_limit,
            presets=presets,
            path=path,
            eval_metric=eval_metric,
            verbosity=verbosity,
            n_jobs=n_jobs,
            fit_kwargs=dict(fit_kwargs or {}),
        )
        self.predictor: Any | None = None
        self._column_map: dict[str, str] = {}
        self._temp_path: str | None = None

    @staticmethod
    def _import_tabular_predictor() -> Any:
        """Import ``TabularPredictor`` or explain how to get it."""
        try:
            from autogluon.tabular import TabularPredictor  # noqa: PLC0415
        except ImportError as exc:
            raise ProbemapError(
                "backend='autogluon' needs AutoGluon, which is an optional "
                "extra and is not installed. Install it with:\n"
                "    pip install 'probemap[autogluon]'\n"
                "(or `pip install autogluon.tabular` directly). AutoGluon is "
                "a large, slow install, which is exactly why it is kept out "
                "of the base dependencies -- use backend='sklearn' if you "
                "just want a model on a laptop."
            ) from exc
        return TabularPredictor

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> AutoGluonBackend:
        import tempfile  # noqa: PLC0415

        TabularPredictor = self._import_tabular_predictor()

        self._column_map = _sanitize_columns(list(X.columns))
        label = self.options["label"]
        frame = X.rename(columns=self._column_map).copy()
        frame[label] = np.asarray(y)

        path = self.options["path"]
        if path is None:
            path = tempfile.mkdtemp(prefix="probemap_autogluon_")
            self._temp_path = path

        predictor = TabularPredictor(
            label=label,
            problem_type="binary",
            eval_metric=self.options["eval_metric"],
            path=path,
            verbosity=self.options["verbosity"],
        )
        fit_kwargs = dict(self.options["fit_kwargs"])
        if self.options["time_limit"] is not None:
            fit_kwargs.setdefault("time_limit", self.options["time_limit"])
        if self.options["presets"] is not None:
            fit_kwargs.setdefault("presets", self.options["presets"])

        with _limit_threads(self.options["n_jobs"]) as limited:
            self.threads_limited = limited
            predictor.fit(frame, **fit_kwargs)

        self.predictor = predictor
        self.classes_ = np.asarray(predictor.class_labels)
        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        assert self.predictor is not None
        frame = X.rename(columns=self._column_map)
        proba = self.predictor.predict_proba(frame)
        if isinstance(proba, pd.DataFrame):
            # Reorder to match classes_ rather than trusting column order.
            proba = proba[list(self.classes_)]
            return proba.to_numpy(dtype=float)
        return np.asarray(proba, dtype=float)

    def clone_unfitted(self) -> AutoGluonBackend:
        options = dict(self.options)
        # A cloned backend must not reuse the original's model directory.
        options["path"] = None
        options["fit_kwargs"] = dict(options["fit_kwargs"])
        return AutoGluonBackend(**options)

    def cleanup(self) -> None:
        """Delete the temporary model directory, if this fit created one."""
        import shutil  # noqa: PLC0415

        if self._temp_path is not None:
            shutil.rmtree(self._temp_path, ignore_errors=True)
            self._temp_path = None
            self.predictor = None
            self.is_fitted = False


#: Backend registry. ``train(backend=...)`` takes one of these names.
BACKENDS: dict[str, type[ModelBackend]] = {
    "sklearn": SklearnBackend,
    "autogluon": AutoGluonBackend,
}


# --------------------------------------------------------------------------
# Column selection
# --------------------------------------------------------------------------

def columns_for_modules(
    features: pd.DataFrame,
    modules: list[str],
) -> list[str]:
    """Pick the feature columns belonging to ``modules``, in table order.

    Parameters
    ----------
    features:
        A concatenated feature table, e.g. ``FeatureTable.features``.
    modules:
        Feature-module names.

    Returns
    -------
    list of str
        Matching column names, in the order they appear in ``features``
        (not in the order the modules were listed), so that two calls with the
        same module *set* produce an identical design matrix.

    Raises
    ------
    ProbemapError
        If a module matches no columns. That usually means the table was
        featurized without it; the message says so rather than silently
        training on fewer features than asked for.
    """
    selected: list[str] = []
    for module in modules:
        prefixes = MODULE_COLUMN_PREFIXES.get(module, (f"{module}_",))
        matches = [
            column
            for column in features.columns
            if any(str(column).startswith(prefix) for prefix in prefixes)
        ]
        if not matches:
            raise ProbemapError(
                f"No feature columns matched module {module!r} (looked for "
                f"columns starting with {list(prefixes)}). The table has "
                f"{list(features.columns)[:8]}... -- featurize() was probably "
                f"run without {module!r}. If this is a custom module whose "
                "columns use a different prefix, pass columns=[...] to "
                "train() instead."
            )
        selected.extend(matches)

    ordered = [c for c in features.columns if c in set(selected)]
    if len(ordered) != len(set(selected)):  # pragma: no cover - defensive
        raise ProbemapError("Module column selection produced duplicates.")
    return [str(c) for c in ordered]


# --------------------------------------------------------------------------
# The trained model
# --------------------------------------------------------------------------

@dataclass
class TrainedModel:
    """What :func:`train` returns: a fitted backend plus its recipe.

    The recipe matters as much as the fitted object. :func:`clone_unfitted`
    rebuilds an identical *unfitted* model from it, which is how
    :func:`probemap.evaluate.evaluate` refits per cross-validation fold
    without the caller having to describe the model a second time.

    Attributes
    ----------
    backend:
        The fitted :class:`ModelBackend`.
    backend_name:
        ``"sklearn"`` or ``"autogluon"``.
    task:
        ``"paired"`` or ``"binding_site"`` (SPEC 3), recorded for reporting.
    modules:
        Feature modules this model was trained on. One name means
        *independent* training, several mean *mixed* (SPEC 6.1).
    columns:
        The exact feature columns used, in order. :meth:`predict_proba`
        reselects them, so a caller may pass a wider table.
    mode:
        ``"independent"`` or ``"mixed"`` -- derived from ``len(modules)``.
    n_train:
        Rows the model was fitted on.
    class_balance:
        ``{label: count}`` in the training data.
    n_jobs:
        The value handed to :func:`train`.
    n_jobs_applied:
        True when the estimator itself accepted ``n_jobs``; False when it was
        only used to bound native thread pools (``HistGradientBoosting``).
    """

    backend: ModelBackend
    backend_name: str
    task: str
    modules: list[str]
    columns: list[str]
    n_train: int = 0
    class_balance: dict[int, int] = field(default_factory=dict)
    n_jobs: int | None = None
    n_jobs_applied: bool = False
    estimator_spec: Any = "hist_gb"
    random_state: int | None = 0
    backend_options: dict[str, Any] = field(default_factory=dict)

    @property
    def mode(self) -> str:
        """``"independent"`` for one module, ``"mixed"`` for several."""
        return "independent" if len(self.modules) == 1 else "mixed"

    @property
    def classes_(self) -> np.ndarray:
        return self.backend.classes_

    def _design_matrix(self, X: pd.DataFrame | FeatureTable) -> pd.DataFrame:
        frame = X.features if isinstance(X, FeatureTable) else X
        missing = [c for c in self.columns if c not in frame.columns]
        if missing:
            raise ProbemapError(
                f"This model was trained on {len(self.columns)} column(s) and "
                f"{len(missing)} of them are absent from the table it was "
                f"asked to predict on: {missing[:8]}. Featurize the new data "
                f"with the same modules ({self.modules})."
            )
        return frame[self.columns]

    def fit(self, X: pd.DataFrame | FeatureTable, y: Any) -> TrainedModel:
        """Refit in place on ``X``/``y``. Used by cross-validation."""
        labels = _as_binary_labels(y)
        frame = self._design_matrix(X)
        self.backend.fit(frame, labels)
        self.n_train = len(frame)
        values, counts = np.unique(labels, return_counts=True)
        self.class_balance = {int(v): int(c) for v, c in zip(values, counts)}
        self.n_jobs_applied = self.backend.n_jobs_applied
        return self

    def predict_proba(self, X: pd.DataFrame | FeatureTable) -> np.ndarray:
        """Class probabilities, ``(n_samples, 2)``, column 1 = positive class."""
        return self.backend.predict_proba(self._design_matrix(X))

    def predict(self, X: pd.DataFrame | FeatureTable) -> np.ndarray:
        """Hard class labels at a 0.5 probability cutoff."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def clone_unfitted(self) -> TrainedModel:
        """An unfitted copy with the same recipe (backend, estimator, columns)."""
        return TrainedModel(
            backend=self.backend.clone_unfitted(),
            backend_name=self.backend_name,
            task=self.task,
            modules=list(self.modules),
            columns=list(self.columns),
            n_jobs=self.n_jobs,
            estimator_spec=self.estimator_spec,
            random_state=self.random_state,
            backend_options=dict(self.backend_options),
        )

    def describe(self) -> str:
        """One-line description used in evaluation reports."""
        estimator = self.estimator_spec
        if not isinstance(estimator, str):
            estimator = type(estimator).__name__
        return (
            f"{self.backend_name}/{estimator} [{self.mode}] "
            f"modules={self.modules} ({len(self.columns)} columns)"
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<TrainedModel {self.describe()}>"


def _as_binary_labels(y: Any) -> np.ndarray:
    """Coerce labels to an integer 0/1 array, rejecting anything else."""
    if isinstance(y, pd.Series):
        y = y.to_numpy()
    array = np.asarray(y)
    if array.dtype == bool:
        array = array.astype(int)
    if array.ndim != 1:
        raise ProbemapError(
            f"Labels must be one-dimensional; got shape {array.shape}."
        )
    if pd.isna(array).any():
        raise ProbemapError(
            "Labels contain missing values. Drop or impute those nucleotides "
            "before training -- a missing label is not a negative."
        )
    unique = set(np.unique(array).tolist())
    if not unique <= {0, 1}:
        raise ProbemapError(
            f"Both probemap tasks are binary (SPEC 3), so labels must be 0/1 "
            f"or False/True; found {sorted(unique)[:8]}."
        )
    return array.astype(int)


def resolve_training_data(
    features: pd.DataFrame | FeatureTable,
    labels: Any = None,
    modules: list[str] | str | None = None,
    columns: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """Normalize :func:`train`'s inputs.

    Accepts either a :class:`~probemap.featurize.FeatureTable` (whose
    ``labels`` and ``modules`` are used when the arguments are omitted) or a
    plain feature ``DataFrame`` with explicit labels.

    Returns ``(design_matrix, labels, modules, columns)``.
    """
    if isinstance(features, FeatureTable):
        frame = features.features
        if labels is None:
            labels = features.labels
            if labels is None:
                raise ProbemapError(
                    "No labels. The FeatureTable carries none (featurize() was "
                    "called without `labels=`), so pass labels= to train(). "
                    "For Task A, probemap.paired_labels_from_table() or "
                    "paired_labels_from_ct() builds them."
                )
        if modules is None:
            modules = list(features.modules)
    else:
        frame = features
        if labels is None:
            raise ProbemapError(
                "train() needs labels: pass labels=, or pass a FeatureTable "
                "that was featurized with labels."
            )
        if modules is None and columns is None:
            raise ProbemapError(
                "train() needs to know which feature modules to use (SPEC "
                "6.1). Pass modules=['reactivity'] for independent training "
                "or modules=['reactivity', 'seqcontext'] for mixed training; "
                "or pass columns=[...] to bypass module selection."
            )

    if not isinstance(frame, pd.DataFrame):
        raise ProbemapError(
            f"`features` must be a FeatureTable or a DataFrame, not "
            f"{type(features).__name__}."
        )
    if frame.empty:
        raise ProbemapError("The feature table is empty; nothing to train on.")

    if isinstance(modules, str):
        modules = [modules]
    modules = list(modules or [])

    if columns is None:
        columns = columns_for_modules(frame, modules)
    else:
        missing = [c for c in columns if c not in frame.columns]
        if missing:
            raise ProbemapError(
                f"columns={missing} are not in the feature table."
            )
        columns = [str(c) for c in columns]

    y = _as_binary_labels(labels)
    if len(y) != len(frame):
        raise ProbemapError(
            f"Got {len(y)} labels for {len(frame)} nucleotides. They must line "
            "up row for row; featurize() returns labels already aligned."
        )
    if len(set(y.tolist())) < 2:
        raise ProbemapError(
            "All training labels are the same class, so there is nothing to "
            "learn. Check the label source before going further."
        )

    return frame[columns], y, modules, columns


# --------------------------------------------------------------------------
# train()
# --------------------------------------------------------------------------

def train(
    features: pd.DataFrame | FeatureTable,
    labels: Any = None,
    task: str | None = None,
    modules: list[str] | str | None = None,
    backend: str | _Required = REQUIRED,
    *,
    n_jobs: int | None = None,
    estimator: str | Any = "hist_gb",
    random_state: int | None = 0,
    columns: list[str] | None = None,
    fit: bool = True,
    **backend_options: Any,
) -> TrainedModel:
    """Fit one model on a chosen set of feature modules (SPEC 6.1).

    Parameters
    ----------
    features:
        A :class:`~probemap.featurize.FeatureTable`, or a feature
        ``DataFrame``. A ``FeatureTable`` also supplies ``labels`` and the
        default ``modules``.
    labels:
        Binary 0/1 labels, one per nucleotide, aligned row for row with
        ``features``. Optional when ``features`` is a ``FeatureTable`` that
        carries labels.
    task:
        ``"paired"`` (Task A) or ``"binding_site"`` (Task B). Recorded on the
        result and used in messages; the model itself is task-agnostic, as
        SPEC 3 requires.
    modules:
        Feature modules to train on. **One name trains "independently" on that
        module alone; several train "mixed" on their concatenated columns.**
        Both are this same call -- there is no separate mixed-training
        function. Defaults to every module in a ``FeatureTable``.
    backend:
        ``"sklearn"`` or ``"autogluon"``. **Required, with no default.**
        Omitting it raises rather than picking one, because which model family
        produced a score is part of the result.
    n_jobs:
        Parallelism *within one fit*. ``RandomForestClassifier`` takes it
        directly; ``HistGradientBoostingClassifier`` has no such parameter, so
        it is used to bound OpenMP threads instead (see
        :attr:`TrainedModel.n_jobs_applied`). Cross-validation fold
        parallelism is the ``n_jobs`` on
        :func:`probemap.evaluate.evaluate`, which is a separate pool.
    estimator:
        For the sklearn backend: ``"hist_gb"`` (default,
        ``HistGradientBoostingClassifier``), ``"random_forest"``, or a
        scikit-learn classifier instance. Ignored by the AutoGluon backend.
    random_state:
        Seed for the estimator, so a reported number can be reproduced.
    columns:
        Explicit feature columns, bypassing module-prefix selection. Use for a
        custom :class:`~probemap.features.FeatureModule` whose column names do
        not start with its module name.
    fit:
        Set ``False`` to build the model without fitting it, e.g. to hand a
        recipe straight to :func:`probemap.evaluate.evaluate`, which refits per
        fold anyway.
    **backend_options:
        Passed to the backend. sklearn: ``estimator_params={...}``.
        AutoGluon: ``time_limit``, ``presets``, ``path``, ``eval_metric``,
        ``verbosity``, ``fit_kwargs``.

    Returns
    -------
    TrainedModel
        Fitted model plus the recipe needed to refit it.

    Raises
    ------
    ProbemapError
        If ``backend`` is omitted or unknown, if a module matches no feature
        columns, or if the labels are not binary and aligned.

    Examples
    --------
    Independent training on reactivity alone, then mixed training::

        solo = train(table, task="paired", modules=["reactivity"],
                     backend="sklearn")
        both = train(table, task="paired",
                     modules=["reactivity", "seqcontext"],
                     backend="sklearn")
    """
    if isinstance(backend, _Required):
        raise ProbemapError(
            "train() requires an explicit `backend`: 'sklearn' (default "
            "estimator HistGradientBoostingClassifier -- laptop-friendly, no "
            "GPU) or 'autogluon' (optional extra, for an HPC allocation). "
            "SPEC 6.1 gives it no default on purpose: which model family "
            "produced a number is part of the result, so probemap will not "
            "choose one for you."
        )
    if backend not in BACKENDS:
        raise ProbemapError(
            f"Unknown backend {backend!r}. Available: {sorted(BACKENDS)}."
        )
    if task is not None and task not in TASKS:
        raise ProbemapError(
            f"Unknown task {task!r}. SPEC 3 defines {list(TASKS)}."
        )

    design, y, modules, columns = resolve_training_data(
        features, labels, modules, columns
    )

    if backend == "sklearn":
        model_backend: ModelBackend = SklearnBackend(
            estimator=estimator,
            n_jobs=n_jobs,
            random_state=random_state,
            estimator_params=backend_options.pop("estimator_params", None),
        )
        if backend_options:
            raise ProbemapError(
                f"The sklearn backend does not take {sorted(backend_options)}. "
                "Pass estimator hyper-parameters as "
                "estimator_params={'max_iter': 200}."
            )
    else:
        # Mirror the sklearn branch above. Checked against the signature
        # rather than caught as a TypeError, so an unrelated TypeError raised
        # inside the constructor is not relabelled as a bad option name.
        accepted = {
            name
            for name in inspect.signature(AutoGluonBackend.__init__).parameters
            if name != "self"
        }
        unknown = sorted(set(backend_options) - accepted)
        if unknown:
            raise ProbemapError(
                f"The autogluon backend does not take {unknown}. It accepts "
                f"{sorted(accepted - {'n_jobs'})}. Anything meant for "
                "AutoGluon's own fit() goes in fit_kwargs={'...': ...}."
            )
        model_backend = AutoGluonBackend(n_jobs=n_jobs, **backend_options)

    model = TrainedModel(
        backend=model_backend,
        backend_name=str(backend),
        task=task or "paired",
        modules=list(modules),
        columns=list(columns),
        n_jobs=n_jobs,
        estimator_spec=estimator if backend == "sklearn" else "autogluon",
        random_state=random_state,
        backend_options=dict(backend_options),
    )
    if fit:
        model.fit(design, y)
    return model


__all__ = [
    "AutoGluonBackend",
    "BACKENDS",
    "MODULE_COLUMN_PREFIXES",
    "ModelBackend",
    "Predictor",
    "REQUIRED",
    "SklearnBackend",
    "TASKS",
    "TrainedModel",
    "columns_for_modules",
    "resolve_training_data",
    "train",
]
