"""Unit tests for ``train()`` -- one model over a chosen set of modules (SPEC 6.1).

Four claims carry this file; the rest is scaffolding around them.

**``backend`` genuinely has no default.** The sentinel in ``train.py`` exists so
that omitting the argument produces a ``ProbemapError`` naming both choices
rather than ``TypeError: missing 1 required positional argument``. A test that
only checked "it raises" would pass for the bad version too, so the tests below
assert the exception *type* and that both backend names appear in the message.

**``modules`` alone decides independent vs mixed.** SPEC 6.1 asks for one entry
point, not three, so ``mode`` is checked from the *same* ``train()`` call with a
different list -- and alongside the column count and the design matrix, so the
test would fail if ``mode`` were right while the matrix was not.

**Hyper-parameters are checked by their effect, not by their echo.** Asserting
``estimator.max_iter == 5`` only proves the value was stored. Each such test
also asserts the predictions change, so a backend that accepted the parameter
and dropped it on the floor goes red.

**The AutoGluon extra is tested from both sides.** The dev machine has
AutoGluon installed and CI deliberately does not, so every test that touches a
real AutoGluon fit calls ``pytest.importorskip``, and the extra-*absent* path is
exercised by blocking the import with ``sys.modules`` rather than by uninstalling
anything. Both paths therefore run somewhere.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from probemap.baseline import ReactivityThresholdBaseline
from probemap.errors import ProbemapError
from probemap.evaluate import evaluate
from probemap.featurize import featurize
from probemap.labels import paired_labels_from_table
from probemap.train import (
    BACKENDS,
    MODULE_COLUMN_PREFIXES,
    REQUIRED,
    TASKS,
    AutoGluonBackend,
    ModelBackend,
    Predictor,
    SklearnBackend,
    TrainedModel,
    _limit_threads,
    _sanitize_columns,
    columns_for_modules,
    resolve_training_data,
    train,
)

#: Keep every fitted model in these tests small. The numbers that matter are
#: pinned in ``test_evaluate.py`` on the real 22-RNA set with default
#: hyper-parameters; here only behaviour is under test, so the estimator is
#: shrunk to keep the file fast.
FAST = {"max_iter": 10}


# ---------------------------------------------------------------------------
# Fixtures: the six simulated RNAs, featurized once
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sim_features(request):
    """``FeatureTable`` over the simulated set, with labels and both modules."""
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
def sim_frame(sim_features):
    """The plain feature ``DataFrame``, for the no-FeatureTable call paths."""
    return sim_features.features


@pytest.fixture(scope="module")
def sim_labels(sim_features):
    return sim_features.labels


def quick(table, modules=("reactivity",), **kwargs):
    """A deliberately small sklearn model, fitted."""
    kwargs.setdefault("estimator_params", dict(FAST))
    return train(
        table, task="paired", modules=list(modules), backend="sklearn", **kwargs
    )


def tiny_frame(n: int = 40) -> tuple[pd.DataFrame, np.ndarray]:
    """A dependency-free two-column table whose label is a step in column 0."""
    values = np.linspace(-1.0, 1.0, n)
    frame = pd.DataFrame(
        {"reactivity_norm": values, "reactivity_std_err": np.zeros(n)}
    )
    return frame, (values > 0).astype(int)


# ---------------------------------------------------------------------------
# `backend` is required, with no default
# ---------------------------------------------------------------------------


def test_omitting_backend_raises_probemap_error_naming_both_options(sim_features):
    with pytest.raises(ProbemapError) as excinfo:
        train(sim_features, modules=["reactivity"])
    message = str(excinfo.value)
    assert "sklearn" in message
    assert "autogluon" in message
    assert "backend" in message


def test_omitting_backend_is_not_a_bare_type_error(sim_features):
    """The whole point of the sentinel: a message, not an arity complaint."""
    with pytest.raises(ProbemapError) as excinfo:
        train(sim_features, modules=["reactivity"])
    assert not isinstance(excinfo.value, TypeError)
    assert "missing 1 required positional argument" not in str(excinfo.value)


def test_no_backend_is_ever_chosen_for_the_caller(sim_features):
    """``REQUIRED`` must not be mistakable for a usable backend name."""
    assert not REQUIRED
    assert REQUIRED not in BACKENDS
    assert not isinstance(REQUIRED, str)


def test_an_unknown_backend_is_refused_and_lists_the_registry(sim_features):
    with pytest.raises(ProbemapError, match="Unknown backend") as excinfo:
        train(sim_features, modules=["reactivity"], backend="xgboost")
    assert "'autogluon'" in str(excinfo.value)
    assert "'sklearn'" in str(excinfo.value)


def test_the_registry_holds_exactly_the_two_documented_backends():
    assert sorted(BACKENDS) == ["autogluon", "sklearn"]
    assert issubclass(BACKENDS["sklearn"], ModelBackend)
    assert issubclass(BACKENDS["autogluon"], ModelBackend)


def test_an_unknown_task_is_refused_listing_the_two_spec_tasks(sim_features):
    with pytest.raises(ProbemapError, match="Unknown task") as excinfo:
        train(sim_features, task="folding", modules=["reactivity"], backend="sklearn")
    assert "paired" in str(excinfo.value)
    assert "binding_site" in str(excinfo.value)
    assert TASKS == ("paired", "binding_site")


def test_task_is_recorded_but_does_not_change_the_model(sim_features):
    """SPEC 3: the model is task-agnostic; ``task`` is provenance only."""
    paired = quick(sim_features, modules=["reactivity"])
    binding = train(
        sim_features,
        task="binding_site",
        modules=["reactivity"],
        backend="sklearn",
        estimator_params=dict(FAST),
    )
    assert paired.task == "paired"
    assert binding.task == "binding_site"
    assert binding.predict_proba(sim_features) == pytest.approx(
        paired.predict_proba(sim_features), abs=0.0
    )


# ---------------------------------------------------------------------------
# modules -> mode: the same call, a different list
# ---------------------------------------------------------------------------


def test_one_module_trains_independently(sim_features):
    model = quick(sim_features, modules=["reactivity"])
    assert model.modules == ["reactivity"]
    assert model.mode == "independent"
    assert all(column.startswith("reactivity_") for column in model.columns)


def test_two_modules_train_mixed_from_the_identical_call(sim_features):
    """Only the ``modules`` list differs between these two calls."""
    independent = quick(sim_features, modules=["reactivity"])
    mixed = quick(sim_features, modules=["reactivity", "seqcontext"])

    assert independent.mode == "independent"
    assert mixed.mode == "mixed"
    assert set(independent.columns) < set(mixed.columns)
    assert len(mixed.columns) == len(independent.columns) + 28


def test_mixed_training_really_consumes_both_module_blocks(sim_features):
    """``mode`` could be right while the design matrix was not."""
    mixed = quick(sim_features, modules=["reactivity", "seqcontext"])
    prefixes = {column.split("_")[0] for column in mixed.columns}
    assert prefixes == {"reactivity", "seq"}
    frame = mixed._design_matrix(sim_features)
    assert list(frame.columns) == mixed.columns
    assert frame.shape == (len(sim_features), len(mixed.columns))


@pytest.mark.parametrize(
    ("modules", "expected"),
    [
        (["reactivity"], "independent"),
        (["seqcontext"], "independent"),
        (["reactivity", "seqcontext"], "mixed"),
        (["seqcontext", "reactivity"], "mixed"),
    ],
)
def test_mode_follows_the_module_count(sim_features, modules, expected):
    assert quick(sim_features, modules=modules).mode == expected


def test_a_bare_module_name_is_treated_as_a_one_module_list(sim_features):
    model = train(
        sim_features,
        modules="reactivity",
        backend="sklearn",
        estimator_params=dict(FAST),
    )
    assert model.modules == ["reactivity"]
    assert model.mode == "independent"


def test_describe_names_the_backend_the_mode_and_the_column_count(sim_features):
    description = quick(sim_features, modules=["reactivity", "seqcontext"]).describe()
    assert "sklearn/hist_gb" in description
    assert "[mixed]" in description
    assert "30 columns" in description


# ---------------------------------------------------------------------------
# Column selection
# ---------------------------------------------------------------------------


def test_columns_follow_table_order_not_the_order_modules_were_listed(sim_frame):
    forwards = columns_for_modules(sim_frame, ["reactivity", "seqcontext"])
    backwards = columns_for_modules(sim_frame, ["seqcontext", "reactivity"])
    assert forwards == backwards
    assert forwards == [c for c in sim_frame.columns if c in set(forwards)]


def test_the_same_module_set_gives_an_identical_design_matrix(sim_features):
    """Stated in the docstring, and the reason the order is normalized."""
    forwards = quick(sim_features, modules=["reactivity", "seqcontext"])
    backwards = quick(sim_features, modules=["seqcontext", "reactivity"])
    assert forwards.columns == backwards.columns
    assert forwards.predict_proba(sim_features) == pytest.approx(
        backwards.predict_proba(sim_features), abs=0.0
    )


def test_a_module_that_matched_no_columns_is_refused_by_name(sim_frame):
    with pytest.raises(ProbemapError, match="ringcorr") as excinfo:
        columns_for_modules(sim_frame, ["ringcorr"])
    assert "featurize() was probably" in str(excinfo.value)


def test_an_unregistered_module_falls_back_to_its_own_prefix():
    frame = pd.DataFrame({"mine_a": [1.0], "mine_b": [2.0], "other": [3.0]})
    assert columns_for_modules(frame, ["mine"]) == ["mine_a", "mine_b"]
    assert "mine" not in MODULE_COLUMN_PREFIXES


def test_the_prefix_map_covers_every_module_it_claims_to():
    assert set(MODULE_COLUMN_PREFIXES) == {
        "reactivity",
        "seqcontext",
        "ringcorr",
        "diffreact",
    }
    assert MODULE_COLUMN_PREFIXES["seqcontext"] == ("seq_",)


# ---------------------------------------------------------------------------
# resolve_training_data
# ---------------------------------------------------------------------------


def test_a_featuretable_supplies_its_own_labels_and_modules(sim_features):
    design, y, modules, columns = resolve_training_data(sim_features)
    assert modules == list(sim_features.modules)
    assert columns == list(design.columns)
    assert len(design) == len(sim_features)
    assert y.tolist() == sim_features.labels.tolist()


def test_a_dataframe_without_labels_is_refused(sim_frame):
    with pytest.raises(ProbemapError, match="needs labels"):
        resolve_training_data(sim_frame, modules=["reactivity"])


def test_a_featuretable_without_labels_names_the_helper(sim_table):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unlabelled = featurize(sim_table, modules=["reactivity"], warn=False)
    with pytest.raises(ProbemapError, match="paired_labels_from_table"):
        resolve_training_data(unlabelled)


def test_a_dataframe_without_modules_or_columns_is_refused(sim_frame, sim_labels):
    with pytest.raises(ProbemapError, match="which feature modules"):
        resolve_training_data(sim_frame, sim_labels)


def test_explicit_columns_bypass_module_selection(sim_frame, sim_labels):
    design, _, modules, columns = resolve_training_data(
        sim_frame, sim_labels, columns=["reactivity_norm", "seq_+0_A"]
    )
    assert columns == ["reactivity_norm", "seq_+0_A"]
    assert modules == []
    assert list(design.columns) == columns


def test_unknown_explicit_columns_are_refused(sim_frame, sim_labels):
    with pytest.raises(ProbemapError, match="not in the feature table"):
        resolve_training_data(sim_frame, sim_labels, columns=["nope"])


def test_labels_must_line_up_row_for_row(sim_frame, sim_labels):
    with pytest.raises(ProbemapError, match="labels for"):
        resolve_training_data(
            sim_frame, sim_labels.iloc[:-1], modules=["reactivity"]
        )


def test_single_class_labels_are_refused(sim_frame):
    with pytest.raises(ProbemapError, match="same class"):
        resolve_training_data(
            sim_frame, np.ones(len(sim_frame), dtype=int), modules=["reactivity"]
        )


def test_missing_labels_are_refused_rather_than_read_as_negatives(sim_frame):
    labels = np.zeros(len(sim_frame))
    labels[: len(sim_frame) // 2] = 1.0
    labels[3] = np.nan
    with pytest.raises(ProbemapError, match="missing value"):
        resolve_training_data(sim_frame, labels, modules=["reactivity"])


def test_non_binary_labels_are_refused(sim_frame):
    labels = np.arange(len(sim_frame)) % 3
    with pytest.raises(ProbemapError, match="binary"):
        resolve_training_data(sim_frame, labels, modules=["reactivity"])


def test_boolean_labels_are_accepted_and_become_integers(sim_frame, sim_labels):
    _, y, _, _ = resolve_training_data(
        sim_frame, sim_labels.astype(bool), modules=["reactivity"]
    )
    assert y.dtype.kind == "i"
    assert y.tolist() == sim_labels.tolist()


def test_two_dimensional_labels_are_refused(sim_frame, sim_labels):
    square = np.column_stack([sim_labels, sim_labels])
    with pytest.raises(ProbemapError, match="one-dimensional"):
        resolve_training_data(sim_frame, square, modules=["reactivity"])


def test_an_empty_feature_table_is_refused():
    with pytest.raises(ProbemapError, match="empty"):
        resolve_training_data(
            pd.DataFrame({"reactivity_norm": []}), [], modules=["reactivity"]
        )


def test_something_that_is_neither_a_table_nor_a_frame_is_refused():
    with pytest.raises(ProbemapError, match="must be a FeatureTable"):
        resolve_training_data({"reactivity_norm": [1, 2]}, [0, 1], modules=["x"])


# ---------------------------------------------------------------------------
# The fitted model
# ---------------------------------------------------------------------------


def test_predict_proba_is_two_columns_that_sum_to_one(sim_features):
    proba = quick(sim_features).predict_proba(sim_features)
    assert proba.shape == (len(sim_features), 2)
    assert proba.sum(axis=1) == pytest.approx(np.ones(len(sim_features)))
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_column_one_is_the_positive_class(sim_features, sim_labels):
    """Checked against the labels, not against the estimator's own ordering."""
    model = quick(sim_features, modules=["reactivity", "seqcontext"])
    positive = model.predict_proba(sim_features)[:, 1]
    truth = sim_labels.to_numpy()
    assert positive[truth == 1].mean() > positive[truth == 0].mean()
    assert model.classes_.tolist() == [0, 1]


def test_predict_is_the_argmax_of_predict_proba(sim_features):
    model = quick(sim_features, modules=["reactivity", "seqcontext"])
    proba = model.predict_proba(sim_features)
    assert model.predict(sim_features).tolist() == np.argmax(proba, axis=1).tolist()


def test_a_wider_table_is_fine_because_columns_are_reselected(sim_features):
    model = quick(sim_features, modules=["reactivity"])
    wider = sim_features.features.copy()
    wider["an_unrelated_column"] = 1.0
    assert model.predict_proba(wider) == pytest.approx(
        model.predict_proba(sim_features), abs=0.0
    )


def test_column_order_in_the_table_does_not_change_predictions(sim_features):
    """Columns are selected by name; a positional selection would go red here."""
    model = quick(sim_features, modules=["reactivity", "seqcontext"])
    shuffled = sim_features.features[list(reversed(sim_features.features.columns))]
    assert list(shuffled.columns) != list(sim_features.features.columns)
    assert model.predict_proba(shuffled) == pytest.approx(
        model.predict_proba(sim_features), abs=0.0
    )


def test_a_table_missing_the_trained_columns_is_refused_naming_them(sim_features):
    model = quick(sim_features, modules=["reactivity", "seqcontext"])
    narrow = sim_features.features[["reactivity_norm"]]
    with pytest.raises(ProbemapError) as excinfo:
        model.predict_proba(narrow)
    message = str(excinfo.value)
    assert "seq_" in message
    assert "Featurize the new data" in message


def test_the_training_size_and_class_balance_are_recorded(sim_features, sim_labels):
    model = quick(sim_features)
    assert model.n_train == len(sim_features)
    assert model.class_balance == {
        0: int((sim_labels == 0).sum()),
        1: int((sim_labels == 1).sum()),
    }


def test_a_featuretable_and_its_frame_are_interchangeable(sim_features):
    model = quick(sim_features)
    assert model.predict_proba(sim_features) == pytest.approx(
        model.predict_proba(sim_features.features), abs=0.0
    )


# ---------------------------------------------------------------------------
# clone_unfitted -- what makes honest cross-validation possible
# ---------------------------------------------------------------------------


def test_a_clone_is_unfitted_and_refuses_to_predict(sim_features):
    clone = quick(sim_features).clone_unfitted()
    assert clone.backend.is_fitted is False
    with pytest.raises(ProbemapError, match="has not been fitted yet"):
        clone.predict_proba(sim_features)


def test_a_clone_keeps_the_whole_recipe(sim_features):
    model = quick(sim_features, modules=["reactivity", "seqcontext"], n_jobs=2)
    clone = model.clone_unfitted()
    assert clone.backend_name == model.backend_name
    assert clone.task == model.task
    assert clone.modules == model.modules
    assert clone.columns == model.columns
    assert clone.n_jobs == model.n_jobs
    assert clone.random_state == model.random_state
    assert clone.backend is not model.backend


def test_fitting_a_clone_leaves_the_original_untouched(sim_features, sim_labels):
    model = quick(sim_features, modules=["reactivity", "seqcontext"])
    before = model.predict_proba(sim_features).copy()
    half = len(sim_features) // 2

    clone = model.clone_unfitted()
    clone.fit(sim_features.features.iloc[:half], sim_labels.iloc[:half])

    assert clone.n_train == half
    assert model.n_train == len(sim_features)
    assert model.predict_proba(sim_features) == pytest.approx(before, abs=0.0)


def test_fit_false_builds_the_recipe_without_fitting(sim_features):
    model = train(sim_features, modules=["reactivity"], backend="sklearn", fit=False)
    assert model.backend.is_fitted is False
    assert model.n_train == 0
    assert model.columns  # the recipe is still complete
    with pytest.raises(ProbemapError, match="has not been fitted yet"):
        model.predict_proba(sim_features)


def test_the_same_seed_gives_bit_identical_probabilities(sim_features):
    first = quick(sim_features, modules=["reactivity", "seqcontext"], random_state=0)
    second = quick(sim_features, modules=["reactivity", "seqcontext"], random_state=0)
    assert np.array_equal(
        first.predict_proba(sim_features), second.predict_proba(sim_features)
    )


# ---------------------------------------------------------------------------
# Estimator choice and parallelism
# ---------------------------------------------------------------------------


def test_estimator_params_reach_the_estimator_and_change_its_output(sim_features):
    """Echoing the parameter back is not evidence it was used."""
    shallow = quick(sim_features, estimator_params={"max_iter": 2})
    deep = quick(sim_features, estimator_params={"max_iter": 150})
    assert shallow.backend.estimator.max_iter == 2
    assert deep.backend.estimator.max_iter == 150
    assert not np.allclose(
        shallow.predict_proba(sim_features), deep.predict_proba(sim_features)
    )


def test_random_forest_takes_n_jobs_directly(sim_features):
    model = quick(
        sim_features,
        estimator="random_forest",
        n_jobs=2,
        estimator_params={"n_estimators": 5},
    )
    assert model.n_jobs_applied is True
    assert model.backend.estimator.n_jobs == 2
    assert model.backend.estimator.n_estimators == 5


def test_hist_gb_has_no_n_jobs_so_only_the_thread_pools_are_bounded(sim_features):
    pytest.importorskip("threadpoolctl")
    model = quick(sim_features, n_jobs=2)
    assert model.n_jobs_applied is False
    assert model.backend.threads_limited is True


def test_an_unknown_estimator_name_is_refused_listing_the_known_ones(sim_features):
    with pytest.raises(ProbemapError, match="Unknown sklearn estimator") as excinfo:
        quick(sim_features, estimator="svm")
    assert "hist_gb" in str(excinfo.value)
    assert "random_forest" in str(excinfo.value)


def test_a_scikit_learn_instance_is_used_as_given(sim_features):
    linear = pytest.importorskip("sklearn.linear_model")
    model = train(
        sim_features,
        modules=["reactivity"],
        backend="sklearn",
        estimator=linear.LogisticRegression(max_iter=200),
    )
    assert type(model.backend.estimator).__name__ == "LogisticRegression"
    assert "LogisticRegression" in model.describe()
    assert model.n_jobs_applied is False


def test_the_sklearn_backend_refuses_autogluon_options(sim_features):
    with pytest.raises(ProbemapError, match="does not take") as excinfo:
        train(
            sim_features,
            modules=["reactivity"],
            backend="sklearn",
            time_limit=30,
        )
    assert "time_limit" in str(excinfo.value)
    assert "estimator_params" in str(excinfo.value)


@pytest.mark.parametrize("n_jobs", [None, 0, -1])
def test_thread_limiting_is_skipped_for_none_or_non_positive(n_jobs):
    with _limit_threads(n_jobs) as limited:
        assert limited is False


def test_thread_limiting_reports_that_it_applied():
    pytest.importorskip("threadpoolctl")
    with _limit_threads(2) as limited:
        assert limited is True


# ---------------------------------------------------------------------------
# The AutoGluon extra, with AutoGluon ABSENT
# ---------------------------------------------------------------------------


@pytest.fixture
def no_autogluon(monkeypatch):
    """Make ``import autogluon`` fail, however it is spelled.

    ``None`` in ``sys.modules`` is the documented way to make an import raise
    ``ImportError`` without touching the filesystem, so this works identically
    on the dev machine (where AutoGluon is installed) and in CI (where it is
    not) -- which is the only way the extra-absent branch can be covered at all
    on a machine that has the extra.
    """
    for name in ("autogluon", "autogluon.tabular"):
        monkeypatch.setitem(sys.modules, name, None)


def test_building_an_autogluon_model_does_not_import_autogluon(no_autogluon):
    """The import is lazy, so a recipe can be built on a machine without it."""
    frame, labels = tiny_frame()
    model = train(
        frame, labels=labels, modules=["reactivity"], backend="autogluon", fit=False
    )
    assert model.backend_name == "autogluon"
    assert isinstance(model.backend, AutoGluonBackend)
    assert model.mode == "independent"


def test_a_missing_autogluon_gives_an_actionable_probemap_error(no_autogluon):
    frame, labels = tiny_frame()
    with pytest.raises(ProbemapError) as excinfo:
        train(frame, labels=labels, modules=["reactivity"], backend="autogluon")
    message = str(excinfo.value)
    assert "pip install 'probemap[autogluon]'" in message
    assert "optional" in message
    assert "backend='sklearn'" in message


def test_the_missing_autogluon_error_does_not_leak_a_raw_import_failure(
    no_autogluon,
):
    """A ``ModuleNotFoundError`` reaching the user would be the bug."""
    frame, labels = tiny_frame()
    with pytest.raises(ProbemapError) as excinfo:
        train(frame, labels=labels, modules=["reactivity"], backend="autogluon")
    assert type(excinfo.value) is ProbemapError
    message = str(excinfo.value)
    assert "ModuleNotFoundError" not in message
    assert "Traceback" not in message
    # The original cause is preserved for a debugger, just not shown as the
    # message the user has to read.
    assert isinstance(excinfo.value.__cause__, ImportError)


def test_an_unfitted_autogluon_backend_refuses_to_predict():
    frame, _ = tiny_frame()
    with pytest.raises(ProbemapError, match="has not been fitted yet"):
        AutoGluonBackend().predict_proba(frame)


def test_the_autogluon_clone_forgets_the_model_directory():
    """Two folds sharing one directory would overwrite each other's models."""
    backend = AutoGluonBackend(path="somewhere", fit_kwargs={"num_bag_folds": 2})
    clone = backend.clone_unfitted()
    assert clone.options["path"] is None
    assert backend.options["path"] == "somewhere"
    clone.options["fit_kwargs"]["num_bag_folds"] = 9
    assert backend.options["fit_kwargs"]["num_bag_folds"] == 2


def test_column_sanitization_keeps_plus_and_minus_offsets_apart():
    """``seq_-3_A`` and ``seq_+3_A`` must not collapse onto one name."""
    mapping = _sanitize_columns(["seq_-3_A", "seq_+3_A", "seq_+0_A"])
    assert len(set(mapping.values())) == 3
    assert mapping["seq_-3_A"] == "seq_m3_A"
    assert mapping["seq_+3_A"] == "seq_p3_A"
    assert all(name.replace("_", "").isalnum() for name in mapping.values())


def test_column_sanitization_breaks_residual_collisions_and_leading_digits():
    mapping = _sanitize_columns(["a b", "a/b", "3prime", ""])
    assert len(set(mapping.values())) == 4
    assert mapping["a b"] == "a_b"
    assert mapping["a/b"] == "a_b__2"
    assert mapping["3prime"].startswith("f_")
    assert mapping[""].startswith("f_")


# ---------------------------------------------------------------------------
# The AutoGluon extra, with AutoGluon PRESENT
#
# CI deliberately installs no AutoGluon (the base matrix is 12 cells and the
# extra pulls in torch), so everything below skips there and runs on a dev
# machine that has it.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def autogluon_model(sim_features):
    """One real AutoGluon fit, shared by every test that needs one.

    Restricted to a single LightGBM model with no presets: the point is that
    the backend plumbing works, not that AutoGluon's model zoo does.
    """
    pytest.importorskip("autogluon.tabular")
    model = train(
        sim_features,
        task="paired",
        modules=["reactivity"],
        backend="autogluon",
        time_limit=20,
        presets=None,
        fit_kwargs={"hyperparameters": {"GBM": {}}},
    )
    yield model
    model.backend.cleanup()


def test_autogluon_fits_and_predicts_through_the_same_interface(
    autogluon_model, sim_features, sim_labels
):
    proba = autogluon_model.predict_proba(sim_features)
    assert proba.shape == (len(sim_features), 2)
    assert proba.sum(axis=1) == pytest.approx(np.ones(len(sim_features)))
    assert autogluon_model.classes_.tolist() == [0, 1]
    truth = sim_labels.to_numpy()
    assert proba[truth == 1, 1].mean() > proba[truth == 0, 1].mean()


def test_autogluon_cross_validates_down_the_identical_evaluate_path(
    autogluon_model, sim_features
):
    report = evaluate(autogluon_model, sim_features, n_splits=2, random_state=0)
    assert report.leakage_checked
    assert all(not fold.overlap for fold in report.folds)
    assert np.isfinite(report.auroc)
    assert "autogluon" in report.model_description


def test_autogluon_cleanup_removes_the_temporary_model_directory(sim_features):
    pytest.importorskip("autogluon.tabular")
    frame, labels = tiny_frame(60)
    model = train(
        frame,
        labels=labels,
        modules=["reactivity"],
        backend="autogluon",
        time_limit=15,
        presets=None,
        fit_kwargs={"hyperparameters": {"GBM": {}}},
    )
    path = Path(model.backend._temp_path)
    assert path.is_dir()
    model.backend.cleanup()
    assert not path.exists()
    assert model.backend.is_fitted is False


# ---------------------------------------------------------------------------
# The Predictor protocol
# ---------------------------------------------------------------------------


def test_train_returns_the_documented_class(sim_features):
    model = quick(sim_features)
    assert isinstance(model, TrainedModel)
    assert isinstance(model.backend, SklearnBackend)
    assert model.backend_name == "sklearn"


def test_the_protocol_is_satisfied_by_everything_evaluate_accepts(sim_features):
    model = quick(sim_features)
    assert isinstance(model, Predictor)
    assert isinstance(ReactivityThresholdBaseline(), Predictor)
    for method in ("fit", "predict_proba", "clone_unfitted"):
        assert callable(getattr(model, method))


def test_the_base_backend_leaves_fit_and_predict_to_its_subclasses():
    backend = ModelBackend()
    frame, labels = tiny_frame(4)
    with pytest.raises(NotImplementedError):
        backend.fit(frame, labels)
    with pytest.raises(NotImplementedError):
        backend.predict_proba(frame)
    assert backend.classes_.tolist() == [0, 1]
    assert backend.is_fitted is False


def test_an_unfitted_sklearn_backend_says_how_to_fix_it():
    with pytest.raises(ProbemapError, match="train"):
        SklearnBackend().predict_proba(tiny_frame(4)[0])


# ---------------------------------------------------------------------------
# A mistyped backend option is a user mistake, on both backends
#
# The sklearn branch has always raised a ProbemapError naming what it accepts.
# The autogluon branch forwarded straight into the constructor, so a typo came
# back as a bare TypeError naming a class the caller never mentioned. Both
# branches now answer the same way -- and the autogluon check reads the
# signature rather than catching TypeError, so an unrelated TypeError raised
# inside the constructor is not relabelled as a bad option name.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["sklearn", "autogluon"])
def test_a_mistyped_backend_option_is_a_probemap_error(backend):
    frame, labels = tiny_frame(40)
    with pytest.raises(ProbemapError) as excinfo:
        train(
            frame,
            labels=labels,
            modules=["reactivity"],
            backend=backend,
            fit=False,
            time_limi=5,
        )
    message = str(excinfo.value)
    assert "time_limi" in message
    assert not isinstance(excinfo.value, TypeError)
    assert "unexpected keyword argument" not in message


def test_the_autogluon_option_error_lists_what_it_does_accept():
    """Naming the bad option is not enough to act on; name the good ones."""
    frame, labels = tiny_frame(40)
    with pytest.raises(ProbemapError) as excinfo:
        train(
            frame,
            labels=labels,
            modules=["reactivity"],
            backend="autogluon",
            fit=False,
            presests="best_quality",
        )
    message = str(excinfo.value)
    assert "presests" in message
    for option in ("presets", "time_limit", "eval_metric", "fit_kwargs"):
        assert option in message
    # `n_jobs` is train()'s own argument, not a backend option to pass again.
    assert "'n_jobs'" not in message


def test_a_correctly_spelled_autogluon_option_still_builds():
    """The guard must not reject the real option names it lists."""
    frame, labels = tiny_frame(40)
    model = train(
        frame,
        labels=labels,
        modules=["reactivity"],
        backend="autogluon",
        fit=False,
        time_limit=5,
        presets="medium_quality",
    )
    assert isinstance(model.backend, AutoGluonBackend)
    assert model.backend_options["time_limit"] == 5
