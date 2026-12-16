"""Unit tests for the ``reactivity`` feature module (SPEC 4.1).

The headline regression tests for boxplot normalization -- idempotence on
already-normalized data, branch agreement, and the ``reactivity_std_err``
scaling -- live in ``test_regressions.py``, which is where ``AGENT_LOG.md``'s
bug list is pinned. This module covers the module's own contract: the shape
and naming of its output, its options, and the degenerate inputs.
"""

from __future__ import annotations

import math

import helpers
import numpy as np
import pandas as pd
import pytest

from probemap.errors import ProbemapError
from probemap.features import FeatureContext
from probemap.features.reactivity import (
    NORMALIZATION_METHODS,
    ReactivityModule,
    boxplot_norm_factor,
    normalize_profile,
)


def build(table, **options) -> pd.DataFrame:
    return ReactivityModule()(table, FeatureContext(options={"reactivity": options}))


# ---------------------------------------------------------------------------
# boxplot_norm_factor
# ---------------------------------------------------------------------------


def test_factor_matches_the_reference_on_simulated_profiles(sim_table, manifest):
    """Every simulated RNA reproduces ShapeMapper2's own ``find_boxplot_factor``.

    ``helpers.reference_boxplot_factor`` is transcribed from ShapeMapper2's
    source, not imported from probemap, so the two sides are independent.
    """
    for name in manifest["rnas"]:
        values = sim_table.loc[sim_table["rna_id"] == name, "reactivity"]
        usable = [v for v in values if not math.isnan(v)]
        assert len(usable) >= 20, name
        assert boxplot_norm_factor(values.to_numpy()) == pytest.approx(
            helpers.reference_boxplot_factor(usable), rel=1e-12, abs=1e-15
        ), name


def test_factor_is_nan_when_nothing_is_usable():
    assert math.isnan(boxplot_norm_factor(np.array([np.nan, np.nan])))
    assert math.isnan(boxplot_norm_factor(np.array([], dtype=float)))


def test_factor_ignores_infinities():
    finite = np.array([0.1, 0.2, 0.3, 0.4, 0.5] * 8, dtype=float)
    with_inf = np.concatenate([finite, [np.inf, -np.inf]])
    assert boxplot_norm_factor(with_inf) == pytest.approx(boxplot_norm_factor(finite))


def test_factor_is_positively_homogeneous(sim_table):
    """Scaling a profile by ``k`` scales its factor by ``k``.

    That is what makes normalization put every RNA on one scale; a factor that
    did not scale with the data would leave the scale of the output tied to
    the scale of the input.
    """
    values = sim_table.loc[sim_table["rna_id"] == "sim_D", "reactivity"].to_numpy()
    base = boxplot_norm_factor(values)
    for multiplier in (0.25, 3.0, 17.5):
        assert boxplot_norm_factor(values * multiplier) == pytest.approx(
            base * multiplier, rel=1e-12
        )


def test_factor_of_a_flat_profile_is_that_constant():
    """Degenerate input: every value identical, so nothing survives trimming."""
    assert boxplot_norm_factor(np.full(200, 0.7)) == pytest.approx(0.7)


def test_only_boxplot_ships():
    assert sorted(NORMALIZATION_METHODS) == ["boxplot"]


def test_unknown_method_raises():
    with pytest.raises(ProbemapError, match="winsor_zscore|Unknown normalization"):
        normalize_profile(pd.Series([0.1, 0.2, 0.3]), method="winsor_zscore")


def test_normalize_profile_divides_by_the_factor():
    values = pd.Series(np.linspace(0.0, 2.0, 200))
    normalized, factor = normalize_profile(values)
    assert factor == pytest.approx(boxplot_norm_factor(values.to_numpy()))
    assert np.allclose(normalized.to_numpy(), values.to_numpy() / factor)


def test_normalize_profile_leaves_unnormalizable_data_alone():
    values = pd.Series([np.nan, np.nan, np.nan])
    normalized, factor = normalize_profile(values)
    assert math.isnan(factor)
    assert normalized.isna().all()


def test_normalize_profile_handles_a_zero_factor():
    """A factor of 0 must not produce ``inf``; the profile passes through."""
    values = pd.Series(np.zeros(100))
    normalized, factor = normalize_profile(values)
    assert math.isnan(factor)
    assert (normalized == 0).all()


# ---------------------------------------------------------------------------
# ReactivityModule
# ---------------------------------------------------------------------------


def test_module_columns_and_index(sim_profile):
    features = build(sim_profile)
    assert list(features.columns) == ["reactivity_norm", "reactivity_std_err"]
    assert features.index.equals(sim_profile.index)


def test_module_records_factors_and_method_in_attrs(sim_profile):
    features = build(sim_profile)
    assert set(features.attrs["norm_factors"]) == {"sim_D"}
    assert features.attrs["norm_method"] == "boxplot"


def test_include_std_err_false_drops_the_column(sim_profile):
    features = build(sim_profile, include_std_err=False)
    assert list(features.columns) == ["reactivity_norm"]


def test_std_err_column_absent_from_the_table(sim_profile):
    stripped = sim_profile.drop(columns=["std_err"])
    features = build(stripped)
    assert list(features.columns) == ["reactivity_norm"]


def test_nan_is_left_in_place_for_featurize_to_count(sim_profile, manifest):
    features = build(sim_profile)
    assert int(features["reactivity_norm"].isna().sum()) == (
        manifest["rnas"]["sim_D"]["missing"]
    )


def test_normalization_is_per_rna_not_pooled():
    """A loud RNA must not rescale a quiet one.

    Two RNAs differing only by a factor of 50 must come out on the same scale;
    a pooled factor would leave them 50x apart.
    """
    rng = np.random.default_rng(0)
    base = np.abs(rng.normal(1.0, 0.4, 200))
    table = pd.DataFrame(
        {
            "rna_id": ["quiet"] * 200 + ["loud"] * 200,
            "position": list(range(1, 201)) * 2,
            "nucleotide": ["A"] * 400,
            "reactivity": np.concatenate([base, base * 50.0]),
            "std_err": np.concatenate([base * 0.1, base * 5.0]),
        }
    )
    features = build(table)
    factors = features.attrs["norm_factors"]
    assert factors["loud"] == pytest.approx(factors["quiet"] * 50.0, rel=1e-9)
    quiet = features["reactivity_norm"].to_numpy()[:200]
    loud = features["reactivity_norm"].to_numpy()[200:]
    assert np.allclose(quiet, loud, rtol=1e-9)


def test_unnormalizable_rna_is_passed_through_with_a_nan_factor():
    table = pd.DataFrame(
        {
            "rna_id": ["blank"] * 5,
            "position": range(1, 6),
            "nucleotide": list("ACGUA"),
            "reactivity": [np.nan] * 5,
            "std_err": [np.nan] * 5,
        }
    )
    features = build(table)
    assert math.isnan(features.attrs["norm_factors"]["blank"])
    assert features["reactivity_norm"].isna().all()


def test_unnormalizable_rna_leaves_std_err_unscaled():
    """With no usable factor the error cannot be rescaled, so it passes through."""
    table = pd.DataFrame(
        {
            "rna_id": ["blank"] * 5,
            "position": range(1, 6),
            "nucleotide": list("ACGUA"),
            "reactivity": [np.nan] * 5,
            "std_err": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )
    features = build(table)
    assert list(features["reactivity_std_err"]) == [0.1, 0.2, 0.3, 0.4, 0.5]


def test_module_identity():
    module = ReactivityModule()
    assert module.name == "reactivity"
    assert module.description
    assert "reactivity" in repr(module)
