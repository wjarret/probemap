"""Unit tests for the ``ringcorr`` feature module (SPEC 4.3).

SPEC 4.3's exception contract -- a clear ``MissingInputError``, never a bare
``KeyError`` -- is pinned in ``test_regressions.py``. This module covers the
three summary statistics themselves, recomputed from the raw correlation pairs
rather than from the module's own helpers, plus the filtering options.
"""

from __future__ import annotations

import helpers
import numpy as np
import pandas as pd
import pytest

from conftest import SIM_CORRS
from probemap.errors import MissingInputError
from probemap.features import FeatureContext
from probemap.features.ringcorr import RingCorrModule

COLUMNS = ["ring_degree", "ring_max_z", "ring_mean_partner_distance"]


def build(table, rings, **options) -> pd.DataFrame:
    return RingCorrModule()(
        table, FeatureContext(rings=rings, options={"ringcorr": options})
    )


def raw_pairs() -> list[tuple[int, int, float]]:
    """The simulated ``.corrs`` read without probemap."""
    _, header, rows = helpers.read_corrs_raw(SIM_CORRS)
    i, j, z = header.index("i"), header.index("j"), header.index("Zij")
    return [(int(row[i]), int(row[j]), float(row[z])) for row in rows]


# ---------------------------------------------------------------------------
# Shape and naming
# ---------------------------------------------------------------------------


def test_columns_and_index(sim_profile, sim_rings):
    features = build(sim_profile, sim_rings)
    assert list(features.columns) == COLUMNS
    assert features.index.equals(sim_profile.index)


def test_options_are_recorded_in_attrs(sim_profile, sim_rings):
    features = build(sim_profile, sim_rings, z_threshold=3.0, positive_only=True)
    assert features.attrs["z_threshold"] == 3.0
    assert features.attrs["positive_only"] is True


# ---------------------------------------------------------------------------
# The three statistics, against an independent recomputation
# ---------------------------------------------------------------------------


def test_degree_sums_to_twice_the_pair_count(sim_profile, sim_rings):
    """Each correlation contributes to both of its nucleotides."""
    features = build(sim_profile, sim_rings)
    assert features["ring_degree"].sum() == 2 * len(raw_pairs())


def test_every_statistic_matches_a_brute_force_recomputation(sim_profile, sim_rings):
    features = build(sim_profile, sim_rings)
    expected = helpers.brute_force_ringcorr(raw_pairs())
    for position, row in zip(sim_profile["position"], features.itertuples(index=False)):
        if position in expected:
            degree, max_z, distance = expected[position]
            assert row.ring_degree == degree, position
            assert row.ring_max_z == pytest.approx(max_z), position
            assert row.ring_mean_partner_distance == pytest.approx(distance), position
        else:
            assert row.ring_degree == 0.0, position
            assert np.isnan(row.ring_max_z), position
            assert np.isnan(row.ring_mean_partner_distance), position


def test_positions_without_partners_are_nan_not_zero(sim_profile, sim_rings):
    """``degree`` 0 is a measurement; ``max_z`` and distance are undefined.

    They stay NaN so ``featurize`` can count them and warn that a filled
    distance of 0 is not a physically possible distance.
    """
    features = build(sim_profile, sim_rings)
    no_partner = features["ring_degree"] == 0
    assert no_partner.any()
    assert features.loc[no_partner, "ring_max_z"].isna().all()
    assert features.loc[no_partner, "ring_mean_partner_distance"].isna().all()
    assert features.loc[~no_partner, "ring_max_z"].notna().all()


def test_max_z_is_the_largest_zij_in_the_file(sim_profile, sim_rings):
    features = build(sim_profile, sim_rings)
    assert features["ring_max_z"].max() == pytest.approx(
        max(z for _, _, z in raw_pairs())
    )


def test_distance_is_absolute_separation(sim_profile, sim_rings):
    features = build(sim_profile, sim_rings)
    assert (features["ring_mean_partner_distance"].dropna() > 0).all()
    assert features["ring_mean_partner_distance"].max() <= max(
        abs(j - i) for i, j, _ in raw_pairs()
    )


# ---------------------------------------------------------------------------
# Filtering options
# ---------------------------------------------------------------------------


def test_z_threshold_drops_weak_correlations(sim_profile, sim_rings):
    cutoff = float(sim_rings["zij"].median())
    kept = int((sim_rings["zij"] >= cutoff).sum())
    assert 0 < kept < len(sim_rings)
    features = build(sim_profile, sim_rings, z_threshold=cutoff)
    assert features["ring_degree"].sum() == 2 * kept
    assert features["ring_max_z"].dropna().min() >= cutoff


def test_positive_only_keeps_only_positive_correlations(sim_profile, sim_rings):
    kept = int((sim_rings["sign"] > 0).sum())
    assert 0 < kept < len(sim_rings)
    features = build(sim_profile, sim_rings, positive_only=True)
    assert features["ring_degree"].sum() == 2 * kept


def test_a_threshold_that_removes_everything_leaves_degree_zero(sim_profile, sim_rings):
    features = build(sim_profile, sim_rings, z_threshold=1e9)
    assert (features["ring_degree"] == 0).all()
    assert features["ring_max_z"].isna().all()


# ---------------------------------------------------------------------------
# Multi-RNA behaviour
# ---------------------------------------------------------------------------


def test_correlations_are_matched_per_rna(sim_profile, sim_rings):
    """An RNA the correlation table does not cover gets degree 0, not someone
    else's correlations."""
    other = sim_profile.copy()
    other["rna_id"] = "uncovered"
    combined = pd.concat([sim_profile, other], ignore_index=True)
    features = build(combined, sim_rings)

    covered = features[: len(sim_profile)]
    uncovered = features[len(sim_profile) :]
    assert covered["ring_degree"].sum() == 2 * len(raw_pairs())
    assert (uncovered["ring_degree"] == 0).all()
    assert uncovered["ring_max_z"].isna().all()


def test_requires_at_least_one_shared_rna(sim_profile, sim_rings):
    mismatched = sim_rings.copy()
    mismatched["rna_id"] = "somewhere_else"
    with pytest.raises(MissingInputError, match="does not cover any RNA"):
        build(sim_profile, mismatched)


def test_module_identity():
    module = RingCorrModule()
    assert module.name == "ringcorr"
    assert module.description
