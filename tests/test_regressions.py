"""Regression tests for the specific bugs ``AGENT_LOG.md`` records as fixed.

Each test here corresponds to a named defect that was found in working code,
measured, and repaired. They are the highest-value tests in the suite because
each one is known to have gone red once already, on real data, for a real
reason.

``AGENT_LOG.md`` also records a *failed* check: validating normalization by
Pearson ``r > 0.95`` against ``Norm_profile``. That was vacuous -- ``r`` was
1.000000 both before and after the fix, because Pearson is scale-invariant and
both columns are multiples of the same raw profile, so the check was
structurally incapable of detecting a normalization-factor error. Every
normalization test below is therefore written to be **scale-sensitive**:
absolute factors, element-wise differences, and ratios. None of them is a
correlation.

One further regression -- the missing-value report must be printed *after* the
output file is written -- needs a subprocess and lives in
``test_cli.py::test_report_is_not_printed_when_the_write_fails``.
"""

from __future__ import annotations

import math
import statistics

import helpers
import numpy as np
import pytest

from conftest import RNASEP_CORRS, RNASEP_CT, RNASEP_PROFILE, WEEKS_SHAPE
from probemap import io
from probemap.errors import MissingInputError
from probemap.features import FeatureContext
from probemap.features.reactivity import ReactivityModule, boxplot_norm_factor
from probemap.features.seqcontext import BASES, SeqContextModule
from probemap.featurize import featurize

# ShapeMapper2 writes Norm_profile with six significant figures, so agreement
# with it can only be checked down to that rounding floor.
NORM_PRINT_TOLERANCE = 1e-6

#: The factor ShapeMapper2's own algorithm produces for the shipped RNase P
#: profile. The implementation that shipped before the fix produced
#: 0.00795624 here -- 2.206x too small, i.e. every reactivity 2.206x too large.
RNASEP_REFERENCE_FACTOR = 0.017551310344827587
RNASEP_BUGGY_FACTOR = 0.00795624


# ===========================================================================
# Bug 1 -- boxplot normalization did not implement the cited scheme
# ===========================================================================


def test_rnasep_norm_factor_is_the_reference_value(rnasep_raw):
    """Absolute pin on the RNase P normalization factor.

    Three deviations from ShapeMapper2's ``find_boxplot_factor`` were present
    at once: the Tukey fence ``Q3 + 1.5*IQR`` instead of ``1.5*|Q1 - Q3|``, a
    missing ``max(quartile_limit, rank_limit)`` rule, and an average over
    ``ceil(0.10 * kept)`` rather than ``n // 10`` of the original count.
    Together they gave 0.00795624 instead of 0.01755131.
    """
    values = rnasep_raw["Reactivity_profile"].to_numpy(float)
    factor = boxplot_norm_factor(values)
    assert factor == pytest.approx(RNASEP_REFERENCE_FACTOR, rel=1e-12)
    assert factor != pytest.approx(RNASEP_BUGGY_FACTOR, rel=1e-3)


def test_rnasep_norm_factor_matches_an_independent_transcription(rnasep_raw):
    """The same number, re-derived from ShapeMapper2's source in ``helpers``."""
    values = [
        value
        for value in rnasep_raw["Reactivity_profile"].tolist()
        if not math.isnan(value)
    ]
    assert boxplot_norm_factor(
        rnasep_raw["Reactivity_profile"].to_numpy(float)
    ) == pytest.approx(helpers.reference_boxplot_factor(values), rel=1e-12)


def test_normalized_reactivity_matches_shapemapper_element_by_element(
    rnasep_profile, rnasep_raw
):
    """``reactivity_norm`` equals ShapeMapper2's ``Norm_profile`` to its
    printed precision.

    Deliberately an element-wise absolute difference, **not** a correlation:
    a wrong normalization factor leaves the correlation at exactly 1.000000
    while moving every value, which is how the original bug survived review.
    """
    features = ReactivityModule()(rnasep_profile, FeatureContext())
    ours = features["reactivity_norm"].to_numpy(float)
    theirs = rnasep_raw["Norm_profile"].to_numpy(float)
    comparable = np.isfinite(theirs)
    assert comparable.sum() == 295

    difference = np.max(np.abs(ours[comparable] - theirs[comparable]))
    assert difference < NORM_PRINT_TOLERANCE, (
        f"max |ours - Norm_profile| = {difference:.3e}; a factor error shows up "
        "here even though it leaves Pearson r at 1.000000"
    )


def test_a_wrong_factor_would_be_caught_by_the_element_wise_check(
    rnasep_profile, rnasep_raw
):
    """Proof that the element-wise check is not vacuous.

    A 1% error in the factor -- far smaller than the 2.206x the real bug
    introduced -- already blows past the tolerance, while Pearson ``r`` stays
    at 1.000000. This test is the control for the one above it.
    """
    theirs = rnasep_raw["Norm_profile"].to_numpy(float)
    comparable = np.isfinite(theirs)
    perturbed = (
        rnasep_profile["reactivity"].to_numpy(float) / (RNASEP_REFERENCE_FACTOR * 1.01)
    )

    difference = np.max(np.abs(perturbed[comparable] - theirs[comparable]))
    assert difference > NORM_PRINT_TOLERANCE

    correlation = float(
        np.corrcoef(perturbed[comparable], theirs[comparable])[0, 1]
    )
    assert correlation == pytest.approx(1.0, abs=1e-12), (
        "Pearson r is blind to this error -- which is why it is not used"
    )


def test_all_weeks_rnas_reproduce_the_reference_factor():
    """Both branches of the algorithm, on all 22 real RNAs.

    The old implementation used a *different algorithm* below 100 usable
    nucleotides, so this parametrisation over 7 small and 15 large RNAs is
    what pins the branch that diverged.
    """
    raw = helpers.read_shape_raw(WEEKS_SHAPE)
    assert len(raw) == 22
    small = large = 0
    for name, tokens in raw.items():
        values = np.array(
            [np.nan if token.lower() == "nan" else float(token) for token in tokens]
        )
        usable = [value for value in values.tolist() if not math.isnan(value)]
        if len(usable) < 100:
            small += 1
        else:
            large += 1
        assert boxplot_norm_factor(values) == pytest.approx(
            helpers.reference_boxplot_factor(usable), rel=1e-12, abs=1e-15
        ), name
    assert small == 7 and large == 15, "the example set should exercise both branches"


def _weeks_factors() -> dict[str, tuple[int, float]]:
    """``{rna: (usable_count, norm_factor)}`` for the 22-RNA set."""
    raw = helpers.read_shape_raw(WEEKS_SHAPE)
    out = {}
    for name, tokens in raw.items():
        values = np.array(
            [np.nan if token.lower() == "nan" else float(token) for token in tokens]
        )
        usable = int(np.isfinite(values).sum())
        out[name] = (usable, boxplot_norm_factor(values))
    return out


def test_normalization_is_idempotent_on_already_normalized_data():
    """``weeks_set.shape`` ships pre-normalized, so re-normalizing is a no-op.

    This is the strongest available check that does not depend on a reference
    column: the boxplot scheme is idempotent, so a correct implementation
    returns factors near 1.0 on data that has already been through it. The
    implementation that shipped before the fix returned 0.35 to 1.25 here --
    a 3.58x spread. The corrected one returns 0.71 to 1.07, a 1.51x spread.
    """
    factors = {name: factor for name, (_, factor) in _weeks_factors().items()}
    assert len(factors) == 22

    out_of_band = {
        name: factor for name, factor in factors.items() if not 0.60 < factor < 1.20
    }
    assert out_of_band == {}, (
        "re-normalizing already-normalized data should return ~1.0 per RNA; "
        f"these did not: {out_of_band}"
    )

    spread = max(factors.values()) / min(factors.values())
    assert spread < 2.0, (
        f"per-RNA factors span {spread:.2f}x on data that is already "
        "normalized; the pre-fix implementation spanned 3.58x"
    )


def test_the_two_branches_agree_with_each_other():
    """The ``<100`` and ``>=100`` branches must not disagree systematically.

    The pre-fix code made feature scale a function of RNA size: factors
    clustered around 0.50 for the seven small RNAs and 1.13 for the fifteen
    large ones, a ratio of 0.44. Because SPEC 6.3 splits cross-validation
    **by RNA**, that artifact would have sat directly across the train/test
    boundary. The fixed code gives 0.81 and 1.00, a ratio of 0.81.
    """
    factors = _weeks_factors()
    small = [factor for usable, factor in factors.values() if usable < 100]
    large = [factor for usable, factor in factors.values() if usable >= 100]
    assert len(small) == 7 and len(large) == 15

    ratio = statistics.median(small) / statistics.median(large)
    assert 0.70 <= ratio <= 1.40, (
        f"the <100 and >=100 branches disagree by {ratio:.3f}x; "
        "the pre-fix implementation gave 0.44"
    )

    for group, name in ((small, "<100"), (large, ">=100")):
        assert 0.60 < statistics.median(group) < 1.20, (
            f"the {name} branch is off-scale on already-normalized data"
        )


# A third framing of "feature scale must not track RNA size" was written and
# then deliberately removed: a Spearman rank correlation between usable count
# and normalization factor over the 22 RNAs gives rho=0.38 with the fixed
# implementation and rho=0.48 with the pre-fix one. It cannot separate them,
# so it would have been a second vacuous check of exactly the kind
# AGENT_LOG.md's Pearson note warns about. A branch-continuity framing
# (factors at 99 vs 100 usable nucleotides) was also tried and rejected: the
# reference algorithm itself moves by 1.3-1.9x there, because a prefix of a
# real profile is genuinely different data. The two tests above --- the
# absolute idempotence band and the per-branch median ratio --- are the ones
# that actually go red, and they are verified to do so.


# ===========================================================================
# Bug 3 -- reactivity_std_err was not divided by the per-RNA factor
# ===========================================================================


def test_std_err_is_scaled_by_the_same_factor_as_the_reactivity(
    rnasep_profile, rnasep_raw
):
    """``reactivity_std_err`` must match ShapeMapper2's own ``Norm_stderr``.

    Before the fix the column passed through unscaled, so it described the
    *raw* reactivity while sitting next to the *normalized* one -- two columns
    on different scales, and not comparable across RNAs with different
    factors. The error was 2.592e-02; it is now 4.998e-07, the file's printing
    floor.
    """
    features = ReactivityModule()(rnasep_profile, FeatureContext())
    ours = features["reactivity_std_err"].to_numpy(float)
    theirs = rnasep_raw["Norm_stderr"].to_numpy(float)
    comparable = np.isfinite(theirs)
    assert comparable.sum() == 295

    difference = np.max(np.abs(ours[comparable] - theirs[comparable]))
    assert difference < NORM_PRINT_TOLERANCE, (
        f"max |ours - Norm_stderr| = {difference:.3e}"
    )

    # ...and the unscaled column, which is what used to ship, is far away.
    raw_std_err = rnasep_profile["std_err"].to_numpy(float)
    unscaled_difference = np.max(np.abs(raw_std_err[comparable] - theirs[comparable]))
    assert unscaled_difference > 1e-3, (
        "the unscaled column must be clearly distinguishable from the scaled one, "
        "otherwise this test could not have caught the bug"
    )


def test_std_err_ratio_is_exactly_one_over_the_norm_factor(rnasep_profile):
    """The scaling is the same single factor, not an approximation of it."""
    features = ReactivityModule()(rnasep_profile, FeatureContext())
    factor = features.attrs["norm_factors"]["rnasep"]
    assert factor == pytest.approx(RNASEP_REFERENCE_FACTOR, rel=1e-12)

    raw = rnasep_profile["std_err"].to_numpy(float)
    scaled = features["reactivity_std_err"].to_numpy(float)
    usable = np.isfinite(raw) & (raw != 0)
    ratios = scaled[usable] / raw[usable]
    assert np.allclose(ratios, 1.0 / factor, rtol=1e-12)


def test_both_reactivity_columns_share_one_scale(sim_table):
    """Across RNAs with genuinely different factors, the ratio is per-RNA."""
    features = ReactivityModule()(sim_table, FeatureContext())
    factors = features.attrs["norm_factors"]
    assert len({round(value, 6) for value in factors.values()}) > 1

    for name, factor in factors.items():
        mask = (sim_table["rna_id"] == name).to_numpy()
        raw = sim_table.loc[mask, "std_err"].to_numpy(float)
        scaled = features.loc[mask, "reactivity_std_err"].to_numpy(float)
        usable = np.isfinite(raw) & (raw != 0)
        assert np.allclose(scaled[usable] / raw[usable], 1.0 / factor, rtol=1e-12), name


# ===========================================================================
# seqcontext must not bleed across rna_id boundaries
# ===========================================================================


def test_seqcontext_does_not_pick_up_the_next_rnas_bases(weeks_table):
    """The 22-RNA probe: 21 adjacent pairs, every boundary block all-zero.

    The strongest form of the check -- for each pair of RNAs adjacent in the
    table, assert the earlier one's final rows do not encode the later one's
    opening bases.
    """
    window = 3
    features = SeqContextModule()(
        weeks_table, FeatureContext(options={"seqcontext": {"window": window}})
    )
    order = list(dict.fromkeys(weeks_table["rna_id"]))
    assert len(order) == 22

    bleeds = []
    for current, following in zip(order, order[1:]):
        current_rows = weeks_table.index[weeks_table["rna_id"] == current]
        following_rows = weeks_table.index[weeks_table["rna_id"] == following]
        next_bases = list(weeks_table.loc[following_rows[:window], "nucleotide"])
        for offset, base in enumerate(next_bases, start=1):
            if base in BASES:
                value = features.loc[current_rows[-1], f"seq_+{offset}_{base}"]
                if value != 0:
                    bleeds.append((current, following, offset, base))
    assert bleeds == [], f"window crossed an rna_id boundary: {bleeds[:5]}"


def test_seqcontext_boundary_blocks_are_all_zero(weeks_table):
    """Every RNA's first and last ``window`` offset blocks are empty."""
    window = 3
    features = SeqContextModule()(
        weeks_table, FeatureContext(options={"seqcontext": {"window": window}})
    )
    checked = 0
    for _, rows in weeks_table.groupby("rna_id", sort=False):
        first, last = rows.index[0], rows.index[-1]
        for offset in range(1, window + 1):
            assert sum(features.loc[last, f"seq_+{offset}_{b}"] for b in BASES) == 0
            assert sum(features.loc[first, f"seq_-{offset}_{b}"] for b in BASES) == 0
            checked += 2
    assert checked == 2 * window * 22 == 132


def test_seqcontext_matches_a_brute_force_recomputation_on_real_data(weeks_table):
    """All 28 columns, 11,070 rows, recomputed without the module."""
    features = SeqContextModule()(weeks_table, FeatureContext())
    expected = helpers.brute_force_seqcontext(
        list(weeks_table["rna_id"]), list(weeks_table["nucleotide"]), window=3
    )
    assert len(expected) == 28
    mismatched = [
        name for name, values in expected.items() if list(features[name]) != values
    ]
    assert mismatched == []


# ===========================================================================
# _default_rna_id must strip .corrs / .ct / .dot
# ===========================================================================


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("example1-rnasep.corrs", "example1-rnasep"),
        ("RNaseP.ct", "RNaseP"),
        ("weeks_set.dot", "weeks_set"),
        ("weeks_set.shape", "weeks_set"),
        ("example1_rnasep_profile.txt", "example1_rnasep"),
        ("thing.profile.txt", "thing"),
        ("table.csv", "table"),
        ("table.tsv", "table"),
        ("notes.txt", "notes"),
        ("no_extension", "no_extension"),
    ],
)
def test_default_rna_id_strips_known_extensions(filename, expected):
    """``read_ringmapper_corrs(path)`` without ``rna_id`` used to return
    ``'example1-rnasep.corrs'``, which matched no profile and raised a
    spurious ``MissingInputError``. Masked in practice because the CLI always
    passes ``rna_id``.
    """
    assert io._default_rna_id(filename) == expected


def test_corrs_default_rna_id_can_match_a_profile_without_help():
    """End to end: the defaulted ids line up, so ``ringcorr`` runs."""
    profile = io.read_shapemapper_profile(RNASEP_PROFILE, rna_id="example1-rnasep")
    rings = io.read_ringmapper_corrs(RNASEP_CORRS)
    assert set(rings["rna_id"]) == {"example1-rnasep"}

    result = featurize(profile, modules=["ringcorr"], rings=rings, warn=False)
    assert result.features["ring_degree"].sum() == 2 * len(rings)


def test_ct_default_rna_id_is_usable_as_a_label_key():
    structure = io.read_ct(RNASEP_CT)
    assert set(structure["rna_id"]) == {"RNaseP"}


# ===========================================================================
# SPEC 4.3 -- ringcorr raises MissingInputError, never a bare KeyError
# ===========================================================================


def test_ringcorr_without_rings_raises_missing_input_error(rnasep_profile):
    """SPEC 4.3: "a clear, specific exception telling the user which input was
    missing, not a generic KeyError"."""
    with pytest.raises(MissingInputError) as info:
        featurize(rnasep_profile, task="paired", warn=False)

    message = str(info.value)
    assert "ringcorr" in message
    assert "RING-MaP" in message
    assert "read_ringmapper_corrs" in message
    assert "--rings" in message


def test_ringcorr_errors_are_probemap_errors_not_key_errors(rnasep_profile, rnasep_rings):
    from probemap.errors import ProbemapError

    cases = [
        {"rings": None},
        {"rings": rnasep_rings.iloc[0:0]},
        {"rings": rnasep_rings.assign(rna_id="a_different_rna")},
    ]
    for case in cases:
        with pytest.raises(ProbemapError) as info:
            featurize(rnasep_profile, modules=["ringcorr"], warn=False, **case)
        assert isinstance(info.value, MissingInputError)
        assert not isinstance(info.value, KeyError)


def test_a_missing_ring_input_does_not_abort_the_other_modules(rnasep_profile):
    """Dropping ``ringcorr`` is the documented way out, and it works."""
    result = featurize(
        rnasep_profile, modules=["reactivity", "seqcontext"], warn=False
    )
    assert result.features.shape == (325, 30)
