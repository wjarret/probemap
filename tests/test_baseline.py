"""Unit tests for the reactivity-threshold baseline (SPEC 6.4).

The baseline exists so that a model's AUROC can be read against something, and
it is worth testing for two reasons that have nothing to do with its own
accuracy.

**The sign is the easy thing to get wrong.** SHAPE and DMS reagents modify
flexible nucleotides, so a *low* reactivity is evidence of base pairing: the
positive-class score must be a **decreasing** function of reactivity. Get it
backwards and the AUROC comes out near ``1 - x``, which for a weak signal
reads as disappointing rather than as broken. The tests below pin the
arithmetic (``threshold - reactivity``, re-derived from the column by hand),
pin the measured AUROC on the real 22-RNA set, and pin the mirror symmetry
between the two directions.

**``check_direction()`` must report and not repair.** A function that
quietly negated the scores whenever the AUROC came out below 0.5 would turn a
one-line sign bug into a permanent invisible one, and would be wrong outright
for a dataset whose chemistry runs the other way. So there is a test that
builds a genuinely inverted baseline, runs the checker over it, and then
asserts that *nothing moved*: the same out-of-fold scores, the same AUROC,
still below chance. That test is the reason this file exists.

**And it must not claim more than it measured.** ``check_direction`` reads one
number, the AUROC, which says which way the scores rank and nothing about
which tail of the reactivity distribution was called positive. The polarity
sentence in its verdict therefore has to be read off the rule itself. The last
section of this file pins that: a ``high_is_positive`` baseline scoring above
chance must not be told that low reactivity is its positive class, and a report
that carries no direction at all must be told nothing either way.

**Why these tolerances.** Nothing here is fitted, so the only machinery between
the raw reactivity column and the number is the ranking and the fold
assignment -- and the fold assignment is the part that moves.
``StratifiedGroupKFold(5, shuffle=True, random_state=0)`` lays the 22 RNAs out
differently under scikit-learn 1.7.2 and 1.10.0, which alone takes this AUROC
from 0.7809 to 0.7749. An earlier version of this file claimed 0.005 was wide
enough to absorb that; measured, the gap is 0.0060, so
``BASELINE_TOLERANCE = 0.01`` is what the shuffled split actually needs. A
direction error moves the number from 0.78 to 0.22, so even at 0.01 the
tolerance has more than an order of magnitude of headroom over the failure it
guards against.

``PINNED_AUROC_FIXED_SPLIT`` is the number with the shuffle taken out:
``GroupKFold`` does not shuffle, and the baseline fits nothing, so that value
is identical to six decimal places on both dependency sets and is pinned a
decimal tighter.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from probemap.baseline import (
    DEFAULT_THRESHOLD,
    DIRECTIONS,
    REACTIVITY_COLUMN_CANDIDATES,
    ReactivityThresholdBaseline,
    _sigmoid,
    check_direction,
)
from probemap.errors import ProbemapError
from probemap.evaluate import (
    GROUP_COLUMN,
    EvaluationReport,
    FoldResult,
    MetricSet,
    evaluate,
    groups_overlap_table,
)
from probemap.featurize import featurize
from probemap.labels import paired_labels_from_table
from probemap.train import train

#: See the module docstring.
BASELINE_TOLERANCE = 0.01

#: Measured on ``data/example/weeks_set`` (22 RNAs, 11,070 nt) with
#: ``StratifiedGroupKFold(5, shuffle=True, random_state=0)``.
PINNED_AUROC = 0.7809
PINNED_AUROC_SD = 0.0319
PINNED_AUPRC = 0.7904
PREVALENCE = 0.5924

#: The same run under ``GroupKFold(5)``, which does not shuffle. Nothing is
#: fitted and the split is fixed, so this one does not move: 0.775202 on
#: scikit-learn 1.7.2 and on 1.10.0 alike.
PINNED_AUROC_FIXED_SPLIT = 0.7752
FIXED_SPLIT_TOLERANCE = 0.001


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sim_features(request):
    table = request.getfixturevalue("sim_table")
    labels = paired_labels_from_table(table)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return featurize(
            table, modules=["reactivity", "seqcontext"], labels=labels, warn=False
        )


@pytest.fixture(scope="module")
def weeks_features(request):
    table = request.getfixturevalue("weeks_table")
    labels = paired_labels_from_table(table)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return featurize(
            table, modules=["reactivity", "seqcontext"], labels=labels, warn=False
        )


@pytest.fixture(scope="module")
def weeks_baseline(weeks_features):
    """The baseline cross-validated on the real set -- the pinned run."""
    return evaluate(
        ReactivityThresholdBaseline(), weeks_features, n_splits=5, random_state=0
    )


@pytest.fixture(scope="module")
def weeks_inverted(weeks_features):
    """The same thing with the sign deliberately the wrong way round."""
    return evaluate(
        ReactivityThresholdBaseline(direction="high_is_positive"),
        weeks_features,
        n_splits=5,
        random_state=0,
    )


def handmade_report(auroc: float, pooled: float | None = None, subset: str = "all"):
    """An ``EvaluationReport`` with a chosen AUROC and nothing else real.

    ``check_direction`` reads only the summary numbers, so building the report
    directly is the only way to put it on an exact branch boundary without
    hunting for a dataset that happens to land there.
    """
    fold = FoldResult(fold=1, n_train=100, n_test=50)
    fold.metrics[subset] = MetricSet(
        n=50, n_positive=25, n_negative=25, auroc=auroc, auprc=0.5
    )
    report = EvaluationReport(folds=[fold], subsets=[subset])
    report.pooled[subset] = MetricSet(
        n=50,
        n_positive=25,
        n_negative=25,
        auroc=auroc if pooled is None else pooled,
        auprc=0.5,
    )
    return report


def frame_with(reactivity) -> pd.DataFrame:
    values = np.asarray(reactivity, dtype=float)
    return pd.DataFrame({"reactivity_norm": values})


# ---------------------------------------------------------------------------
# The sign: low reactivity means base-paired
# ---------------------------------------------------------------------------


def test_the_paired_score_is_the_negated_reactivity():
    """``threshold - reactivity``, re-derived here rather than read off."""
    values = [0.0, 0.1, 0.4, 0.85, 2.0]
    baseline = ReactivityThresholdBaseline(threshold=0.4)
    expected = [0.4 - value for value in values]
    assert baseline.decision_values(frame_with(values)) == pytest.approx(
        expected, abs=0.0
    )


def test_an_unreactive_nucleotide_is_the_one_called_paired():
    baseline = ReactivityThresholdBaseline()
    positive = baseline.predict_proba(frame_with([0.0, 0.2, 0.4, 0.9, 3.0]))[:, 1]
    assert list(positive) == sorted(positive, reverse=True)
    assert positive[0] > 0.5  # unreactive -> paired
    assert positive[-1] < 0.5  # highly reactive -> unpaired


def test_the_probability_is_exactly_one_half_at_the_threshold():
    baseline = ReactivityThresholdBaseline(threshold=0.4)
    assert baseline.predict_proba(frame_with([0.4]))[0, 1] == pytest.approx(0.5)
    assert DEFAULT_THRESHOLD == 0.4


def test_the_other_direction_is_the_exact_mirror_image():
    values = [0.0, 0.3, 0.4, 1.2]
    low = ReactivityThresholdBaseline(direction="low_is_positive")
    high = ReactivityThresholdBaseline(direction="high_is_positive")
    assert high.decision_values(frame_with(values)) == pytest.approx(
        -low.decision_values(frame_with(values)), abs=0.0
    )
    assert DIRECTIONS == ("low_is_positive", "high_is_positive")


def test_predict_calls_the_positive_class_at_and_below_the_threshold():
    baseline = ReactivityThresholdBaseline(threshold=0.4)
    calls = baseline.predict(frame_with([0.0, 0.39999, 0.4, 0.40001, 5.0]))
    assert calls.tolist() == [1, 1, 1, 0, 0]


# ---------------------------------------------------------------------------
# The measured numbers, on data/example/weeks_set
# ---------------------------------------------------------------------------


def test_the_baseline_beats_chance_on_the_real_data(weeks_baseline):
    """The first thing SPEC 6.4 asks of it, stated on its own."""
    assert weeks_baseline.auroc > 0.5
    assert weeks_baseline.pooled["all"].auroc > 0.5
    assert all(fold.metrics["all"].auroc > 0.5 for fold in weeks_baseline.folds)


def test_the_measured_baseline_auroc_still_holds(weeks_baseline):
    assert weeks_baseline.auroc == pytest.approx(
        PINNED_AUROC, abs=BASELINE_TOLERANCE
    )
    assert weeks_baseline.std("auroc") == pytest.approx(
        PINNED_AUROC_SD, abs=BASELINE_TOLERANCE
    )


def test_the_measured_baseline_auprc_still_holds(weeks_baseline):
    assert weeks_baseline.auprc == pytest.approx(
        PINNED_AUPRC, abs=BASELINE_TOLERANCE
    )


def test_the_baseline_auprc_is_read_against_prevalence_not_one_half(weeks_baseline):
    pooled = weeks_baseline.pooled["all"]
    assert pooled.prevalence == pytest.approx(PREVALENCE, abs=5e-5)
    assert pooled.auprc > pooled.prevalence
    assert f"(chance {PREVALENCE:.4f})" in weeks_baseline.format()


def test_a_trivial_rule_already_reaches_most_of_the_way(weeks_baseline):
    """SPEC 9.3's whole point: 0.78 without any learning at all."""
    assert 0.70 < weeks_baseline.auroc < 0.85
    assert weeks_baseline.model_description.startswith("baseline/threshold")
    assert "[no learning]" in weeks_baseline.model_description


def test_the_baseline_is_cross_validated_down_the_identical_path(weeks_baseline):
    assert weeks_baseline.leakage_checked is True
    assert weeks_baseline.n_groups == 22
    assert weeks_baseline.n_splits == 5
    assert int(groups_overlap_table(weeks_baseline)["n_overlapping"].sum()) == 0


def test_inverting_the_direction_inverts_the_auroc(weeks_baseline, weeks_inverted):
    """``1 - x`` per fold, which is why a sign error looks merely weak."""
    assert weeks_inverted.auroc < 0.5
    assert weeks_inverted.auroc == pytest.approx(1.0 - weeks_baseline.auroc, abs=1e-9)
    for right, wrong in zip(weeks_baseline.folds, weeks_inverted.folds):
        assert wrong.metrics["all"].auroc == pytest.approx(
            1.0 - right.metrics["all"].auroc, abs=1e-9
        )


# ---------------------------------------------------------------------------
# check_direction() reports; it does not repair
# ---------------------------------------------------------------------------


def test_check_direction_approves_a_correctly_signed_baseline(weeks_baseline):
    verdict = check_direction(weeks_baseline, warn=False)
    assert verdict.startswith("Baseline direction OK")
    assert f"{weeks_baseline.auroc:.4f}" in verdict
    assert "Low reactivity is being scored as the positive class" in verdict


def test_check_direction_is_silent_when_the_direction_is_right(weeks_baseline):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_direction(weeks_baseline)


def test_check_direction_reports_an_inverted_baseline(weeks_inverted):
    with pytest.warns(UserWarning, match="BASELINE DIRECTION LOOKS WRONG"):
        verdict = check_direction(weeks_inverted)
    assert "BELOW" in verdict
    assert "direction=" in verdict
    assert "NOT been corrected automatically" in verdict


def test_check_direction_leaves_the_inverted_result_exactly_as_it_found_it(
    weeks_inverted,
):
    """The test that goes red if anyone adds a silent auto-flip.

    A sign error that the library repairs on the way out is a sign error
    nobody ever finds, and the same flip would be wrong for a dataset whose
    chemistry genuinely runs the other way.
    """
    before_scores = weeks_inverted.oof["score"].to_numpy().copy()
    before_auroc = weeks_inverted.auroc
    before_pooled = weeks_inverted.pooled["all"].auroc
    before_folds = [fold.metrics["all"].auroc for fold in weeks_inverted.folds]

    verdict = check_direction(weeks_inverted, warn=False)

    assert isinstance(verdict, str)
    assert np.array_equal(weeks_inverted.oof["score"].to_numpy(), before_scores)
    assert weeks_inverted.auroc == before_auroc
    assert weeks_inverted.pooled["all"].auroc == before_pooled
    assert [f.metrics["all"].auroc for f in weeks_inverted.folds] == before_folds
    # Still wrong, and still visibly wrong.
    assert weeks_inverted.auroc < 0.5


def test_check_direction_can_be_asked_not_to_warn(weeks_inverted):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        verdict = check_direction(weeks_inverted, warn=False)
    assert "LOOKS WRONG" in verdict


def test_check_direction_flags_a_baseline_that_is_merely_chance():
    report = handmade_report(0.5100)
    with pytest.warns(UserWarning, match="essentially chance"):
        verdict = check_direction(report)
    assert "0.5100" in verdict
    assert "treat" in verdict
    assert report.auroc == 0.51  # untouched


def test_check_direction_draws_the_chance_line_at_two_points_of_auroc():
    """0.52 passes, 0.5199 does not -- the boundary is where it is claimed."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_direction(handmade_report(0.5200)).startswith(
            "Baseline direction OK"
        )
    with pytest.warns(UserWarning):
        assert "essentially chance" in check_direction(handmade_report(0.5199))


def test_check_direction_says_nothing_when_the_auroc_is_undefined():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        verdict = check_direction(handmade_report(float("nan")))
    assert verdict == "Baseline AUROC is undefined; nothing to check."


def test_check_direction_reads_the_subset_it_is_asked_for(weeks_features):
    mask = weeks_features.features["reactivity_norm"] != 0.0
    report = evaluate(
        ReactivityThresholdBaseline(),
        weeks_features,
        n_splits=3,
        random_state=0,
        subsets={"measured": mask},
    )
    measured = check_direction(report, subset="measured", warn=False)
    overall = check_direction(report, subset="all", warn=False)
    assert measured.startswith("Baseline direction OK")
    assert measured != overall
    assert f"{report.mean('auroc', 'measured'):.4f}" in measured


def test_check_direction_quotes_the_pooled_number_as_well():
    verdict = check_direction(handmade_report(0.80, pooled=0.77), warn=False)
    assert "0.8000" in verdict
    assert "0.7700" in verdict


# ---------------------------------------------------------------------------
# The polarity clause is read off the rule, never inferred from the AUROC
#
# An above-chance AUROC says which way the scores rank, and nothing at all
# about which tail of the reactivity distribution was called positive. A
# verdict that announced "low reactivity is the positive class" on the
# strength of a good score stated the exact opposite of the truth for a
# ``high_is_positive`` baseline -- the correct setting for a Task B run where
# protein binding exposes a site rather than protecting it.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def high_is_positive_report(sim_features):
    """A ``high_is_positive`` baseline that genuinely scores above chance.

    The labels are inverted so that high reactivity really is the positive
    class. Without that the AUROC lands below 0.5 and the verdict never
    reaches the polarity clause at all, so the regression would hide.
    """
    report = evaluate(
        ReactivityThresholdBaseline(direction="high_is_positive"),
        sim_features.features,
        labels=1 - sim_features.labels,
        groups=sim_features.index[GROUP_COLUMN],
        n_splits=3,
        random_state=0,
    )
    assert report.auroc > 0.52, "the fixture stopped exercising the OK branch"
    return report


def test_a_high_is_positive_baseline_is_not_told_low_reactivity_is_positive(
    high_is_positive_report,
):
    """The regression: the clause used to be printed unconditionally."""
    verdict = check_direction(high_is_positive_report, warn=False)
    assert verdict.startswith("Baseline direction OK")
    assert "Low reactivity is being scored as the positive class" not in verdict
    assert "as Task A chemistry requires" not in verdict


def test_a_high_is_positive_baseline_is_told_which_tail_it_called_positive(
    high_is_positive_report,
):
    verdict = check_direction(high_is_positive_report, warn=False)
    assert "HIGH reactivity is being scored as the positive class" in verdict
    assert "high_is_positive" in verdict
    assert "confirm it is the one you meant" in verdict


def test_the_two_directions_get_opposite_polarity_clauses(
    weeks_baseline, high_is_positive_report
):
    """Same branch of the function, same verdict prefix, opposite claim."""
    low = check_direction(weeks_baseline, warn=False)
    high = check_direction(high_is_positive_report, warn=False)
    assert low.startswith("Baseline direction OK")
    assert high.startswith("Baseline direction OK")
    assert "Low reactivity is being scored" in low
    assert "Low reactivity is being scored" not in high
    assert "HIGH reactivity is being scored" in high
    assert "HIGH reactivity is being scored" not in low


def test_a_report_with_no_direction_in_it_gets_no_polarity_claim():
    """``handmade_report`` carries no description, so nothing may be claimed."""
    verdict = check_direction(handmade_report(0.80), warn=False)
    assert verdict.startswith("Baseline direction OK")
    assert "reactivity is being scored" not in verdict
    assert verdict.endswith("above chance.")


def test_a_trained_models_report_gets_no_polarity_claim_either(sim_features):
    """A model's description names a backend, not a threshold direction."""
    model = train(
        sim_features,
        modules=["reactivity", "seqcontext"],
        backend="sklearn",
        fit=False,
        estimator_params={"max_iter": 20},
    )
    report = evaluate(model, sim_features, n_splits=3, random_state=0)
    verdict = check_direction(report, warn=False)
    assert verdict.startswith("Baseline direction OK")
    assert "low_is_positive" not in report.model_description
    assert "reactivity is being scored" not in verdict


# ---------------------------------------------------------------------------
# A classifier that learns nothing
# ---------------------------------------------------------------------------


def test_fit_changes_no_prediction(sim_features):
    baseline = ReactivityThresholdBaseline()
    before = baseline.predict_proba(sim_features).copy()
    baseline.fit(sim_features.features.iloc[:100], sim_features.labels.iloc[:100])
    assert baseline.n_seen == 100
    assert np.array_equal(baseline.predict_proba(sim_features), before)


def test_fitting_on_opposite_labels_changes_nothing(sim_features):
    """There is no parameter for a label to move; that is the claim."""
    honest = ReactivityThresholdBaseline().fit(
        sim_features.features, sim_features.labels
    )
    misled = ReactivityThresholdBaseline().fit(
        sim_features.features, 1 - sim_features.labels
    )
    assert np.array_equal(
        honest.predict_proba(sim_features), misled.predict_proba(sim_features)
    )


def test_the_cross_validated_score_is_the_whole_dataset_score(sim_features):
    """True by construction for a model with nothing to fit -- so assert it.

    Out-of-fold scores come from five separate clones, each shown a different
    training fold. For this predictor they must reproduce, bit for bit, the
    scores from one call over the whole table. If they ever did not, something
    in the harness would be feeding the model information from its fold.
    """
    report = evaluate(
        ReactivityThresholdBaseline(), sim_features, n_splits=3, random_state=0
    )
    direct = ReactivityThresholdBaseline().predict_proba(sim_features)[:, 1]
    assert np.array_equal(report.oof["score"].to_numpy(), direct)


def test_a_clone_is_an_independent_copy_with_the_same_configuration():
    baseline = ReactivityThresholdBaseline(
        threshold=0.7, column="reactivity", direction="high_is_positive", scale=2.0,
        task="binding_site",
    )
    clone = baseline.clone_unfitted()
    assert clone is not baseline
    assert (clone.threshold, clone.column, clone.direction, clone.scale, clone.task) == (
        0.7,
        "reactivity",
        "high_is_positive",
        2.0,
        "binding_site",
    )
    assert clone.n_seen == 0


def test_the_threshold_moves_the_hard_calls_but_not_the_metric(sim_features):
    """Rank-based metrics ignore it; ``predict`` does not. Both are asserted."""
    loose = ReactivityThresholdBaseline(threshold=0.1)
    strict = ReactivityThresholdBaseline(threshold=0.9)

    assert not np.array_equal(
        loose.predict(sim_features), strict.predict(sim_features)
    )
    low = evaluate(loose, sim_features, n_splits=3, random_state=0)
    high = evaluate(strict, sim_features, n_splits=3, random_state=0)
    assert low.auroc == pytest.approx(high.auroc, abs=1e-12)
    assert low.auprc == pytest.approx(high.auprc, abs=1e-12)


def test_the_scale_moves_the_probabilities_but_not_the_ranking(sim_features):
    sharp = ReactivityThresholdBaseline(scale=0.1)
    soft = ReactivityThresholdBaseline(scale=2.0)
    sharp_positive = sharp.predict_proba(sim_features)[:, 1]
    soft_positive = soft.predict_proba(sim_features)[:, 1]

    # Both sides must stay off the floor and the ceiling, or this would be a
    # test about floating-point saturation rather than about the ranking.
    assert np.all((sharp_positive > 0.0) & (sharp_positive < 1.0))
    assert np.all((soft_positive > 0.0) & (soft_positive < 1.0))
    assert not np.allclose(sharp_positive, soft_positive)

    # Ranked with averaged ties. The 0.0-filled rows share a reactivity and so
    # share a score, and `np.argsort` does not promise a tie order -- comparing
    # argsorts of two differently-scaled arrays would be flaky rather than
    # wrong. Averaged ranks are defined for ties, so this comparison is exact.
    sharp_ranks = pd.Series(sharp_positive).rank(method="average").to_numpy()
    soft_ranks = pd.Series(soft_positive).rank(method="average").to_numpy()
    assert len(np.unique(sharp_ranks)) < len(sharp_ranks), "no ties left to handle"
    assert np.array_equal(sharp_ranks, soft_ranks)


def test_predict_proba_is_two_columns_that_sum_to_one(sim_features):
    proba = ReactivityThresholdBaseline().predict_proba(sim_features)
    assert proba.shape == (len(sim_features), 2)
    assert proba.sum(axis=1) == pytest.approx(np.ones(len(sim_features)))
    assert np.all((proba > 0.0) & (proba < 1.0))


def test_the_positive_column_tracks_the_labels(sim_features):
    positive = ReactivityThresholdBaseline().predict_proba(sim_features)[:, 1]
    truth = sim_features.labels.to_numpy()
    assert positive[truth == 1].mean() > positive[truth == 0].mean()


def test_a_featuretable_and_its_frame_are_interchangeable(sim_features):
    baseline = ReactivityThresholdBaseline()
    assert np.array_equal(
        baseline.predict_proba(sim_features),
        baseline.predict_proba(sim_features.features),
    )


# ---------------------------------------------------------------------------
# Finding the reactivity column
# ---------------------------------------------------------------------------


def test_the_normalized_column_is_preferred_over_the_raw_one():
    frame = pd.DataFrame({"reactivity": [9.0, 9.0], "reactivity_norm": [0.0, 1.0]})
    baseline = ReactivityThresholdBaseline()
    assert baseline.resolve_column(frame) == "reactivity_norm"
    assert baseline.decision_values(frame) == pytest.approx([0.4, -0.6])
    assert REACTIVITY_COLUMN_CANDIDATES == ("reactivity_norm", "reactivity")


def test_the_raw_column_is_used_when_there_is_no_normalized_one():
    frame = pd.DataFrame({"reactivity": [0.0, 1.0]})
    assert ReactivityThresholdBaseline().resolve_column(frame) == "reactivity"


def test_an_explicit_column_overrides_the_search():
    frame = pd.DataFrame({"reactivity_norm": [0.0, 1.0], "other": [1.0, 0.0]})
    baseline = ReactivityThresholdBaseline(column="other")
    assert baseline.resolve_column(frame) == "other"
    assert baseline.decision_values(frame) == pytest.approx([-0.6, 0.4])


def test_an_explicit_column_that_is_absent_is_refused():
    with pytest.raises(ProbemapError, match="is not in the table"):
        ReactivityThresholdBaseline(column="nope").resolve_column(
            pd.DataFrame({"reactivity_norm": [0.0]})
        )


def test_a_table_with_no_reactivity_at_all_is_refused_naming_the_candidates():
    with pytest.raises(ProbemapError) as excinfo:
        ReactivityThresholdBaseline().resolve_column(
            pd.DataFrame({"seq_+0_A": [1.0]})
        )
    message = str(excinfo.value)
    assert "reactivity_norm" in message
    assert "'reactivity'" in message
    assert "Featurize with the" in message


def test_fit_validates_the_column_rather_than_failing_on_the_first_fold():
    """Better a clear error at ``fit`` than a mystery five folds later."""
    with pytest.raises(ProbemapError, match="needs a reactivity column"):
        ReactivityThresholdBaseline().fit(pd.DataFrame({"seq_+0_A": [1.0, 0.0]}))


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_an_unknown_direction_is_refused_listing_both():
    with pytest.raises(ProbemapError, match="Unknown direction") as excinfo:
        ReactivityThresholdBaseline(direction="whichever")
    message = str(excinfo.value)
    assert "low_is_positive" in message
    assert "high_is_positive" in message
    assert "base pairing" in message


@pytest.mark.parametrize("scale", [0.0, -1.0])
def test_a_non_positive_scale_is_refused(scale):
    with pytest.raises(ProbemapError, match="scale must be positive"):
        ReactivityThresholdBaseline(scale=scale)


def test_missing_reactivity_is_refused_with_a_count():
    baseline = ReactivityThresholdBaseline()
    with pytest.raises(ProbemapError, match="2 of 4 values") as excinfo:
        baseline.decision_values(frame_with([0.1, np.nan, 0.3, np.nan]))
    assert "fill or drop" in str(excinfo.value)


def test_infinite_reactivity_is_refused():
    with pytest.raises(ProbemapError, match="NaN or"):
        ReactivityThresholdBaseline().decision_values(frame_with([0.1, np.inf]))


def test_a_non_numeric_column_becomes_a_missing_value_error():
    frame = pd.DataFrame({"reactivity_norm": ["0.1", "not a number"]})
    with pytest.raises(ProbemapError, match="1 of 2 values"):
        ReactivityThresholdBaseline().decision_values(frame)


# ---------------------------------------------------------------------------
# Reporting and interface parity
# ---------------------------------------------------------------------------


def test_describe_shows_the_comparison_in_the_right_direction():
    low = ReactivityThresholdBaseline().describe()
    high = ReactivityThresholdBaseline(direction="high_is_positive").describe()
    assert "reactivity_norm <= 0.4" in low
    assert "(low_is_positive)" in low
    assert "reactivity_norm >= 0.4" in high
    assert "(high_is_positive)" in high


def test_describe_names_an_explicit_column():
    description = ReactivityThresholdBaseline(column="diff_zscore").describe()
    assert "diff_zscore" in description


def test_the_baseline_advertises_the_reactivity_module_and_binary_classes():
    baseline = ReactivityThresholdBaseline()
    assert baseline.modules == ["reactivity"]
    assert baseline.classes_.tolist() == [0, 1]


# ---------------------------------------------------------------------------
# The logistic squash
# ---------------------------------------------------------------------------


def test_the_sigmoid_is_a_half_at_zero_and_monotone():
    values = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    out = _sigmoid(values)
    assert out[2] == pytest.approx(0.5)
    assert list(out) == sorted(out)
    assert out == pytest.approx(1.0 - _sigmoid(-values))


def test_the_sigmoid_does_not_overflow_on_extreme_input():
    """The stable formulation matters: these are real inputs at scale=0.01."""
    extreme = np.array([-1e4, -800.0, 0.0, 800.0, 1e4])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = _sigmoid(extreme)
    assert np.all(np.isfinite(out))
    assert np.all((out >= 0.0) & (out <= 1.0))
    assert out[0] == pytest.approx(0.0)
    assert out[-1] == pytest.approx(1.0)


def test_extreme_scales_still_produce_usable_scores(sim_features):
    sharp = ReactivityThresholdBaseline(scale=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        proba = sharp.predict_proba(sim_features)
    assert np.all(np.isfinite(proba))
    assert proba.sum(axis=1) == pytest.approx(np.ones(len(sim_features)))


def test_the_baseline_keeps_its_group_column_name_in_step_with_evaluate():
    assert GROUP_COLUMN == "rna_id"


def test_the_baseline_auroc_does_not_move_on_a_fixed_split(weeks_features):
    """The pinned number with the splitter's RNG taken out of it.

    Every other pinned baseline number here goes through
    ``StratifiedGroupKFold(shuffle=True)``, whose layout of the 22 RNAs is a
    scikit-learn implementation detail that changed between 1.7.2 and 1.10.0
    and took this AUROC with it. On an unshuffled grouped split the baseline
    is fully determined: no estimator, no RNG, one answer.
    """
    report = evaluate(
        ReactivityThresholdBaseline(), weeks_features, cv=GroupKFold(n_splits=5)
    )
    assert report.auroc == pytest.approx(
        PINNED_AUROC_FIXED_SPLIT, abs=FIXED_SPLIT_TOLERANCE
    )
    assert report.leakage_checked
    assert report.n_groups == 22
