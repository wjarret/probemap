"""Unit tests for ``probemap.qc.check_batch_effects`` (SPEC 5.2).

The diagnostic has to do two opposite things well: flag a real confound, and
stay quiet on a null. Both are tested against committed fixtures with known
ground truth, so neither direction can drift. SPEC 5.2 also insists the
function is standalone and wired into nothing -- that is asserted directly
against the package source.
"""

from __future__ import annotations

import math
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import SRC_DIR
from probemap import qc
from probemap.errors import MissingInputError, ProbemapError


def quiet_check(table, **kwargs):
    kwargs.setdefault("warn", False)
    return qc.check_batch_effects(table, **kwargs)


# ---------------------------------------------------------------------------
# The two ground-truth cases
# ---------------------------------------------------------------------------


def test_planted_batch_effect_is_flagged(sim_batch, manifest):
    """``DMS`` is drawn from a different distribution; ``1M7`` and ``NAI`` are not."""
    report = quiet_check(sim_batch, by="reagent")
    assert report.has_batch_effect is True
    assert report.verdict in ("moderate", "strong")

    shifted = manifest["batch"]["shifted_reagent"]
    flagged = {
        tuple(sorted((test.group_a, test.group_b))) for test in report.flagged_tests
    }
    assert flagged == {("1M7", shifted), (shifted, "NAI")}

    quiet_pair = next(
        test for test in report.tests
        if shifted not in (test.group_a, test.group_b)
    )
    assert quiet_pair.flagged is False
    assert quiet_pair.statistic < report.max_statistic


def test_null_case_is_not_flagged(sim_batch_null):
    """Three groups from one distribution must produce no alarm."""
    report = quiet_check(sim_batch_null, by="reagent")
    assert report.has_batch_effect is False
    assert report.verdict == "none"
    assert report.flagged_tests == []
    assert report.max_statistic < 0.15
    assert "no evidence of a batch effect" in report.verdict_line()


def test_every_pair_is_tested(sim_batch, manifest):
    groups = len(manifest["batch"]["reagents"])
    report = quiet_check(sim_batch, by="reagent")
    assert len(report.groups) == groups
    assert len(report.tests) == groups * (groups - 1) // 2


def test_worst_pair_involves_the_shifted_reagent(sim_batch, manifest):
    report = quiet_check(sim_batch, by="reagent")
    worst = report.worst_pair
    assert worst is not None
    assert manifest["batch"]["shifted_reagent"] in (worst.group_a, worst.group_b)
    assert worst.statistic == report.max_statistic
    assert worst.magnitude in ("moderate", "strong")


# ---------------------------------------------------------------------------
# Missing values and differential dropout
# ---------------------------------------------------------------------------


def test_missing_values_are_excluded_not_filled(sim_batch):
    """Filling would pile mass at one point and distort the very comparison."""
    report = quiet_check(sim_batch, by="reagent")
    for group in report.groups:
        rows = sim_batch[sim_batch["reagent"] == group.group]
        assert group.n_rows == len(rows)
        assert group.n_usable == int(rows["reactivity"].notna().sum())
        assert group.n_missing == int(rows["reactivity"].isna().sum())
        assert group.n_usable + group.n_missing == group.n_rows


def test_differential_dropout_is_reported(sim_batch, manifest):
    """The shifted group also drops out more; the KS test cannot see that."""
    report = quiet_check(sim_batch, by="reagent")
    fractions = {group.group: group.missing_fraction for group in report.groups}
    shifted = manifest["batch"]["shifted_reagent"]
    others = [value for name, value in fractions.items() if name != shifted]
    assert fractions[shifted] > 3 * max(others)
    assert any("dropout" in caveat.lower() for caveat in report.caveats)


def test_table_is_not_modified(sim_batch):
    before = sim_batch.copy(deep=True)
    quiet_check(sim_batch, by="reagent")
    pd.testing.assert_frame_equal(sim_batch, before)


def test_rows_with_a_null_group_are_counted_and_dropped(sim_batch):
    sim_batch.loc[sim_batch.index[:10], "reagent"] = np.nan
    report = quiet_check(sim_batch, by="reagent")
    assert report.n_rows == len(sim_batch)
    assert report.n_ungrouped == 10
    assert sum(group.n_rows for group in report.groups) == len(sim_batch) - 10


def test_shared_rnas_is_empty_when_batch_is_confounded_with_rna(sim_batch):
    """Each reagent has its own RNAs, so nothing is shared -- and that is a
    caveat worth printing, because batch and RNA identity cannot be separated."""
    report = quiet_check(sim_batch, by="reagent")
    assert report.shared_rnas == []
    assert any("confound" in caveat.lower() or "rna" in caveat.lower()
               for caveat in report.caveats)


# ---------------------------------------------------------------------------
# Statistical behaviour
# ---------------------------------------------------------------------------


def test_backends_agree(sim_batch):
    """The NumPy fallback must reproduce SciPy's answer.

    ``D`` has one definition and must agree to machine precision. The
    p-values need only agree in substance: SciPy switches to an exact method
    for small samples while the fallback is always asymptotic, so they differ
    in the third decimal. What matters is that both land on the same side of
    alpha, which is what the verdict is built on.
    """
    try:
        import scipy.stats  # noqa: F401
    except ImportError:
        pytest.skip("SciPy is an optional dependency and is not importable here")

    with_scipy = quiet_check(sim_batch, by="reagent", backend="scipy")
    with_numpy = quiet_check(sim_batch, by="reagent", backend="numpy")
    assert with_scipy.ks_backend == "scipy"
    assert with_numpy.ks_backend == "numpy"
    for left, right in zip(with_scipy.tests, with_numpy.tests):
        assert left.statistic == pytest.approx(right.statistic, abs=1e-12)
        assert left.p_value == pytest.approx(right.p_value, rel=0.1, abs=1e-9)
        assert left.flagged == right.flagged
    assert with_scipy.verdict == with_numpy.verdict


def test_numpy_backend_reaches_the_same_verdict(sim_batch, sim_batch_null):
    assert quiet_check(sim_batch, by="reagent", backend="numpy").has_batch_effect
    assert not quiet_check(
        sim_batch_null, by="reagent", backend="numpy"
    ).has_batch_effect


def test_ks_2samp_numpy_on_a_known_case():
    """Two disjoint samples: D must be exactly 1."""
    statistic, p_value = qc.ks_2samp_numpy(
        np.arange(0.0, 50.0), np.arange(100.0, 150.0)
    )
    assert statistic == pytest.approx(1.0)
    assert p_value < 1e-10

    statistic, p_value = qc.ks_2samp_numpy(np.arange(50.0), np.arange(50.0))
    assert statistic == pytest.approx(0.0)
    assert p_value == pytest.approx(1.0)


def test_large_n_with_a_tiny_effect_is_not_flagged():
    """The large-n trap: significant but far too small to confound a model."""
    rng = np.random.default_rng(615)
    size = 20000
    table = pd.DataFrame(
        {
            "rna_id": ["a"] * size + ["b"] * size,
            "position": list(range(size)) * 2,
            "nucleotide": ["A"] * (2 * size),
            "reactivity": np.concatenate(
                [rng.normal(1.0, 1.0, size), rng.normal(1.05, 1.0, size)]
            ),
            "reagent": ["1M7"] * size + ["NAI"] * size,
        }
    )
    report = quiet_check(table, by="reagent")
    assert report.max_statistic < report.min_effect
    assert report.has_batch_effect is False
    assert report.verdict in ("none", "negligible")
    if report.verdict == "negligible":
        assert "too little to matter" in report.verdict_line()


def test_min_effect_gate_can_be_lowered(sim_batch):
    report = quiet_check(sim_batch, by="reagent", min_effect=0.0)
    assert len(report.flagged_tests) >= len(
        quiet_check(sim_batch, by="reagent").flagged_tests
    )


def test_alpha_tightening_reduces_flags(sim_batch):
    loose = quiet_check(sim_batch, by="reagent", alpha=0.5)
    tight = quiet_check(sim_batch, by="reagent", alpha=1e-300)
    assert len(tight.flagged_tests) <= len(loose.flagged_tests)
    assert tight.flagged_tests == []


@pytest.mark.parametrize("method", ["holm", "bh", "none"])
def test_corrections_are_monotone_in_the_raw_p_values(sim_batch, method):
    report = quiet_check(sim_batch, by="reagent", correction=method)
    for test in report.tests:
        assert test.p_adjusted >= test.p_value - 1e-12
        assert 0.0 <= test.p_adjusted <= 1.0


def test_adjust_pvalues_holm():
    raw = [0.01, 0.02, 0.03]
    adjusted = qc.adjust_pvalues(raw, method="holm")
    assert adjusted[0] == pytest.approx(0.03)
    assert all(
        later >= earlier for earlier, later in zip(adjusted, adjusted[1:])
    ), "Holm must be monotone"


def test_adjust_pvalues_none_is_identity():
    raw = [0.4, 0.01, 0.9]
    assert qc.adjust_pvalues(raw, method="none") == raw


def test_adjust_pvalues_bh_is_no_larger_than_holm():
    raw = [0.001, 0.02, 0.04, 0.3]
    bh = qc.adjust_pvalues(raw, method="bh")
    holm = qc.adjust_pvalues(raw, method="holm")
    assert all(left <= right + 1e-12 for left, right in zip(bh, holm))


def test_adjust_pvalues_on_empty():
    assert qc.adjust_pvalues([], method="holm") == []


def test_small_groups_are_summarized_but_not_tested(sim_batch):
    report = quiet_check(sim_batch, by="reagent", min_group_size=10)
    assert all(group.tested for group in report.groups)

    tiny = sim_batch[sim_batch["reagent"] != "DMS"].copy()
    tiny = pd.concat(
        [
            tiny,
            pd.DataFrame(
                {
                    "rna_id": ["tiny"] * 3,
                    "position": [1, 2, 3],
                    "nucleotide": ["A", "C", "G"],
                    "reactivity": [0.1, 0.2, 0.3],
                    "std_err": [0.01, 0.02, 0.03],
                    "reagent": ["ODD"] * 3,
                }
            ),
        ],
        ignore_index=True,
    )
    report = quiet_check(tiny, by="reagent")
    odd = next(group for group in report.groups if group.group == "ODD")
    assert odd.tested is False
    assert "min_group_size" in odd.skip_reason
    assert all("ODD" not in (test.group_a, test.group_b) for test in report.tests)


def test_group_summaries_are_correct(sim_batch):
    report = quiet_check(sim_batch, by="reagent")
    for group in report.groups:
        values = sim_batch.loc[
            sim_batch["reagent"] == group.group, "reactivity"
        ].dropna()
        assert group.mean == pytest.approx(values.mean())
        assert group.median == pytest.approx(values.median())
        assert group.std == pytest.approx(values.std(ddof=1))
        assert group.minimum == pytest.approx(values.min())
        assert group.maximum == pytest.approx(values.max())


@pytest.mark.parametrize(
    "statistic,expected",
    [(0.0, "negligible"), (0.05, "negligible"), (float("nan"), "unknown")],
)
def test_grade_edges(statistic, expected):
    assert qc._grade(statistic) == expected


def test_grade_is_monotone():
    grades = [qc._grade(value) for value in (0.02, 0.12, 0.25, 0.45, 0.9)]
    ranking = {"negligible": 0, "weak": 1, "moderate": 2, "strong": 3}
    scores = [ranking[grade] for grade in grades]
    assert scores == sorted(scores)
    assert scores[0] == 0 and scores[-1] == 3


# ---------------------------------------------------------------------------
# Reporting surface
# ---------------------------------------------------------------------------


def test_group_frame_and_test_frame(sim_batch, manifest):
    report = quiet_check(sim_batch, by="reagent")
    groups = report.group_frame()
    assert len(groups) == len(manifest["batch"]["reagents"])
    assert {"group", "n_rows", "n_usable", "mean", "median", "tested"} <= set(
        groups.columns
    )

    tests = report.test_frame()
    assert len(tests) == len(report.tests)
    assert {"group_a", "group_b", "ks_statistic", "p_adjusted", "flagged"} <= set(
        tests.columns
    )


def test_format_contains_the_verdict(sim_batch):
    report = quiet_check(sim_batch, by="reagent")
    text = report.format()
    assert "VERDICT" in text
    assert "reagent" in text
    assert "DMS" in text
    assert str(report) == text


def test_value_column_can_be_switched(sim_batch):
    sim_batch["other_metric"] = sim_batch["reactivity"] * 2.0
    report = quiet_check(sim_batch, by="reagent", value_column="other_metric")
    assert report.value_column == "other_metric"
    # A pure rescale leaves the KS statistic unchanged.
    baseline = quiet_check(sim_batch, by="reagent")
    for left, right in zip(report.tests, baseline.tests):
        assert left.statistic == pytest.approx(right.statistic)


def test_warning_is_emitted_when_flagged(sim_batch):
    with pytest.warns(UserWarning, match="batch effect"):
        qc.check_batch_effects(sim_batch, by="reagent", warn=True)


def test_no_warning_on_the_null_case(sim_batch_null):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        qc.check_batch_effects(sim_batch_null, by="reagent", warn=True)


# ---------------------------------------------------------------------------
# Error paths: no bare KeyError may escape
# ---------------------------------------------------------------------------


def test_missing_group_column_raises_missing_input_error(sim_table):
    with pytest.raises(MissingInputError, match="reagent"):
        quiet_check(sim_table, by="reagent")


def test_missing_group_column_suggests_candidates(sim_table):
    with pytest.raises(MissingInputError) as info:
        quiet_check(sim_table, by="batch")
    assert "structure" in str(info.value) or "mutation_rate" in str(info.value)


def test_missing_value_column_raises(sim_batch):
    with pytest.raises(MissingInputError, match="not_a_column"):
        quiet_check(sim_batch, by="reagent", value_column="not_a_column")


def test_single_group_raises(sim_batch):
    one = sim_batch[sim_batch["reagent"] == "1M7"]
    with pytest.raises(ProbemapError, match="only 1 distinct value"):
        quiet_check(one, by="reagent")


def test_empty_table_raises():
    with pytest.raises(ProbemapError, match="empty"):
        quiet_check(pd.DataFrame({"reagent": [], "reactivity": []}))


def test_non_dataframe_raises():
    with pytest.raises(ProbemapError, match="pandas DataFrame"):
        quiet_check({"reagent": ["a"], "reactivity": [0.1]})


def test_all_null_groups_raise(sim_batch):
    sim_batch["reagent"] = np.nan
    with pytest.raises(ProbemapError, match="null"):
        quiet_check(sim_batch, by="reagent")


def test_too_few_usable_values_raise(sim_batch):
    with pytest.raises(ProbemapError, match="Fewer than 2 groups"):
        quiet_check(sim_batch, by="reagent", min_group_size=10**6)


@pytest.mark.parametrize(
    "kwargs,pattern",
    [
        ({"correction": "bogus"}, "correction"),
        ({"backend": "bogus"}, "backend"),
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": 1.0}, "alpha"),
        ({"alpha": -0.5}, "alpha"),
    ],
)
def test_bad_arguments_raise_probemap_errors(sim_batch, kwargs, pattern):
    with pytest.raises(ProbemapError, match=pattern):
        quiet_check(sim_batch, by="reagent", **kwargs)


def test_non_numeric_values_become_nan_rather_than_crashing(sim_batch):
    sim_batch["reactivity"] = sim_batch["reactivity"].astype(object)
    sim_batch.loc[sim_batch.index[:5], "reactivity"] = "junk"
    report = quiet_check(sim_batch, by="reagent")
    assert report.has_batch_effect is True


# ---------------------------------------------------------------------------
# SPEC 5.2: standalone, wired into nothing
# ---------------------------------------------------------------------------


def test_qc_is_not_imported_anywhere_in_the_pipeline():
    """SPEC 5.2: "must not be wired into featurize, train, or any required
    code path -- it's a standalone QC helper the user calls if they want to."

    Checked against the source, because an accidental import is exactly the
    kind of thing a behavioural test would not notice. ``__init__.py`` is
    exempt: re-exporting the helper is how a user reaches it.
    """
    import ast

    # Limited to the modules this wave owns; later waves' files get the same
    # check in their own suites.
    owned = [
        SRC_DIR / "probemap" / name
        for name in ("io.py", "labels.py", "featurize.py", "cli.py")
    ] + sorted((SRC_DIR / "probemap" / "features").glob("*.py"))

    offenders = []
    for path in owned:
        if not path.is_file():
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [alias.name for alias in node.names]
            if any(name.split(".")[-1] == "qc" for name in names):
                offenders.append(path.name)
    assert offenders == [], f"qc is imported by {offenders}"


def test_featurize_does_not_call_the_qc_diagnostic(sim_batch, monkeypatch):
    """Behavioural half of the same guarantee: ``featurize`` never calls it."""
    from probemap.featurize import featurize

    calls = []
    monkeypatch.setattr(
        qc, "check_batch_effects", lambda *a, **k: calls.append(1)
    )
    featurize(sim_batch.assign(nucleotide="A"), modules=["reactivity"], warn=False)
    assert calls == []


def test_qc_is_still_exported_from_the_package():
    import probemap

    assert probemap.check_batch_effects is qc.check_batch_effects
    assert probemap.BatchEffectReport is qc.BatchEffectReport


def test_scipy_is_lazily_imported():
    """SciPy is not in ``pyproject.toml``, so it must not be a module import."""
    import ast

    tree = ast.parse((SRC_DIR / "probemap" / "qc.py").read_text(encoding="utf-8"))
    top_level = []
    for node in tree.body:  # module level only, not inside any function
        if isinstance(node, ast.Import):
            top_level += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            top_level.append(node.module or "")
    assert not any(name.split(".")[0] == "scipy" for name in top_level), (
        "scipy must be imported inside the function that needs it, not at "
        f"module level -- it is an optional dependency. Found: {top_level}"
    )
    assert "numpy" in qc.KS_BACKENDS


def test_auto_backend_falls_back_to_numpy_without_scipy(sim_batch, monkeypatch):
    """With SciPy unavailable the diagnostic still runs, on the NumPy path."""
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.stats", None)

    report = quiet_check(sim_batch, by="reagent", backend="auto")
    assert report.ks_backend == "numpy"
    assert report.has_batch_effect is True


def test_explicit_scipy_backend_without_scipy_raises(sim_batch, monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.stats", None)

    with pytest.raises(ProbemapError, match="SciPy is not installed"):
        quiet_check(sim_batch, by="reagent", backend="scipy")


def test_empty_report_has_no_verdict():
    report = qc.BatchEffectReport(by="reagent")
    assert report.verdict == "none"
    assert report.worst_pair is None
    assert math.isnan(report.max_statistic)
    assert report.has_batch_effect is False
