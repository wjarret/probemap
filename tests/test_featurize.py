"""Unit tests for ``featurize()`` and the ``MissingValueReport`` (SPEC 4).

``featurize`` is the orchestration layer: it resolves the module list, runs
each module, concatenates the blocks, fills what is missing and -- the part
that is easy to get quietly wrong -- *accounts* for every cell it filled. The
accounting tests below compare the report against NaN counts derived from the
raw files, not against the report's own inputs.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from probemap import features as registry
from probemap.errors import MissingInputError, UnknownModuleError
from probemap.featurize import (
    DEFAULT_FILL_VALUE,
    INDEX_COLUMNS,
    FeatureTable,
    MissingValueReport,
    featurize,
)
from probemap.features import FeatureContext, FeatureModule


def quiet_featurize(*args, **kwargs) -> FeatureTable:
    kwargs.setdefault("warn", False)
    return featurize(*args, **kwargs)


# ---------------------------------------------------------------------------
# Module selection
# ---------------------------------------------------------------------------


def test_task_paired_uses_the_spec_default_module_set(sim_profile, sim_rings):
    result = quiet_featurize(sim_profile, task="paired", rings=sim_rings)
    assert result.modules == ["reactivity", "seqcontext", "ringcorr"]
    assert registry.DEFAULT_MODULES["paired"] == result.modules


def test_explicit_modules_override_the_task(sim_profile):
    result = quiet_featurize(sim_profile, modules=["seqcontext"])
    assert result.modules == ["seqcontext"]
    assert result.features.shape[1] == 28


def test_module_order_is_preserved(sim_profile):
    result = quiet_featurize(sim_profile, modules=["seqcontext", "reactivity"])
    assert list(result.features.columns)[:4] == [
        "seq_-3_A", "seq_-3_C", "seq_-3_G", "seq_-3_U"
    ]
    assert list(result.features.columns)[-2:] == [
        "reactivity_norm", "reactivity_std_err"
    ]


def test_neither_modules_nor_task_raises(sim_profile):
    with pytest.raises(ValueError, match="needs either an explicit"):
        quiet_featurize(sim_profile)


def test_unknown_module_raises_unknown_module_error(sim_profile):
    with pytest.raises(UnknownModuleError, match="Unknown feature module"):
        quiet_featurize(sim_profile, modules=["nonsense"])


def test_unknown_task_raises(sim_profile):
    with pytest.raises(UnknownModuleError, match="Unknown task"):
        quiet_featurize(sim_profile, task="not_a_task")


def test_task_b_default_set_names_diffreact():
    """SPEC 4.4: ``diffreact`` is the Task B default, whether or not it exists."""
    assert registry.DEFAULT_MODULES["binding_site"] == [
        "reactivity",
        "seqcontext",
        "diffreact",
    ]


def test_an_unregistered_task_b_module_fails_by_name(sim_profile):
    """While ``diffreact`` is missing, asking for it must say so clearly.

    ``AGENT_LOG.md`` lists "``--task binding_site`` advertises an unregistered
    module" as an open item owned by Wave 2. Until that lands, the failure
    must at least be a named ``UnknownModuleError`` rather than a KeyError.
    Once ``diffreact`` is registered this test steps aside -- Wave 2's own
    suite covers the module.
    """
    if "diffreact" in registry.available_modules():
        pytest.skip("diffreact is now registered; Wave 2 owns its tests")

    with pytest.raises(UnknownModuleError, match="Task B"):
        registry.get_module("diffreact")
    with pytest.raises(UnknownModuleError):
        quiet_featurize(sim_profile, task="binding_site")


def test_empty_module_list_raises(sim_profile):
    with pytest.raises(ValueError, match="No feature modules"):
        quiet_featurize(sim_profile, modules=[])


def test_duplicate_modules_raise_on_duplicate_columns(sim_profile):
    with pytest.raises(ValueError, match="duplicate column name"):
        quiet_featurize(sim_profile, modules=["reactivity", "reactivity"])


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_empty_table_raises():
    empty = pd.DataFrame(columns=INDEX_COLUMNS + ["reactivity", "std_err"])
    with pytest.raises(ValueError, match="empty"):
        quiet_featurize(empty, modules=["seqcontext"])


@pytest.mark.parametrize("dropped", INDEX_COLUMNS)
def test_missing_index_column_raises(sim_profile, dropped):
    with pytest.raises(ValueError, match=dropped):
        quiet_featurize(sim_profile.drop(columns=[dropped]), modules=["seqcontext"])


def test_label_length_mismatch_raises(sim_profile):
    with pytest.raises(ValueError, match="labels for"):
        quiet_featurize(
            sim_profile, modules=["seqcontext"], labels=pd.Series([1, 0, 1])
        )


def test_ringcorr_without_rings_raises_missing_input_error(sim_profile):
    with pytest.raises(MissingInputError):
        quiet_featurize(sim_profile, task="paired")


# ---------------------------------------------------------------------------
# Output shape
# ---------------------------------------------------------------------------


def test_result_layout(sim_profile, sim_rings, manifest):
    labels = pd.Series([0] * len(sim_profile), name="paired")
    result = quiet_featurize(
        sim_profile, task="paired", rings=sim_rings, labels=labels
    )
    length = manifest["rnas"]["sim_D"]["length"]
    assert len(result) == length
    assert result.features.shape == (length, 2 + 28 + 3)
    assert list(result.index.columns) == INDEX_COLUMNS
    assert result.labels is not None

    frame = result.frame()
    assert list(frame.columns) == INDEX_COLUMNS + ["paired"] + list(
        result.features.columns
    )
    assert len(frame) == length


def test_frame_without_labels(sim_profile):
    frame = quiet_featurize(sim_profile, modules=["seqcontext"]).frame()
    assert "paired" not in frame.columns
    assert list(frame.columns)[:3] == INDEX_COLUMNS


def test_input_table_is_not_mutated(sim_profile):
    before = sim_profile.copy(deep=True)
    quiet_featurize(sim_profile, modules=["reactivity", "seqcontext"])
    pd.testing.assert_frame_equal(sim_profile, before)


def test_norm_factors_are_exposed(sim_table, manifest):
    result = quiet_featurize(sim_table, modules=["reactivity"])
    assert set(result.norm_factors) == set(manifest["rnas"])
    assert all(np.isfinite(value) for value in result.norm_factors.values())


def test_norm_factors_empty_without_the_reactivity_module(sim_profile):
    result = quiet_featurize(sim_profile, modules=["seqcontext"])
    assert result.norm_factors == {}


# ---------------------------------------------------------------------------
# MissingValueReport accounting
# ---------------------------------------------------------------------------


def test_no_nan_survives_featurize(sim_profile, sim_rings):
    result = quiet_featurize(sim_profile, task="paired", rings=sim_rings)
    assert not result.features.isna().any().any()


def test_report_counts_match_the_raw_nan_counts(sim_profile, sim_rings, manifest):
    """Per-column fill counts re-derived from the inputs, not from the report."""
    result = quiet_featurize(sim_profile, task="paired", rings=sim_rings)
    report = result.report
    missing = manifest["rnas"]["sim_D"]["missing"]

    assert report.n_rows == len(sim_profile)
    assert report.per_column["reactivity_norm"] == missing
    assert report.per_column["reactivity_std_err"] == missing

    covered = set(sim_rings["i"]) | set(sim_rings["j"])
    without_partner = len(sim_profile) - len(covered)
    assert report.per_column["ring_max_z"] == without_partner
    assert report.per_column["ring_mean_partner_distance"] == without_partner

    assert "ring_degree" not in report.per_column, "degree 0 is a measurement"
    assert not any(name.startswith("seq_") for name in report.per_column), (
        "an off-the-end one-hot block is zero by construction, not missing"
    )


def test_total_filled_and_rows_affected_are_consistent(sim_profile, sim_rings):
    result = quiet_featurize(sim_profile, task="paired", rings=sim_rings)
    report = result.report
    assert report.total_filled == sum(report.per_column.values())
    assert report.any_filled is True
    assert max(report.per_column.values()) <= report.rows_affected
    assert report.rows_affected <= min(report.total_filled, report.n_rows)


def test_rows_affected_counts_nucleotides_not_cells():
    """One row with two missing features is one affected row, two filled cells."""
    table = pd.DataFrame(
        {
            "rna_id": ["r"] * 60,
            "position": range(1, 61),
            "nucleotide": list("ACGU") * 15,
            "reactivity": [np.nan] + [0.3] * 59,
            "std_err": [np.nan] + [0.03] * 59,
        }
    )
    report = quiet_featurize(table, modules=["reactivity"]).report
    assert report.total_filled == 2
    assert report.rows_affected == 1


def test_report_with_nothing_missing(sim_profile):
    report = quiet_featurize(sim_profile, modules=["seqcontext"]).report
    assert report.per_column == {}
    assert report.total_filled == 0
    assert report.any_filled is False
    assert report.rows_affected == 0
    assert "No missing values" in report.format()


def test_fill_value_is_applied(sim_profile):
    result = quiet_featurize(sim_profile, modules=["reactivity"], fill_value=-1.0)
    assert result.report.fill_value == -1.0
    assert (result.features["reactivity_norm"] == -1.0).sum() == (
        result.report.per_column["reactivity_norm"]
    )


def test_default_fill_value_is_zero(sim_profile):
    assert DEFAULT_FILL_VALUE == 0.0
    result = quiet_featurize(sim_profile, modules=["reactivity"])
    assert (result.features["reactivity_norm"] == 0.0).sum() >= 1


def test_caveats_name_what_zero_filling_distorts(sim_profile, sim_rings):
    report = quiet_featurize(sim_profile, task="paired", rings=sim_rings).report
    joined = " ".join(report.caveats)
    assert "placeholder" in joined
    assert "BASE-PAIRED" in joined, "the reactivity-0 hazard must be spelled out"
    assert "ring_mean_partner_distance" in joined
    assert "ring_max_z" in joined


def test_no_caveats_for_a_non_zero_fill_value(sim_profile, sim_rings):
    report = quiet_featurize(
        sim_profile, task="paired", rings=sim_rings, fill_value=-1.0
    ).report
    assert report.caveats == []


def test_unnormalizable_rnas_are_listed():
    table = pd.DataFrame(
        {
            "rna_id": ["blank"] * 30 + ["good"] * 30,
            "position": list(range(1, 31)) * 2,
            "nucleotide": list("ACGUA") * 12,
            "reactivity": [np.nan] * 30 + list(np.linspace(0.1, 1.0, 30)),
            "std_err": [np.nan] * 60,
        }
    )
    report = quiet_featurize(table, modules=["reactivity"]).report
    assert report.unnormalizable_rnas == ["blank"]


def test_report_format_sections(sim_profile, sim_rings):
    text = quiet_featurize(sim_profile, task="paired", rings=sim_rings).report.format()
    assert "MISSING-VALUE REPORT" in text
    assert "Per feature column:" in text
    assert "WHAT THIS MAY DISTORT:" in text
    assert "reactivity_norm" in text
    assert str(text) == text
    assert text.splitlines()[0] == "=" * 68


def test_report_format_truncates_long_column_lists():
    report = MissingValueReport(
        n_rows=10,
        per_column={f"col_{index}": index + 1 for index in range(20)},
        rows_affected=10,
    )
    text = report.format(max_columns=5)
    assert "... and 15 more column(s)" in text


def test_report_str_is_format():
    report = MissingValueReport(n_rows=1, per_column={"a": 1}, rows_affected=1)
    assert str(report) == report.format()


# ---------------------------------------------------------------------------
# Warning behaviour
# ---------------------------------------------------------------------------


def test_warning_is_emitted_when_anything_is_filled(sim_profile):
    with pytest.warns(UserWarning, match="filled"):
        featurize(sim_profile, modules=["reactivity"])


def test_warn_false_silences_the_warning(sim_profile):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        featurize(sim_profile, modules=["reactivity"], warn=False)


def test_no_warning_when_nothing_is_filled(sim_profile):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        featurize(sim_profile, modules=["seqcontext"], warn=True)


# ---------------------------------------------------------------------------
# Registry extensibility (SPEC 4: modules are swappable units)
# ---------------------------------------------------------------------------


def test_a_user_supplied_module_can_be_registered_and_run(sim_profile):
    class PositionModule(FeatureModule):
        name = "test_position"
        description = "position as a feature, for testing"

        def build(self, table, context):
            return pd.DataFrame(
                {"test_position": table["position"].astype(float)}, index=table.index
            )

    registry.register_module(PositionModule())
    try:
        assert "test_position" in registry.available_modules()
        result = quiet_featurize(sim_profile, modules=["seqcontext", "test_position"])
        assert list(result.features["test_position"]) == list(
            sim_profile["position"].astype(float)
        )
    finally:
        registry._REGISTRY.pop("test_position", None)


def test_registering_a_nameless_module_raises():
    with pytest.raises(UnknownModuleError, match="non-empty"):
        registry.register_module(FeatureModule())


def test_a_module_that_breaks_the_index_contract_is_caught(sim_profile):
    class BadModule(FeatureModule):
        name = "test_bad_index"

        def build(self, table, context):
            return pd.DataFrame({"x": [0.0] * len(table)}, index=range(1000, 1000 + len(table)))

    with pytest.raises(RuntimeError, match="index that does not match"):
        BadModule()(sim_profile, FeatureContext())


def test_base_module_build_is_abstract():
    with pytest.raises(NotImplementedError):
        FeatureModule().build(pd.DataFrame(), FeatureContext())


def test_context_options_are_copied_not_shared():
    context = FeatureContext(options={"seqcontext": {"window": 2}})
    taken = context.options_for("seqcontext")
    taken["window"] = 99
    assert context.options_for("seqcontext")["window"] == 2
    assert context.options_for("absent") == {}
