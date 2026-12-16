"""Parsing tests against real upstream example output (SPEC 9 item 2).

SPEC 9 item 2: "pull small fixtures from the upstream repos and assert the
parser produces the expected standard table shape/values."

Two real datasets ship under ``data/example/``:

* **RNase P** -- ShapeMapper2 ``_profile.txt``, RingMapper ``.corrs`` and a
  ``.ct`` reference structure (325 nt);
* **weeks_set** -- 22 RNAs as a patteRNA-style ``.shape`` file plus matching
  dot-bracket structures (11,070 nt).

Both are small enough to parse in full, so these tests use the real files
rather than extracts: an extract would not exercise, for instance, the 30
lower-cased primer-mask bases or the 22-record multi-RNA join. Every expected
value is re-derived from the raw bytes by ``tests/helpers.py``, which does not
import ``probemap``.
"""

from __future__ import annotations

import math

import helpers
import numpy as np
import pytest

from conftest import (
    RNASEP_CORRS,
    RNASEP_CT,
    RNASEP_PROFILE,
    WEEKS_DOT,
    WEEKS_SHAPE,
)
from probemap import io

# Fixed facts about the shipped example data. These are the numbers the whole
# suite is calibrated against; if a file is replaced, these fail first.
RNASEP_LENGTH = 325
RNASEP_CORRELATIONS = 39
RNASEP_PAIRED = 202
RNASEP_MISSING = 30
WEEKS_RNAS = 22
WEEKS_NUCLEOTIDES = 11070
WEEKS_PAIRED = 6558
WEEKS_MISSING = 380


def test_example_data_is_present():
    for path in (RNASEP_PROFILE, RNASEP_CORRS, RNASEP_CT, WEEKS_SHAPE, WEEKS_DOT):
        assert path.is_file(), f"missing example data: {path}"


# ---------------------------------------------------------------------------
# ShapeMapper2 _profile.txt
# ---------------------------------------------------------------------------


def test_shapemapper_standard_table_shape(rnasep_profile):
    assert list(rnasep_profile.columns) == io.STANDARD_COLUMNS
    assert len(rnasep_profile) == RNASEP_LENGTH
    assert set(rnasep_profile["rna_id"]) == {"rnasep"}
    assert list(rnasep_profile["position"]) == list(range(1, RNASEP_LENGTH + 1))


def test_shapemapper_values_match_the_raw_file(rnasep_profile):
    header, rows = helpers.read_tsv(RNASEP_PROFILE)
    assert header[:2] == ["Nucleotide", "Sequence"]
    assert len(rows) == RNASEP_LENGTH

    assert list(rnasep_profile["position"]) == [
        int(token) for token in helpers.column(header, rows, "Nucleotide")
    ]
    assert list(rnasep_profile["nucleotide"]) == [
        token.upper().replace("T", "U")
        for token in helpers.column(header, rows, "Sequence")
    ]
    for name, column in (
        ("Reactivity_profile", "reactivity"),
        ("Std_err", "std_err"),
    ):
        raw = helpers.as_float(helpers.column(header, rows, name))
        parsed = list(rnasep_profile[column])
        for index, (left, right) in enumerate(zip(parsed, raw)):
            if math.isnan(right):
                assert math.isnan(left), (name, index)
            else:
                assert left == right, (name, index)


def test_shapemapper_missing_values_are_preserved(rnasep_profile):
    """The real profile's primer-mask region stays NaN, it is not zero-filled."""
    assert int(rnasep_profile["reactivity"].isna().sum()) == RNASEP_MISSING
    assert int(rnasep_profile["std_err"].isna().sum()) == RNASEP_MISSING


def test_shapemapper_lower_case_bases_are_uppercased(rnasep_profile):
    header, rows = helpers.read_tsv(RNASEP_PROFILE)
    raw_sequence = helpers.column(header, rows, "Sequence")
    assert sum(1 for base in raw_sequence if base.islower()) == RNASEP_MISSING
    assert set(rnasep_profile["nucleotide"]) == {"A", "C", "G", "U"}


def test_shapemapper_rna_id_defaults_from_the_real_filename():
    parsed = io.read_shapemapper_profile(RNASEP_PROFILE)
    assert set(parsed["rna_id"]) == {"example1_rnasep"}


def test_shapemapper_can_read_the_norm_columns():
    """The upstream file ships ``Norm_profile``/``Norm_stderr``; both are readable."""
    parsed = io.read_shapemapper_profile(
        RNASEP_PROFILE,
        rna_id="rnasep",
        reactivity_column="Norm_profile",
        std_err_column="Norm_stderr",
    )
    header, rows = helpers.read_tsv(RNASEP_PROFILE)
    expected = helpers.as_float(helpers.column(header, rows, "Norm_profile"))
    assert np.allclose(
        parsed["reactivity"].to_numpy(), np.asarray(expected), equal_nan=True
    )


# ---------------------------------------------------------------------------
# RingMapper .corrs
# ---------------------------------------------------------------------------


def test_ringmapper_standard_table(rnasep_rings):
    assert list(rnasep_rings.columns) == [
        "rna_id", "i", "j", "statistic", "sign", "zij"
    ]
    assert len(rnasep_rings) == RNASEP_CORRELATIONS
    assert rnasep_rings.attrs["rna_length"] == RNASEP_LENGTH


def test_ringmapper_values_match_the_raw_file(rnasep_rings):
    preamble, header, rows = helpers.read_corrs_raw(RNASEP_CORRS)
    assert preamble["Window"] == "1"
    assert preamble["Metric"] == "APC"
    assert header[:7] == ["i", "j", "Statistic", "+/-", "Zij", "Zi", "Zj"]

    assert list(rnasep_rings["i"]) == [int(row[0]) for row in rows]
    assert list(rnasep_rings["j"]) == [int(row[1]) for row in rows]
    assert list(rnasep_rings["statistic"]) == [float(row[2]) for row in rows]
    assert list(rnasep_rings["sign"]) == [float(row[3]) for row in rows]
    assert list(rnasep_rings["zij"]) == [float(row[4]) for row in rows]


def test_ringmapper_first_and_last_rows(rnasep_rings):
    """Spot-check against the literal file contents."""
    first = rnasep_rings.iloc[0]
    assert (int(first["i"]), int(first["j"])) == (28, 61)
    assert first["statistic"] == pytest.approx(55.48)
    assert first["sign"] == 1
    assert first["zij"] == pytest.approx(6.18)

    _, _, rows = helpers.read_corrs_raw(RNASEP_CORRS)
    last = rnasep_rings.iloc[-1]
    assert int(last["i"]) == int(rows[-1][0])
    assert int(last["j"]) == int(rows[-1][1])


def test_ringmapper_positions_lie_inside_the_profile(rnasep_rings):
    assert rnasep_rings["i"].between(1, RNASEP_LENGTH).all()
    assert rnasep_rings["j"].between(1, RNASEP_LENGTH).all()


# ---------------------------------------------------------------------------
# .ct reference structure
# ---------------------------------------------------------------------------


def test_ct_standard_table(rnasep_ct):
    assert list(rnasep_ct.columns) == [
        "rna_id", "position", "nucleotide", "pair", "is_paired"
    ]
    assert len(rnasep_ct) == RNASEP_LENGTH
    assert int(rnasep_ct["is_paired"].sum()) == RNASEP_PAIRED


def test_ct_values_match_the_raw_file(rnasep_ct):
    declared, rows = helpers.read_ct_raw(RNASEP_CT)
    assert declared == RNASEP_LENGTH == len(rows)
    assert list(rnasep_ct["position"]) == [row[0] for row in rows]
    assert list(rnasep_ct["pair"]) == [row[2] for row in rows]
    assert list(rnasep_ct["is_paired"]) == [row[2] != 0 for row in rows]


def test_ct_sequence_matches_the_profile(rnasep_ct, rnasep_profile):
    """The ``.ct`` and the profile describe the same 325-nt construct."""
    assert list(rnasep_ct["nucleotide"]) == list(rnasep_profile["nucleotide"])


def test_ct_paired_fraction_is_biologically_plausible(rnasep_ct):
    fraction = float(rnasep_ct["is_paired"].mean())
    assert 0.50 <= fraction <= 0.70
    assert fraction == pytest.approx(RNASEP_PAIRED / RNASEP_LENGTH)


def test_ct_pairings_are_mutual(rnasep_ct):
    partner = dict(zip(rnasep_ct["position"], rnasep_ct["pair"]))
    assert all(partner[pair] == position for position, pair in partner.items() if pair)


# ---------------------------------------------------------------------------
# weeks_set: .shape + dot-bracket, 22 RNAs
# ---------------------------------------------------------------------------


def test_weeks_standard_table_shape(weeks_table):
    assert list(weeks_table.columns) == io.STANDARD_COLUMNS + ["structure"]
    assert len(weeks_table) == WEEKS_NUCLEOTIDES
    assert weeks_table["rna_id"].nunique() == WEEKS_RNAS


def test_weeks_per_rna_lengths_match_the_shape_records(weeks_table):
    raw = helpers.read_shape_raw(WEEKS_SHAPE)
    assert len(raw) == WEEKS_RNAS
    counts = weeks_table.groupby("rna_id").size().to_dict()
    assert counts == {name: len(tokens) for name, tokens in raw.items()}
    assert sum(counts.values()) == WEEKS_NUCLEOTIDES


def test_weeks_reactivity_matches_the_raw_tokens(weeks_table):
    raw = helpers.read_shape_raw(WEEKS_SHAPE)
    for name, rows in weeks_table.groupby("rna_id"):
        tokens = raw[name]
        values = list(rows["reactivity"])
        assert len(values) == len(tokens)
        for index, (value, token) in enumerate(zip(values, tokens)):
            if token.lower() == "nan":
                assert math.isnan(value), (name, index)
            else:
                assert value == float(token), (name, index)


def test_weeks_missing_token_count(weeks_table):
    raw = helpers.read_shape_raw(WEEKS_SHAPE)
    expected = sum(
        1 for tokens in raw.values() for token in tokens if token.lower() == "nan"
    )
    assert expected == WEEKS_MISSING
    assert int(weeks_table["reactivity"].isna().sum()) == WEEKS_MISSING


def test_weeks_sequence_comes_from_the_dot_file(weeks_table):
    structures = helpers.read_dot_raw(WEEKS_DOT)
    assert len(structures) == WEEKS_RNAS
    for name, rows in weeks_table.groupby("rna_id"):
        sequence, structure = structures[name]
        assert list(rows["nucleotide"]) == [
            base.upper().replace("T", "U") for base in sequence
        ]
        assert "".join(rows["structure"]) == structure


def test_weeks_dna_bases_are_folded_to_rna(weeks_table):
    """``weeks_set.dot`` contains ``T``; the standard table must not."""
    raw_bases = {
        base for sequence, _ in helpers.read_dot_raw(WEEKS_DOT).values()
        for base in sequence
    }
    assert "T" in raw_bases
    assert set(weeks_table["nucleotide"]) <= {"A", "C", "G", "U"}


def test_weeks_structures_use_pseudoknot_notation(weeks_table):
    """The real set includes ``<>`` and ``{}``, which must read as paired."""
    characters = set(weeks_table["structure"])
    assert {"<", ">", "{", "}"} <= characters


def test_weeks_std_err_is_absent_but_present_as_a_column(weeks_table):
    assert "std_err" in weeks_table.columns
    assert weeks_table["std_err"].isna().all()


def test_weeks_labels_from_the_dot_bracket(weeks_table):
    from probemap import labels

    structures = helpers.read_dot_raw(WEEKS_DOT)
    expected: list[int] = []
    for name in dict.fromkeys(weeks_table["rna_id"]):
        expected.extend(helpers.paired_flags(structures[name][1]))
    derived = labels.paired_labels_from_table(weeks_table)
    assert list(derived) == expected
    assert int(derived.sum()) == WEEKS_PAIRED


def test_weeks_rows_are_grouped_and_ordered(weeks_table):
    names = list(dict.fromkeys(weeks_table["rna_id"]))
    assert len(names) == WEEKS_RNAS
    assert names == sorted(names)
    for _, rows in weeks_table.groupby("rna_id"):
        assert list(rows["position"]) == list(range(1, len(rows) + 1))


# ---------------------------------------------------------------------------
# End to end on real data
# ---------------------------------------------------------------------------


def test_rnasep_featurizes_to_the_expected_table(rnasep_profile, rnasep_rings):
    """The full Task A module set on the real RNase P data: 325 x 33."""
    from probemap import labels
    from probemap.featurize import featurize

    derived = labels.paired_labels_from_ct(rnasep_profile, str(RNASEP_CT))
    result = featurize(
        rnasep_profile,
        task="paired",
        rings=rnasep_rings,
        labels=derived,
        warn=False,
    )
    assert result.features.shape == (RNASEP_LENGTH, 33)
    assert not result.features.isna().any().any()
    assert int(result.labels.sum()) == RNASEP_PAIRED
    assert result.report.per_column["reactivity_norm"] == RNASEP_MISSING


def test_weeks_featurizes_to_the_expected_table(weeks_table):
    """22 RNAs, reactivity + seqcontext: 11,070 x 30."""
    from probemap.featurize import featurize

    result = featurize(weeks_table, modules=["reactivity", "seqcontext"], warn=False)
    assert result.features.shape == (WEEKS_NUCLEOTIDES, 30)
    assert not result.features.isna().any().any()
    assert result.report.per_column["reactivity_norm"] == WEEKS_MISSING
    assert result.report.per_column["reactivity_std_err"] == WEEKS_NUCLEOTIDES


def test_weeks_std_err_column_is_a_constant_zero_after_filling(weeks_table):
    """Known wart, pinned: ``.shape`` carries no errors, so the whole column
    is filled and lands as a constant 0 -- a feature with no information.

    ``AGENT_LOG.md`` lists this as open. The report does say "100.0% affected",
    which is the user's only warning that the column is meaningless.
    """
    from probemap.featurize import featurize

    result = featurize(weeks_table, modules=["reactivity"], warn=False)
    assert (result.features["reactivity_std_err"] == 0.0).all()
    assert result.features["reactivity_std_err"].nunique() == 1
    assert "100.0%" in result.report.format()
