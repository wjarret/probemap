"""Unit tests for the structure readers: ``.ct``, ``.shape``, dot-bracket.

Covers ``read_ct``, ``read_shape_file``, ``read_dot_bracket`` and
``read_shape_dot_pair``. Real-data assertions live in
``test_real_data_parsing.py``.
"""

from __future__ import annotations

import math

import helpers
import numpy as np
import pandas as pd
import pytest

from conftest import MALFORMED_DIR, SIM_CT, SIM_DOT, SIM_SHAPE
from probemap import io
from probemap.errors import ParseError


# ---------------------------------------------------------------------------
# read_ct
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sim_ct() -> pd.DataFrame:
    return io.read_ct(SIM_CT)


def test_ct_columns_and_length(sim_ct, manifest):
    assert list(sim_ct.columns) == ["rna_id", "position", "nucleotide", "pair", "is_paired"]
    assert len(sim_ct) == manifest["rnas"]["sim_D"]["length"]


def test_ct_pair_column_is_raw_column_five(sim_ct):
    declared, rows = helpers.read_ct_raw(SIM_CT)
    assert declared == len(rows)
    assert list(sim_ct["position"]) == [row[0] for row in rows]
    assert list(sim_ct["pair"]) == [row[2] for row in rows]
    assert list(sim_ct["nucleotide"]) == [
        io.normalize_base(row[1]) for row in rows
    ]


def test_ct_is_paired_is_pair_nonzero(sim_ct, manifest):
    expected = (sim_ct["pair"] != 0)
    assert list(sim_ct["is_paired"]) == list(expected)
    assert int(sim_ct["is_paired"].sum()) == manifest["rnas"]["sim_D"]["paired"]


def test_ct_pairings_are_mutual(sim_ct):
    """If i pairs with j then j pairs with i. A real structural invariant."""
    partner = dict(zip(sim_ct["position"], sim_ct["pair"]))
    for position, pair in partner.items():
        if pair:
            assert partner[pair] == position, f"{position} <-> {pair} is one-sided"


def test_ct_agrees_with_the_dot_bracket_fixture(sim_ct):
    """The ``.ct`` and the ``.dot`` describe the same simulated structure."""
    structures = helpers.read_dot_raw(SIM_DOT)
    sequence, structure = structures["sim_D"]
    assert list(sim_ct["nucleotide"]) == [io.normalize_base(b) for b in sequence]
    assert list(sim_ct["is_paired"].astype(int)) == helpers.paired_flags(structure)


def test_ct_rna_id_defaults_to_the_stem(sim_ct):
    assert set(sim_ct["rna_id"]) == {"sim"}


def test_ct_explicit_rna_id():
    parsed = io.read_ct(SIM_CT, rna_id="sim_D")
    assert set(parsed["rna_id"]) == {"sim_D"}


def test_ct_declared_length_mismatch_raises():
    with pytest.raises(ParseError, match="declares"):
        io.read_ct(MALFORMED_DIR / "length_mismatch.ct")


def test_ct_short_row_raises():
    with pytest.raises(ParseError, match="at least 5 columns"):
        io.read_ct(MALFORMED_DIR / "short_row.ct")


def test_ct_without_a_leading_count_raises():
    with pytest.raises(ParseError, match="nucleotide count"):
        io.read_ct(MALFORMED_DIR / "no_header.ct")


def test_ct_empty_file_raises(tmp_path):
    path = tmp_path / "empty.ct"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ParseError, match="empty"):
        io.read_ct(path)


def test_ct_missing_file_raises_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.read_ct(tmp_path / "absent.ct")


# ---------------------------------------------------------------------------
# read_shape_file
# ---------------------------------------------------------------------------


def test_shape_records_and_lengths(manifest):
    records = io.read_shape_file(SIM_SHAPE)
    assert set(records) == set(manifest["rnas"])
    for name, truth in manifest["rnas"].items():
        assert len(records[name]) == truth["length"], name


def test_shape_preserves_nan_tokens(manifest):
    records = io.read_shape_file(SIM_SHAPE)
    raw = helpers.read_shape_raw(SIM_SHAPE)
    for name, values in records.items():
        tokens = raw[name]
        assert len(values) == len(tokens)
        for index, (value, token) in enumerate(zip(values, tokens)):
            if token.lower() == "nan":
                assert math.isnan(value), (name, index)
            else:
                assert value == float(token), (name, index)
    total_missing = sum(int(np.isnan(v).sum()) for v in records.values())
    assert total_missing == (
        manifest["total_nucleotides"] - manifest["total_usable"]
    )


def test_shape_values_are_float_arrays():
    records = io.read_shape_file(SIM_SHAPE)
    for values in records.values():
        assert isinstance(values, np.ndarray)
        assert values.dtype == np.float64


def test_shape_without_records_raises():
    with pytest.raises(ParseError, match="no '>name' records"):
        io.read_shape_file(MALFORMED_DIR / "no_records.dot")


# ---------------------------------------------------------------------------
# read_dot_bracket
# ---------------------------------------------------------------------------


def test_dot_bracket_records(manifest):
    records = io.read_dot_bracket(SIM_DOT)
    assert set(records) == set(manifest["rnas"])
    for name, (sequence, structure) in records.items():
        assert len(sequence) == len(structure) == manifest["rnas"][name]["length"]


def test_dot_bracket_values_match_the_raw_file():
    assert io.read_dot_bracket(SIM_DOT) == helpers.read_dot_raw(SIM_DOT)


def test_dot_bracket_length_mismatch_raises():
    with pytest.raises(ParseError, match="structure is"):
        io.read_dot_bracket(MALFORMED_DIR / "length_mismatch.dot")


def test_dot_bracket_missing_structure_line_raises():
    with pytest.raises(ParseError, match="payload line"):
        io.read_dot_bracket(MALFORMED_DIR / "single_line.dot")


def test_dot_bracket_without_records_raises():
    with pytest.raises(ParseError, match="no '>name' records"):
        io.read_dot_bracket(MALFORMED_DIR / "no_records.dot")


# ---------------------------------------------------------------------------
# read_shape_dot_pair
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sim_pair() -> pd.DataFrame:
    return io.read_shape_dot_pair(SIM_SHAPE, SIM_DOT)


def test_pair_shape_and_columns(sim_pair, manifest):
    assert list(sim_pair.columns) == io.STANDARD_COLUMNS + ["structure"]
    assert len(sim_pair) == manifest["total_nucleotides"]
    assert sim_pair["rna_id"].nunique() == manifest["n_rnas"]


def test_pair_rows_are_sorted_by_rna_then_position(sim_pair):
    names = list(dict.fromkeys(sim_pair["rna_id"]))
    assert names == sorted(names), "_finalize sorts by rna_id"
    for _, rows in sim_pair.groupby("rna_id"):
        assert list(rows["position"]) == list(range(1, len(rows) + 1))


def test_pair_joins_reactivity_to_the_right_sequence(sim_pair):
    shapes = helpers.read_shape_raw(SIM_SHAPE)
    structures = helpers.read_dot_raw(SIM_DOT)
    for name, rows in sim_pair.groupby("rna_id"):
        sequence, structure = structures[name]
        assert list(rows["nucleotide"]) == [io.normalize_base(b) for b in sequence]
        assert "".join(rows["structure"]) == structure
        for index, token in enumerate(shapes[name]):
            value = rows["reactivity"].iloc[index]
            if token.lower() == "nan":
                assert math.isnan(value), (name, index)
            else:
                assert value == float(token), (name, index)


def test_pair_std_err_is_all_nan(sim_pair):
    """``.shape`` carries no errors, so the column exists but is empty."""
    assert sim_pair["std_err"].isna().all()


def test_pair_names_argument_selects_a_subset(manifest):
    subset = io.read_shape_dot_pair(SIM_SHAPE, SIM_DOT, names=["sim_A", "sim_C"])
    assert list(dict.fromkeys(subset["rna_id"])) == ["sim_A", "sim_C"]
    assert len(subset) == (
        manifest["rnas"]["sim_A"]["length"] + manifest["rnas"]["sim_C"]["length"]
    )


def test_pair_unknown_name_raises():
    with pytest.raises(ParseError, match="no record"):
        io.read_shape_dot_pair(SIM_SHAPE, SIM_DOT, names=["not_an_rna"])


def test_pair_length_disagreement_raises():
    """A 3-value ``.shape`` record against a 40-nt structure must not truncate."""
    with pytest.raises(ParseError, match="reactivity values"):
        io.read_shape_dot_pair(MALFORMED_DIR / "length_mismatch.shape", SIM_DOT)


def test_pair_record_absent_from_the_dot_file_raises(tmp_path):
    shape = tmp_path / "extra.shape"
    shape.write_text("> ghost\n0.1 0.2 0.3\n", encoding="utf-8")
    with pytest.raises(ParseError, match="but not in"):
        io.read_shape_dot_pair(shape, SIM_DOT)
