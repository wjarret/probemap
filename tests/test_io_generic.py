"""Unit tests for ``probemap.io.read_generic_table`` (SPEC 5.1 item 4).

The generic CSV/TSV path is the documented minimal schema and the lowest
friction entry point, so its required-column contract and its preservation of
optional columns both matter.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from conftest import MALFORMED_DIR, SIM_PROFILES_CSV
from probemap import io
from probemap.errors import ParseError


def test_required_columns_constant():
    assert io.GENERIC_REQUIRED_COLUMNS == [
        "rna_id",
        "position",
        "nucleotide",
        "reactivity",
    ]


def test_standard_columns_come_first(sim_table):
    assert list(sim_table.columns)[:5] == io.STANDARD_COLUMNS


def test_optional_columns_are_preserved(sim_table):
    for column in ("mutation_rate", "structure", "paired"):
        assert column in sim_table.columns


def test_shape_and_rna_count(sim_table, manifest):
    assert len(sim_table) == manifest["total_nucleotides"]
    assert sim_table["rna_id"].nunique() == manifest["n_rnas"]


def test_values_match_the_raw_csv(sim_table):
    raw = pd.read_csv(SIM_PROFILES_CSV)
    ordered = raw.sort_values(["rna_id", "position"], kind="stable").reset_index(drop=True)
    assert list(sim_table["rna_id"]) == list(ordered["rna_id"])
    assert list(sim_table["position"]) == list(ordered["position"])
    for parsed, original in zip(sim_table["reactivity"], ordered["reactivity"]):
        if math.isnan(original):
            assert math.isnan(parsed)
        else:
            assert parsed == original


def test_rows_are_sorted_by_rna_then_position(sim_table):
    names = list(dict.fromkeys(sim_table["rna_id"]))
    assert names == sorted(names)
    for _, rows in sim_table.groupby("rna_id"):
        assert list(rows["position"]) == list(range(1, len(rows) + 1))


def test_position_is_integer_and_nucleotide_normalized(sim_table):
    assert pd.api.types.is_integer_dtype(sim_table["position"])
    assert set(sim_table["nucleotide"]) <= set("ACGUN")


def test_missing_required_column_raises():
    with pytest.raises(ParseError, match="nucleotide"):
        io.read_generic_table(MALFORMED_DIR / "missing_columns.csv")


def test_duplicate_rna_position_raises():
    with pytest.raises(ParseError, match="duplicate"):
        io.read_generic_table(MALFORMED_DIR / "duplicate_positions.csv")


def test_std_err_is_created_when_absent(tmp_path):
    path = tmp_path / "minimal.csv"
    path.write_text(
        "rna_id,position,nucleotide,reactivity\nr1,1,A,0.5\nr1,2,T,0.9\n",
        encoding="utf-8",
    )
    parsed = io.read_generic_table(path)
    assert "std_err" in parsed.columns
    assert parsed["std_err"].isna().all()
    assert list(parsed["nucleotide"]) == ["A", "U"], "T must fold to U"


def test_tab_separated_input_is_sniffed(tmp_path):
    path = tmp_path / "minimal.tsv"
    path.write_text(
        "rna_id\tposition\tnucleotide\treactivity\tstd_err\n"
        "r1\t1\tA\t0.5\t0.05\nr1\t2\tC\t0.9\t0.09\n",
        encoding="utf-8",
    )
    parsed = io.read_generic_table(path)
    assert len(parsed) == 2
    assert list(parsed["reactivity"]) == [0.5, 0.9]


def test_explicit_separator_is_honoured(tmp_path):
    path = tmp_path / "explicit.tsv"
    path.write_text(
        "rna_id\tposition\tnucleotide\treactivity\nr1\t1\tA\t0.5\n", encoding="utf-8"
    )
    parsed = io.read_generic_table(path, sep="\t")
    assert len(parsed) == 1


def test_non_numeric_reactivity_becomes_nan(tmp_path):
    path = tmp_path / "junk.csv"
    path.write_text(
        "rna_id,position,nucleotide,reactivity\nr1,1,A,oops\nr1,2,C,0.4\n",
        encoding="utf-8",
    )
    parsed = io.read_generic_table(path)
    assert math.isnan(parsed["reactivity"].iloc[0])
    assert parsed["reactivity"].iloc[1] == 0.4


def test_unreadable_file_raises_parse_error(tmp_path):
    with pytest.raises(ParseError):
        io.read_generic_table(tmp_path / "absent.csv")
