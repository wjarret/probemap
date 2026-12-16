"""Unit tests for ``probemap.io.read_ringmapper_corrs``.

Real-data assertions live in ``test_real_data_parsing.py``; this module covers
the reader's contract and its error paths on the simulated ``.corrs`` fixture.
"""

from __future__ import annotations

import helpers
import pandas as pd
import pytest

from conftest import MALFORMED_DIR, SIM_CORRS
from probemap import io
from probemap.errors import ParseError

EXPECTED_COLUMNS = ["rna_id", "i", "j", "statistic", "sign", "zij"]


def test_columns_and_row_count(sim_rings):
    _, _, raw_rows = helpers.read_corrs_raw(SIM_CORRS)
    assert list(sim_rings.columns) == EXPECTED_COLUMNS
    assert len(sim_rings) == len(raw_rows)
    assert len(sim_rings) > 0


def test_values_match_the_raw_file(sim_rings):
    _, header, raw_rows = helpers.read_corrs_raw(SIM_CORRS)
    assert list(sim_rings["i"]) == [int(row[header.index("i")]) for row in raw_rows]
    assert list(sim_rings["j"]) == [int(row[header.index("j")]) for row in raw_rows]
    assert list(sim_rings["zij"]) == [
        float(row[header.index("Zij")]) for row in raw_rows
    ]
    assert list(sim_rings["sign"]) == [
        float(row[header.index("+/-")]) for row in raw_rows
    ]
    assert list(sim_rings["statistic"]) == [
        float(row[header.index("Statistic")]) for row in raw_rows
    ]


def test_positions_are_integers_within_the_declared_length(sim_rings):
    assert pd.api.types.is_integer_dtype(sim_rings["i"])
    assert pd.api.types.is_integer_dtype(sim_rings["j"])
    length = sim_rings.attrs["rna_length"]
    assert sim_rings["i"].between(1, length).all()
    assert sim_rings["j"].between(1, length).all()
    assert (sim_rings["i"] < sim_rings["j"]).all()


def test_preamble_length_is_recorded_in_attrs(sim_rings):
    preamble, _, _ = helpers.read_corrs_raw(SIM_CORRS)
    assert sim_rings.attrs["rna_length"] == int(preamble["length"])
    assert sim_rings.attrs["source"].endswith("sim.corrs")


def test_explicit_rna_id_is_stamped_on_every_row(sim_rings):
    assert set(sim_rings["rna_id"]) == {"sim_D"}


def test_sign_column_carries_both_directions(sim_rings):
    """The ``+/-`` column is ingested, not dropped: both signs are present."""
    assert set(sim_rings["sign"].unique()) == {1.0, -1.0}


# -- error paths ------------------------------------------------------------


def test_missing_preamble_raises_parse_error():
    with pytest.raises(ParseError, match="preamble"):
        io.read_ringmapper_corrs(MALFORMED_DIR / "no_preamble.corrs")


def test_missing_zij_column_raises_parse_error():
    with pytest.raises(ParseError, match="Zij"):
        io.read_ringmapper_corrs(MALFORMED_DIR / "missing_zij.corrs")


def test_empty_file_raises_parse_error(tmp_path):
    path = tmp_path / "empty.corrs"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ParseError):
        io.read_ringmapper_corrs(path)


def test_header_only_file_parses_to_zero_rows(tmp_path):
    """A ``.corrs`` with no correlations parses; ``ringcorr`` is what rejects it."""
    path = tmp_path / "headeronly.corrs"
    path.write_text("40\tWindow=1\tMetric=APC\ni\tj\tStatistic\t+/-\tZij\n", encoding="utf-8")
    parsed = io.read_ringmapper_corrs(path, rna_id="x")
    assert len(parsed) == 0
    assert list(parsed.columns) == EXPECTED_COLUMNS


def test_missing_file_raises_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.read_ringmapper_corrs(tmp_path / "absent.corrs")


def test_absent_optional_columns_become_nan(tmp_path):
    """``Statistic`` and ``+/-`` are optional; ``i``/``j``/``Zij`` are not."""
    path = tmp_path / "minimal.corrs"
    path.write_text(
        "40\tWindow=1\tMetric=APC\ni\tj\tZij\n4\t20\t3.0\n5\t19\t4.0\n",
        encoding="utf-8",
    )
    parsed = io.read_ringmapper_corrs(path, rna_id="x")
    assert parsed["statistic"].isna().all()
    assert parsed["sign"].isna().all()
    assert list(parsed["zij"]) == [3.0, 4.0]
