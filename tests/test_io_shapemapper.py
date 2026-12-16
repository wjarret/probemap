"""Unit tests for ``probemap.io.read_shapemapper_profile`` and ``normalize_base``.

Real-data assertions for this reader live in ``test_real_data_parsing.py``
(SPEC 9 item 2); this module covers the reader's contract, its options and its
error paths, mostly against the small simulated ShapeMapper2 profile.
"""

from __future__ import annotations

import math

import helpers
import numpy as np
import pandas as pd
import pytest

from conftest import MALFORMED_DIR, SIM_PROFILE_TXT
from probemap import io
from probemap.errors import ParseError


def test_returns_exactly_the_standard_columns(sim_profile):
    assert list(sim_profile.columns) == io.STANDARD_COLUMNS


def test_row_count_and_positions(sim_profile, manifest):
    length = manifest["rnas"]["sim_D"]["length"]
    assert len(sim_profile) == length
    assert list(sim_profile["position"]) == list(range(1, length + 1))


def test_dtypes_are_usable(sim_profile):
    assert pd.api.types.is_integer_dtype(sim_profile["position"])
    assert pd.api.types.is_float_dtype(sim_profile["reactivity"])
    assert pd.api.types.is_float_dtype(sim_profile["std_err"])
    assert sim_profile["rna_id"].map(type).eq(str).all()


def test_values_match_the_raw_file(sim_profile):
    """Every parsed value equals the raw token, read without probemap."""
    header, rows = helpers.read_tsv(SIM_PROFILE_TXT)
    raw_reactivity = helpers.as_float(helpers.column(header, rows, "Reactivity_profile"))
    raw_std_err = helpers.as_float(helpers.column(header, rows, "Std_err"))

    parsed_reactivity = list(sim_profile["reactivity"])
    parsed_std_err = list(sim_profile["std_err"])
    assert len(parsed_reactivity) == len(raw_reactivity)
    for index, (parsed, raw) in enumerate(zip(parsed_reactivity, raw_reactivity)):
        if math.isnan(raw):
            assert math.isnan(parsed), index
        else:
            assert parsed == raw, index
    for index, (parsed, raw) in enumerate(zip(parsed_std_err, raw_std_err)):
        if math.isnan(raw):
            assert math.isnan(parsed), index
        else:
            assert parsed == raw, index


def test_missing_values_stay_nan_and_are_not_filled(sim_profile, manifest):
    """The reader never imputes; ``featurize`` is what accounts for NaN."""
    expected = manifest["rnas"]["sim_D"]["missing"]
    assert int(sim_profile["reactivity"].isna().sum()) == expected
    assert int(sim_profile["std_err"].isna().sum()) == expected


def test_lowercase_masked_bases_are_normalized(sim_profile):
    """ShapeMapper2 lower-cases masked nucleotides; the table must not."""
    header, rows = helpers.read_tsv(SIM_PROFILE_TXT)
    raw_sequence = helpers.column(header, rows, "Sequence")
    assert any(base.islower() for base in raw_sequence), "fixture has no masked bases"
    assert set(sim_profile["nucleotide"]) <= set("ACGUN")
    assert list(sim_profile["nucleotide"]) == [base.upper() for base in raw_sequence]


def test_rna_id_defaults_to_the_filename_stem():
    """``sim_profile.txt`` -> ``sim``: the ``_profile.txt`` suffix is stripped.

    ``_default_rna_id`` checks ``_profile.txt`` before the bare ``.txt``, so a
    ShapeMapper2 file named ``<rna>_profile.txt`` yields ``<rna>``. See
    ``test_regressions.py`` for the full extension table.
    """
    parsed = io.read_shapemapper_profile(SIM_PROFILE_TXT)
    assert set(parsed["rna_id"]) == {"sim"}


def test_explicit_rna_id_wins():
    parsed = io.read_shapemapper_profile(SIM_PROFILE_TXT, rna_id="custom")
    assert set(parsed["rna_id"]) == {"custom"}


def test_reactivity_column_option_selects_a_different_column(sim_profile):
    """``reactivity_column`` really switches columns, it is not decorative.

    ``Norm_profile`` is ShapeMapper2's own normalized column, so the values
    must differ from ``Reactivity_profile`` by the file's normalization
    factor -- a constant ratio, but definitely not 1.
    """
    normalized = io.read_shapemapper_profile(
        SIM_PROFILE_TXT, rna_id="sim_D", reactivity_column="Norm_profile"
    )
    # Restricted to values well away from zero, where the fixture's 6-decimal
    # rounding would otherwise dominate the ratio.
    both = (
        sim_profile["reactivity"].notna()
        & normalized["reactivity"].notna()
        & (normalized["reactivity"].abs() > 0.05)
    )
    assert both.sum() > 50
    ratios = (sim_profile.loc[both, "reactivity"] / normalized.loc[both, "reactivity"]).abs()
    assert ratios.std() < 1e-3, "ratio should be a constant normalization factor"
    assert abs(ratios.mean() - 1.0) > 1e-3, "Norm_profile is not the raw column"


def test_std_err_column_option(sim_profile):
    alternate = io.read_shapemapper_profile(
        SIM_PROFILE_TXT, rna_id="sim_D", std_err_column="Norm_stderr"
    )
    both = sim_profile["std_err"].notna() & alternate["std_err"].notna()
    assert both.sum() > 50
    assert not np.allclose(
        sim_profile.loc[both, "std_err"], alternate.loc[both, "std_err"]
    )


def test_absent_std_err_column_yields_all_nan(tmp_path):
    path = tmp_path / "no_stderr_profile.txt"
    path.write_text(
        "Nucleotide\tSequence\tReactivity_profile\n1\tA\t0.5\n2\tC\t0.8\n",
        encoding="utf-8",
    )
    parsed = io.read_shapemapper_profile(path)
    assert parsed["std_err"].isna().all()
    assert list(parsed["reactivity"]) == [0.5, 0.8]


def test_rows_are_sorted_by_rna_then_position(tmp_path):
    path = tmp_path / "unsorted_profile.txt"
    path.write_text(
        "Nucleotide\tSequence\tReactivity_profile\tStd_err\n"
        "3\tG\t0.3\t0.03\n1\tA\t0.1\t0.01\n2\tC\t0.2\t0.02\n",
        encoding="utf-8",
    )
    parsed = io.read_shapemapper_profile(path)
    assert list(parsed["position"]) == [1, 2, 3]
    assert list(parsed["reactivity"]) == [0.1, 0.2, 0.3]


def test_source_is_recorded_in_attrs(sim_profile):
    assert sim_profile.attrs["source"].endswith("sim_profile.txt")


# -- error paths ------------------------------------------------------------


def test_missing_sequence_column_raises_parse_error():
    with pytest.raises(ParseError, match="Sequence"):
        io.read_shapemapper_profile(MALFORMED_DIR / "no_sequence_column.txt")


def test_missing_reactivity_column_raises_parse_error():
    with pytest.raises(ParseError, match="Reactivity_profile"):
        io.read_shapemapper_profile(MALFORMED_DIR / "no_reactivity_column.txt")


def test_unknown_reactivity_column_raises_parse_error():
    with pytest.raises(ParseError, match="Nope"):
        io.read_shapemapper_profile(SIM_PROFILE_TXT, reactivity_column="Nope")


def test_duplicate_positions_are_rejected(tmp_path):
    path = tmp_path / "dup_profile.txt"
    path.write_text(
        "Nucleotide\tSequence\tReactivity_profile\tStd_err\n"
        "1\tA\t0.1\t0.01\n1\tA\t0.2\t0.02\n",
        encoding="utf-8",
    )
    with pytest.raises(ParseError, match="duplicate"):
        io.read_shapemapper_profile(path)


def test_missing_file_raises_a_probemap_error(tmp_path):
    """A nonexistent path surfaces as ``ParseError``, not a bare OSError.

    Note the asymmetry this pins down: ``read_shapemapper_profile`` and
    ``read_generic_table`` wrap pandas' ``FileNotFoundError`` into
    ``ParseError`` (their ``except Exception`` around ``pd.read_csv``), while
    ``read_ct``/``read_ringmapper_corrs``/``read_shape_file`` let
    ``FileNotFoundError`` through -- see ``test_io_structures.py``. The CLI
    exits 2 either way, so this is a message-quality wart rather than a
    behavioural bug, but a change in either direction should be deliberate.
    """
    with pytest.raises(ParseError):
        io.read_shapemapper_profile(tmp_path / "absent_profile.txt")


# -- normalize_base ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("A", "A"), ("a", "A"),
        ("C", "C"), ("c", "C"),
        ("G", "G"), ("g", "G"),
        ("U", "U"), ("u", "U"),
        ("T", "U"), ("t", "U"),
        ("N", "N"), ("n", "N"),
        ("X", "N"), ("-", "N"), ("", "N"), (" g ", "G"),
    ],
)
def test_normalize_base(raw, expected):
    assert io.normalize_base(raw) == expected


def test_dna_t_is_folded_to_rna_u(tmp_path):
    path = tmp_path / "dna_profile.txt"
    path.write_text(
        "Nucleotide\tSequence\tReactivity_profile\tStd_err\n"
        "1\tT\t0.1\t0.01\n2\tt\t0.2\t0.02\n",
        encoding="utf-8",
    )
    parsed = io.read_shapemapper_profile(path)
    assert list(parsed["nucleotide"]) == ["U", "U"]
