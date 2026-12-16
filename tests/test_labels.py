"""Unit tests for ``probemap.labels`` -- Task A label derivation (SPEC 3).

Labels come from two reference-structure formats, and both are covered:
dot-bracket strings (``paired_labels_from_table``) and ``.ct`` connectivity
tables (``paired_labels_from_ct``). A one-position offset between a profile
and its reference structure would corrupt every downstream label silently, so
the alignment checks get as much attention as the happy path.
"""

from __future__ import annotations

import helpers
import pandas as pd
import pytest

from conftest import MALFORMED_DIR, SIM_CT, SIM_DOT, SIM_SHAPE
from probemap import io, labels
from probemap.errors import ParseError


# ---------------------------------------------------------------------------
# paired_from_structure_string
# ---------------------------------------------------------------------------


def test_unpaired_character_set():
    assert labels.UNPAIRED_CHARACTERS == frozenset(".-:_,")


@pytest.mark.parametrize(
    "structure,expected",
    [
        ("....", [False, False, False, False]),
        ("((((", [True, True, True, True]),
        ("((..))", [True, True, False, False, True, True]),
        ("<<..>>", [True, True, False, False, True, True]),
        ("{{..}}", [True, True, False, False, True, True]),
        ("[[..]]", [True, True, False, False, True, True]),
        (".-:_,", [False] * 5),
        ("", []),
    ],
)
def test_paired_from_structure_string(structure, expected):
    assert labels.paired_from_structure_string(structure) == expected


def test_pseudoknot_brackets_count_as_paired():
    """SPEC/labels docstring: any bracket flavour is 'paired'."""
    mixed = "((<<[[{{..}}]]>>))"
    assert all(labels.paired_from_structure_string(mixed[:8]))
    assert labels.paired_from_structure_string(mixed) == [
        character not in ".-:_," for character in mixed
    ]


# ---------------------------------------------------------------------------
# paired_labels_from_table
# ---------------------------------------------------------------------------


def test_labels_from_table_on_simulated_data(manifest):
    table = io.read_shape_dot_pair(SIM_SHAPE, SIM_DOT)
    derived = labels.paired_labels_from_table(table)
    assert derived.name == "paired"
    assert len(derived) == manifest["total_nucleotides"]
    assert int(derived.sum()) == manifest["total_paired"]
    assert set(derived.unique()) <= {0, 1}


def test_labels_from_table_match_the_raw_dot_bracket():
    table = io.read_shape_dot_pair(SIM_SHAPE, SIM_DOT)
    structures = helpers.read_dot_raw(SIM_DOT)
    expected: list[int] = []
    for name in dict.fromkeys(table["rna_id"]):
        expected.extend(helpers.paired_flags(structures[name][1]))
    assert list(table.pipe(labels.paired_labels_from_table)) == expected


def test_labels_from_table_cover_the_pseudoknot_rnas(manifest):
    """``sim_E`` uses ``<>`` and ``sim_F`` uses ``{}``; neither may read as unpaired."""
    table = io.read_shape_dot_pair(SIM_SHAPE, SIM_DOT)
    derived = labels.paired_labels_from_table(table)
    for name in ("sim_E", "sim_F"):
        mask = (table["rna_id"] == name).to_numpy()
        assert int(derived[mask].sum()) == manifest["rnas"][name]["paired"]
        assert int(derived[mask].sum()) > 0


def test_labels_from_table_requires_a_structure_column():
    table = pd.DataFrame(
        {"rna_id": ["r"], "position": [1], "nucleotide": ["A"], "reactivity": [0.5]}
    )
    with pytest.raises(ParseError, match="no 'structure' column"):
        labels.paired_labels_from_table(table)


def test_labels_from_table_preserves_the_index():
    table = pd.DataFrame({"structure": list("((..))")}, index=[10, 11, 12, 13, 14, 15])
    derived = labels.paired_labels_from_table(table)
    assert list(derived.index) == [10, 11, 12, 13, 14, 15]
    assert list(derived) == [1, 1, 0, 0, 1, 1]


# ---------------------------------------------------------------------------
# paired_labels_from_ct
# ---------------------------------------------------------------------------


def test_labels_from_ct_on_simulated_data(sim_profile, manifest):
    derived = labels.paired_labels_from_ct(sim_profile, str(SIM_CT))
    assert derived.name == "paired"
    assert len(derived) == len(sim_profile)
    assert int(derived.sum()) == manifest["rnas"]["sim_D"]["paired"]


def test_labels_from_ct_equal_column_five_of_the_raw_file(sim_profile):
    """Derived independently from the raw ``.ct``, not from ``read_ct``."""
    _, rows = helpers.read_ct_raw(SIM_CT)
    expected = [1 if row[2] != 0 else 0 for row in rows]
    derived = labels.paired_labels_from_ct(sim_profile, str(SIM_CT))
    assert list(derived) == expected


def test_labels_from_ct_index_matches_the_profile(sim_profile):
    shifted = sim_profile.copy()
    shifted.index = range(100, 100 + len(shifted))
    derived = labels.paired_labels_from_ct(shifted, str(SIM_CT))
    assert list(derived.index) == list(shifted.index)


def test_labels_from_ct_length_mismatch_raises(sim_profile):
    truncated = sim_profile.iloc[:50]
    with pytest.raises(ParseError, match="describes"):
        labels.paired_labels_from_ct(truncated, str(SIM_CT))


def test_labels_from_ct_sequence_mismatch_raises(sim_profile):
    """A different construct of the same length must be rejected, not aligned."""
    wrong = sim_profile.copy()
    wrong["nucleotide"] = [
        {"A": "C", "C": "A", "G": "U", "U": "G", "N": "N"}[base]
        for base in wrong["nucleotide"]
    ]
    with pytest.raises(ParseError, match="Sequence mismatch"):
        labels.paired_labels_from_ct(wrong, str(SIM_CT))


def test_labels_from_ct_unknown_rna_id_raises(sim_profile):
    with pytest.raises(ParseError, match="No rows in the table"):
        labels.paired_labels_from_ct(sim_profile, str(SIM_CT), rna_id="nope")


def test_labels_from_ct_selects_one_rna_from_a_multi_rna_table(sim_profile, manifest):
    """Known sharp edge: the result covers only the selected RNA.

    ``featurize`` requires labels as long as the whole table, so pairing a
    multi-RNA profile with a single-RNA ``.ct`` is a two-step job for the
    caller. Pinned here so the behaviour is deliberate rather than accidental
    (``AGENT_LOG.md``, Agent 1 "flagged, not fixed").
    """
    other = sim_profile.copy()
    other["rna_id"] = "other_rna"
    combined = pd.concat([sim_profile, other], ignore_index=True)
    derived = labels.paired_labels_from_ct(combined, str(SIM_CT), rna_id="sim_D")
    assert len(derived) == len(sim_profile)
    assert len(derived) < len(combined)
    assert int(derived.sum()) == manifest["rnas"]["sim_D"]["paired"]


def test_labels_from_ct_rejects_a_mismatched_ct_file(sim_profile):
    with pytest.raises(ParseError):
        labels.paired_labels_from_ct(
            sim_profile, str(MALFORMED_DIR / "length_mismatch.ct")
        )


def test_labels_from_ct_tolerates_masked_n_bases(sim_profile):
    """``N`` on either side is not comparable, so it must not trip the check."""
    masked = sim_profile.copy()
    masked.loc[masked.index[:5], "nucleotide"] = "N"
    derived = labels.paired_labels_from_ct(masked, str(SIM_CT))
    assert len(derived) == len(masked)


# ---------------------------------------------------------------------------
# label_summary
# ---------------------------------------------------------------------------


def test_label_summary_text():
    summary = labels.label_summary(pd.Series([1, 1, 1, 0]))
    assert "4 labeled nucleotides" in summary
    assert "3 paired (75.0%)" in summary
    assert "1 unpaired (25.0%)" in summary


def test_label_summary_on_empty():
    assert labels.label_summary(pd.Series([], dtype=int)) == "no labels"
