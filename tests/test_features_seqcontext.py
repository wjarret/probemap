"""Unit tests for the ``seqcontext`` feature module (SPEC 4.2).

The cross-RNA bleed regression (``AGENT_LOG.md``, Agent 1) is pinned in
``test_regressions.py`` against the real 22-RNA set; this module covers the
module's contract, its window option, and a constructed bleed probe where the
two RNAs use disjoint alphabets so a leak is unmistakable.
"""

from __future__ import annotations

import helpers
import numpy as np
import pandas as pd
import pytest

from probemap.errors import ProbemapError
from probemap.features import FeatureContext
from probemap.features.seqcontext import BASES, SeqContextModule


def build(table, **options) -> pd.DataFrame:
    return SeqContextModule()(table, FeatureContext(options={"seqcontext": options}))


def make_table(blocks: dict[str, str]) -> pd.DataFrame:
    rows = []
    for name, sequence in blocks.items():
        for index, base in enumerate(sequence, start=1):
            rows.append((name, index, base))
    return pd.DataFrame(rows, columns=["rna_id", "position", "nucleotide"])


# ---------------------------------------------------------------------------
# Shape and naming
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("window,expected", [(0, 4), (1, 12), (3, 28), (5, 44)])
def test_column_count_follows_the_window(sim_profile, window, expected):
    features = build(sim_profile, window=window)
    assert features.shape == (len(sim_profile), expected)


def test_default_window_is_three(sim_profile):
    """SPEC 4.2: default +/-3 nt, 7 offsets x 4 bases = 28 columns."""
    features = build(sim_profile)
    assert features.shape[1] == 28
    assert features.attrs["window"] == 3


def test_column_names(sim_profile):
    features = build(sim_profile, window=1)
    assert list(features.columns) == [
        f"seq_{offset:+d}_{base}" for offset in (-1, 0, 1) for base in BASES
    ]


def test_values_are_binary(sim_profile):
    features = build(sim_profile)
    assert set(np.unique(features.to_numpy())) <= {0, 1}
    assert (features.dtypes == np.int8).all()


def test_index_is_preserved(sim_profile):
    shifted = sim_profile.copy()
    shifted.index = range(500, 500 + len(shifted))
    features = build(shifted)
    assert features.index.equals(shifted.index)


def test_no_missing_values_are_produced(sim_table):
    """Off-the-end is encoded as all-zero, which is data, not a missing value."""
    features = build(sim_table)
    assert not features.isna().any().any()


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------


def test_offset_zero_is_the_nucleotide_itself(sim_table):
    features = build(sim_table)
    for base in BASES:
        expected = (sim_table["nucleotide"] == base).astype(int)
        assert list(features[f"seq_+0_{base}"]) == list(expected)


@pytest.mark.parametrize("window", [1, 3, 5])
def test_matches_a_brute_force_recomputation(sim_table, window):
    """Every column re-derived the slow, obvious way, per RNA block."""
    features = build(sim_table, window=window)
    expected = helpers.brute_force_seqcontext(
        list(sim_table["rna_id"]), list(sim_table["nucleotide"]), window=window
    )
    assert set(features.columns) == set(expected)
    mismatched = [
        name for name, values in expected.items()
        if list(features[name]) != values
    ]
    assert mismatched == []


def test_window_does_not_cross_rna_boundaries():
    """Constructed probe: two RNAs with disjoint alphabets.

    If the window leaked across the boundary, the poly-A RNA's last rows would
    show ``seq_+k_G`` and the poly-G RNA's first rows would show ``seq_-k_A``.
    """
    table = make_table({"polyA": "A" * 10, "polyG": "G" * 10})
    features = build(table, window=3)

    poly_a = features[table["rna_id"].to_numpy() == "polyA"]
    poly_g = features[table["rna_id"].to_numpy() == "polyG"]

    assert poly_a.filter(like="_G").to_numpy().sum() == 0, "polyA picked up a G"
    assert poly_g.filter(like="_A").to_numpy().sum() == 0, "polyG picked up an A"

    for offset in (1, 2, 3):
        assert poly_a[f"seq_+{offset}_A"].iloc[-1] == 0
        assert poly_g[f"seq_-{offset}_G"].iloc[0] == 0


def test_off_the_end_blocks_are_all_zero():
    table = make_table({"r": "ACGUACGU"})
    features = build(table, window=3)
    first, last = features.index[0], features.index[-1]
    for offset in (1, 2, 3):
        assert sum(features.loc[first, f"seq_-{offset}_{b}"] for b in BASES) == 0
        assert sum(features.loc[last, f"seq_+{offset}_{b}"] for b in BASES) == 0


def test_interior_offsets_are_exactly_one_hot():
    table = make_table({"r": "ACGUACGU"})
    features = build(table, window=1)
    interior = features.iloc[1:-1]
    for offset in (-1, 0, 1):
        block = interior[[f"seq_{offset:+d}_{b}" for b in BASES]]
        assert list(block.sum(axis=1)) == [1] * len(interior)


def test_unknown_base_is_an_all_zero_block():
    table = make_table({"r": "AANAA"})
    features = build(table, window=1)
    assert features.loc[2, [f"seq_+0_{b}" for b in BASES]].sum() == 0
    # ...and its neighbours see nothing at the offset pointing at it.
    assert features.loc[1, [f"seq_+1_{b}" for b in BASES]].sum() == 0
    assert features.loc[3, [f"seq_-1_{b}" for b in BASES]].sum() == 0


def test_window_zero_is_just_the_nucleotide():
    table = make_table({"r": "ACGU"})
    features = build(table, window=0)
    assert list(features.columns) == [f"seq_+0_{base}" for base in BASES]
    assert features.to_numpy().tolist() == [
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]
    ]


def test_window_larger_than_the_rna():
    table = make_table({"r": "AC"})
    features = build(table, window=4)
    assert features.shape == (2, 36)
    assert features[["seq_+0_A", "seq_+1_C"]].iloc[0].tolist() == [1, 1]
    assert features.filter(like="seq_+2_").to_numpy().sum() == 0


def test_negative_window_raises():
    table = make_table({"r": "ACGU"})
    with pytest.raises(ProbemapError, match="window must be >= 0"):
        build(table, window=-1)


def test_single_row_rna():
    table = make_table({"r": "A"})
    features = build(table, window=2)
    assert features.to_numpy().sum() == 1
    assert features["seq_+0_A"].iloc[0] == 1


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known open issue (AGENT_LOG.md 'seqcontext windows by row adjacency, "
        "not by position'): the module steps by row, so a table with gaps in "
        "`position` borrows context across the gap. Harmless for the readers "
        "in probemap.io, which emit contiguous positions, but a trap for a "
        "user-supplied generic table. Remove this xfail when it is fixed."
    ),
)
def test_window_respects_gaps_in_position():
    table = pd.DataFrame(
        {
            "rna_id": ["r"] * 4,
            "position": [1, 2, 50, 51],
            "nucleotide": list("AAGG"),
        }
    )
    features = build(table, window=1)
    # Position 2 and position 50 are 48 nt apart; neither is the other's
    # neighbour, so neither should appear in the other's +/-1 block.
    assert features.loc[1, "seq_+1_G"] == 0
    assert features.loc[2, "seq_-1_A"] == 0


def test_module_identity():
    module = SeqContextModule()
    assert module.name == "seqcontext"
    assert module.description
