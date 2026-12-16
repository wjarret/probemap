"""Task A labels: is each nucleotide base-paired in the reference structure?

SPEC 3 Task A is a binary per-nucleotide label. Two reference-structure
formats are supported, because the two example datasets use one each:

* ``.ct`` connectivity tables (RNase P from RNAvigate)
* dot-bracket strings (the 22-RNA patteRNA set)

Only the paired/unpaired distinction matters here, so pseudoknot brackets
(``<>``, ``{}``, ``[]``) count as paired exactly like ``()`` does -- there is
no need to match partners to produce this label.
"""

from __future__ import annotations

import pandas as pd

from . import io
from .errors import ParseError

#: Every character that denotes an unpaired nucleotide in dot-bracket notation.
UNPAIRED_CHARACTERS = frozenset(".-:_,")


def paired_from_structure_string(structure: str) -> list[bool]:
    """Map a dot-bracket string to one boolean per position.

    Any bracket character -- round, angle, curly or square -- counts as paired.
    """
    return [char not in UNPAIRED_CHARACTERS for char in structure]


def paired_labels_from_table(table: pd.DataFrame) -> pd.Series:
    """Build Task A labels from a standard table that carries ``structure``.

    :func:`probemap.io.read_shape_dot_pair` produces such a table.
    """
    if "structure" not in table.columns:
        raise ParseError(
            "This table has no 'structure' column, so Task A labels cannot be "
            "derived from it. Load it with read_shape_dot_pair(), or supply a "
            "separate .ct file."
        )
    labels = table["structure"].map(lambda c: c not in UNPAIRED_CHARACTERS)
    return labels.astype(int).rename("paired")


def paired_labels_from_ct(
    table: pd.DataFrame,
    ct_path: str,
    rna_id: str | None = None,
) -> pd.Series:
    """Build Task A labels for ``table`` by aligning it to a ``.ct`` file.

    The ``.ct`` is matched to the table on ``position``. A length or sequence
    disagreement is raised rather than silently truncated, since a one-position
    offset between a profile and its reference structure would corrupt every
    label downstream.

    Parameters
    ----------
    table:
        A standard per-nucleotide table. When it holds more than one RNA,
        ``rna_id`` selects which one the ``.ct`` describes.
    ct_path:
        Path to the connectivity table.
    rna_id:
        Which RNA in ``table`` the structure belongs to.

    Returns
    -------
    pandas.Series
        ``1`` for paired, ``0`` for unpaired, indexed like ``table``.
    """
    structure = io.read_ct(ct_path)

    subset = table if rna_id is None else table[table["rna_id"] == rna_id]
    if subset.empty:
        raise ParseError(
            f"No rows in the table have rna_id={rna_id!r}. "
            f"Present: {sorted(table['rna_id'].unique())}"
        )
    if len(subset) != len(structure):
        raise ParseError(
            f"{ct_path} describes {len(structure)} nucleotides but the profile has "
            f"{len(subset)} rows. They must correspond 1:1; check that the .ct and "
            "the profile are from the same construct."
        )

    merged = subset.merge(
        structure[["position", "nucleotide", "is_paired"]],
        on="position",
        how="left",
        suffixes=("", "_ct"),
    )
    if merged["is_paired"].isna().any():
        missing = int(merged["is_paired"].isna().sum())
        raise ParseError(
            f"{missing} profile position(s) have no matching row in {ct_path}."
        )

    # Sequence agreement is the real check that the two files describe the same
    # construct; ShapeMapper2 lower-cases masked bases, so compare normalized.
    comparable = merged["nucleotide"].ne("N") & merged["nucleotide_ct"].ne("N")
    mismatches = comparable & merged["nucleotide"].ne(merged["nucleotide_ct"])
    if mismatches.any():
        first = merged.loc[mismatches].iloc[0]
        raise ParseError(
            f"Sequence mismatch between the profile and {ct_path}: at position "
            f"{int(first['position'])} the profile has {first['nucleotide']!r} but the "
            f".ct has {first['nucleotide_ct']!r} ({int(mismatches.sum())} mismatches "
            "in total). The two files are probably different constructs."
        )

    labels = merged["is_paired"].astype(int).rename("paired")
    labels.index = subset.index
    return labels


def label_summary(labels: pd.Series) -> str:
    """One readable line describing class balance, for logs and reports."""
    total = len(labels)
    positive = int(labels.sum())
    if total == 0:
        return "no labels"
    share = 100.0 * positive / total
    return (
        f"{total} labeled nucleotides: {positive} paired ({share:.1f}%), "
        f"{total - positive} unpaired ({100 - share:.1f}%)"
    )
