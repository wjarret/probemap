"""The ``seqcontext`` module: one-hot local sequence context (SPEC 4.2).

Default window is +/-3 nt, giving 7 offsets x 4 bases = 28 columns. The
window size is configurable.

Two details that matter for correctness:

* The window never crosses an RNA boundary. Offsets are taken within each
  ``rna_id`` group, so position 1 of one RNA does not borrow context from the
  last nucleotide of the previous one.
* Positions whose window runs off the end of the RNA get an all-zero block for
  that offset. That is a genuine "no nucleotide here" encoding, not a missing
  value, so it is written as zero at construction time and is **not** counted
  in the NA report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..errors import ProbemapError
from .base import FeatureContext, FeatureModule

#: Bases encoded as one-hot columns. ``N`` and anything unrecognized encode as
#: an all-zero block, matching the off-the-end convention.
BASES = ("A", "C", "G", "U")


class SeqContextModule(FeatureModule):
    """One-hot nucleotide identity in a window around each position."""

    name = "seqcontext"
    description = "One-hot sequence context in a window around each nucleotide"

    def build(self, table: pd.DataFrame, context: FeatureContext) -> pd.DataFrame:
        options = context.options_for(self.name)
        window = int(options.get("window", 3))
        if window < 0:
            raise ProbemapError(
                f"seqcontext window must be >= 0, got {window}. "
                "window=0 encodes the nucleotide itself only."
            )

        offsets = range(-window, window + 1)
        columns = {
            f"seq_{offset:+d}_{base}": np.zeros(len(table), dtype=np.int8)
            for offset in offsets
            for base in BASES
        }

        # Row numbers let us write into the flat column arrays while still
        # respecting per-RNA boundaries.
        row_number = np.arange(len(table))
        nucleotides = table["nucleotide"].to_numpy()

        for _, rows in table.groupby("rna_id", sort=False):
            positions = row_number[table.index.get_indexer(rows.index)]
            size = len(positions)
            for offset in offsets:
                # Source index within this RNA for each target position.
                source = np.arange(size) + offset
                in_range = (source >= 0) & (source < size)
                target_rows = positions[in_range]
                source_rows = positions[source[in_range]]
                neighbor_bases = nucleotides[source_rows]
                for base in BASES:
                    hits = neighbor_bases == base
                    if hits.any():
                        columns[f"seq_{offset:+d}_{base}"][target_rows[hits]] = 1

        features = pd.DataFrame(columns, index=table.index)
        features.attrs["window"] = window
        return features
