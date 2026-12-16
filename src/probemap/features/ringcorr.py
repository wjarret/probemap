"""The ``ringcorr`` module: RING-MaP correlation summaries (SPEC 4.3).

RingMapper reports *pairs* of correlated nucleotides. This module collapses
that pairwise table into three per-nucleotide summary statistics:

================================  ==========================================
``ring_degree``                   number of significant partners
``ring_max_z``                    strongest partner correlation (max Zij)
``ring_mean_partner_distance``    mean ``|i - j|`` over partners
================================  ==========================================

A correlation between ``i`` and ``j`` contributes to **both** nucleotides.

Note on missing values: a nucleotide with no partners gets ``degree = 0``,
which is a true measurement, but ``max_z`` and ``mean_partner_distance`` are
genuinely undefined for it. Those stay NaN here and are filled downstream --
see the caveat in the featurize report, since a filled distance of 0 is not a
physically meaningful distance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..errors import MissingInputError
from .base import FeatureContext, FeatureModule


class RingCorrModule(FeatureModule):
    """Per-nucleotide summaries of RING-MaP pairwise correlations."""

    name = "ringcorr"
    description = "RING-MaP correlation degree, strength and partner distance"

    def check_inputs(self, table: pd.DataFrame, context: FeatureContext) -> None:
        if context.rings is None:
            raise MissingInputError(
                "The 'ringcorr' feature module needs RING-MaP correlation data, but "
                "none was supplied. Pass a correlation table loaded with "
                "probemap.io.read_ringmapper_corrs(path) as featurize(..., rings=...), "
                "or drop 'ringcorr' from the module list. "
                "(On the command line: --rings PATH.)"
            )
        if context.rings.empty:
            raise MissingInputError(
                "The RING-MaP correlation table supplied to 'ringcorr' is empty, so "
                "no correlation features can be computed. Check that the .corrs file "
                "has rows below its header."
            )

        profile_rnas = set(table["rna_id"].unique())
        ring_rnas = set(context.rings["rna_id"].unique())
        if not (profile_rnas & ring_rnas):
            raise MissingInputError(
                "The RING-MaP correlation table does not cover any RNA in the "
                f"profile. Profile RNAs: {sorted(profile_rnas)}. "
                f"Correlation-table RNAs: {sorted(ring_rnas)}. "
                "Load the .corrs file with a matching rna_id, e.g. "
                "read_ringmapper_corrs(path, rna_id='<profile rna_id>')."
            )

    def build(self, table: pd.DataFrame, context: FeatureContext) -> pd.DataFrame:
        options = context.options_for(self.name)
        z_threshold = options.get("z_threshold")
        positive_only = bool(options.get("positive_only", False))

        rings = context.rings
        assert rings is not None  # guaranteed by check_inputs

        if z_threshold is not None:
            rings = rings[rings["zij"] >= float(z_threshold)]
        if positive_only and "sign" in rings.columns:
            rings = rings[rings["sign"] > 0]

        degree = pd.Series(0.0, index=table.index, dtype=float)
        max_z = pd.Series(np.nan, index=table.index, dtype=float)
        mean_distance = pd.Series(np.nan, index=table.index, dtype=float)

        for rna_id, rows in table.groupby("rna_id", sort=False):
            rna_rings = rings[rings["rna_id"] == rna_id]
            if rna_rings.empty:
                # Covered RNAs with zero surviving correlations: degree is a
                # true 0, the other two stay undefined.
                degree.loc[rows.index] = 0.0
                continue

            # Each pair contributes once to i and once to j.
            partners = pd.DataFrame(
                {
                    "position": pd.concat(
                        [rna_rings["i"], rna_rings["j"]], ignore_index=True
                    ),
                    "zij": pd.concat(
                        [rna_rings["zij"], rna_rings["zij"]], ignore_index=True
                    ),
                    "distance": pd.concat(
                        [
                            (rna_rings["j"] - rna_rings["i"]).abs(),
                            (rna_rings["j"] - rna_rings["i"]).abs(),
                        ],
                        ignore_index=True,
                    ),
                }
            )

            grouped = partners.groupby("position")
            summary = pd.DataFrame(
                {
                    "degree": grouped.size(),
                    "max_z": grouped["zij"].max(),
                    "mean_distance": grouped["distance"].mean(),
                }
            )

            aligned = rows[["position"]].merge(
                summary, left_on="position", right_index=True, how="left"
            )
            aligned.index = rows.index

            degree.loc[rows.index] = aligned["degree"].fillna(0.0)
            max_z.loc[rows.index] = aligned["max_z"]
            mean_distance.loc[rows.index] = aligned["mean_distance"]

        features = pd.DataFrame(
            {
                "ring_degree": degree,
                "ring_max_z": max_z,
                "ring_mean_partner_distance": mean_distance,
            },
            index=table.index,
        )
        features.attrs["z_threshold"] = z_threshold
        features.attrs["positive_only"] = positive_only
        return features
