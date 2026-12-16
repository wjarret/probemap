"""The ``reactivity`` module: normalized per-nucleotide reactivity (SPEC 4.1).

Default normalization is the boxplot / "2-8%" scheme from the SHAPE-MaP
pipeline (Smola et al. 2015, *Nat Protoc*, doi:10.1038/nprot.2015.103):
discard high outliers, then divide the profile by the mean of the most
reactive band that survives. :func:`boxplot_norm_factor` matches the
reference implementation in ShapeMapper2's ``normalize_profiles.py``, so a
profile that ShapeMapper2 already normalized comes back out with a factor of
~1.0. The method is swappable via ``method=``, but only ``"boxplot"`` ships
in this milestone, per SPEC.

Normalization is computed **per RNA**. A normalization factor pooled across
RNAs would let a highly reactive RNA rescale a quiet one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..errors import ProbemapError
from .base import FeatureContext, FeatureModule


def boxplot_norm_factor(values: np.ndarray) -> float:
    """Return the boxplot normalization factor for one RNA's reactivities.

    This follows the reference implementation shipped with ShapeMapper2
    (``internals/bin/normalize_profiles.py::find_boxplot_factor``, itself
    derived from Gregg Rice's boxplot script), which is the concrete form of
    the scheme SPEC 4.1 cites from Smola et al. 2015:

    1. Keep only finite reactivities and sort them.
    2. Compute two candidate outlier cutoffs -- ``1.5 * |Q1 - Q3|`` and the
       value sitting 10% down from the top (5% down, for profiles with fewer
       than 100 usable nucleotides).
    3. Take the **larger** of the two, so the cutoff that discards the fewest
       points wins, and drop everything at or above it.
    4. Average the top ``n // 10`` of what survives. ``n`` is the *original*
       usable count, not the count after trimming.

    Note that step 2's cutoff is ``1.5 * IQR``, not the familiar Tukey fence
    ``Q3 + 1.5 * IQR``; that is what the reference implementation uses and
    reproducing its factor requires matching it.

    Returns ``nan`` when the profile has no usable values, which the caller
    surfaces rather than silently dividing by zero.

    Deviations from the reference, both confined to degenerate inputs that it
    simply raises on: profiles with fewer than 20 usable nucleotides still get
    a factor here, and the final average divides by however many values were
    actually averaged rather than unconditionally by ``n // 10``.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    size = finite.size
    if size == 0:
        return float("nan")

    ascending = np.sort(finite)
    ten_pct = max(1, size // 10)
    five_pct = max(1, size // 20)

    q1, q3 = np.percentile(ascending, [25, 75])
    quartile_limit = 1.5 * abs(q3 - q1)
    rank_limit = ascending[size - 1 - min(ten_pct if size >= 100 else five_pct,
                                          size - 1)]

    limit = max(quartile_limit, rank_limit)
    kept = ascending[ascending < limit]
    if kept.size == 0:
        # Every value sits at or above the cutoff (e.g. a flat profile);
        # fall back to the untrimmed profile rather than averaging nothing.
        kept = ascending

    return float(kept[-ten_pct:].mean())


#: Registry of available normalization schemes. SPEC 4.1 leaves room for
#: ``"winsor_zscore"``; it is deliberately not implemented in this milestone.
NORMALIZATION_METHODS = {"boxplot": boxplot_norm_factor}


def normalize_profile(
    values: pd.Series,
    method: str = "boxplot",
) -> tuple[pd.Series, float]:
    """Normalize one RNA's reactivity profile. Returns ``(values, factor)``."""
    if method not in NORMALIZATION_METHODS:
        raise ProbemapError(
            f"Unknown normalization method {method!r}. "
            f"Available: {sorted(NORMALIZATION_METHODS)}. "
            "(SPEC 4.1 ships boxplot only for the MVP.)"
        )
    factor = NORMALIZATION_METHODS[method](values.to_numpy(dtype=float))
    if not np.isfinite(factor) or factor == 0:
        # Leave the profile untouched rather than producing inf/NaN everywhere;
        # the featurize() report tells the user this RNA was not normalizable.
        return values.astype(float), float("nan")
    return values.astype(float) / factor, factor


class ReactivityModule(FeatureModule):
    """Normalized reactivity, plus its standard error on the same scale.

    Both columns are divided by the same per-RNA normalization factor, so
    ``reactivity_std_err`` is the error on ``reactivity_norm`` rather than on
    the raw reactivity it was read from.
    """

    name = "reactivity"
    description = "Normalized per-nucleotide reactivity (boxplot / 2-8% scheme)"

    def build(self, table: pd.DataFrame, context: FeatureContext) -> pd.DataFrame:
        options = context.options_for(self.name)
        method = options.get("method", "boxplot")
        include_std_err = options.get("include_std_err", True)

        normalized = pd.Series(np.nan, index=table.index, dtype=float)
        scaled_std_err = pd.Series(np.nan, index=table.index, dtype=float)
        factors: dict[str, float] = {}
        has_std_err = include_std_err and "std_err" in table.columns

        for rna_id, rows in table.groupby("rna_id", sort=False):
            values, factor = normalize_profile(rows["reactivity"], method=method)
            normalized.loc[rows.index] = values
            factors[str(rna_id)] = factor
            if has_std_err:
                raw_std_err = rows["std_err"].astype(float)
                # A standard error scales with the quantity it describes. Since
                # reactivity is divided by `factor`, its error must be too --
                # otherwise this column describes the RAW reactivity while
                # sitting next to the NORMALIZED one, and the two are not
                # comparable across RNAs with different factors. ShapeMapper2
                # applies the same rule: Norm_stderr = Std_err / factor.
                usable = np.isfinite(factor) and factor != 0
                scaled_std_err.loc[rows.index] = (
                    raw_std_err / factor if usable else raw_std_err
                )

        features = pd.DataFrame(
            {"reactivity_norm": normalized},
            index=table.index,
        )
        if has_std_err:
            features["reactivity_std_err"] = scaled_std_err

        features.attrs["norm_factors"] = factors
        features.attrs["norm_method"] = method
        return features
