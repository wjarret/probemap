"""The ``diffreact`` module: differential reactivity score (SPEC 4.4).

Compares the profile being featurized against a **second condition** of the
same RNA (+/-protein, +/-ligand, in vivo/in vitro) and reports, per
nucleotide, how much its reactivity changed. Three columns:

================================  ==========================================
``diff_reactivity``               normalized reactivity difference at this nt
``diff_smoothed``                 sliding-window mean of ``diff_reactivity``
``diff_zscore``                   standard score of ``diff_smoothed``
================================  ==========================================

``diff_smoothed`` and ``diff_zscore`` are the two quantities SPEC 4.4 asks
for; ``diff_reactivity`` is the un-smoothed signal they are built from, kept
because a one-nucleotide change is exactly what the smoothing blurs.

Scope (SPEC 1, read it before extending this file)
--------------------------------------------------
This is the deltaSHAPE *statistic* and nothing else. There is deliberately no
significance call here -- no p-value, no hypothesis test, no Z-factor, no
hit-calling, no threshold. SPEC 1 says verbatim: "Do not build a general
differential-testing framework; build one feature column." A classifier
downstream decides what a given difference means; this module only measures
it.

Sign convention
---------------
``diff_* = profiles - second_condition``: positive means the nucleotide is
**more** reactive in the table being featurized than in the condition supplied
for comparison. The featurized table is the subject, the supplied table is the
reference. To flip the sign, swap which table you pass to ``featurize``.

Four correctness details
------------------------
* **Alignment is by** ``(rna_id, position)``, never by row order. A one-
  nucleotide offset between two conditions would corrupt every value in all
  three columns while still producing plausible-looking numbers, so the two
  tables are merged on their keys and then cross-checked: identical position
  sets per RNA, and -- the check that actually catches a shifted profile --
  agreeing sequences. This mirrors
  :func:`probemap.labels.paired_labels_from_ct`, which guards the same hazard
  between a profile and its ``.ct``.
* **Both conditions are normalized before differencing**, per RNA, through
  :func:`probemap.features.reactivity.normalize_profile`. Subtracting two
  profiles that were scaled differently measures the scaling, not the biology.
* **The window never crosses an** ``rna_id`` **boundary**, and it is measured
  on the nucleotide axis rather than on row adjacency: the window around
  position *p* covers positions *p-h .. p+h*, not "the h rows on either side".
  For the usual table -- one row per nucleotide of the RNA -- those are the
  same thing. They differ when a table omits interior positions, and there the
  position axis is the honest one: a window containing an unlisted nucleotide
  is incomplete, so it yields NaN instead of quietly averaging two nucleotides
  that are 7 nt apart. A sparse table (e.g. DMS rows at A/C only) therefore
  produces mostly-NaN difference columns -- which ``featurize`` counts and
  reports, rather than hiding.
* **NaN propagates.** A nucleotide missing from either condition has a
  genuinely unknown difference, and a window containing such a nucleotide has
  a genuinely unknown mean. Both come out NaN and are left for
  :func:`probemap.featurize.featurize` to fill and report; neither is quietly
  turned into 0, which here would read as "no change".

Errors raised: :class:`~probemap.errors.MissingInputError` when the second
condition is absent, empty, or does not cover an RNA in the profile (the
``ringcorr`` convention); :class:`~probemap.errors.ParseError` when it is
present but disagrees with the profile about schema, positions or sequence
(the ``paired_labels_from_ct`` convention). Both subclass ``ProbemapError``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..errors import MissingInputError, ParseError, ProbemapError
from ..io import normalize_base
from .base import FeatureContext, FeatureModule
from .reactivity import normalize_profile

#: Full width of the smoothing window in nucleotides (SPEC 4.4). Note this is
#: a *full* width, unlike ``seqcontext``'s ``window``, which is a half-width.
DEFAULT_WINDOW = 3

#: Columns the second-condition table must carry.
REQUIRED_COLUMNS = ("rna_id", "position", "reactivity")

#: Accepted values for the ``zscore_scope`` option.
ZSCORE_SCOPES = ("rna", "global")

_HOW_TO_SUPPLY = (
    "Load it like any other profile -- probemap.io.read_shapemapper_profile(path) "
    "or probemap.io.read_generic_table(path) -- and pass it as "
    "featurize(..., second_condition=<table>), or drop 'diffreact' from the "
    "module list. (On the command line this is --second-condition PATH; "
    "probemap.cli does not expose that flag yet, so use the Python API until "
    "it does.)"
)


class DiffReactModule(FeatureModule):
    """Per-nucleotide reactivity change between two experimental conditions.

    Options (via ``featurize(options={"diffreact": {...}})``):

    ``window``
        Full width of the smoothing window in nucleotides. Must be odd and
        >= 1 so it can be centered. Default 3.
    ``normalize``
        Normalize both conditions before differencing. Default ``True``.
    ``method``
        Normalization scheme, passed to ``normalize_profile``. Default
        ``"boxplot"``.
    ``zscore_scope``
        ``"rna"`` (default) standardizes within each RNA; ``"global"``
        standardizes over the whole table.
    """

    name = "diffreact"
    description = (
        "Smoothed reactivity difference between two conditions, and its Z-score"
    )

    # -- input validation --------------------------------------------------

    def check_inputs(self, table: pd.DataFrame, context: FeatureContext) -> None:
        if context.second_condition is None:
            raise MissingInputError(
                "The 'diffreact' feature module needs a second experimental "
                "condition to compare against, but none was supplied. "
                + _HOW_TO_SUPPLY
            )

        second = context.second_condition
        if second.empty:
            raise MissingInputError(
                "The second-condition table supplied to 'diffreact' is empty, so "
                "there is nothing to compare the profile against. Check that the "
                "file has rows below its header."
            )

        if "reactivity" not in table.columns:
            raise ParseError(
                "'diffreact' needs a 'reactivity' column in the profile table and "
                "there is none. Load the profile through probemap.io so it carries "
                "the standard schema."
            )

        missing = [c for c in REQUIRED_COLUMNS if c not in second.columns]
        if missing:
            raise ParseError(
                f"The second-condition table is missing required column(s) "
                f"{missing}. It must use the same standard schema as the profile "
                f"{list(REQUIRED_COLUMNS)}; load it through probemap.io. "
                f"Found: {list(second.columns)}"
            )

        _reject_duplicate_positions(table, "profile")
        _reject_duplicate_positions(second, "second-condition")

        profile_rnas = set(table["rna_id"].unique())
        second_rnas = set(second["rna_id"].unique())
        uncovered = sorted(profile_rnas - second_rnas)
        if uncovered:
            raise MissingInputError(
                "The second-condition table does not cover "
                f"{len(uncovered)} RNA(s) in the profile: {uncovered}. "
                f"Second-condition RNAs: {sorted(second_rnas)}. Every RNA being "
                "featurized needs both conditions, otherwise its difference is "
                "undefined. Load the comparison profile with a matching rna_id, "
                "e.g. read_shapemapper_profile(path, rna_id='<profile rna_id>'), "
                "or featurize those RNAs separately."
            )

    # -- feature construction ----------------------------------------------

    def build(self, table: pd.DataFrame, context: FeatureContext) -> pd.DataFrame:
        options = context.options_for(self.name)
        window = _validated_window(options.get("window", DEFAULT_WINDOW))
        method = options.get("method", "boxplot")
        normalize = bool(options.get("normalize", True))
        scope = str(options.get("zscore_scope", "rna"))
        if scope not in ZSCORE_SCOPES:
            raise ProbemapError(
                f"Unknown zscore_scope {scope!r} for 'diffreact'. "
                f"Available: {list(ZSCORE_SCOPES)}."
            )

        second = context.second_condition
        assert second is not None  # guaranteed by check_inputs
        aligned = _align_second_condition(table, second)

        primary_raw = table["reactivity"].astype(float)
        second_raw = aligned["reactivity_second"].astype(float)

        primary_factors: dict[str, float] = {}
        second_factors: dict[str, float] = {}
        if normalize:
            primary = pd.Series(np.nan, index=table.index, dtype=float)
            compared = pd.Series(np.nan, index=table.index, dtype=float)
            for rna_id, rows in table.groupby("rna_id", sort=False):
                values, factor = normalize_profile(
                    primary_raw.loc[rows.index], method=method
                )
                primary.loc[rows.index] = values
                primary_factors[str(rna_id)] = factor

                values, factor = normalize_profile(
                    second_raw.loc[rows.index], method=method
                )
                compared.loc[rows.index] = values
                second_factors[str(rna_id)] = factor
        else:
            primary = primary_raw
            compared = second_raw

        # NaN on either side stays NaN: an unmeasured nucleotide in one
        # condition makes the change genuinely unknown, not zero.
        delta = primary - compared

        smoothed = _smooth_within_rna(delta, table, window)
        keys = table["rna_id"] if scope == "rna" else None
        zscore, zstats = _standard_score(smoothed, keys)

        features = pd.DataFrame(
            {
                "diff_reactivity": delta,
                "diff_smoothed": smoothed,
                "diff_zscore": zscore,
            },
            index=table.index,
        )
        features.attrs["window"] = window
        features.attrs["normalize"] = normalize
        features.attrs["norm_method"] = method if normalize else None
        features.attrs["sign_convention"] = "profiles - second_condition"
        features.attrs["zscore_scope"] = scope
        features.attrs["zscore_stats"] = zstats
        features.attrs["norm_factors_profile"] = primary_factors
        features.attrs["norm_factors_second_condition"] = second_factors
        # False means the second condition carried no sequence, so the two
        # conditions were checked for position agreement but could not be
        # checked for sequence agreement -- the stronger of the two tests.
        features.attrs["sequence_checked"] = aligned.attrs.get(
            "sequence_checked", False
        )
        return features


# --------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------

def _validated_window(value: object) -> int:
    """Check the smoothing window: a full width in nt, odd so it can center."""
    try:
        window = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ProbemapError(
            f"diffreact window must be an integer number of nucleotides, got "
            f"{value!r}."
        ) from None
    if window < 1 or window % 2 == 0:
        raise ProbemapError(
            f"diffreact window must be an odd number of nucleotides >= 1, got "
            f"{window}. It is a FULL width centered on each nucleotide "
            f"(window=3 means i-1, i, i+1), which is not the same convention as "
            "seqcontext's window, a half-width. Use window=1 for no smoothing."
        )
    return window


# --------------------------------------------------------------------------
# Alignment: by (rna_id, position), never by row order
# --------------------------------------------------------------------------

def _reject_duplicate_positions(frame: pd.DataFrame, label: str) -> None:
    """A repeated (rna_id, position) makes the join ambiguous and row counts lie."""
    duplicated = frame.duplicated(subset=["rna_id", "position"])
    if duplicated.any():
        example = frame.loc[duplicated, ["rna_id", "position"]].iloc[0].to_dict()
        raise ParseError(
            f"The {label} table contains duplicate (rna_id, position) rows, first "
            f"at {example}. 'diffreact' aligns the two conditions on that key, so "
            "it must identify exactly one nucleotide."
        )


def _integer_positions(frame: pd.DataFrame, label: str) -> np.ndarray:
    """Positions as int64, refusing anything that is not a whole number."""
    values = np.asarray(frame["position"].to_numpy(), dtype=float)
    if not np.all(np.isfinite(values)) or not np.all(values == np.rint(values)):
        bad = frame["position"].to_numpy()[
            ~np.isfinite(values) | (values != np.rint(values))
        ]
        raise ParseError(
            f"The {label} table has non-integer position(s), e.g. {bad[:3].tolist()}. "
            "Positions are 1-based nucleotide indices."
        )
    return values.astype(np.int64)


def _align_second_condition(
    table: pd.DataFrame, second: pd.DataFrame
) -> pd.DataFrame:
    """Return the second condition's values on ``table``'s index.

    The result carries ``reactivity_second`` (and ``nucleotide_second``, when
    the second condition has a sequence) for the nucleotide on each row of
    ``table``, plus ``attrs["sequence_checked"]``.

    Joins on ``(rna_id, position)`` and then verifies the join was total and
    the two tables describe the same construct. Follows
    :func:`probemap.labels.paired_labels_from_ct`: disagreements are raised,
    never silently truncated or shifted, because a one-position offset between
    two conditions corrupts every difference while still looking plausible.
    """
    columns = ["rna_id", "position", "reactivity"]
    if "nucleotide" in second.columns:
        columns.append("nucleotide")

    left = table[["rna_id", "position"]].copy()
    left["position"] = _integer_positions(table, "profile")
    # Rename rather than lean on merge suffixes: pandas only suffixes columns
    # that collide, so a column the profile happens not to carry would come
    # back un-suffixed and quietly skip the checks below.
    right = second[columns].rename(
        columns={"reactivity": "reactivity_second", "nucleotide": "nucleotide_second"}
    )
    right["position"] = _integer_positions(second, "second-condition")

    merged = left.merge(
        right,
        on=["rna_id", "position"],
        how="left",
        indicator="_source",
    )
    merged.index = table.index

    # 1. Every profile nucleotide must have found a partner. Note we test the
    #    merge indicator, not the value: a NaN reactivity is a legitimate
    #    measurement outcome, a missing row is not.
    unmatched = merged["_source"] == "left_only"
    if unmatched.any():
        first = merged.loc[unmatched].iloc[0]
        raise ParseError(
            f"{int(unmatched.sum())} of {len(merged)} profile nucleotide(s) have no "
            f"matching row in the second condition, first at rna_id="
            f"{first['rna_id']!r} position={int(first['position'])}. The two "
            "conditions are aligned on (rna_id, position) and must cover the same "
            "nucleotides; a run of missing positions at one end usually means the "
            "two profiles are numbered with an offset."
        )

    # 2. ...and the second condition must not carry extra nucleotides for an RNA
    #    being featurized, which would mean a different construct. (Extra RNAs
    #    are fine and ignored; extra positions within a shared RNA are not.)
    profile_counts = table.groupby("rna_id", sort=False).size()
    second_counts = second.groupby("rna_id", sort=False).size()
    for rna_id, n_profile in profile_counts.items():
        n_second = int(second_counts.get(rna_id, 0))
        if n_second != int(n_profile):
            raise ParseError(
                f"RNA {rna_id!r} has {int(n_profile)} nucleotide(s) in the profile "
                f"but {n_second} in the second condition. They must correspond "
                "1:1; check that both conditions are from the same construct."
            )

    # 3. The check that actually catches a shifted profile: do the two
    #    conditions agree on the sequence? ShapeMapper2 lower-cases masked
    #    bases and may write T for U, so compare normalized bases, and let N
    #    match anything.
    checked = "nucleotide_second" in merged.columns and "nucleotide" in table.columns
    merged.attrs["sequence_checked"] = checked
    if checked:
        ours = table["nucleotide"].map(normalize_base)
        theirs = merged["nucleotide_second"].map(normalize_base)
        comparable = ours.ne("N") & theirs.ne("N")
        mismatches = comparable & ours.ne(theirs)
        if mismatches.any():
            first = merged.loc[mismatches].iloc[0]
            raise ParseError(
                "Sequence mismatch between the two conditions: at rna_id="
                f"{first['rna_id']!r} position={int(first['position'])} the profile "
                f"has {ours[mismatches].iloc[0]!r} but the second condition has "
                f"{theirs[mismatches].iloc[0]!r} "
                f"({int(mismatches.sum())} mismatches in total). The two tables are "
                "probably different constructs, or numbered with an offset."
            )

    return merged


# --------------------------------------------------------------------------
# Smoothing: on the nucleotide axis, within one RNA
# --------------------------------------------------------------------------

def _smooth_one_rna(
    positions: np.ndarray, values: np.ndarray, window: int
) -> np.ndarray:
    """Centered sliding-window mean for one RNA.

    ``positions`` must be sorted ascending and unique. The window around
    position ``p`` is ``p-h .. p+h`` clipped to the RNA, so nucleotides at the
    ends average over the shorter window that exists rather than going NaN.
    The result is NaN where the window holds a NaN value or a position the
    table does not list -- in both cases part of the window is unmeasured.
    """
    half = window // 2
    present = np.isfinite(values)
    filled = np.where(present, values, 0.0)

    # Prefix sums turn every window into two lookups.
    value_prefix = np.concatenate(([0.0], np.cumsum(filled)))
    missing_prefix = np.concatenate(([0], np.cumsum(~present)))

    low = np.searchsorted(positions, positions - half, side="left")
    high = np.searchsorted(positions, positions + half, side="right")

    n_rows = (high - low).astype(float)
    totals = value_prefix[high] - value_prefix[low]
    n_missing = missing_prefix[high] - missing_prefix[low]

    # How many nucleotides the window *should* contain, given the RNA's extent.
    expected = (
        np.minimum(positions + half, positions[-1])
        - np.maximum(positions - half, positions[0])
        + 1
    )

    usable = (n_missing == 0) & (n_rows == expected) & (n_rows > 0)
    out = np.full(positions.size, np.nan, dtype=float)
    np.divide(totals, n_rows, out=out, where=usable)
    return out


def _smooth_within_rna(
    delta: pd.Series, table: pd.DataFrame, window: int
) -> pd.Series:
    """Smooth ``delta`` per RNA. Windows never span two RNAs."""
    smoothed = pd.Series(np.nan, index=table.index, dtype=float)

    for _, rows in table.groupby("rna_id", sort=False):
        # Sort by position, not by row order: the window is defined on the
        # nucleotide axis, and nothing guarantees the caller sorted the table.
        positions = _integer_positions(rows, "profile")
        order = np.argsort(positions, kind="stable")
        ordered_index = rows.index.to_numpy()[order]

        values = delta.loc[ordered_index].to_numpy(dtype=float)
        smoothed.loc[ordered_index] = _smooth_one_rna(
            positions[order], values, window
        )

    return smoothed


# --------------------------------------------------------------------------
# Standard score
# --------------------------------------------------------------------------

def _standard_score(
    values: pd.Series, keys: pd.Series | None
) -> tuple[pd.Series, dict[str, dict[str, float]]]:
    """``(values - mean) / sd``, per group when ``keys`` is given.

    Standardizing per RNA by default follows ``reactivity``: pooling across
    RNAs would let one RNA with a large global shift rescale a quiet one.

    A zero or non-finite ``sd`` -- identical conditions, a single usable
    nucleotide, an all-NaN RNA -- yields 0.0 rather than inf or a divide-by-
    zero: with no spread, no nucleotide deviates from the mean. NaN inputs stay
    NaN, so ``featurize`` still counts them.
    """
    zscore = pd.Series(np.nan, index=values.index, dtype=float)
    stats: dict[str, dict[str, float]] = {}

    if keys is None:
        groups: list[tuple[str, pd.Index]] = [("__all__", values.index)]
    else:
        groups = [(str(key), index) for key, index in keys.groupby(keys).groups.items()]

    for label, index in groups:
        subset = values.loc[index]
        usable = subset.notna()
        mean = float(subset.mean()) if usable.any() else float("nan")
        sd = float(subset.std(ddof=1)) if int(usable.sum()) > 1 else float("nan")
        stats[label] = {
            "mean": mean,
            "std": sd,
            "n": float(int(usable.sum())),
        }

        if not usable.any():
            continue  # nothing measured here; leave the whole group NaN
        if not np.isfinite(sd) or sd == 0.0:
            zscore.loc[index] = np.where(usable, 0.0, np.nan)
            continue
        zscore.loc[index] = (subset - mean) / sd

    return zscore, stats
