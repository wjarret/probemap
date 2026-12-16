"""Regenerate RNP-MaP protein-binding-site calls — Task B labels.

Why this script exists
----------------------
SPEC 7.2 assumed the RNP-MaP study's functional-hub calls could be read
straight out of a public source. They cannot. The calls are published
**nowhere**: not in GEO series GSE152483, not in the paper's supplementary
tables. The paper reports only site *totals* (3,766 for human XIST), and the
"repeat regions A–F" that SPEC names as the positive-label source are drawn as
rectangles in the figures with no nucleotide coordinates given anywhere.

So the labels have to be regenerated from the raw mutation counts. This script
implements the calling rule described in the paper's Methods. It is an
independent reimplementation, not a copy: the reference tool
(github.com/chaseaw/RNPMaPper) carries an MIT header but ships no LICENSE
file, and it does not run on pandas >= 2.0 (it uses ``DataFrame.append`` and
``.any(1)``, both removed).

Validation: on ``Hs-XIST-RNPMaP-shapemapper-output.txt`` this reproduces
**3,741** sites against the paper's **3,766** — within 0.7%.

Reference
---------
Weidmann, Mustoe, Jariwala, Calabrese, Weeks. "Analysis of RNA-protein
networks with RNP-MaP defines functional hubs on RNA."
*Nat Biotechnol* 39, 347-356 (2021). doi:10.1038/s41587-020-0709-7
Data: GEO GSE152483.

Getting the data
----------------
The archive is not committed (NCBI applies no explicit licence to GEO
submissions, so redistribution terms are unclear). Fetch it yourself::

    curl -O https://ftp.ncbi.nlm.nih.gov/geo/series/GSE152nnn/GSE152483/suppl/GSE152483_processed_data_files.tar.gz
    tar xzf GSE152483_processed_data_files.tar.gz

Usage
-----
::

    python scripts/rnpmap_call_sites.py Hs-XIST-RNPMaP-shapemapper-output.txt \
        --crosslinked SDAUV --control UV_Alone --out xist_labels.csv

The condition prefixes are NOT a fixed convention — they name the experiment,
and differ per file. Inspect the header before choosing:

===================  ==================================  =====================
File                 crosslinked                         control
===================  ==================================  =====================
XIST / Xist          ``SDAUV``                           ``UV_Alone``
U1, RNase P, RMRP    ``Modified``                        ``Untreated``
XIST-E in vitro      ``100nMPTBP1`` etc.                 ``NoProtein``
===================  ==================================  =====================

A WARNING about mouse Xist
--------------------------
The mouse RNP-MaP and SHAPE-MaP files are both 17,917 rows but hold
**different sequences** — they agree to position 551 then diverge, with
12,519 of 17,917 positions disagreeing. Equal row counts make this invisible
to a length check. Always assert that the ``nucleotide`` columns agree after
joining, never trust row counts. Human XIST joins cleanly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

#: Paper Methods thresholds. Changing these changes the label definition.
MIN_DEPTH = 10_000          # effective depth required in both conditions
MAX_BACKGROUND_RATE = 0.06  # control mutation rate ceiling
MIN_MUTATIONS_ABOVE_BG = 50
Z_CRITICAL = 2.575          # 99% two-sided, for the Z-factor

#: Per-nucleotide SD multipliers for the relative-difference threshold.
#: These differ by base because crosslinking chemistry does.
SD_FACTORS = {"A": 0.29, "C": 0.93, "G": 0.78, "U": 0.59}


def call_sites(
    frame: pd.DataFrame,
    crosslinked: str,
    control: str,
    min_depth: int = MIN_DEPTH,
    max_background: float = MAX_BACKGROUND_RATE,
) -> pd.DataFrame:
    """Return the per-nucleotide table with an added 0/1 ``RNPsite`` column."""
    needed = [
        "Sequence",
        f"{crosslinked}_mutations", f"{crosslinked}_effective_depth",
        f"{control}_mutations", f"{control}_effective_depth",
    ]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        conditions = sorted(
            {c.rsplit("_", 1)[0] for c in frame.columns if c.endswith("_mutations")}
        )
        raise SystemExit(
            f"error: missing column(s) {missing}.\n"
            f"Condition prefixes present in this file: {conditions}\n"
            "Pass the right --crosslinked / --control for THIS file; the "
            "prefixes name the experiment and are not a fixed convention."
        )

    data = frame[needed].rename(columns={
        f"{crosslinked}_mutations": "xl_mutations",
        f"{crosslinked}_effective_depth": "xl_depth",
        f"{control}_mutations": "ctrl_mutations",
        f"{control}_effective_depth": "ctrl_depth",
    }).copy()

    # A control count of zero makes the rate ratio infinite; the reference
    # implementation floors it at one mutation wherever the crosslinked
    # sample saw any.
    floored = (data["ctrl_mutations"] == 0) & (data["xl_mutations"] > 0)
    data.loc[floored, "ctrl_mutations"] = 1

    data["xl_rate"] = data["xl_mutations"] / data["xl_depth"]
    data["ctrl_rate"] = data["ctrl_mutations"] / data["ctrl_depth"]

    usable = data[
        (data["ctrl_depth"] >= min_depth)
        & (data["xl_depth"] >= min_depth)
        & (data["ctrl_rate"] < max_background)
    ]
    usable = usable[~usable.isin([np.nan, np.inf, -np.inf]).any(axis=1)]

    blocks = []
    for base, factor in SD_FACTORS.items():
        # Sequence is lower-cased at primer-masked positions.
        block = usable[usable["Sequence"].isin([base, base.lower()])].copy()
        if block.empty:
            continue
        xl_err = np.sqrt(block["xl_rate"]) / np.sqrt(block["xl_depth"])
        ctrl_err = np.sqrt(block["ctrl_rate"]) / np.sqrt(block["ctrl_depth"])
        separation = (block["xl_rate"] - block["ctrl_rate"]).abs()
        block["z_factor"] = (
            1 - (Z_CRITICAL * (xl_err + ctrl_err)) / separation
        ).replace([np.inf, -np.inf], -100)
        block["rel_diff"] = block["xl_rate"] / block["ctrl_rate"]
        block["mutations_above_bg"] = (
            block["xl_mutations"] - block["ctrl_rate"] * block["xl_depth"]
        )
        threshold = (
            block["rel_diff"].median() + factor * block["rel_diff"].std(ddof=0)
        )
        block["RNPsite"] = (
            (block["mutations_above_bg"] >= MIN_MUTATIONS_ABOVE_BG)
            & (block["z_factor"] > 0)
            & (block["rel_diff"] > threshold)
        ).astype(int)
        blocks.append(block)

    if not blocks:
        raise SystemExit("error: no nucleotides survived the depth/background filters.")
    return pd.concat(blocks).sort_index()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate RNP-MaP binding-site calls (Task B labels).",
        epilog="See the module docstring for condition prefixes per file.",
    )
    parser.add_argument("profile", type=Path, help="*-RNPMaP-*-shapemapper-output.txt")
    parser.add_argument("--crosslinked", required=True, help="e.g. SDAUV, Modified")
    parser.add_argument("--control", required=True, help="e.g. UV_Alone, Untreated")
    parser.add_argument("--out", type=Path, help="write the labelled table here")
    parser.add_argument("--min-depth", type=int, default=MIN_DEPTH)
    parser.add_argument("--max-background", type=float, default=MAX_BACKGROUND_RATE)
    args = parser.parse_args(argv)

    frame = pd.read_csv(args.profile, sep="\t", index_col=0)
    called = call_sites(
        frame, args.crosslinked, args.control,
        min_depth=args.min_depth, max_background=args.max_background,
    )
    n_sites = int(called["RNPsite"].sum())
    print(
        f"{args.profile.name}: {len(frame)} nucleotides, "
        f"{len(called)} passed filters, {n_sites} RNP-MaP sites "
        f"({100 * called['RNPsite'].mean():.1f}% of filtered)",
        file=sys.stderr,
    )
    if args.out:
        called.to_csv(args.out)
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
