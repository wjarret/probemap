"""Task B (protein-binding site vs. non-site) end to end on real RNP-MaP data.

What this script is
-------------------
The first end-to-end run of SPEC 3's **Task B** on real data: fetch GEO
GSE152483, regenerate the RNP-MaP binding-site labels, build features with
``featurize``, ``train`` a model, and ``evaluate`` it under grouped
cross-validation against the SPEC 6.4 reactivity-threshold baseline.

Read it as a **demonstration that the API generalizes to Task B**, not as a
validated biological result. SPEC's own timeline-fallback anticipates exactly
that, and the "Verdict" block printed at the end says so in the output too.

====================================================================
THE CIRCULARITY HAZARD -- the single most important thing in this file
====================================================================
The Task B labels do not exist in any public file. They are *regenerated*
(see ``scripts/rnpmap_call_sites.py``) by comparing two columns of one
RNP-MaP table: the crosslinked condition against its no-crosslinker control.
For human XIST those columns are ``SDAUV_*`` and ``UV_Alone_*``::

    RNPsite(i) = f( SDAUV_mutations, SDAUV_effective_depth,
                    UV_Alone_mutations, UV_Alone_effective_depth,
                    Sequence )

Therefore **any feature computed from those same columns is a near-tautology.**
In particular, running ``diffreact`` with ``SDAUV`` as one condition and
``UV_Alone`` as the other reconstructs the label's own test statistic and
scores near-perfectly while predicting nothing. That is the most likely way
this task goes wrong, so this script does three things about it:

1. It takes **every feature from a different experiment** -- the in-cell /
   cell-free SHAPE-MaP pair -- which shares no column with the label rule.
2. It refuses to let the ``SDAUV``/``UV_Alone`` columns reach ``featurize``
   on the reported runs (see ``LABEL_ONLY_PREFIXES`` and ``_assert_not_circular``).
3. It runs the circular version once, on purpose, clearly labelled as a
   **leakage positive control** (``--leak-control``), so the reader can see
   what circularity looks like on this data and calibrate the sanity check
   below against it. That number is NOT a result.

SANITY CHECK: if a reported AUROC comes out above ~0.95, treat it as evidence
of leakage rather than success. Task A on this package tops out near 0.85 with
a well-separated signal. The script flags any run that crosses the line.

======================================
Features vs. labels: who reads what
======================================
================  ====================================================  =============
Role              File                                                  Columns used
================  ====================================================  =============
**LABELS**        ``*-RNPMaP-*-shapemapper-output.txt``                 ``SDAUV_mutations``, ``SDAUV_effective_depth``,
                  (RNP-MaP, SDA crosslinker +/- UV)                     ``UV_Alone_mutations``, ``UV_Alone_effective_depth``, ``Sequence``
**FEATURES**      ``*-InCell-SHAPE-MaP*``                               ``Reactivity_profile``, ``Std_err``, ``Sequence``
                  (1M7 SHAPE acylation, in cells)
**FEATURES**      ``*-CellFree-SHAPE-MaP*``                             ``Reactivity_profile``, ``Std_err``
                  (1M7 SHAPE acylation, deproteinized)
================  ====================================================  =============

Why that is not circular: the two feature files are a **different chemical
probe** (1M7 SHAPE acylation of the 2'-OH) in a **different experiment** from
the label files (SDA, an amine-selective psoralen-free photo-crosslinker).
Neither feature file contains a ``SDAUV`` or ``UV_Alone`` column; neither label
file contributes a number to the design matrix. The only thing they share is
the coordinate system -- the nucleotide index of the same transcript -- which
is what makes the join possible and is not information about the label.

The relationship that remains is *biological*, and that is the hypothesis
under test: protein occupancy is one cause of in-cell/cell-free structural
change, so a SHAPE difference may predict a crosslinking site. It may also
not. ``evaluate()`` is what decides.

One residual dependence, stated plainly
---------------------------------------
``seqcontext`` is pure sequence and can never be circular in the column sense,
but the RNP-MaP calling rule applies a **different threshold per nucleobase**
(SD factors 0.29 A, 0.93 C, 0.78 G, 0.59 U). That makes the positive rate
depend on base identity by construction -- on human XIST it runs A 26.7%,
U 23.7%, G 16.0%, C 11.2%. A model given one-hot sequence can read some of
that off directly. So this script reports a **seqcontext-only** run as the
sequence floor, and any gain over it is what the chemistry features bought.

=========================================================
THE CV DESIGN PROBLEM, and what this script does about it
=========================================================
SPEC 6.3 requires cross-validation grouped by ``rna_id``, and ``evaluate()``
refuses an ungrouped splitter. Grouping needs at least two RNAs with both
labels and features. The obvious reading of the archive says there is only
one (human XIST), which would force a choice between dropping ``diffreact``
and abandoning the SPEC grouping.

There are in fact **three**. Besides human XIST, the archive carries
in-cell/cell-free SHAPE-MaP pairs for **mouse RNase P** and **mouse Rmrp**,
each with a matching RNP-MaP table::

    HsXIST    Hs-XIST-{InCell,CellFree}-SHAPE-MaP-Rep1.txt   + Hs-XIST-RNPMaP-...
    MmRNaseP  Mm-RNaseP-{InCell,CellFree}-SHAPE-MaP.txt      + MmRNasePBG_...
    MmRmrp    Mm-Rmrp-{InCell,CellFree}-SHAPE-MaP.txt        + MmRmrpBG_...

Both mouse pairs were checked the way the mouse-Xist trap teaches: their
sequences agree with their RNP-MaP table at **every** position (325/325 and
275/275). They are genuine, independent groups.

So this script runs **two** designs and reports both:

``rna`` (primary, SPEC-compliant)
    Leave-one-RNA-out over the three RNAs. This is the grouping SPEC 6.3
    mandates and the only one whose AUROC may be read as "predicts a new RNA".
    **What it costs:** the groups are wildly unbalanced (18,368 vs 323 vs 274
    nucleotides). The fold that holds XIST out trains on 597 mouse
    nucleotides; the folds that hold a mouse RNA out are scored on a few
    hundred rows with 25-34 positives. The spread across folds is therefore
    enormous and the mean is close to meaningless as a point estimate. It is
    still the honest number.

``block`` (secondary, NOT the SPEC grouping -- say so whenever you quote it)
    Human XIST alone, split into contiguous regions of the RNA, grouped by
    region. **What it costs:** adjacent nucleotides are correlated -- they
    share a helix, a protein footprint and a normalization factor -- so a
    held-out region is not a held-out RNA and this leaks relative to one.
    Three specific leaks: (i) ``diffreact``'s 3-nt smoothing window straddles
    each region boundary; (ii) RNP-MaP sites cluster in runs, so a model can
    learn "this stretch of XIST is site-dense"; (iii) the per-RNA reactivity
    normalization and the ``diff_zscore`` are computed over all of XIST before
    the split, which is mildly transductive. Under ``rna`` grouping that last
    one vanishes -- per-RNA normalization is leak-free exactly when the groups
    are RNAs.

Neither design makes Task B a validated result. Together they bracket it:
``rna`` is correct and underpowered, ``block`` is powered and optimistic.

==================
Getting the data
==================
Not committed -- NCBI attaches no explicit licence to GEO submissions, so
redistribution terms are unclear and that call is the maintainer's. Fetch it::

    mkdir -p /tmp/gse152483 && cd /tmp/gse152483
    curl -O https://ftp.ncbi.nlm.nih.gov/geo/series/GSE152nnn/GSE152483/suppl/GSE152483_processed_data_files.tar.gz
    tar xzf GSE152483_processed_data_files.tar.gz

or let this script do it with ``--download``.

=======
Usage
=======
::

    PYTHONPATH=src python scripts/taskb_demo.py --data-dir /tmp/gse152483
    PYTHONPATH=src python scripts/taskb_demo.py --data-dir /tmp/gse152483 --download
    PYTHONPATH=src python scripts/taskb_demo.py --data-dir ... --design rna
    PYTHONPATH=src python scripts/taskb_demo.py --data-dir ... --leak-control
    PYTHONPATH=src python scripts/taskb_demo.py --data-dir ... --out results.csv

Reference
---------
Weidmann, Mustoe, Jariwala, Calabrese, Weeks. "Analysis of RNA-protein
networks with RNP-MaP defines functional hubs on RNA."
*Nat Biotechnol* 39, 347-356 (2021). doi:10.1038/s41587-020-0709-7
Data: GEO GSE152483.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# The site caller lives beside this file; import it rather than restating the
# label rule, so the labels here are the same ones docs/datasets.md verified.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rnpmap_call_sites import call_sites  # noqa: E402

import probemap  # noqa: E402

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

GEO_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE152nnn/GSE152483/suppl/"
    "GSE152483_processed_data_files.tar.gz"
)

#: Above this, a reported AUROC is treated as evidence of leakage rather than
#: success. Task A on this package tops out near 0.85 on a well-separated
#: signal, so anything in the 0.95+ range on a noisier task is a red flag.
LEAKAGE_AUROC = 0.95

#: Column prefixes that define the LABEL. No reported run may build a feature
#: from a table carrying these -- see :func:`_assert_not_circular`.
LABEL_ONLY_PREFIXES = ("SDAUV", "UV_Alone")

#: Sentinel for "no data" in the 4-column SHAPE ``.map`` files.
MAP_NO_DATA = -999.0

#: Contiguous regions human XIST is cut into for the ``block`` design.
#: Fewer, larger blocks mean fewer boundaries for the smoothing window to
#: straddle; ten still leaves five folds with two blocks each.
N_BLOCKS = 10

TASK = "binding_site"


@dataclass(frozen=True)
class RnaSpec:
    """One RNA: where its labels come from and where its features come from."""

    rna_id: str
    label_file: str
    crosslinked: str
    control: str
    in_cell: str
    cell_free: str
    #: ``"shapemapper"`` (tab-separated, header) or ``"map"`` (4 columns, none).
    feature_format: str


#: The three RNAs with BOTH a regenerable RNP-MaP label set AND an
#: in-cell/cell-free SHAPE-MaP pair. Mouse Xist is deliberately absent: its
#: RNP-MaP and SHAPE-MaP files are both 17,917 rows but hold DIFFERENT
#: sequences (they diverge at position 552; 12,519 positions disagree), so
#: equal row counts hide the mismatch from a length check. See
#: docs/datasets.md and the warning in rnpmap_call_sites.py.
RNAS: tuple[RnaSpec, ...] = (
    RnaSpec(
        rna_id="HsXIST",
        label_file="Hs-XIST-RNPMaP-shapemapper-output.txt",
        crosslinked="SDAUV",
        control="UV_Alone",
        in_cell="Hs-XIST-InCell-SHAPE-MaP-Rep1.txt",
        cell_free="Hs-XIST-CellFree-SHAPE-MaP-Rep1.txt",
        feature_format="shapemapper",
    ),
    RnaSpec(
        rna_id="MmRNaseP",
        label_file="MmRNasePBG_shapemapper_output.txt",
        crosslinked="SDAUV",
        control="UV_Alone",
        in_cell="Mm-RNaseP-InCell-SHAPE-MaP.txt",
        cell_free="Mm-RNaseP-CellFree-SHAPE-MaP.txt",
        feature_format="map",
    ),
    RnaSpec(
        rna_id="MmRmrp",
        label_file="MmRmrpBG_shapemapper_output.txt",
        crosslinked="SDAUV",
        control="UV_Alone",
        in_cell="Mm-Rmrp-InCell-SHAPE-MaP.txt",
        cell_free="Mm-Rmrp-CellFree-SHAPE-MaP.txt",
        feature_format="map",
    ),
)


# --------------------------------------------------------------------------
# Failing loudly
# --------------------------------------------------------------------------

class DataMissing(SystemExit):
    """Raised instead of half-running. Carries an actionable message."""


def _missing_data_message(data_dir: Path, missing: list[str]) -> str:
    listing = "\n".join(f"      {name}" for name in missing)
    return (
        f"\nerror: the GSE152483 data is not where this script was told to look.\n"
        f"  --data-dir : {data_dir}\n"
        f"  {'exists' if data_dir.is_dir() else 'DOES NOT EXIST'}\n"
        f"  missing {len(missing)} required file(s):\n{listing}\n\n"
        "  Nothing has been computed. Fetch the archive first:\n\n"
        f"      mkdir -p {data_dir}\n"
        f"      cd {data_dir}\n"
        f"      curl -O {GEO_URL}\n"
        "      tar xzf GSE152483_processed_data_files.tar.gz\n\n"
        "  or re-run this script with --download, which does exactly that.\n"
        "  The archive is 17 MB and expands to 61 plain-text files. If it\n"
        "  unpacked into a subdirectory, point --data-dir at that instead.\n"
    )


def require_files(data_dir: Path, specs: tuple[RnaSpec, ...]) -> None:
    """Check every input exists before any work starts. Fail loudly if not."""
    needed: list[str] = []
    for spec in specs:
        needed += [spec.label_file, spec.in_cell, spec.cell_free]
    missing = [name for name in dict.fromkeys(needed) if not (data_dir / name).is_file()]
    if missing:
        raise DataMissing(_missing_data_message(data_dir, missing))


def download(data_dir: Path) -> None:
    """Fetch and unpack the GEO archive into ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "GSE152483_processed_data_files.tar.gz"
    if not archive.is_file():
        say(f"downloading {GEO_URL}")
        subprocess.run(
            ["curl", "-fsSL", "-o", str(archive), GEO_URL], check=True
        )
    say(f"unpacking {archive.name}")
    subprocess.run(["tar", "xzf", str(archive), "-C", str(data_dir)], check=True)


def say(message: str) -> None:
    print(f"[taskb] {message}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def read_map_profile(path: Path, rna_id: str) -> pd.DataFrame:
    """Read a 4-column SHAPE ``.map`` file into the standard probemap table.

    The mouse SHAPE-MaP files are headerless ``position reactivity stderr
    nucleotide``, with ``-999`` for "no data". probemap has no reader for that
    layout, so the columns are renamed into the generic schema and handed to
    :func:`probemap.read_generic_table`, which does the validation, the base
    normalization and the duplicate-position check.
    """
    frame = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["position", "reactivity", "std_err", "nucleotide"],
    )
    frame["reactivity"] = frame["reactivity"].replace(MAP_NO_DATA, np.nan)
    frame["std_err"] = frame["std_err"].replace(MAP_NO_DATA, np.nan)
    frame.insert(0, "rna_id", rna_id)
    with tempfile.TemporaryDirectory(prefix="probemap_taskb_") as tmp:
        staged = Path(tmp) / "profile.csv"
        frame.to_csv(staged, index=False)
        return probemap.read_generic_table(staged)


def read_feature_profile(data_dir: Path, spec: RnaSpec, which: str) -> pd.DataFrame:
    """Read one condition of the SHAPE-MaP pair. Never touches a label column."""
    name = spec.in_cell if which == "in_cell" else spec.cell_free
    path = data_dir / name
    if spec.feature_format == "map":
        return read_map_profile(path, spec.rna_id)
    return probemap.read_shapemapper_profile(path, rna_id=spec.rna_id)


def _assert_not_circular(frame: pd.DataFrame, path: Path) -> None:
    """Refuse a feature table that carries a label-defining column.

    This is cheap insurance against the one failure mode that would not look
    like a failure: a feature built from ``SDAUV``/``UV_Alone`` would score
    near-perfectly and read as a discovery.
    """
    guilty = [
        column
        for column in frame.columns
        if any(str(column).startswith(p) for p in LABEL_ONLY_PREFIXES)
    ]
    if guilty:
        raise SystemExit(
            f"error: {path.name} carries label-defining column(s) {guilty}, so a "
            "feature built from it would be circular -- the RNP-MaP labels ARE "
            f"a function of {list(LABEL_ONLY_PREFIXES)}. Features must come from "
            "the SHAPE-MaP files, which are a different experiment. Refusing to "
            "continue."
        )


def load_labels(data_dir: Path, spec: RnaSpec) -> pd.DataFrame:
    """Regenerate this RNA's binding-site calls. Returns ``position``/``RNPsite``."""
    path = data_dir / spec.label_file
    raw = pd.read_csv(path, sep="\t", index_col=0)
    called = call_sites(raw, spec.crosslinked, spec.control)
    out = pd.DataFrame(
        {
            "position": called.index.to_numpy().astype(np.int64),
            "label_nucleotide": called["Sequence"].map(probemap.io.normalize_base),
            "RNPsite": called["RNPsite"].astype(int).to_numpy(),
        }
    )
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# The join -- row counts are never trusted
# --------------------------------------------------------------------------

def assert_sequences_agree(
    profile: pd.DataFrame, labels: pd.DataFrame, rna_id: str
) -> int:
    """Check the label table and the feature table describe the same construct.

    Equal row counts prove nothing: ``Mm-Xist-RNPMaP-shapemapper-output.txt``
    and ``Mm-Xist-InCell-SHAPE-MaP-Rep1.txt`` are both 17,917 rows and hold
    different sequences. The only honest check is base-by-base agreement on
    the shared positions, which is what this does.
    """
    merged = labels.merge(
        profile[["position", "nucleotide"]], on="position", how="inner"
    )
    if merged.empty:
        raise SystemExit(
            f"error: {rna_id}: the label table and the feature table share no "
            "position at all. They are not the same construct, or one of them "
            "is numbered with an offset."
        )
    comparable = merged["label_nucleotide"].ne("N") & merged["nucleotide"].ne("N")
    mismatch = comparable & merged["label_nucleotide"].ne(merged["nucleotide"])
    if mismatch.any():
        first = merged.loc[mismatch].iloc[0]
        raise SystemExit(
            f"error: {rna_id}: {int(mismatch.sum())} of {len(merged)} shared "
            f"positions disagree on the nucleotide, first at position "
            f"{int(first['position'])} (labels say {first['label_nucleotide']!r}, "
            f"features say {first['nucleotide']!r}). The two files are different "
            "sequences -- joining them on position would produce garbage. This is "
            "the mouse-Xist failure mode; see docs/datasets.md. Refusing to "
            "continue."
        )
    return len(merged)


# --------------------------------------------------------------------------
# Dataset assembly
# --------------------------------------------------------------------------

@dataclass
class Dataset:
    """Everything one design needs, already aligned row for row."""

    features: pd.DataFrame
    labels: np.ndarray
    groups: np.ndarray
    rna_ids: np.ndarray
    positions: np.ndarray
    measured: np.ndarray
    n_filled: int = 0
    notes: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.features)

    @property
    def prevalence(self) -> float:
        return float(self.labels.mean())


def build_dataset(
    data_dir: Path,
    specs: tuple[RnaSpec, ...],
    modules: list[str],
    circular: bool = False,
) -> Dataset:
    """Load, join, featurize and subset to the labelled nucleotides.

    The order matters. ``featurize`` runs on the **whole** profile, before the
    label filter, so that ``diffreact``'s sliding window never spans a gap --
    the depth/background filters drop ~5% of XIST's nucleotides, scattered, and
    featurizing the filtered table would NaN out both neighbours of every one
    of them. Only afterwards are the rows the labels cover selected. Nothing
    label-derived enters featurize, so this is not a leak: both the boxplot
    normalization and the ``diff_zscore`` are unsupervised.

    ``circular=True`` builds the LEAKAGE POSITIVE CONTROL instead: features
    from the very columns the labels are defined by. Never a result.
    """
    profiles: list[pd.DataFrame] = []
    seconds: list[pd.DataFrame] = []
    labels: list[pd.DataFrame] = []
    notes: list[str] = []

    for spec in specs:
        label_frame = load_labels(data_dir, spec)
        label_frame.insert(0, "rna_id", spec.rna_id)

        if circular:
            path = data_dir / spec.label_file
            primary = probemap.read_shapemapper_profile(
                path, rna_id=spec.rna_id,
                reactivity_column=f"{spec.crosslinked}_rate", std_err_column="__none__",
            )
            second = probemap.read_shapemapper_profile(
                path, rna_id=spec.rna_id,
                reactivity_column=f"{spec.control}_rate", std_err_column="__none__",
            )
        else:
            primary = read_feature_profile(data_dir, spec, "in_cell")
            second = read_feature_profile(data_dir, spec, "cell_free")
            _assert_not_circular(primary, data_dir / spec.in_cell)
            _assert_not_circular(second, data_dir / spec.cell_free)

        shared = assert_sequences_agree(primary, label_frame, spec.rna_id)
        n_sites = int(label_frame["RNPsite"].sum())
        notes.append(
            f"{spec.rna_id}: {len(primary)} nt profiled, {len(label_frame)} passed "
            f"the RNP-MaP depth/background filters, {n_sites} sites "
            f"({100 * label_frame['RNPsite'].mean():.1f}%), {shared} join cleanly "
            f"(sequence agreement VERIFIED base-by-base)"
        )

        profiles.append(primary)
        seconds.append(second)
        labels.append(label_frame)

    profile = pd.concat(profiles, ignore_index=True)
    second = pd.concat(seconds, ignore_index=True)
    label_frame = pd.concat(labels, ignore_index=True)

    # Measured-vs-filled, taken from the SOURCE table before featurize fills.
    measured_all = probemap.measured_mask(profile).to_numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # reported explicitly below
        table = probemap.featurize(
            profile,
            modules=modules,
            task=TASK,
            second_condition=second if "diffreact" in modules else None,
            warn=False,
        )

    # The measured mask was taken from `profile` and is indexed positionally,
    # so it is only valid if featurize() returned rows in the input order. It
    # does, but a silent reordering would misattribute every "measured" flag
    # without changing any row count, so the invariant is checked, not assumed.
    index = table.index.reset_index(drop=True)
    if not (
        index["rna_id"].to_numpy() == profile["rna_id"].to_numpy()
    ).all() or not (
        index["position"].to_numpy() == profile["position"].to_numpy()
    ).all():
        raise SystemExit(  # pragma: no cover - guards a silent-failure mode
            "error: featurize() returned rows in a different order from the "
            "profile it was given, so the measured-vs-filled mask no longer "
            "lines up. Refusing to continue."
        )

    # Now, and only now, restrict to the nucleotides the labels cover.
    key = pd.MultiIndex.from_frame(index[["rna_id", "position"]])
    wanted = pd.MultiIndex.from_frame(label_frame[["rna_id", "position"]])
    keep = key.isin(wanted)

    ordered = (
        pd.DataFrame({"rna_id": index["rna_id"], "position": index["position"]})
        .loc[keep]
        .merge(label_frame, on=["rna_id", "position"], how="left")
    )
    if ordered["RNPsite"].isna().any():  # pragma: no cover - defensive
        raise SystemExit("error: label join left gaps; refusing to continue.")

    return Dataset(
        features=table.features.loc[keep].reset_index(drop=True),
        labels=ordered["RNPsite"].to_numpy().astype(int),
        groups=ordered["rna_id"].to_numpy(),
        rna_ids=ordered["rna_id"].to_numpy(),
        positions=ordered["position"].to_numpy().astype(np.int64),
        measured=measured_all[keep],
        n_filled=table.report.total_filled,
        notes=notes,
    )


def block_groups(dataset: Dataset, n_blocks: int = N_BLOCKS) -> np.ndarray:
    """Cut one RNA into ``n_blocks`` CONTIGUOUS regions, by position.

    Contiguous, not interleaved: interleaving would put a nucleotide's
    immediate neighbours in the other fold, which is the leak this is trying
    to limit rather than create. Equal-width position ranges keep each block a
    single stretch of the molecule.
    """
    low, high = dataset.positions.min(), dataset.positions.max()
    edges = np.linspace(low, high + 1, n_blocks + 1)
    index = np.clip(np.searchsorted(edges, dataset.positions, side="right") - 1,
                    0, n_blocks - 1)
    return np.array(
        [f"{rna}_block{i:02d}" for rna, i in zip(dataset.rna_ids, index)]
    )


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def model_recipe(dataset: Dataset, modules: list[str], n_jobs: int | None):
    """An unfitted model; ``evaluate`` refits a clone per fold anyway."""
    return probemap.train(
        dataset.features,
        labels=dataset.labels,
        task=TASK,
        modules=modules,
        backend="sklearn",
        n_jobs=n_jobs,
        random_state=0,
        fit=False,
    )


def run_design(
    name: str,
    dataset: Dataset,
    groups: np.ndarray,
    cv,
    entries: list[tuple[str, object]],
    n_jobs: int,
) -> dict[str, object]:
    """Evaluate every entry on the identical split, so they are comparable."""
    reports: dict[str, object] = {}
    for label, predictor in entries:
        say(f"[{name}] {label}")
        reports[label] = probemap.evaluate(
            predictor,
            dataset.features,
            labels=dataset.labels,
            groups=groups,
            subsets={"measured": dataset.measured},
            cv=cv,
            n_jobs=n_jobs,
        )
    return reports


def results_table(reports: dict[str, object], design: str) -> pd.DataFrame:
    rows = []
    for label, report in reports.items():
        pooled = report.pooled["all"]
        rows.append(
            {
                "design": design,
                "model": label,
                "n": pooled.n,
                "prevalence": pooled.prevalence,
                "auroc_mean": report.mean("auroc"),
                "auroc_sd": report.std("auroc"),
                "auroc_min": report.spread("auroc")[0],
                "auroc_max": report.spread("auroc")[1],
                "auroc_pooled": pooled.auroc,
                "auprc_mean": report.mean("auprc"),
                "auprc_sd": report.std("auprc"),
                "auprc_min": report.spread("auprc")[0],
                "auprc_max": report.spread("auprc")[1],
                "auprc_pooled": pooled.auprc,
                "auprc_chance": pooled.prevalence,
                "auroc_measured": report.mean("auroc", "measured"),
                "auprc_measured": report.mean("auprc", "measured"),
                "folds": len(report.folds),
                "groups": report.n_groups,
            }
        )
    return pd.DataFrame(rows)


def render(frame: pd.DataFrame) -> str:
    rule = "-" * 112
    lines = [
        rule,
        f"  {'model':<46} {'AUROC mean':>11} {'sd':>7} {'[min, max]':>17} "
        f"{'AUPRC mean':>11} {'sd':>7}",
        rule,
    ]
    for _, row in frame.iterrows():
        lines.append(
            f"  {row['model']:<46} {row['auroc_mean']:>11.4f} {row['auroc_sd']:>7.4f} "
            f"  [{row['auroc_min']:.3f}, {row['auroc_max']:.3f}]  "
            f"{row['auprc_mean']:>11.4f} {row['auprc_sd']:>7.4f}"
        )
    lines.append(rule)
    first = frame.iloc[0]
    lines.append(
        f"  n = {int(first['n'])} nucleotides, prevalence = {first['prevalence']:.4f}"
        f"  ->  AUROC chance 0.5000, AUPRC chance {first['auprc_chance']:.4f}"
    )
    lines.append(rule)
    return "\n".join(lines)


FULL_MODEL = "model: reactivity+seqcontext+diffreact"
NO_DIFF = "model: reactivity+seqcontext (no diffreact)"
SEQ_FLOOR = "model: seqcontext only (sequence floor)"
BASELINE_HIGH = "baseline: reactivity threshold (high=site)"
BASELINE_LOW = "baseline: reactivity threshold (low=site)"


def commentary(frame: pd.DataFrame, reports: dict[str, object]) -> None:
    """The three comparisons that decide what the numbers mean."""
    auroc = frame.set_index("model")["auroc_mean"]
    print("  What the comparisons say:")
    print(
        f"    vs SPEC 6.4 baseline : full model {auroc[FULL_MODEL]:.4f} - "
        f"best baseline {max(auroc[BASELINE_HIGH], auroc[BASELINE_LOW]):.4f} = "
        f"{auroc[FULL_MODEL] - max(auroc[BASELINE_HIGH], auroc[BASELINE_LOW]):+.4f} AUROC"
    )
    print(
        f"    vs sequence floor    : full model {auroc[FULL_MODEL]:.4f} - "
        f"seqcontext only {auroc[SEQ_FLOOR]:.4f} = "
        f"{auroc[FULL_MODEL] - auroc[SEQ_FLOOR]:+.4f} AUROC "
        "(what the chemistry bought)"
    )
    print(
        f"    what diffreact added : {auroc[FULL_MODEL]:.4f} - "
        f"{auroc[NO_DIFF]:.4f} = {auroc[FULL_MODEL] - auroc[NO_DIFF]:+.4f} AUROC "
        "(SPEC 4.4 calls diffreact the Task B default module)"
    )
    # Task B has no a-priori correct direction (see baseline.py's docstring),
    # so both are run; AUROC being rank-based, they are exact mirrors.
    #
    # check_direction() used to close with "Low reactivity is being scored as
    # the positive class, as Task A chemistry requires" no matter which
    # direction the rule actually used -- the opposite of the truth for the
    # 'high_is_positive' baseline this run needs. That was fixed in
    # src/probemap/baseline.py, so the whole verdict can be printed as-is.
    verdict = probemap.check_direction(reports[BASELINE_HIGH], warn=False)
    print(f"    baseline direction   : {verdict}")
    print(
        f"      HIGH in-cell SHAPE reactivity is the predictive direction here "
        f"({auroc[BASELINE_HIGH]:.4f} vs {auroc[BASELINE_LOW]:.4f})."
    )
    print(
        "      That 'low=site' scores below chance is NOT a bug: AUROC is "
        "rank-based, so the two"
    )
    print(
        "      directions are exact mirrors (x and 1-x). For Task B the sign is "
        "an empirical"
    )
    print(
        "      question -- protein contact can protect a nucleotide or expose "
        "it -- not chemistry."
    )
    print()


def sanity_check(frame: pd.DataFrame) -> list[str]:
    """SPEC-adjacent guard: a high AUROC here is a leak until proven otherwise."""
    flagged = frame[frame["auroc_mean"] > LEAKAGE_AUROC]
    if flagged.empty:
        best = frame["auroc_mean"].max()
        return [
            f"SANITY CHECK PASSED: highest reported AUROC is {best:.4f}, below the "
            f"{LEAKAGE_AUROC:.2f} leakage line.",
            "  Nothing here looks like a circular result. (Task A on this package "
            "tops out near 0.85.)",
        ]
    out = [
        f"SANITY CHECK TRIPPED: {len(flagged)} run(s) exceed AUROC "
        f"{LEAKAGE_AUROC:.2f}. Treat as leakage, not success:"
    ]
    out += [
        f"  - {row['model']}: AUROC {row['auroc_mean']:.4f}"
        for _, row in flagged.iterrows()
    ]
    out.append(
        "  Hunt the circularity before reporting any of these. The usual cause is "
        "a feature built from the label-defining columns."
    )
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Task B (binding site vs. non-site) end to end on GSE152483.",
        epilog="Read the module docstring first: the circularity hazard is the "
               "whole difficulty of this task.",
    )
    parser.add_argument(
        "--data-dir", type=Path, required=True,
        help="directory holding the unpacked GSE152483 files",
    )
    parser.add_argument(
        "--download", action="store_true",
        help=f"fetch and unpack {GEO_URL} into --data-dir first",
    )
    parser.add_argument(
        "--design", choices=("rna", "block", "both"), default="both",
        help="'rna' = SPEC 6.3 grouping over 3 RNAs; 'block' = XIST contiguous "
             "regions (NOT the SPEC grouping); default both",
    )
    parser.add_argument(
        "--leak-control", action="store_true",
        help="also run the circular diffreact(SDAUV vs UV_Alone) positive "
             "control. Demonstrates what leakage looks like; NOT a result.",
    )
    parser.add_argument("--n-jobs", type=int, default=1, help="CV folds in parallel")
    parser.add_argument("--blocks", type=int, default=N_BLOCKS)
    parser.add_argument("--out", type=Path, help="write the results table here as CSV")
    args = parser.parse_args(argv)

    from sklearn.model_selection import LeaveOneGroupOut  # noqa: PLC0415

    if args.download:
        download(args.data_dir)
    require_files(args.data_dir, RNAS)

    full = ["reactivity", "seqcontext", "diffreact"]
    say(f"building dataset: {len(RNAS)} RNA(s), modules={full}")
    dataset = build_dataset(args.data_dir, RNAS, full)

    print("=" * 108)
    print("TASK B -- protein binding site vs. non-site, GEO GSE152483")
    print("=" * 108)
    print()
    print("FEATURES come from : in-cell / cell-free SHAPE-MaP (1M7 acylation)")
    print("                     columns Reactivity_profile, Std_err, Sequence")
    print("LABELS come from   : RNP-MaP (SDA photo-crosslinker +/- UV)")
    print("                     columns SDAUV_*, UV_Alone_*, Sequence")
    print("They share only the nucleotide coordinate system. No column feeds both.")
    print()
    for note in dataset.notes:
        print(f"  {note}")
    print()
    print(f"  design matrix      : {len(dataset)} nucleotides x "
          f"{dataset.features.shape[1]} features")
    print(f"  positives          : {int(dataset.labels.sum())} "
          f"({100 * dataset.prevalence:.1f}%)")
    print(f"  measured reactivity: {int(dataset.measured.sum())} of {len(dataset)} "
          f"({100 * dataset.measured.mean():.1f}%)")
    print(f"  cells filled by featurize(): {dataset.n_filled}")
    print()

    # The by-construction sequence dependence, quantified rather than asserted.
    base = dataset.features.filter(regex=r"^seq_\+0_").idxmax(axis=1).str[-1]
    rates = pd.DataFrame({"base": base.to_numpy(), "y": dataset.labels})
    summary = rates.groupby("base")["y"].agg(["size", "sum", "mean"])
    print("  Positive rate by nucleobase (the RNP-MaP rule thresholds each base")
    print("  differently, so sequence has a by-construction handle on the label):")
    for b, row in summary.iterrows():
        print(f"    {b}: {int(row['size']):>6} nt, {int(row['sum']):>5} sites, "
              f"{100 * row['mean']:>5.1f}%")
    print()

    frames: list[pd.DataFrame] = []

    def entries_for(ds: Dataset) -> list[tuple[str, object]]:
        return [
            ("model: reactivity+seqcontext+diffreact",
             model_recipe(ds, full, None)),
            ("model: reactivity+seqcontext (no diffreact)",
             model_recipe(ds, ["reactivity", "seqcontext"], None)),
            ("model: diffreact only", model_recipe(ds, ["diffreact"], None)),
            ("model: seqcontext only (sequence floor)",
             model_recipe(ds, ["seqcontext"], None)),
            ("baseline: reactivity threshold (low=site)",
             probemap.ReactivityThresholdBaseline(direction="low_is_positive",
                                                  task=TASK)),
            ("baseline: reactivity threshold (high=site)",
             probemap.ReactivityThresholdBaseline(direction="high_is_positive",
                                                  task=TASK)),
        ]

    if args.design in ("rna", "both"):
        print("=" * 108)
        print("DESIGN 'rna' -- leave-one-RNA-out, grouped by rna_id. "
              "THIS IS THE SPEC 6.3 GROUPING.")
        print("=" * 108)
        print("  Honest about the cost: the three groups are 18,368 / 323 / 274")
        print("  nucleotides, so every fold is either trained on almost nothing or")
        print("  scored on almost nothing. The spread is the result, not the mean.")
        print()
        reports = run_design(
            "rna", dataset, dataset.groups, LeaveOneGroupOut(),
            entries_for(dataset), args.n_jobs,
        )
        frame = results_table(reports, "rna")
        frames.append(frame)
        print(render(frame))
        print()
        commentary(frame, reports)
        print("  Per fold, full model (test RNA -> AUROC / AUPRC / prevalence):")
        head = reports[FULL_MODEL]
        for fold in head.folds:
            metric = fold.metrics["all"]
            print(f"    {', '.join(fold.test_groups):<12} n={metric.n:>6}  "
                  f"AUROC {metric.auroc:.4f}  AUPRC {metric.auprc:.4f}  "
                  f"prev {metric.prevalence:.3f}  (trained on {fold.n_train} nt)")
        print()

    if args.design in ("block", "both"):
        xist = build_dataset(args.data_dir, (RNAS[0],), full)
        groups = block_groups(xist, args.blocks)
        print("=" * 108)
        print(f"DESIGN 'block' -- human XIST alone, {args.blocks} contiguous regions.")
        print("  *** NOT THE SPEC 6.3 GROUPING. A held-out region is not a held-out")
        print("  *** RNA: adjacent nucleotides share helices, protein footprints and")
        print("  *** a normalization factor, RNP-MaP sites come in runs, and the")
        print("  *** diffreact window straddles each boundary. This number is")
        print("  *** optimistic relative to a true held-out RNA. Quote it only with")
        print("  *** that sentence attached.")
        print("=" * 108)
        print()
        reports = run_design(
            "block", xist, groups, None, entries_for(xist), args.n_jobs,
        )
        frame = results_table(reports, "block")
        frames.append(frame)
        print(render(frame))
        print()
        commentary(frame, reports)

    if args.leak_control:
        print("=" * 108)
        print("LEAKAGE POSITIVE CONTROL -- diffreact(SDAUV vs UV_Alone) on XIST.")
        print("  *** NOT A RESULT. These are the columns the LABELS are computed")
        print("  *** from, so this measures how well the label predicts itself. It")
        print("  *** is run to show what circularity looks like on this data and to")
        print("  *** calibrate the >0.95 sanity line above. Never report it.")
        print("=" * 108)
        print()
        leak = build_dataset(args.data_dir, (RNAS[0],), full, circular=True)
        reports = run_design(
            "LEAK", leak, block_groups(leak, args.blocks), None,
            [("CIRCULAR: diffreact on the label's own columns",
              model_recipe(leak, full, None))],
            args.n_jobs,
        )
        leak_frame = results_table(reports, "LEAK-CONTROL-NOT-A-RESULT")
        frames.append(leak_frame)
        print(render(leak_frame))
        print()

    results = pd.concat(frames, ignore_index=True)
    reported = results[results["design"] != "LEAK-CONTROL-NOT-A-RESULT"]

    print("=" * 108)
    print("SANITY CHECK")
    print("=" * 108)
    for line in sanity_check(reported):
        print(line)
    if args.leak_control:
        circular = results[results["design"] == "LEAK-CONTROL-NOT-A-RESULT"]
        print(f"  For contrast, the deliberately circular control scored AUROC "
              f"{circular['auroc_mean'].iloc[0]:.4f}. That is what a tautology "
              f"looks like.")
    print()

    print("=" * 108)
    print("HOW TO READ THIS")
    print("=" * 108)
    print("  * AUPRC chance level is the PREVALENCE, not 0.5. On XIST that is ~0.20,")
    print("    so an AUPRC of 0.25 is a small real gain and 0.20 is nothing.")
    print("  * Every model is reported against the SPEC 6.4 reactivity-threshold")
    print("    baseline on the identical split (SPEC 9.3). AUROC is rank-based, so")
    print("    the two baseline directions are exact mirrors: x and 1-x.")
    print("  * The seqcontext-only row is the sequence floor. The RNP-MaP calling")
    print("    rule uses a different threshold per nucleobase, so some of that row")
    print("    is an artefact of how the labels were made, not biology. Judge the")
    print("    chemistry features by what they add ON TOP of it.")
    print("  * The biggest caveat is not leakage, it is CONFOUNDING. A plain")
    print("    reactivity threshold already scores 0.69-0.77, and the most likely")
    print("    reason is shared accessibility: a flexible, solvent-exposed")
    print("    nucleotide is both more 1M7-reactive and more SDA-crosslinkable.")
    print("    That is a common cause, not evidence that anything here detects")
    print("    protein binding as such. The differential feature (diffreact) is the")
    print("    only one that is specifically about protein-dependent change, and it")
    print("    is the one that adds least.")
    print("  * This is a DEMONSTRATION that the probemap API reaches Task B on real")
    print("    data, not a validated biological result. For that you would need")
    print("    many more RNAs with both an RNP-MaP table and a SHAPE-MaP pair --")
    print("    this archive has three, and one of them is 97% of the data.")
    print("=" * 108)

    if args.out:
        results.to_csv(args.out, index=False)
        say(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
