# Project status

This page is the honest boundary between what is built and what is only
specified in `SPEC.md`, so you can tell at a glance whether the thing you want
exists. It also says, plainly, where the results are weak — a feature that
runs is not the same as a feature that works.

## Implemented

**Data ingestion** (`probemap.io`) — ShapeMapper2 `_profile.txt`, RingMapper
`.corrs`, `.shape` + dot-bracket pairs, `.ct` connectivity tables, and the
[generic CSV/TSV schema](input-schema.md). All readers return the same standard
table and leave missing values as NaN.

**Four feature modules** — `reactivity`, `seqcontext`, `ringcorr`, `diffreact`,
plus an open registry so you can add your own. See
[Feature modules](features.md).

**Label derivation** (`probemap.labels`) — Task A paired/unpaired labels from
either a `.ct` file or a dot-bracket `structure` column, with sequence-agreement
checks.

**`featurize()`** — the orchestrator, including the missing-value accounting
described in [Missing values](missing-values.md).

**`train()`** (SPEC 6.1) — scikit-learn backend
(`HistGradientBoostingClassifier` by default, `random_forest` also available)
and an optional AutoGluon backend behind the `autogluon` extra. Independent
(one model per module) and mixed (one model over all columns) strategies.

**`ensemble()`** (SPEC 6.2) — weighted averaging over per-module models, with
simplex-constrained weight fitting. On the shipped Task A data it **loses** to
mixed training; see below.

**`evaluate()`** (SPEC 6.3) — cross-validation grouped by `rna_id`, AUROC and
AUPRC with prevalence reported as the AUPRC chance level, and a per-fold
leakage check that runs before anything is fitted and refuses ungrouped
splitters outright.

**Reactivity-threshold baseline** (SPEC 6.4) — `ReactivityThresholdBaseline`,
plus `check_direction()` to catch an inverted sign.

**Command line** — `probemap-featurize`, covering all three input modes. See
the [CLI reference](cli.md).

**Batch-effect QC** (`probemap.qc.check_batch_effects()`) — an optional,
standalone diagnostic. Not wired into any required code path; call it yourself.

**Test suite** (SPEC 9) — 667 tests, including bug-injection checks that the
leakage guard actually fires.

**SLURM example** (SPEC 8) — `examples/probemap_slurm.sbatch`, a batch
script running the same `train()`/`evaluate()` calls on a cluster, with the
`n_jobs` budget derived from `$SLURM_CPUS_PER_TASK`. Includes the
interactive/Jupyter-on-an-allocation note SPEC 8 asks for.

**CI matrix** (SPEC 10) — GitHub Actions, Ubuntu / macOS / Windows × Python
3.10–3.13, plus an advisory lint job.

## Not implemented

| Thing | SPEC | Status |
| --- | --- | --- |
| `--second-condition` CLI flag | 4.4 | Missing, so `diffreact` — and therefore `--task binding_site` — is reachable only from the Python API. The error message says so. |
| `winsor_zscore` normalization | 4.1 | Only `boxplot` ships. Asking for it raises a `ProbemapError` listing what is available. |
| `mutation_rate` as a feature | 5.1 | Ingested and preserved, but no module reads it. |

## What the numbers actually say

Both tasks run end to end on real data. That is not the same as either one
working well.

| | model | SPEC 6.4 baseline | |
| --- | --- | --- | --- |
| **Task A** — paired vs unpaired, 22 RNAs | 0.85 | 0.78 | model wins by 0.07 |
| **Task B** — binding site vs non-site, 3 RNAs | 0.73 | 0.77 | **baseline wins** |

AUROC, cross-validation grouped by `rna_id`. Read these as measured values, not
constants:

- **On Task B the modelling has bought nothing.** A reactivity cutoff that
  learns nothing scores higher than the trained model. `diffreact`, which
  SPEC 4.4 names the Task B default module, adds about 0.01. The most likely
  explanation is confounding rather than a code fault — a flexible, exposed
  nucleotide is both more reactive and more crosslinkable — so the feature
  that is specifically about protein-dependent change is the one that adds
  least.
- **Task B rests on three RNAs**, one of which is 97% of the nucleotides.
  The fold-to-fold spread (±0.11) is the honest headline, not the mean.
- **The exact figures move with scikit-learn.** The default splitter shuffles,
  and `StratifiedGroupKFold` lays the same 22 RNAs out differently across
  versions, which moves Task A's means by up to 0.010 with the model
  untouched. For a reproducible number, pass an unshuffled
  `cv=GroupKFold(n_splits=5)`.
- **`ensemble()` loses to mixed training here** (0.844 uniform, 0.843 fitted,
  against 0.848 mixed). It is implemented because SPEC 6.2 asks for it, not
  because it helps on this data.

Before you trust any number at all, read [Missing values](missing-values.md):
every missing cell is filled with `0.0`, and for Task A that is a value with
meaning.

## Known discrepancies with SPEC.md

- **Generic schema required columns.** SPEC 5.1 item 4 lists
  `rna_id,position,nucleotide,reactivity,mutation_rate,std_err` as required. The
  implementation requires only the first four and treats `mutation_rate` and
  `std_err` as optional. The docs follow the implementation.
- **`mutation_rate` is unused.** Named in the SPEC schema and preserved on
  ingest, but no feature module reads it.
- **`window` means two different things.** It is a *full* width in `diffreact`
  and a *half* width in `seqcontext`. Both are documented per module, but the
  shared name is a trap.
- **SPEC 5.1 item 3 describes RNP-MaP files incorrectly.** They carry no
  `Reactivity_profile` or `Std_err` column, and the ± crosslinker conditions
  are columns of one file rather than separate profiles. No separate reader is
  needed even so — `read_shapemapper_profile(reactivity_column=...)` reads them
  unchanged.
- **Task B labels are not published anywhere.** The binding-site calls SPEC
  points to exist only as figures without coordinates, so they are regenerated
  from the RNP-MaP calling rule by `scripts/rnpmap_call_sites.py`, which
  reproduces 3,741 sites against the paper's 3,766.
