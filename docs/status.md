# Project status

`probemap` is at an early milestone. This page is the honest boundary between
what is built and what is only specified in `SPEC.md`, so you can tell at a
glance whether the thing you want exists.

## Implemented

**Data ingestion** (`probemap.io`) — ShapeMapper2 `_profile.txt`, RingMapper
`.corrs`, `.shape` + dot-bracket pairs, `.ct` connectivity tables, and the
[generic CSV/TSV schema](input-schema.md). All readers return the same standard
table and leave missing values as NaN.

**Feature modules** — `reactivity`, `seqcontext`, `ringcorr`, plus an open
registry so you can add your own. See [Feature modules](features.md).

**Label derivation** (`probemap.labels`) — Task A paired/unpaired labels from
either a `.ct` file or a dot-bracket `structure` column, with sequence-agreement
checks.

**`featurize()`** — the orchestrator, including the missing-value accounting
described in [Missing values](missing-values.md).

**Command line** — `probemap-featurize`, covering all three input modes. See the
[CLI reference](cli.md).

**Batch-effect QC** (`probemap.qc.check_batch_effects()`) — an optional,
standalone diagnostic that tests whether reactivity distributions differ across
reagent/batch groups. Not wired into any required code path; call it yourself.
See the [API reference](api.md).

## Not implemented

| Thing | SPEC | Status |
| --- | --- | --- |
| `train()` | 6.1 | Not started. No sklearn or AutoGluon backend exists. |
| `ensemble()` | 6.2 | Not started. |
| `evaluate()` | 6.3 | Not started. No grouped K-fold, no AUROC/AUPRC. |
| Reactivity-threshold baseline | 6.4 | Not started. |
| `diffreact` feature module | 4.4 | Not started. Listed in the Task B default set, so `--task binding_site` fails. |
| Task B (binding-site) end to end | 3 | Not reachable — `diffreact` is its default module and there is no training code. |
| `winsor_zscore` normalization | 4.1 | Not started. Only `boxplot` ships. |
| `n_jobs` / HPC parallelism | 6.1, 8 | Not applicable yet — it belongs on `train()`/`evaluate()`. |
| SLURM example (`docs/hpc_example.md`) | 8 | Not written. |
| Test suite | 9 | No tests yet. |
| CI matrix | 10 | No GitHub Actions workflow yet. |

`scikit-learn` is already declared as a dependency in anticipation of the
training backend, but **nothing in the package imports it yet**.

## What this means for you

You can build feature tables today. You cannot train, ensemble or evaluate a
model with `probemap` — hand `result.frame()` to scikit-learn yourself.

If you do, two things from SPEC 6.3 are worth honoring even though the package
does not enforce them yet:

- **Split by RNA, not by nucleotide.** Nucleotides from the same RNA are highly
  correlated; letting one RNA span both train and test folds leaks structure and
  inflates your scores. Group by `rna_id`.
- **Compare against a trivial baseline.** A bare reactivity threshold — predict
  "paired" below some cutoff, with no learning at all — is a surprisingly strong
  classifier for Task A. A model that does not beat it has not earned its
  complexity.

And before you trust any number at all, read [Missing values](missing-values.md).

## Known discrepancies with SPEC.md

- **Generic schema required columns.** SPEC 5.1 item 4 lists
  `rna_id,position,nucleotide,reactivity,mutation_rate,std_err` as required. The
  implementation requires only the first four and treats `mutation_rate` and
  `std_err` as optional. The docs follow the implementation.
- **`mutation_rate` is unused.** It is named in the SPEC schema and preserved on
  ingest, but no feature module reads it.
- **Nothing but the scaffold is in git.** `src/` and `data/` are both
  untracked; the only pushed commit contains six scaffold files. A fresh clone
  therefore has neither the package nor the example data.
- **Install URL.** SPEC 2 gives
  `pip install git+https://github.com/wjarret/probemap` as the install route.
  That URL is reachable, but the package source has not been pushed to it, so
  the install silently produces an empty package. See
  [Installation](installation.md).
