# Examples

Runnable examples and the small datasets they use. Everything here works
from a fresh clone with no downloads.

| | |
| --- | --- |
| [`getting_started.py`](getting_started.py) | The whole pipeline in one command, ~15 seconds. **Start here.** |
| [`pipeline_steps.py`](pipeline_steps.py) | The same pipeline, stopping at each stage to save what it produced |
| [`probemap_slurm.sbatch`](probemap_slurm.sbatch) | The same calls submitted as a cluster job (SPEC §8) |
| [`make_figures.py`](make_figures.py) | ROC, precision-recall and model-vs-baseline figures (needs the `plots` extra) |
| [`update_env.sh`](update_env.sh) | Builds or refreshes that environment on a cluster, and proves it works |
| [`../environment.yml`](../environment.yml) | Conda/micromamba environment the cluster job expects |
| [`data/`](data/) | Example datasets in the generic CSV schema |

```bash
python3 examples/getting_started.py        # end to end
python3 examples/pipeline_steps.py         # step by step, writes 8 files
```

> On macOS there is usually no bare `python` — use `python3`. Inside an
> activated virtualenv either name works.

## Figures

probemap itself draws nothing -- `matplotlib` is an optional extra, not a
dependency, because a library other code imports should not drag a plotting
stack along. `make_figures.py` is where the plotting lives:

```bash
pip install -e ".[plots]"
python3 examples/make_figures.py              # full benchmark set
python3 examples/make_figures.py --data demo  # the 18-RNA demo set, faster
```

It writes three PNGs to `examples/output/figures/`:

| File | What it shows |
| --- | --- |
| `<task>-roc-<theme>.png` | Pooled out-of-fold ROC, model against the fixed-threshold baseline |
| `<task>-pr-<theme>.png` | The same for precision-recall, with **prevalence** marked as the chance level -- AUPRC's chance level is not 0.5 |
| `<task>-delta-<theme>.png` | AUROC advantage over the baseline per feature set |

`<task>` is `taskA` or `taskB`. Task B needs the GSE152483 archive, which is
not redistributed here:

```bash
PYTHONPATH=src python3 scripts/taskb_demo.py --data-dir /tmp/gse152483 --download
PYTHONPATH=src python3 examples/make_figures.py --task b --data-dir /tmp/gse152483
```

Both themes are drawn by default, because the documentation site has a dark
mode and a white figure on a slate page is a defect. `--theme light` or
`--theme dark` draws just one. The committed copies under `docs/assets/` were
made with `--out docs/assets`.

`delta.png` plots **differences**, not absolute AUROC, for two reasons. A
difference has a real zero, so the bars start at the baseline honestly -- the
alternative was a bar chart truncated at 0.70, which exaggerates every gap.
And because every configuration is scored on the same `GroupKFold` splits, the
fold-by-fold differences are *paired*, which says far more about whether a
margin is real than two independent standard deviations that mostly measure
which RNAs landed in which fold. Whiskers that cross zero mean the difference
is not resolved at n=5, and the figure says so.

## On a cluster

`update_env.sh` is idempotent -- run it after every `git pull`, on a **login
node**, and it does only what is needed:

```bash
./examples/update_env.sh                  # pull, sync the env, reinstall, verify
./examples/update_env.sh --recreate       # delete the environment and rebuild it
./examples/update_env.sh --no-pull        # skip the git pull
./examples/update_env.sh --extras plots   # also install matplotlib, for make_figures.py
```

It creates the environment from [`../environment.yml`](../environment.yml) if
it is missing and updates it if not, repairs a missing `pip`, reinstalls
`probemap` editable, prints the versions it ended up with, and creates `logs/`
-- which Slurm will not create for you, and whose absence kills the job before
it can say why.

The job writes two files into `results/job-<jobid>/`:

| File | What it holds |
| --- | --- |
| `comparison.csv` | The model-vs-baseline table |
| `evaluation_reports.txt` | For each configuration: the model that produced it, the CV splitter and grouping, whether the leakage guard fired, and the per-fold breakdown |

The second one is the point of reading a log months later. AUROCs on their own
do not say which model, which split, or whether the folds were actually
disjoint; `EvaluationReport.format()` carries all three, and the same block is
echoed into `logs/probemap-<jobid>.out`.

Then submit, from the repository root:

```bash
sbatch --account=<your account> --mail-user=<uniqname>@umich.edu \
       examples/probemap_slurm.sbatch
```

Passing those two as **command-line flags** overrides the `#SBATCH` lines in
the script and leaves your working tree clean, so `git pull` never conflicts
with per-machine settings and your account never lands in a commit.

## The datasets

Both files are in the four-column [generic CSV schema](../docs/input-schema.md),
so they double as templates for your own data:

```csv
rna_id,position,nucleotide,reactivity,structure
Pre-Q1_riboswitch,1,A,0.19,(
```

| File | RNAs | Nucleotides | Use it for |
| --- | ---: | ---: | --- |
| [`data/demo_single_rna.csv`](data/demo_single_rna.csv) | 1 | 34 | Reading every row by eye. Too small for cross-validation — `pipeline_steps.py` stops after featurizing and explains why |
| [`data/demo_rnas.csv`](data/demo_rnas.csv) | 18 | 3,647 | The full pipeline, including grouped cross-validation |

**Provenance.** Both are subsets of `data/example/weeks_set/`, the Weeks lab
benchmark set that ships with this repository (BSD-2-Clause) — real measured
SHAPE reactivities and real reference structures, not simulated numbers.
`demo_rnas.csv` is every RNA in that set shorter than 600 nucleotides, which
drops exactly the four ribosomal giants (`ecoli_16S`, `ecoli_23S`, `cdiff_16S`,
`hvol_16S`) that are two thirds of the nucleotides between them.
`demo_single_rna.csv` is the smallest RNA in the set.

About 2% of the reactivity values are missing, which is deliberate: it keeps
the [missing-value report](../docs/missing-values.md) meaningful instead of
empty. `std_err` is omitted because it is absent for every row of the source
data, and an all-empty column teaches nothing.

Regenerate them from the shipped source data at any time:

```python
import probemap
p = probemap.read_shape_dot_pair("data/example/weeks_set/weeks_set.shape",
                                 "data/example/weeks_set/weeks_set.dot")
cols = ["rna_id", "position", "nucleotide", "reactivity", "structure"]
sizes = p.groupby("rna_id").size()
p[p.rna_id.isin(sizes[sizes < 600].index)][cols].to_csv(
    "examples/data/demo_rnas.csv", index=False)
```

## What `pipeline_steps.py` writes

Into `examples/output/` (git-ignored — regenerate rather than commit):

| File | What it shows |
| --- | --- |
| `01_standard_table.csv` | After ingest. Every reader produces this one shape, so nothing downstream knows the input format |
| `02_labels.csv` | What the model must predict, taken from the **structure** column — never from reactivity, which would make the task circular |
| `03_features.csv` | The design matrix actually handed to the model |
| `03_missing_value_report.txt` | What was filled with `0.0`, and what that distorts |
| `04_fold_assignments.csv` | Which RNA was held out in which fold |
| `05_fold_metrics.csv` | Per-fold scores for model *and* baseline |
| `06_oof_predictions.csv` | A score for every nucleotide, from a model that never saw its RNA |
| `07_comparison.csv` | The summary table |

## A result worth understanding

The margin over the baseline grows with the amount of data. Measured on
`GroupKFold(n_splits=5)` with `reactivity` + `seqcontext`, scikit-learn 1.7.2:

| Dataset | Nucleotides | Model | Baseline | Margin |
| --- | ---: | ---: | ---: | ---: |
| 8 smallest RNAs | 616 | 0.7292 | 0.7523 | **−0.0231** |
| `demo_rnas.csv` (18 RNAs) | 3,647 | 0.7967 | 0.7756 | **+0.0211** |
| Full `weeks_set` (22 RNAs) | 11,070 | 0.8432 | 0.7752 | **+0.0680** |

On only 616 nucleotides the trained model **loses** to a fixed reactivity
threshold that learns nothing at all. That is not a bug in the package, and it
is the reason every result in this project is reported against that baseline on
the identical split: a model that cannot beat one line of arithmetic has not
earned the complexity.

For the headline numbers on the full dataset, and for Task B, see
[docs/results.md](../docs/results.md).
