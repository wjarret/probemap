# probemap

[![CI](https://github.com/wjarret/probemap/actions/workflows/ci.yml/badge.svg)](https://github.com/wjarret/probemap/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Modular machine-learning toolkit for RNA chemical-probing data
(SHAPE-MaP, RING-MaP, RNP-MaP).

| | |
| --- | --- |
| **Documentation** | <https://wjarret.github.io/probemap/> · or read [`docs/`](docs/) in this repo |
| **Install** | `pip install git+https://github.com/wjarret/probemap.git` — see [why not PyPI](#why-this-is-not-on-pypi) |
| **Results report** | [Results and verification](docs/results.md) — every measured number, and how it was checked |
| **Start here** | [`examples/getting_started.py`](examples/getting_started.py) — the whole pipeline in 30 seconds |
| **AI workflow** | [AI_USAGE.md](AI_USAGE.md) — how this was built with coding agents, including what went wrong |

## What it does, and who it is for

RNA chemical probing measures how reactive each nucleotide is to a chemical
reagent — a readout of local structure and protein contact. Turning those raw
per-nucleotide measurements into something a classifier can learn from means
normalizing reactivity, pulling in sequence context, summarizing correlated
positions, and keeping all of it aligned across several file formats. That
plumbing gets rewritten, slightly differently, in every lab.

`probemap` does it once. It turns raw probing data into a **feature table** you
can train on, from independent **swappable modules** — normalized reactivity,
local sequence context, RING-MaP correlation summaries, differential reactivity
— and you pick any subset. Input goes in as ShapeMapper2 profiles, RingMapper
correlations, `.shape`/dot-bracket pairs, `.ct` files, or a
[generic CSV/TSV](docs/input-schema.md); output comes out as a `pandas`
DataFrame or a CSV. From there `train()`, `evaluate()` and `ensemble()` run
cross-validation **grouped by RNA**, scored against a documented baseline.

**It is for** anyone with chemical-probing data who wants ML features without
writing the ingest-and-normalize layer again: RNA structural biologists,
computational biologists benchmarking a structure predictor, and students who
need a worked, honest end-to-end example of the task.

It implements two tasks:

- **Task A — is this nucleotide base-paired?** Works, and beats its baseline.
- **Task B — is this nucleotide a protein binding site or reactive site?** Runs end to end on
  real data, and **loses to its baseline.** That is reported, not hidden.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="docs/assets/pipeline-dark.svg">
    <img src="docs/assets/pipeline-light.svg" width="100%"
         alt="The probemap pipeline. Task A (what is base-paired?) reads
              ShapeMapper2 profiles, RingMapper correlations, .ct/.shape/.dot
              structures or any CSV; Task B (where does protein bind?) reads
              RNP-MaP tables and an in-cell/cell-free SHAPE-MaP pair. Every
              reader emits the same standard table of rna_id, position,
              nucleotide, reactivity and std_err, and each task derives its own
              labels. From featurize() onward both tasks run identical code:
              four swappable feature modules, train() on scikit-learn or
              AutoGluon, and evaluate() under cross-validation grouped by
              rna_id. Task A scores AUROC 0.85 against a 0.78 baseline; Task B
              scores 0.73 against a 0.77 baseline, which the baseline wins.">
  </picture>
</p>

**Scope today:** the whole path in the diagram above runs — ingestion, four
feature modules, label derivation, `featurize()`, a CLI, `train()`,
`ensemble()` and `evaluate()`. Both tasks have been run end to end on real
data. What that does **not** mean is that the results are good: on Task B a
reactivity threshold that learns nothing still beats the trained model. See
[docs/status.md](docs/status.md) for built vs. specified-only, and
[docs/results.md](docs/results.md) for every measured number.

## Install

```bash
pip install git+https://github.com/wjarret/probemap.git
```

Or from a clone, which also gets you the example data and scripts:

```bash
git clone https://github.com/wjarret/probemap.git
cd probemap
pip install .
```

Verify:

```bash
python3 -c "import probemap; print(probemap.__version__)"
probemap-featurize --help
```

Commands here use `python3`, which is what macOS and most Linux installs
provide; a bare `python` often does not exist there. On Windows, and inside an
activated virtualenv on any platform, use `python`.

Requires Python 3.10+. Core dependencies are `numpy`, `pandas` and
`scikit-learn`; `pip install ".[autogluon]"` adds the optional AutoGluon
backend, `".[docs]"` the documentation toolchain, `".[dev]"` the test suite.

### Why this is not on PyPI

The GitHub install above is the supported path, and it is verified in a clean
virtualenv on every release: the built wheel carries the package, imports
cleanly, installs the `probemap-featurize` console script, and runs the full
pipeline.

It is deliberately not published to PyPI. This is a course project at version
0.0.1 whose scientific results are **not validated** — Task B currently loses to
its own baseline. Claiming the `probemap` name on a public index would advertise
it as ready-to-use scientific software that it is not, and an installable
package is a stronger implicit claim than a repository. The packaging itself is
complete and PyPI-ready; publishing is a deliberate hold, not a missing step.

## Quickstart

More examples, and small ready-to-run datasets in the generic CSV schema, are
in **[`examples/`](examples/)** — including
[`pipeline_steps.py`](examples/pipeline_steps.py), which saves the output of
every pipeline stage so you can inspect what each one did.

### Example 1 — the whole pipeline, one command

The fastest way in. Reads the shipped 22-RNA dataset, builds features, trains a
model, cross-validates it grouped by RNA, and scores it against the baseline:

```bash
python3 examples/getting_started.py
```

```
[1] Read the data
    11,070 nucleotides across 22 RNA(s)

[2] Derive the labels
    11070 labeled nucleotides: 6558 paired (59.2%), 4512 unpaired (40.8%)

[3] Build the feature table
    11,070 rows x 34 feature column(s) from module(s): reactivity, seqcontext

[4] Cross-validate, grouped by RNA
    5-fold GroupKFold, grouped by rna_id (22 groups)

[5] Compare them on identical folds
                             AUROC      sd    AUPRC
    model                   0.8432  0.0110   0.8770
    baseline                0.7752  0.0198   0.7865

    leakage checked: True (no RNA appears on both sides of a fold)
    The model beats the baseline by +0.0680 AUROC.
```

Captured on scikit-learn 1.7.2. The baseline is identical on any version,
because the split is unshuffled; the *model* figure moves by about 0.001 with
scikit-learn's own version (0.8420 on 1.10.0, so +0.0668). See the
[reproducibility caveat](docs/results.md#a-caveat-on-reproducibility).

Try `--modules reactivity` to see a single module alone fall back to roughly
baseline performance, or `--out features.csv` to keep the table.

### Example 2 — featurizing one RNA from raw files

Three different file formats, joined on the nucleotide coordinate, from the
command line:

```bash
probemap-featurize \
  --profile data/example/rnasep/example1_rnasep_profile.txt \
  --rings   data/example/rnasep/example1-rnasep.corrs \
  --ct      data/example/rnasep/RNaseP.ct \
  --rna-id  rnasep \
  --out     features.csv
```

```
Loaded 325 nucleotides across 1 RNA(s): rnasep
Labels: 325 labeled nucleotides: 202 paired (62.2%), 123 unpaired (37.8%)
Loaded 39 RING-MaP correlation(s) for 'rnasep'
Built 33 feature column(s) from module(s): reactivity, seqcontext, ringcorr
Wrote features.csv (325 rows)
```

The same thing from Python:

```python
import probemap

profiles = probemap.read_shapemapper_profile(
    "data/example/rnasep/example1_rnasep_profile.txt", rna_id="rnasep"
)
rings = probemap.read_ringmapper_corrs(
    "data/example/rnasep/example1-rnasep.corrs", rna_id="rnasep"
)
labels = probemap.paired_labels_from_ct(profiles, "data/example/rnasep/RNaseP.ct")

result = probemap.featurize(profiles, task="paired", rings=rings, labels=labels)
print(result.report)                      # what was filled, and what it distorts
result.frame().to_csv("features.csv", index=False)
```

`probemap-featurize` is equivalent to `python3 -m probemap.cli`, which also works
from a source checkout with `src/` on `PYTHONPATH`.

### Example 3 — Task B on real RNP-MaP data

Downloads GEO GSE152483, regenerates binding-site labels, and runs
leave-one-RNA-out cross-validation:

```bash
PYTHONPATH=src python3 scripts/taskb_demo.py --data-dir /tmp/gse152483 --download
```

This is the example that reports a **negative** result. See
[docs/results.md](docs/results.md).

## Your own data

The generic CSV/TSV schema is the shortest path in — four required columns,
`rna_id`, `position`, `nucleotide`, `reactivity`:

```csv
rna_id,position,nucleotide,reactivity,std_err,structure
demo,1,G,0.02,0.01,(
demo,2,C,0.05,0.01,(
demo,3,A,1.84,0.21,.
```

```bash
probemap-featurize --table demo.csv --modules reactivity seqcontext --out out.csv
```

Full schema, optional columns and validation rules:
**[docs/input-schema.md](docs/input-schema.md)**.

## Statistical methods implemented

| Method | Where | Reference |
| --- | --- | --- |
| **Boxplot ("2–8%") reactivity normalization** — outlier-robust scale factor, implemented to match ShapeMapper2's `find_boxplot_factor` including its `<100`-nucleotide branch | `features/reactivity.py` | Smola et al. 2015, *Nat Protoc* [10.1038/nprot.2015.103](https://doi.org/10.1038/nprot.2015.103) |
| **SHAPE-MaP** mutational-profiling data model (reactivity, std. error, read depth) | `io.py` | Siegfried et al. 2014, *Nat Methods* [10.1038/nmeth.3029](https://doi.org/10.1038/nmeth.3029) |
| **RING-MaP correlation summaries** — pairwise correlations collapsed to per-nucleotide degree, max *Z*, mean partner distance | `features/ringcorr.py` | Homan et al. 2014, *PNAS* [10.1073/pnas.1407306111](https://doi.org/10.1073/pnas.1407306111) |
| **RNP-MaP binding-site calling** — per-nucleobase thresholds on SDA+UV vs. UV-alone, regenerating the published site calls | `scripts/rnpmap_call_sites.py` | Weidmann et al. 2021, *Nat Biotechnol* [10.1038/s41587-020-0709-7](https://doi.org/10.1038/s41587-020-0709-7) |
| **Differential reactivity** — in-cell vs. cell-free difference, smoothed and *z*-scored | `features/diffreact.py` | Standard ΔSHAPE construction |
| **Grouped cross-validation** — folds split by `rna_id`, never by nucleotide, because nucleotides within one RNA are not independent | `evaluate.py` | `GroupKFold` / `StratifiedGroupKFold`, scikit-learn |
| **AUROC and AUPRC** — AUPRC reported against **prevalence** as its chance level, not 0.5 | `evaluate.py` | Saito & Rehmsmeier 2015, *PLoS ONE* [10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432) |
| **Histogram gradient boosting** (default) and random forest backends | `train.py` | `HistGradientBoostingClassifier`, scikit-learn |
| **Simplex-constrained ensemble weights** — non-negative weights summing to 1, by projected proximal gradient | `ensemble.py` | Duchi et al. 2008, *ICML*, "Efficient projections onto the ℓ1-ball" |
| **Two-sample Kolmogorov–Smirnov test** — batch-effect diagnostic, exact survival function | `qc.py` | Press et al., *Numerical Recipes*, §14.3 |
| **Reactivity-threshold baseline** — fixed cutoff at 0.4 normalized reactivity, the conventional "unreactive, probably paired" line | `baseline.py` | SHAPE-MaP convention, Smola et al. 2015 |

## How correctness was checked

The package was written by AI coding agents, so "it runs" was explicitly not
accepted as the standard. Each claim below is reproducible:

- **Independent recomputation.** `scripts/smoke_check.py` runs **40 checks**
  using only numpy and pandas, recomputing sequence context, RING degree, labels
  and the normalization factor **from the raw files** rather than by calling
  `probemap`'s own helpers — so a bug cannot hide behind the check meant to
  catch it.
- **Against an external reference.** Normalized reactivities match
  ShapeMapper2's own `Norm_profile` column to **4.99e-07**, its
  six-significant-figure rounding floor. Task A labels match column 5 of the
  `.ct` file with **0/325** disagreements. This check caught a real bug: the
  original normalization was off by a factor of 2.206 in a way correlated with
  RNA length, which would have sat directly across the cross-validation
  boundary.
- **Bug injection.** The checks were verified *capable of failing*. Five bugs
  were injected one at a time into the smoke check — each turned it red, all
  files restored byte-identical. Reverting the `evaluate()` leak fix turns 3 of
  its 4 regression tests red.
- **A leakage positive control.** Task B ships a deliberately circular model; it
  scores **0.9856** against 0.7272 for the real one. That contrast is what
  distinguishes a result from a tautology.
- **667 tests**, green on dependency sets from scikit-learn 1.0.2 through
  1.10.0 and on a CI matrix of 3 operating systems × Python 3.10–3.13. A few
  skip where an optional backend is absent; one is a documented `xfail`.

```bash
pip install ".[dev]"
pytest                               # 667 tests
PYTHONPATH=src python3 scripts/smoke_check.py    # 40 independent checks
```

Full detail, including the reproducibility caveat about fold shuffling across
scikit-learn versions: **[docs/results.md](docs/results.md)**.

## ⚠️ Missing values are filled with zero

`featurize()` replaces every missing value with `0.0` and reports what it
filled. This is a **placeholder, not an imputation strategy**, and it has a real
scientific hazard: reactivity 0 means "unreactive", which is evidence a
nucleotide is base-paired. Filling missing reactivity with 0 therefore plants a
fake paired-looking signal exactly where the experiment was uninformative — and
in ShapeMapper2 profiles those positions cluster systematically at the RNA ends.

Read **[docs/missing-values.md](docs/missing-values.md)** before you trust any
Task A number.

## Documentation

Full documentation: **<https://wjarret.github.io/probemap/>**, published from
[`docs/`](docs/) by the [Docs workflow](.github/workflows/docs.yml) on every push
to `main`. Every page is also readable directly in this repository.

Build it locally:

```bash
pip install -e ".[docs]"
mkdocs serve        # http://127.0.0.1:8000
```

| Page | |
| --- | --- |
| [Installation](docs/installation.md) | What installs, what doesn't, and why |
| [Quickstart](docs/quickstart.md) | Runnable examples against the shipped data |
| [Results and verification](docs/results.md) | **Every measured number, and how it was checked** |
| [Generic CSV/TSV schema](docs/input-schema.md) | Getting your own data in |
| [Other formats](docs/input-formats.md) | ShapeMapper2, RingMapper, `.shape`/`.dot`, `.ct` |
| [Missing values](docs/missing-values.md) | The zero-fill hazard |
| [Feature modules](docs/features.md) | Every column, every option |
| [Datasets](docs/datasets.md) | Provenance, licensing and verification of every dataset |
| [CLI reference](docs/cli.md) | Every flag |
| [API reference](docs/api.md) | Generated from docstrings |
| [Project status](docs/status.md) | Built vs. specified-only |

## Credits

This package is built on other people's data and software.

**Example data redistributed in this repository**

| Data | Source | Licence |
| --- | --- | --- |
| `data/example/rnasep/` — RNase P profile, RING correlations, `.ct` | [Weeks-UNC/RNAvigate](https://github.com/Weeks-UNC/RNAvigate) example data | MIT |
| `data/example/weeks_set/` — 22-RNA `.shape` / `.dot` benchmark set | Weeks lab benchmark set | BSD-2-Clause |

**Data downloaded at runtime, not redistributed**

- **GEO [GSE152483](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152483)**
  (RNP-MaP; Weidmann et al. 2021, PMID 33077962). `scripts/taskb_demo.py`
  fetches it from NCBI on request. It carries no explicit licence, so it is
  linked and downloaded rather than vendored. See
  [docs/datasets.md](docs/datasets.md).

**Software and file formats**

- **ShapeMapper2** (Weeks lab) — profile format, and the reference
  `find_boxplot_factor` implementation this package's normalization is
  validated against.
- **RingMapper** (Weeks lab) — `.corrs` correlation format.
- **scikit-learn**, **numpy**, **pandas** — modeling and data handling.
- **AutoGluon** — optional second training backend.
- **MkDocs** + **Material for MkDocs** + **mkdocstrings** — documentation site.

Method references are listed in
[Statistical methods implemented](#statistical-methods-implemented) above.

## AI usage

Built with agentic coding tools. The real workflow, the division of labour, the
verification standard, and several things that went wrong — including a check of
mine that was incapable of failing — are in **[AI_USAGE.md](AI_USAGE.md)**.

Supporting records written as the work happened: [BUILD_LOG.md](BUILD_LOG.md)
(session narrative and design decisions) and [AGENT_LOG.md](AGENT_LOG.md)
(per-agent assignments, findings and open items).

## License

MIT. See [LICENSE](LICENSE).
