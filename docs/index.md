# probemap

Modular machine-learning toolkit for RNA chemical-probing data
(SHAPE-MaP, RING-MaP, RNP-MaP).

`probemap` turns raw per-nucleotide probing data into a **feature table** you can
train a classifier on. Features come from independent, swappable *feature
modules*; you pick any subset, and the table they produce is a plain
`pandas.DataFrame` (or a CSV, from the command line).

!!! warning "Read this before you trust a number"
    `featurize()` fills every missing value with `0.0`. For reactivity that is
    not a neutral placeholder — **0 is positive evidence of base pairing**, so
    the fill plants a fake paired-looking signal exactly where the experiment
    was uninformative. See [Missing values](missing-values.md). This is the one
    page you should not skip.

## The pipeline

Two tasks, one pipeline: they differ only in what they read and what a label
means. From `featurize()` onward the code is identical.

![The probemap pipeline](assets/pipeline-light.svg#only-light)
![The probemap pipeline](assets/pipeline-dark.svg#only-dark)

## What works today

| Stage | Status |
| --- | --- |
| Data ingestion ([`probemap.io`](api.md)) | ShapeMapper2 profiles, RingMapper `.corrs`, `.shape`/dot-bracket pairs, `.ct` structures, generic CSV/TSV |
| Feature modules `reactivity`, `seqcontext`, `ringcorr`, `diffreact` | See [Feature modules](features.md) |
| Label derivation ([`probemap.labels`](api.md)) | Task A, from `.ct` or a dot-bracket column |
| [`featurize()`](api.md) orchestrator | Including the missing-value accounting |
| [Command line](cli.md) (`probemap-featurize`) | All three input modes |
| `train()` | scikit-learn, plus optional AutoGluon |
| `ensemble()` | Weighted averaging over per-module models |
| `evaluate()` | Grouped by `rna_id`, AUROC + AUPRC, leakage checked per fold |
| Reactivity-threshold baseline | `ReactivityThresholdBaseline`, with a direction check |
| Task B (binding-site) | Runs end to end from Python; the CLI cannot reach it yet |
| QC / batch-effect diagnostic (`probemap.qc`) | Optional, standalone |

!!! warning "Running is not the same as working"
    On **Task B the trained model does not beat the trivial baseline** — 0.73
    against 0.77 AUROC. The pipeline is demonstrated on that task, not
    validated. [Project status](status.md) gives the numbers for both tasks
    and says where each one is weak.

## Install

```bash
pip install .
```

Or straight from GitHub, which is verified in a clean virtualenv:

```bash
pip install git+https://github.com/wjarret/probemap.git
```

See [Installation](installation.md).

## 60-second example

```bash
probemap-featurize \
  --profile data/example/rnasep/example1_rnasep_profile.txt \
  --rings   data/example/rnasep/example1-rnasep.corrs \
  --ct      data/example/rnasep/RNaseP.ct \
  --rna-id  rnasep \
  --out     features.csv
```

```python
import probemap

profiles = probemap.read_shapemapper_profile(
    "data/example/rnasep/example1_rnasep_profile.txt", rna_id="rnasep"
)
rings = probemap.read_ringmapper_corrs(
    "data/example/rnasep/example1-rnasep.corrs", rna_id="rnasep"
)
labels = probemap.paired_labels_from_ct(
    profiles, "data/example/rnasep/RNaseP.ct"
)

result = probemap.featurize(profiles, task="paired", rings=rings, labels=labels)
print(result.report)          # what was filled in, and what it may distort
result.frame().to_csv("features.csv", index=False)
```

Full walkthrough: [Quickstart](quickstart.md).

## Where to go next

- **[Installation](installation.md)** — what actually installs, and what doesn't.
- **[Quickstart](quickstart.md)** — runnable commands against the shipped example data.
- **[Generic CSV/TSV schema](input-schema.md)** — the lowest-friction way to get your own data in.
- **[Missing values](missing-values.md)** — the `0.0` fill and its scientific hazard.
- **[Feature modules](features.md)** — every column the three modules produce.
- **[CLI reference](cli.md)** — every flag.
- **[API reference](api.md)** — generated from the source docstrings.

## License

MIT. See `LICENSE` in the repository.
