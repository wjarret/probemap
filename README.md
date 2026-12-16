# probemap

[![CI](https://github.com/wjarret/probemap/actions/workflows/ci.yml/badge.svg)](https://github.com/wjarret/probemap/actions/workflows/ci.yml)

Modular machine-learning toolkit for RNA chemical-probing data
(SHAPE-MaP, RING-MaP, RNP-MaP).

`probemap` turns raw per-nucleotide probing data into a **feature table** you
can train a classifier on. Features come from independent, swappable modules —
normalized reactivity, local sequence context, RING-MaP correlation summaries —
and you pick any subset. Input goes in as ShapeMapper2 profiles, RingMapper
correlations, `.shape`/dot-bracket pairs, or a
[generic CSV/TSV](docs/input-schema.md); output comes out as a `pandas`
DataFrame or a CSV.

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
`AGENT_LOG.md` for every measured number.

## Install

```bash
git clone https://github.com/wjarret/probemap.git
cd probemap
pip install .
```

Installing straight from GitHub also works, and is verified in a clean
virtualenv on every release:

```bash
pip install git+https://github.com/wjarret/probemap.git
```

Verify:

```bash
python -c "import probemap; print(probemap.__version__)"
probemap-featurize --help
```

## 60-second quickstart

Against the example data in `data/example/`, which ships with the repository:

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

`probemap-featurize` is equivalent to `python -m probemap.cli`, which also works
from a source checkout with `src/` on `PYTHONPATH`.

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

Full docs live in [`docs/`](docs/) and build with MkDocs:

```bash
pip install -e ".[docs]"
mkdocs serve        # http://127.0.0.1:8000
```

| Page | |
| --- | --- |
| [Installation](docs/installation.md) | What installs, what doesn't, and why |
| [Quickstart](docs/quickstart.md) | Runnable examples against the shipped data |
| [Generic CSV/TSV schema](docs/input-schema.md) | Getting your own data in |
| [Other formats](docs/input-formats.md) | ShapeMapper2, RingMapper, `.shape`/`.dot`, `.ct` |
| [Missing values](docs/missing-values.md) | The zero-fill hazard |
| [Feature modules](docs/features.md) | Every column, every option |
| [CLI reference](docs/cli.md) | Every flag |
| [API reference](docs/api.md) | Generated from docstrings |
| [Project status](docs/status.md) | Built vs. specified-only |

## AI usage

See [AI_USAGE.md](AI_USAGE.md).

## License

MIT. See [LICENSE](LICENSE).
