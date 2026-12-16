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

**Scope today:** this milestone implements the **Task A (paired vs. unpaired)
featurization path** — ingestion, three feature modules, label derivation,
`featurize()`, and a CLI. Model training, ensembling and evaluation are
specified in `SPEC.md` but **not implemented**. See
[docs/status.md](docs/status.md).

## Install

```bash
git clone https://github.com/wjarret/probemap.git
cd probemap
pip install .
```

> [!WARNING]
> `pip install git+https://github.com/wjarret/probemap.git` — the install
> command in `SPEC.md` — **does not work yet, and fails silently.** Only the
> project scaffold has been pushed; `src/` is still untracked, so pip builds an
> empty wheel and reports success, after which `import probemap` raises
> `ModuleNotFoundError`. Commit and push `src/` to fix it. Details and the
> verification in [docs/installation.md](docs/installation.md).

Verify:

```bash
python -c "import probemap; print(probemap.__version__)"
probemap-featurize --help
```

## 60-second quickstart

Against the example data in `data/example/` (also still untracked — see the warning above):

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
