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

## What works today

This milestone implements the **Task A (paired vs. unpaired) featurization
path**, end to end:

| Stage | Status |
| --- | --- |
| Data ingestion ([`probemap.io`](api.md)) | Implemented — ShapeMapper2 profiles, RingMapper `.corrs`, `.shape`/dot-bracket pairs, `.ct` structures, generic CSV/TSV |
| Feature modules `reactivity`, `seqcontext`, `ringcorr` | Implemented — see [Feature modules](features.md) |
| Feature module `diffreact` | **Not implemented** (Task B) |
| Label derivation ([`probemap.labels`](api.md)) | Implemented for Task A |
| [`featurize()`](api.md) orchestrator | Implemented |
| [Command line](cli.md) (`probemap-featurize`) | Implemented |
| `train()`, `ensemble()`, `evaluate()` | **Not implemented** |
| Task B (binding-site) | **Not implemented** |
| QC / batch-effect diagnostic (`probemap.qc`) | Implemented — optional, standalone |

There is no model training in this package yet. `probemap` currently takes you
*up to* the feature table and stops. See [Project status](status.md) for the
full boundary between what is built and what is only specified.

## Install

```bash
pip install .
```

See [Installation](installation.md) — including an important caveat about the
`pip install git+https://...` form, which **does not currently work** for this
repository.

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
