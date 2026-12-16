# Quickstart

Every command on this page was executed against the example data in
`data/example/`, and the output shown is what it actually printed. Run them from
the repository root.

If you have not installed the package yet, see [Installation](installation.md);
you can also run everything below with `python3 -m probemap.cli` instead of
`probemap-featurize`.

## 1. A single RNA, all three Task A modules

RNase P, with a reactivity profile, RING-MaP correlations, and a reference
structure for labels:

```bash
probemap-featurize \
  --profile data/example/rnasep/example1_rnasep_profile.txt \
  --rings   data/example/rnasep/example1-rnasep.corrs \
  --ct      data/example/rnasep/RNaseP.ct \
  --rna-id  rnasep \
  --out     features_rnasep.csv
```

Progress goes to stderr, the missing-value report to stdout:

```console
Loaded 325 nucleotides across 1 RNA(s): rnasep
Labels: 325 labeled nucleotides: 202 paired (62.2%), 123 unpaired (37.8%)
Loaded 39 RING-MaP correlation(s) for 'rnasep'
Built 33 feature column(s) from module(s): reactivity, seqcontext, ringcorr
Wrote features_rnasep.csv (325 rows)
====================================================================
MISSING-VALUE REPORT
====================================================================
Filled 604 missing cell(s) with 0.0.
Affected 272 of 325 nucleotides (83.7%).

Per feature column:
  ring_max_z                             272  (83.7%)
  ring_mean_partner_distance             272  (83.7%)
  reactivity_norm                         30  (9.2%)
  reactivity_std_err                      30  (9.2%)

WHAT THIS MAY DISTORT:
  - Filling with 0 is a placeholder, not an imputation strategy. ...
====================================================================
```

Read that report before you use the table — see [Missing values](missing-values.md).

The output CSV has 37 columns: three index columns, the label, and 33 features.

```
rna_id,position,nucleotide,paired,reactivity_norm,reactivity_std_err,
seq_-3_A,...,seq_+3_U,ring_degree,ring_max_z,ring_mean_partner_distance
```

## 2. A 22-RNA labeled benchmark, without RING data

The patteRNA "weeks set" ships reactivities and dot-bracket reference
structures for 22 RNAs. There is no RING-MaP data here, so request only the two
modules that do not need it:

```bash
probemap-featurize \
  --shape   data/example/weeks_set/weeks_set.shape \
  --dot     data/example/weeks_set/weeks_set.dot \
  --modules reactivity seqcontext \
  --out     features_weeks.csv
```

```console
Loaded 11070 nucleotides across 22 RNA(s): 5S_rRNA_ecoli, 5domain_16S_rRNA_ecoli, ...
Labels: 11070 labeled nucleotides: 6558 paired (59.2%), 4512 unpaired (40.8%)
Built 30 feature column(s) from module(s): reactivity, seqcontext
Wrote features_weeks.csv (11070 rows)
```

!!! note "Why not the default module set here?"
    The Task A default is `reactivity, seqcontext, ringcorr`. Asking for
    `ringcorr` without `--rings` is an error, by design:

    ```
    error: The 'ringcorr' feature module needs RING-MaP correlation data, but
    none was supplied. Pass a correlation table loaded with
    probemap.io.read_ringmapper_corrs(path) as featurize(..., rings=...), or
    drop 'ringcorr' from the module list. (On the command line: --rings PATH.)
    ```

## 3. Your own data

The [generic CSV/TSV schema](input-schema.md) is the shortest path in. Four
required columns:

```csv
rna_id,position,nucleotide,reactivity,std_err,structure
demo,1,G,0.02,0.01,(
demo,2,C,0.05,0.01,(
demo,3,A,1.84,0.21,.
demo,4,U,2.10,0.30,.
demo,5,G,,,.
demo,6,C,0.03,0.01,)
demo,7,G,0.01,0.01,)
```

```bash
probemap-featurize --table demo.csv --modules reactivity seqcontext \
  --window 1 --out demo_features.csv
```

```console
Loaded 7 nucleotides across 1 RNA(s): demo
Labels: 7 labeled nucleotides: 4 paired (57.1%), 3 unpaired (42.9%)
Built 14 feature column(s) from module(s): reactivity, seqcontext
Wrote demo_features.csv (7 rows)
```

Because the table carried a `structure` column, labels came along for free.

## 4. The same thing from Python

```python
import probemap

# 1. Ingest
profiles = probemap.read_shapemapper_profile(
    "data/example/rnasep/example1_rnasep_profile.txt", rna_id="rnasep"
)
rings = probemap.read_ringmapper_corrs(
    "data/example/rnasep/example1-rnasep.corrs", rna_id="rnasep"
)

# 2. Labels from the reference structure
labels = probemap.paired_labels_from_ct(profiles, "data/example/rnasep/RNaseP.ct")
print(probemap.label_summary(labels))
# 325 labeled nucleotides: 202 paired (62.2%), 123 unpaired (37.8%)

# 3. Featurize
result = probemap.featurize(profiles, task="paired", rings=rings, labels=labels)

print(result.modules)            # ['reactivity', 'seqcontext', 'ringcorr']
print(result.features.shape)     # (325, 33)
print(result.norm_factors)       # {'rnasep': <boxplot normalization factor>}
print(result.report)             # the missing-value report

# 4. Use it
df = result.frame()              # index + labels + features in one DataFrame
df.to_csv("features.csv", index=False)
```

`featurize()` returns a [`FeatureTable`](api.md) with:

| Attribute | What it is |
| --- | --- |
| `.features` | the numeric feature columns |
| `.index` | `rna_id`, `position`, `nucleotide` for the same rows |
| `.labels` | the label `Series`, when you supplied one |
| `.report` | the [`MissingValueReport`](api.md) |
| `.modules` | which modules ran, in order |
| `.norm_factors` | per-RNA reactivity normalization factor |
| `.frame()` | all of the above concatenated into one `DataFrame` |

## 5. Tuning the feature set

```python
result = probemap.featurize(
    profiles,
    modules=["reactivity", "seqcontext", "ringcorr"],
    rings=rings,
    options={
        "seqcontext": {"window": 5},                  # +/-5 nt -> 44 columns
        "reactivity": {"include_std_err": False},     # drop the std_err column
        "ringcorr": {"z_threshold": 4.0,              # only strong correlations
                     "positive_only": True},
    },
    fill_value=-1.0,                                  # see "Missing values"
)
```

See [Feature modules](features.md) for every option each module accepts.

## What happens next

Train and score a model, grouped by RNA so no RNA spans both sides of a
split:

```python
import probemap

model = probemap.train(
    features, modules=["reactivity", "seqcontext"], backend="sklearn", fit=False
)
report = probemap.evaluate(model, features)
print(report.format())
```

`evaluate()` splits by `rna_id` for you and refuses an ungrouped splitter, so
the leak that inflates every score on this kind of data is not something you
have to remember to avoid.

Always read the result against the trivial baseline, which `probemap` ships
for exactly this purpose:

```python
baseline = probemap.ReactivityThresholdBaseline()
print(probemap.compare({
    "model": report,
    "baseline": probemap.evaluate(baseline, features),
}))
```

On Task A the model clears the baseline by about 0.07 AUROC. On Task B it does
not clear it at all — see [Project status](status.md) for what that means.
