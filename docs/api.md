# API reference

Generated from the source docstrings. Most names are importable straight from
the top-level package:

```python
import probemap

probemap.read_shapemapper_profile(...)
probemap.featurize(...)
```

A few are available only from their own module — `normalize_base`,
`paired_from_structure_string`, and everything in `probemap.qc`:

```python
from probemap import qc
from probemap.labels import paired_from_structure_string
```

---

## `probemap.featurize`

The orchestrator: runs the requested feature modules and accounts for every
missing value it fills.

::: probemap.featurize
    options:
      members:
        - featurize
        - FeatureTable
        - MissingValueReport

---

## `probemap.io`

Readers that turn raw chemical-probing files into the standard per-nucleotide
table. See [Other supported formats](input-formats.md) for worked examples.

::: probemap.io
    options:
      members:
        - read_shapemapper_profile
        - read_ringmapper_corrs
        - read_shape_file
        - read_dot_bracket
        - read_shape_dot_pair
        - read_ct
        - read_generic_table
        - normalize_base

---

## `probemap.labels`

Task A label derivation from reference secondary structures.

::: probemap.labels
    options:
      members:
        - paired_labels_from_ct
        - paired_labels_from_table
        - paired_from_structure_string
        - label_summary

---

## `probemap.features`

The feature-module registry. See [Feature modules](features.md) for what each
module produces.

::: probemap.features
    options:
      members:
        - available_modules
        - get_module
        - default_modules
        - register_module

### The module contract

::: probemap.features.base
    options:
      members:
        - FeatureModule
        - FeatureContext

### `reactivity`

::: probemap.features.reactivity
    options:
      members:
        - ReactivityModule
        - normalize_profile
        - boxplot_norm_factor

### `seqcontext`

::: probemap.features.seqcontext
    options:
      members:
        - SeqContextModule

### `ringcorr`

::: probemap.features.ringcorr
    options:
      members:
        - RingCorrModule

---

## `probemap.errors`

Every error raised deliberately by `probemap` derives from `ProbemapError`, so
you can catch the whole family at once.

::: probemap.errors
    options:
      members:
        - ProbemapError
        - ParseError
        - MissingInputError
        - UnknownModuleError

---

## `probemap.qc`

An **optional, standalone** QC diagnostic (SPEC 5.2): do reactivity
distributions differ systematically across reagent or batch groups? If reagent
identity correlates with the label, a model can score well by learning *which
reagent was used* rather than any structural biology.

Nothing here runs unless you call it — it is deliberately not wired into
`featurize()` or any required code path, and it does not modify the table you
hand it.

```python
from probemap import qc

report = qc.check_batch_effects(table, by="reagent")
print(report.format())
```

```
VERDICT: STRONG evidence of a batch effect across 'reagent' -- 1 of 1 pair(s)
flagged. Largest: '1M7' vs 'DMS', KS D=0.570, adjusted p=2.49e-30.
```

It compares each batch's per-nucleotide reactivity distribution against every
other with a two-sample Kolmogorov–Smirnov test, corrects the pairwise p-values
for multiplicity, and grades the effect size. SciPy is used when importable but
is not a declared dependency; a NumPy fallback computes the same statistic, and
the report records which path ran.

::: probemap.qc
    options:
      members:
        - check_batch_effects
        - BatchEffectReport
        - GroupSummary

---

## `probemap.cli`

The command-line entry point. See the [CLI reference](cli.md) for flags.

::: probemap.cli
    options:
      members:
        - main
        - build_parser
