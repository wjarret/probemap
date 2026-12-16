# Feature modules

A feature module is an independent, swappable unit that turns the standard
profile table into a block of numeric feature columns. You request any subset;
`featurize()` runs them in the order you give and concatenates the result.

Modules are **task-agnostic** — they know nothing about whether they are serving
paired-vs-unpaired or binding-site prediction. Only the default *sets* are
task-specific.

```python
probemap.available_modules()
# ['reactivity', 'ringcorr', 'seqcontext']

probemap.DEFAULT_MODULES
# {'paired':       ['reactivity', 'seqcontext', 'ringcorr'],
#  'binding_site': ['reactivity', 'seqcontext', 'diffreact']}
```

| Module | Columns (defaults) | Extra input needed |
| --- | --- | --- |
| [`reactivity`](#reactivity) | 2 | — |
| [`seqcontext`](#seqcontext) | 28 | — |
| [`ringcorr`](#ringcorr) | 3 | RingMapper `.corrs` |
| [`diffreact`](#diffreact) | 3 | a second condition |

The Task A default set (`reactivity`, `seqcontext`, `ringcorr`) therefore
produces **33 feature columns**; the Task B set (`reactivity`,
`seqcontext`, `diffreact`) produces **33** as well.

!!! warning "The `binding_site` default needs a second condition"
    `DEFAULT_MODULES` lists `diffreact` for Task B, and `diffreact` cannot be
    built from one experiment. Pass the comparison table explicitly:

    ```python
    probemap.featurize(in_cell, task="binding_site", second_condition=cell_free)
    ```

    The CLI has no `--second-condition` flag yet, so `--task binding_site`
    fails there with a message saying exactly that. Use the Python API until
    it does.

Options are passed per module, keyed by module name:

```python
probemap.featurize(profiles, modules=["reactivity", "seqcontext"],
                   options={"seqcontext": {"window": 5}})
```

---

## `reactivity`

Normalized per-nucleotide reactivity, plus the standard error that came with it.

**Columns**

| Column | Meaning |
| --- | --- |
| `reactivity_norm` | Reactivity divided by the per-RNA normalization factor |
| `reactivity_std_err` | `std_err` passed through unchanged (omit with `include_std_err=False`) |

**Options**

| Option | Default | Meaning |
| --- | --- | --- |
| `method` | `"boxplot"` | Normalization scheme. Only `"boxplot"` ships. |
| `include_std_err` | `True` | Emit the `reactivity_std_err` column. |

### How boxplot normalization works

The "2–8%" scheme from the SHAPE-MaP pipeline (Smola et al. 2015, *Nat Protoc*,
[doi:10.1038/nprot.2015.103](https://doi.org/10.1038/nprot.2015.103)): discard
high outliers, then divide the profile by the mean of the most reactive band
that survives. Two regimes, chosen by how many usable nucleotides the RNA has:

- **≥ 100 usable nucleotides** — drop values above `Q3 + 1.5 × IQR` as outliers,
  then average the top 10% of what remains.
- **< 100 usable nucleotides** — drop the top 2% of values, then average the
  next 8%.

Normalization is computed **per RNA**, never pooled. A pooled factor would let a
highly reactive RNA rescale a quiet one.

The factors used are reported back to you:

```python
result.norm_factors   # {'rnasep': 1.37, ...}
```

!!! note "RNAs that cannot be normalized"
    If a profile has no usable (finite) values, or the computed factor is `0`,
    the profile is left **un-normalized** rather than producing `inf`/`NaN`
    everywhere, and the RNA is listed in
    `result.report.unnormalizable_rnas`.

!!! info "Only `boxplot` ships"
    SPEC 4.1 leaves room for a `"winsor_zscore"` method. It is not
    implemented; asking for it raises a `ProbemapError` listing the available
    methods.

---

## `seqcontext`

One-hot encoded nucleotide identity in a window around each position.

**Columns** — `seq_{offset}_{base}`, for every offset in `[-window, +window]`
and every base in `A C G U`. The default `window=3` gives 7 offsets × 4 bases =
**28 columns**: `seq_-3_A` … `seq_+3_U`. Offset `+0` is the nucleotide itself.

**Options**

| Option | Default | Meaning |
| --- | --- | --- |
| `window` | `3` | Half-window in nucleotides. `0` encodes the nucleotide itself only (4 columns); `5` gives 44 columns. Must be ≥ 0. |

Two details that matter for correctness:

- **The window never crosses an RNA boundary.** Offsets are taken within each
  `rna_id` group, so position 1 of one RNA does not borrow context from the last
  nucleotide of the previous one.
- **Off-the-end offsets get an all-zero block**, as does an `N` nucleotide. That
  is a genuine "no nucleotide here" encoding, not a missing value, so it is
  written as zero at construction time and is **not** counted in the
  missing-value report.

---

## `ringcorr`

RingMapper reports *pairs* of correlated nucleotides. This module collapses that
pairwise table into three per-nucleotide summary statistics. A correlation
between `i` and `j` contributes to **both** nucleotides.

**Requires** a RingMapper correlation table — `featurize(..., rings=...)` or
`--rings PATH`.

**Columns**

| Column | Meaning |
| --- | --- |
| `ring_degree` | Number of significant partners |
| `ring_max_z` | Strongest partner correlation (max `Zij`) |
| `ring_mean_partner_distance` | Mean `\|i - j\|` over partners |

**Options**

| Option | Default | Meaning |
| --- | --- | --- |
| `z_threshold` | `None` | Keep only correlations with `zij >= threshold`. |
| `positive_only` | `False` | Keep only positive-sign correlations. |

!!! danger "Most nucleotides have no partners"
    A nucleotide with no correlated partners gets `ring_degree = 0` — a true
    measurement. But `ring_max_z` and `ring_mean_partner_distance` are genuinely
    **undefined** for it, so they are left NaN and then filled with `0.0`
    downstream.

    In the shipped RNase P example this affects **272 of 325 nucleotides
    (83.7%)**. A filled `ring_mean_partner_distance` of 0 is not a physically
    possible distance. See [Missing values](missing-values.md).

If `ringcorr` is requested without RING data, the error names the missing input
specifically rather than raising a bare `KeyError`:

```
error: The 'ringcorr' feature module needs RING-MaP correlation data, but none
was supplied. Pass a correlation table loaded with
probemap.io.read_ringmapper_corrs(path) as featurize(..., rings=...), or drop
'ringcorr' from the module list. (On the command line: --rings PATH.)
```

You also get a specific error if the correlation table covers no RNA present in
the profile, or if it is empty.

---

## `diffreact`

A simplified deltaSHAPE-style per-nucleotide difference score between two
conditions (±protein, ±ligand, in vivo/in vitro): a sliding-window mean
difference, standard-score normalized. It is the default third module for
**Task B**.

| Column | Meaning |
| --- | --- |
| `diff_reactivity` | per-nucleotide difference, this condition minus the second |
| `diff_smoothed` | the same difference averaged over a centered window |
| `diff_zscore` | `diff_smoothed` standardized |

```python
features = probemap.featurize(
    in_cell, modules=["diffreact"], second_condition=cell_free
)
```

| Option | Default | Meaning |
| --- | --- | --- |
| `window` | `3` | **Full** width of the smoothing window, in nucleotides. Must be odd. Note that `seqcontext`'s `window` is a *half* width. |
| `normalize` | `True` | Normalize both conditions before differencing. |
| `method` | `"boxplot"` | Normalization scheme, as for [`reactivity`](#reactivity). |
| `zscore_scope` | `"rna"` | `"rna"` standardizes within each RNA; `"global"` over the whole table. |

!!! warning "Both tables must describe the same nucleotides"
    The second condition is joined on `rna_id` and `position`. A mismatch is
    an error rather than a silent partial join — equal row counts are not
    enough, because two files can have the same length and different
    sequences.

!!! note "What it bought on real data"
    On the Task B run in `scripts/taskb_demo.py`, `diffreact` adds about
    **0.01 AUROC** on top of `reactivity` + `seqcontext`. See
    [Project status](status.md) for why that is probably a confound rather
    than a bug.

---

## Writing your own module

The registry is open. Subclass `FeatureModule`, set `name`, implement `build()`,
and register it:

```python
import pandas as pd
from probemap import FeatureModule, FeatureContext, register_module

class GCContentModule(FeatureModule):
    name = "gccontent"
    description = "Fraction of G/C in a sliding window"

    def check_inputs(self, table, context):
        """Optional: raise a clear error if a required input is absent."""

    def build(self, table: pd.DataFrame, context: FeatureContext) -> pd.DataFrame:
        window = context.options_for(self.name).get("window", 5)
        is_gc = table["nucleotide"].isin(["G", "C"]).astype(float)
        gc = (
            is_gc.groupby(table["rna_id"])
            .transform(lambda s: s.rolling(window, center=True, min_periods=1).mean())
        )
        return pd.DataFrame({"gc_fraction": gc}, index=table.index)

register_module(GCContentModule())
probemap.featurize(profiles, modules=["reactivity", "gccontent"])
```

The contract:

- `build()` returns a `DataFrame` of numeric columns **sharing `table`'s index**.
  A mismatched index is caught and reported as a bug in your module.
- **Leave NaN in place.** Filling is `featurize()`'s job, so that it can count
  and report missing values. A module that fills its own gaps makes them
  invisible.
- Column names must not collide with another module's; duplicates are an error.
- `check_inputs()` is optional — override it to raise a specific, actionable
  error when a required input is missing, as `ringcorr` does.
