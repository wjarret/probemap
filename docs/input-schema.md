# Generic CSV/TSV input schema

This is the lowest-friction way to get data into `probemap`. If your data is not
ShapeMapper2 output — simulated data, a different pipeline, a spreadsheet you
exported — put it in this schema and everything else works unchanged.

```bash
probemap-featurize --table mydata.csv --out features.csv
```

```python
profiles = probemap.read_generic_table("mydata.csv")
```

## Required columns

A file is rejected unless it has all four:

| Column | Type | Meaning |
| --- | --- | --- |
| `rna_id` | string | Which RNA the row belongs to. Groups rows for normalization, sequence context, and (later) train/test splitting. |
| `position` | integer | **1-based** nucleotide position within that RNA. |
| `nucleotide` | string | `A`, `C`, `G`, `U`. `T` is folded to `U`; anything else becomes `N`. Case-insensitive. |
| `reactivity` | float | Raw, **un-normalized** reactivity. Blank cells are read as missing (NaN) — which is correct and expected. |

Missing a required column is a clear error, not a crash:

```console
error: mydata.csv is missing required column(s) ['reactivity']. The generic
schema needs ['rna_id', 'position', 'nucleotide', 'reactivity'].
Found: ['rna_id', 'position', 'nucleotide']
```

## Optional columns

Any other column is preserved and carried through. These have meaning to
`probemap`:

| Column | Used by | Meaning |
| --- | --- | --- |
| `std_err` | `reactivity` module | Standard error of `reactivity`. Becomes the `reactivity_std_err` feature. If absent, the column is created as all-NaN — and then filled, producing a constant column. See the warning below. |
| `structure` | label derivation | Dot-bracket character per position. If present, the CLI derives Task A labels from it automatically. |
| `mutation_rate` | — | Preserved but **not currently consumed** by any feature module. |
| `reagent` | `probemap.qc` | Preserved. Which chemical probing reagent was used (`1M7`, `NAI`, `DMS`, ...). Consumed by the optional [batch-effect QC diagnostic](api.md). |

!!! warning "Omitting `std_err` creates a fake feature"
    If you leave `std_err` out, `reactivity_std_err` becomes 100% filled zeros —
    a constant column carrying no information, which the missing-value report
    will flag as affecting every nucleotide. Either supply real standard errors,
    or turn the column off:

    ```python
    probemap.featurize(profiles, modules=["reactivity"],
                       options={"reactivity": {"include_std_err": False}})
    ```

!!! note "SPEC discrepancy"
    SPEC 5.1 item 4 lists `mutation_rate` and `std_err` among the *required*
    columns. The implementation treats only `rna_id`, `position`, `nucleotide`
    and `reactivity` as required (`probemap.io.GENERIC_REQUIRED_COLUMNS`); the
    other two are optional. This page documents the code's actual behavior.

## Delimiters

`read_generic_table()` sniffs the delimiter, so `.csv` and `.tsv` both work with
no extra arguments. Pass `sep=` to force one:

```python
probemap.read_generic_table("mydata.txt", sep="\t")
```

## A complete minimal example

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

Note position 5: a blank `reactivity` is read as missing, then filled with
`0.0`. Read [Missing values](missing-values.md) — that row is the worked
example on that page, and it illustrates the single biggest trap in the
pipeline.

!!! tip "Recording the reagent"
    If your table pools samples probed with different reagents, add a `reagent`
    column and check for a confound before you train:

    ```python
    from probemap import qc
    print(qc.check_batch_effects(profiles, by="reagent").format())
    ```

    DMS methylates only A and C, while SHAPE acylators report every nucleotide
    — so pooling them without checking can let a model learn *which reagent was
    used* instead of any structural biology.

## Multiple RNAs in one file

Just add rows with a different `rna_id`. Grouping is automatic, and it matters:

- Reactivity normalization is computed **per RNA**, so a loud RNA cannot rescale
  a quiet one.
- The `seqcontext` window **never crosses an RNA boundary**; position 1 of one
  RNA does not borrow context from the end of the previous one.

```csv
rna_id,position,nucleotide,reactivity
tRNA_phe,1,G,0.11
tRNA_phe,2,C,0.08
riboswitch_add,1,A,1.42
riboswitch_add,2,U,0.97
```

## Validation rules

`read_generic_table()` enforces these, and raises `probemap.ParseError`
otherwise:

- All four required columns are present.
- `position` is coercible to `int`.
- `reactivity` is coercible to `float`; non-numeric values become NaN rather
  than raising.
- **No duplicate `(rna_id, position)` pairs.** The error names the first
  offender.
- Rows are sorted by `(rna_id, position)` on load, so your file does not have to
  be.

## Adding labels

Two routes to Task A labels:

**Inline `structure` column** (shown above) — simplest, and the CLI picks it up
automatically.

**A separate `.ct` file:**

```bash
probemap-featurize --table mydata.csv --ct reference.ct --rna-id myrna \
  --out features.csv
```

The `.ct` must correspond 1:1 with the profile rows. A length mismatch or a
sequence disagreement is a hard error rather than a silent truncation, because a
one-position offset between a profile and its reference structure would corrupt
every label downstream.
