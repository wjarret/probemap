# Other supported formats

Every profile reader in `probemap.io` returns the **same standard
per-nucleotide table**, so the rest of the pipeline never needs to know which
format the data came from:

| Column | Type | Notes |
| --- | --- | --- |
| `rna_id` | str | Identifies the RNA |
| `position` | int | 1-based |
| `nucleotide` | str | one of `A C G U N` |
| `reactivity` | float | raw, un-normalized; may be NaN |
| `std_err` | float | may be NaN |

Readers **do not fill, drop or normalize anything**. Missing values stay NaN all
the way through parsing, so that `featurize()` can count them honestly and tell
you about them.

If your data is not in one of the formats below, use the
[generic CSV/TSV schema](input-schema.md).

## ShapeMapper2 `_profile.txt`

The primary real-world format, and the input for the `--profile` CLI mode.

```python
profiles = probemap.read_shapemapper_profile(
    "example1_rnasep_profile.txt",
    rna_id="rnasep",                        # default: the filename stem
    reactivity_column="Reactivity_profile", # default
    std_err_column="Std_err",               # default
)
```

The reader requires `Nucleotide` and `Sequence` columns, and reads
`Reactivity_profile` plus `Std_err` by default.

!!! tip "Which reactivity column?"
    `Reactivity_profile` is the **raw** per-nucleotide reactivity, and is the
    right input for `probemap`, which does its own normalization. ShapeMapper2
    also writes `Norm_profile`, its own normalized column — useful for checking
    `probemap`'s normalization against theirs, but not the default input.

ShapeMapper2 lower-cases primer-binding and otherwise masked nucleotides, so
case carries meaning in the raw file but not in base identity. The reader
upper-cases and folds `T` to `U`.

### RNP-MaP profiles

RNP-MaP data comes out of a ShapeMapper2-derived pipeline and uses the same
schema, so there is **no separate RNP-MaP reader** — reuse this one and point it
at the crosslink-rate column:

```python
profiles = probemap.read_shapemapper_profile(
    "rnp_map_profile.txt", reactivity_column="<crosslink rate column>"
)
```

If the column you name is absent, the error lists the reactivity-like columns it
did find.

!!! note
    RNP-MaP is the data source for **Task B**. The binding-site labels it
    implies are not published anywhere, so they are regenerated from the
    calling rule by `scripts/rnpmap_call_sites.py`; `scripts/taskb_demo.py`
    then runs the whole task end to end. Both live outside the package because
    they are analyses, not API.

## RingMapper `.corrs`

Pairwise correlation output, consumed by the [`ringcorr`](features.md#ringcorr)
module via `--rings`.

```python
rings = probemap.read_ringmapper_corrs("example1-rnasep.corrs", rna_id="rnasep")
```

The file is a one-line preamble followed by a tab-separated table:

```
325	Window=1	Metric=APC
i	j	Statistic	+/-	Zij	Zi	Zj	Mod_Depth	Mod_Comuts	Unt_Depth	Unt_Comuts
28	61	55.48	1	6.18	7.03	5.33	309641	339	314528	32
49	61	29.58	-1	4.27	5.70	2.83	311784	1895	329475	9
```

It returns **one row per correlated pair** — not a per-nucleotide table:

| Column | From | Meaning |
| --- | --- | --- |
| `rna_id` | argument | must match the profile's `rna_id` |
| `i`, `j` | `i`, `j` | 1-based positions of the correlated pair |
| `statistic` | `Statistic` | correlation statistic |
| `sign` | `+/-` | `+1` or `-1` |
| `zij` | `Zij` | correlation Z-score |

!!! warning "`rna_id` must match"
    The correlation table is joined to the profile on `rna_id`. If they do not
    overlap, `ringcorr` raises an error naming both sides. The CLI handles this
    for you when the profile holds a single RNA, or when you pass `--rna-id`.

## `.shape` + dot-bracket

A multi-record reactivity file paired with reference structures — the `--shape` /
`--dot` CLI mode. Both are `>name`-delimited, and records are matched by name.

```python
profiles = probemap.read_shape_dot_pair("weeks_set.shape", "weeks_set.dot")
```

`.shape` carries whitespace-separated reactivities (with literal `nan` for
missing values), one record per RNA:

```
> ecoli_23S
nan nan nan nan 2.0303 3.4545 3.9093 ...
```

The dot-bracket file supplies the sequence — which `.shape` lacks — and the
reference structure:

```
> 5S_rRNA_ecoli
UGCCUGGCGGCCGUAGCGCGGUGGUCCCACCUGACCCC...
((((((((((.....((((((((.......((((.....
```

The resulting table carries the standard columns **plus `structure`**, so Task A
labels come for free via `paired_labels_from_table()`. Length disagreements
between a sequence, its structure and its reactivity are errors, not silent
truncations.

Lower-level readers are available if you want the pieces separately:

```python
probemap.read_shape_file("weeks_set.shape")   # {name: np.ndarray}
probemap.read_dot_bracket("weeks_set.dot")    # {name: (sequence, structure)}
```

## `.ct` connectivity tables

Reference secondary structures, used for labels rather than features.

```python
structure = probemap.read_ct("RNaseP.ct", rna_id="rnasep")
labels = probemap.paired_labels_from_ct(profiles, "RNaseP.ct")
```

A `.ct` opens with `<length> <title>` and then one row per nucleotide:

```
  325  RNaseP-Cat Jeff FIXED NONCANON PAIRING
    1 G       0    2   12    1
    2 G       1    3   11    2
```

Column 5 is the 1-based index of the pairing partner, or `0` when unpaired.
`read_ct()` returns `rna_id`, `position`, `nucleotide`, `pair` and the boolean
`is_paired`. A declared length that disagrees with the row count is an error.

## Labels

Both label routes produce a `Series` of `1` (paired) / `0` (unpaired) named
`paired`:

```python
probemap.paired_labels_from_table(profiles)          # needs a 'structure' column
probemap.paired_labels_from_ct(profiles, "ref.ct")   # from a .ct file
probemap.label_summary(labels)
# '325 labeled nucleotides: 202 paired (62.2%), 123 unpaired (37.8%)'
```

Only the paired/unpaired distinction matters, so **every** bracket character —
round, angle, curly or square — counts as paired. Pseudoknots need no special
handling. The characters `.`, `-`, `:`, `_` and `,` mean unpaired.

`paired_labels_from_ct()` also checks that the profile and the `.ct` agree on
**sequence**, not just length, and reports the first mismatching position.
That is the real check that the two files describe the same construct.
