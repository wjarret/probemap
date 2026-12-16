# Missing values: the `0.0` fill and why it is dangerous

!!! danger "Short version"
    `featurize()` replaces **every** missing value in the feature table with
    `0.0`. This is a deliberate placeholder, not an imputation strategy. For
    reactivity it is actively misleading: **reactivity 0 means "unreactive",
    which is evidence that a nucleotide is base-paired.** Filling missing
    reactivity with 0 therefore plants a fake paired-looking signal at exactly
    the positions where the experiment told you nothing. Do not report a Task A
    number without accounting for this.

## What the code does

After the requested feature modules have run, `featurize()` calls an internal
`_fill_missing()` step that:

1. Counts the NaNs in every feature column.
2. Replaces them all with `fill_value` (default `0.0`).
3. Returns a [`MissingValueReport`](api.md) describing precisely what it filled.
4. Emits a `UserWarning` if anything was filled (unless `warn=False`).

Feature modules themselves never fill anything. They leave NaN in place on
purpose, so that `featurize()` is the single place where missing data is
accounted for and can be reported honestly.

## Why zero is the wrong value for reactivity

SHAPE and DMS reactivity measures how chemically accessible a nucleotide is.
Flexible, unpaired nucleotides react; nucleotides locked into a helix do not.
So the mapping that a Task A classifier learns is roughly:

- **high reactivity → unpaired**
- **low reactivity → paired**

A missing reactivity means the experiment produced no usable measurement —
typically because of low read depth, a primer-binding region, or a filtered
nucleotide. The honest encoding of that is "unknown". The encoding `0.0` says
something quite different: *"this nucleotide is maximally unreactive."* That is
the strongest possible evidence for "paired" the `reactivity` feature can carry.

The result is a bias with a specific direction: the model is handed confident
paired-looking evidence at uninformative positions. If those positions happen to
be genuinely paired, Task A scores look better than the data earns. In
ShapeMapper2 profiles the missing positions cluster in the **primer-binding
regions at the RNA ends**, which are systematic, not random — so the bias does
not average out.

### A concrete demonstration

Take a seven-nucleotide table where position 5 is **unpaired** (`.` in the
reference structure) but has no reactivity measurement:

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

Running `probemap-featurize --table demo.csv --modules reactivity seqcontext
--window 1 --out out.csv` gives:

| position | paired (truth) | `reactivity_norm` |
| --- | --- | --- |
| 3 | 0 | 0.876 |
| 4 | 0 | 1.000 |
| **5** | **0** | **0.000** |
| 6 | 1 | 0.014 |
| 7 | 1 | 0.005 |

Position 5 is genuinely unpaired, but its filled feature value (`0.000`) is
*lower than both truly paired positions*. A classifier reading this column
learns the opposite of the truth at that nucleotide.

## How much gets filled in practice

Real numbers from the two example datasets shipped in `data/example/`:

=== "RNase P (single RNA, all three modules)"

    ```
    Filled 604 missing cell(s) with 0.0.
    Affected 272 of 325 nucleotides (83.7%).

    Per feature column:
      ring_max_z                             272  (83.7%)
      ring_mean_partner_distance             272  (83.7%)
      reactivity_norm                         30  (9.2%)
      reactivity_std_err                      30  (9.2%)
    ```

    84% of nucleotides have at least one filled cell — almost entirely because
    most nucleotides have no RING-MaP correlation partner at all.

=== "Weeks set (22 RNAs, reactivity + seqcontext)"

    ```
    Filled 11450 missing cell(s) with 0.0.
    Affected 11070 of 11070 nucleotides (100.0%).

    Per feature column:
      reactivity_std_err                   11070  (100.0%)
      reactivity_norm                        380  (3.4%)
    ```

    Every nucleotide is affected, because the `.shape` format carries no
    standard errors at all — so `reactivity_std_err` is 100% synthetic zeros,
    a constant column with no information in it.

The second case is worth dwelling on: a column that is *entirely* filled is not
a feature, it is a constant. Consider dropping `reactivity_std_err` (set
`options={"reactivity": {"include_std_err": False}}`) when your input format
does not supply standard errors.

## The other columns zero misrepresents

`featurize()` raises these caveats itself, in the report:

| Column | Why `0.0` is wrong |
| --- | --- |
| `reactivity_norm` | 0 means "unreactive" = evidence of **base-paired**. See above. |
| `ring_mean_partner_distance` | 0 is not a physically possible distance between two distinct nucleotides. It marks "no correlated partners" — which `ring_degree = 0` already records truthfully. |
| `ring_max_z` | 0 is a defensible "no correlation" encoding, but it is indistinguishable from a genuinely measured Z-score of 0. |

Note that `ring_degree` is **not** in this list: a nucleotide with no
correlation partners genuinely has degree 0, so that zero is a real
measurement, not a fill. Likewise, `seqcontext` one-hot blocks that run off the
end of an RNA are written as all-zero at construction time; that is a true
"no nucleotide here" encoding and is deliberately **not** counted as a filled
value.

## Reading the report

Every run produces one. From Python:

```python
result = probemap.featurize(profiles, task="paired", rings=rings)

print(result.report)                  # full formatted report
result.report.total_filled            # int: cells filled
result.report.any_filled              # bool
result.report.per_column              # {column: count}, only non-zero entries
result.report.rows_affected           # nucleotides with >= 1 filled cell
result.report.unnormalizable_rnas     # RNAs with no usable reactivity at all
result.report.caveats                 # list[str], the warnings above
```

From the command line the report is printed to **stdout** after the output file
is written, and `--report FILE` also saves it:

```bash
probemap-featurize --table mydata.csv --out features.csv --report report.txt
```

!!! tip "Fail loudly in a pipeline"
    The report is data, so you can act on it:

    ```python
    if result.report.rows_affected / len(result) > 0.25:
        raise RuntimeError(
            f"{result.report.rows_affected} of {len(result)} nucleotides were "
            "filled; refusing to train on this table."
        )
    ```

## Your options right now

Nothing here is settled policy — it is a placeholder waiting to be replaced.
Until it is, you can:

- **Change the fill value.** `featurize(..., fill_value=-1.0)` or
  `--fill-value -1` puts missing data outside the normalized reactivity range,
  so a tree-based model can at least split on "was this measured?" instead of
  confusing it with "measured as unreactive". This is a blunt fix, but it is
  strictly better than `0.0` for reactivity.
- **Drop incomplete nucleotides** before training, using the report to decide
  which. `featurize()` keeps every row, so you still have the index columns
  needed to filter.
- **Add an explicit missingness indicator** column of your own, so the model
  can represent "unknown" rather than inferring it.
- **Drop all-filled columns**, as with `reactivity_std_err` above.

!!! warning "Nothing downstream compensates for the fill"
    A real imputation strategy, and a masking mechanism that would let a model
    ignore unmeasured positions outright, are both **not implemented**.
    `train()` and `evaluate()` exist now, but neither knows which cells were
    filled — they see `0.0` like any other value. `evaluate()` can report a
    `measured` subset alongside `all` if you pass one, which is the closest
    thing to a check: if a score moves a lot between the two, the fill is
    doing work you did not intend.
