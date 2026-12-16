# CLI reference

```bash
probemap-featurize --out FEATURES.csv <input mode> [options]
```

`probemap-featurize` is installed with the package. It is exactly equivalent to
`python3 -m probemap.cli`, which also works from a source checkout with `src/` on
`PYTHONPATH`.

The CLI covers **Task A featurization only**: it ingests raw data, derives
labels when a reference structure is available, builds the feature table, writes
it as CSV, and prints the missing-value report. There is no training command,
because there is no training code.

## Input modes

Choose **exactly one**. Supplying none, or more than one, is an error:

```
error: Choose exactly one input mode: --profile, --shape with --dot, or --table.
```

=== "Mode 1 — `--profile`"

    A ShapeMapper2 `_profile.txt`, optionally with RING-MaP correlations and a
    reference structure.

    ```bash
    probemap-featurize \
      --profile data/example/rnasep/example1_rnasep_profile.txt \
      --rings   data/example/rnasep/example1-rnasep.corrs \
      --ct      data/example/rnasep/RNaseP.ct \
      --rna-id  rnasep \
      --out     features.csv
    ```

    Labels are produced only if you pass `--ct`.

=== "Mode 2 — `--shape` + `--dot`"

    A multi-RNA `.shape` reactivity file with matching dot-bracket structures.
    Both flags are required together.

    ```bash
    probemap-featurize \
      --shape   data/example/weeks_set/weeks_set.shape \
      --dot     data/example/weeks_set/weeks_set.dot \
      --modules reactivity seqcontext \
      --out     features.csv
    ```

    Labels are **always** produced, from the dot-bracket structures.

=== "Mode 3 — `--table`"

    A [generic CSV/TSV](input-schema.md) already in the minimal schema.

    ```bash
    probemap-featurize --table mydata.csv --out features.csv
    ```

    Labels come from `--ct` if given, otherwise from a `structure` column if the
    table has one, otherwise there are none.

## Options

### Input

| Flag | Default | Meaning |
| --- | --- | --- |
| `--profile PATH` | — | ShapeMapper2 `_profile.txt` (mode 1) |
| `--shape PATH` | — | Multi-RNA `.shape` reactivity file (mode 2) |
| `--dot PATH` | — | Dot-bracket structures matching `--shape` (mode 2) |
| `--table PATH` | — | Generic CSV/TSV in the minimal schema (mode 3) |

### Optional inputs

| Flag | Default | Meaning |
| --- | --- | --- |
| `--rings PATH` | — | RingMapper `.corrs` file. **Required by `ringcorr`**, which is in the Task A default set. |
| `--ct PATH` | — | Reference `.ct` structure, to produce Task A labels. |
| `--rna-id ID` | filename stem | Identifier for the RNA in `--profile`. Also used to tag `--rings` and to select an RNA for `--ct`. |
| `--reactivity-column NAME` | `Reactivity_profile` | Which ShapeMapper2 column to ingest. Use this for RNP-MaP crosslink rates. |

### Featurization

| Flag | Default | Meaning |
| --- | --- | --- |
| `--task {paired,binding_site}` | `paired` | Task whose default module set to use. Ignored when `--modules` is given. |
| `--modules NAME [NAME ...]` | task default | Modules to run. Available: `reactivity`, `ringcorr`, `seqcontext`, `diffreact`. |
| `--window N` | `3` | `seqcontext` half-window in nucleotides. |
| `--norm-method NAME` | `boxplot` | Reactivity normalization method. Only `boxplot` ships. |
| `--fill-value F` | `0.0` | Value written into missing cells. See [Missing values](missing-values.md). |

!!! warning "`--task binding_site` does not work from the CLI yet"
    The module it needs, [`diffreact`](features.md#diffreact), is implemented
    — but it requires a second experimental condition to compare against, and
    there is no flag to supply one:

    ```
    error: The 'diffreact' feature module needs a second experimental condition
    to compare against, but none was supplied. ... (On the command line this is
    --second-condition PATH; probemap.cli does not expose that flag yet, so use
    the Python API until it does.)
    ```

    Task B works from Python today. `scripts/taskb_demo.py` runs it end to end
    on real data.

### Output

| Flag | Default | Meaning |
| --- | --- | --- |
| `--out PATH` | **required** | Path for the feature CSV. Parent directories are created. |
| `--report PATH` | — | Also write the missing-value report to this text file. |
| `--quiet` | off | Suppress progress messages on stderr. The report still goes to stdout. |

## Output

### The CSV

One row per nucleotide: index columns, then the label (if any), then the feature
columns.

```
rna_id,position,nucleotide,paired,reactivity_norm,reactivity_std_err,
seq_-3_A,...,seq_+3_U,ring_degree,ring_max_z,ring_mean_partner_distance
```

With the full Task A module set and the default window that is 37 columns:
3 index + 1 label + 33 features.

### Streams

| Stream | Content |
| --- | --- |
| **stderr** | Progress messages — rows loaded, label balance, modules run, file written. Silenced by `--quiet`. |
| **stdout** | The missing-value report, printed after the output file is written. |

So you can keep the report and discard the chatter:

```bash
probemap-featurize --table mydata.csv --out features.csv --quiet > report.txt
```

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `2` | A `probemap` error (bad input mode, parse failure, missing module input) or a missing file. The message is printed to stderr prefixed with `error:`. |

Errors are specific by design. A few you may hit:

```console
error: no such file: missing.txt

error: mydata.csv is missing required column(s) ['reactivity']. The generic
schema needs ['rna_id', 'position', 'nucleotide', 'reactivity'].
Found: ['rna_id', 'position', 'nucleotide']

error: The 'ringcorr' feature module needs RING-MaP correlation data, but none
was supplied. ... (On the command line: --rings PATH.)

error: Unknown feature module 'bogus'. Registered modules: reactivity,
ringcorr, seqcontext.
```

## Full `--help`

```console
usage: probemap-featurize [-h] [--profile PROFILE] [--shape SHAPE] [--dot DOT]
                          [--table TABLE] [--rings RINGS] [--ct CT]
                          [--rna-id RNA_ID]
                          [--reactivity-column REACTIVITY_COLUMN]
                          [--task {binding_site,paired}]
                          [--modules NAME [NAME ...]] [--window WINDOW]
                          [--norm-method NORM_METHOD]
                          [--fill-value FILL_VALUE] --out OUT
                          [--report REPORT] [--quiet]

Build a per-nucleotide feature table from raw RNA chemical-probing data
(Task A: paired vs. unpaired).

options:
  -h, --help            show this help message and exit

input (choose one mode):
  --profile PROFILE     ShapeMapper2 _profile.txt (mode 1)
  --shape SHAPE         multi-RNA .shape reactivity file (mode 2)
  --dot DOT             dot-bracket structures matching --shape (mode 2)
  --table TABLE         generic CSV/TSV in the minimal schema (mode 3)

optional inputs:
  --rings RINGS         RingMapper .corrs file, required by 'ringcorr'
  --ct CT               reference .ct structure, to produce Task A labels
  --rna-id RNA_ID       identifier for the RNA in --profile (default: the
                        filename stem)
  --reactivity-column REACTIVITY_COLUMN
                        which ShapeMapper2 column to ingest (default:
                        Reactivity_profile)

featurization options:
  --task {binding_site,paired}
                        task whose default module set to use (default: paired)
  --modules NAME [NAME ...]
                        feature modules to run; overrides the task default.
                        Available: reactivity, ringcorr, seqcontext
  --window WINDOW       seqcontext half-window in nucleotides (default: 3)
  --norm-method NORM_METHOD
                        reactivity normalization method (default: boxplot)
  --fill-value FILL_VALUE
                        value written into missing cells (default: 0.0)

output:
  --out OUT             path for the feature CSV
  --report REPORT       also write the missing-value report to this text file
  --quiet               suppress progress messages

Missing values are filled with 0.0 by default and reported at the end of the
run. See --fill-value to change it.
```
