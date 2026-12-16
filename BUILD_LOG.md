# Build log — `probemap`

A running record of what was built, what was decided, and why. Append new
sessions below rather than rewriting earlier entries.

**Status key**

| Key | Meaning |
| --- | --- |
| `done` | Complete and verified by execution |
| `written` | Code exists on disk but has **not** been executed or verified |
| `in progress` | Delegated to an agent, still running at time of writing |
| `not started` | No work done |

---

## Session 1 — 2026-12-15

Covers work from the start of the session to the point where parallel agent
work was dispatched. Later sessions should append their own section.

### Starting state

Single commit `95393db` *"Initial project scaffold"*, tracking six files:
`.gitignore`, `AI_USAGE.md`, `LICENSE`, `README.md`, `SPEC.md`,
`pyproject.toml`. Every source, test, docs and data directory existed on disk
but was **empty** — git does not track empty directories, so a fresh clone had
no `src/` at all. No Python code of any kind existed.

Goal for the session: Task A (paired vs. unpaired) featurization from raw
data, per `SPEC.md` §4–5, with a user-facing report of any missing values that
were filled.

### Problem found immediately: mangled scaffold directory names

Every directory created by the original scaffold carried a
`_20261026_211720` timestamp suffix:

| On disk (wrong) | Corrected to |
| --- | --- |
| `src/probemap_20261026_211720` | `src/probemap` |
| `tests_20261026_211720` | `tests` |
| `docs_20261026_211720` | `docs` |
| `.github/workflows_20261026_211720` | `.github/workflows` |
| `data/example_20261026_211720` | `data/example` |

This mattered beyond tidiness: `pyproject.toml` declares
`packages = ["src/probemap"]`, so the package would not have built or imported
under the stamped name.

**Cause.** The user's zsh snapshot defines `mkdir` as a *shell function* that
appends `_$(date +%Y%m%d_%H%M%S)` to every argument not starting with `-`.
Anything scaffolded from an interactive shell gets stamped silently.

A read-only audit of the snapshot (567 lines, 20 functions, 2 aliases) found
the following wrappers over real commands. These are environment facts worth
carrying forward:

| Command | Behaviour | Consequence |
| --- | --- | --- |
| `mkdir` | Appends a timestamp to each non-flag argument | With `-p a/b`, only the **leaf** is mangled, so nested scaffolds end up half-correct. `mkdir -m 755 d` is a hard error, because the mode value is stamped too. Use `command mkdir`. |
| `grep` | Re-execs embedded **ugrep** with `--ignore-files` | Recursive greps **honour `.gitignore` and silently omit matches**. Output also loses the `./` path prefix, and `-I` hides binary matches. Behaviour is not uniform — certain flags fall back to real grep. Use `command grep` when completeness matters. |
| `find` | Re-execs **bfs** with `-regextype findutils-default` | GNU syntax, not BSD: `find -E . -regex ...` fails. Auto-excludes `~/Library/Containers` and `~/Library/Group Containers`. |
| `rg` | Wraps embedded ripgrep, injects Container exclusions | Only defined because `rg` is absent from `PATH`. |
| `pkill` | Refuses patterns matching the Claude CLI PID | Guard is inert on macOS; do not rely on either branch. |
| `micromamba` | `activate`/`install` eval into the calling shell | Mutates the shell environment, unlike the raw binary. |

**Clean — no precautions needed:** `mv`, `cp`, `rm`, `touch`, `ls`, `cat`,
`sed`, `awk`, `chmod`, `ln`, `git`, `python3`. Line 3 of the snapshot runs
`unalias -a`, so nothing else is hiding; the only two surviving aliases are
stock zsh (`run-help`, `which-command`).

Note that the wrapper lives only in the interactive zsh session and is not
exported, so `os.makedirs`, `git clone`, `make` and friends are unaffected.

Directories were renamed with `command mv`. **Status: `done`.**

### Example data sourced

`SPEC.md` §7.1 names RMDB as the primary Task A source with a
"verify at build time" caveat. That verification was **not** performed —
the user redirected to a set of upstream tool repositories instead. Data was
taken from two of them; both licenses permit redistribution with attribution.

| File | Bytes | Source repo | License |
| --- | --- | --- | --- |
| `data/example/rnasep/example1_rnasep_profile.txt` | 51,682 | `Weeks-UNC/RNAvigate` | MIT |
| `data/example/rnasep/example1-rnasep.corrs` | 2,124 | `Weeks-UNC/RNAvigate` | MIT |
| `data/example/rnasep/RNaseP.ct` | 10,121 | `Weeks-UNC/RNAvigate` | MIT |
| `data/example/weeks_set/weeks_set.shape` | 84,838 | `AviranLab/patteRNA` | BSD-2-Clause |
| `data/example/weeks_set/weeks_set.dot` | 22,686 | `AviranLab/patteRNA` | BSD-2-Clause |

176 KB total, committed to the repo so that tests need no network access.

**Why these two.** They are complementary, and between them they cover every
Task A code path:

- **RNase P** is the only source found that ships reactivity, RING-MaP
  correlations *and* a reference secondary structure for the same construct.
  It is therefore the only dataset that exercises all three default Task A
  modules, `ringcorr` included.
- **`weeks_set`** supplies 22 structurally diverse RNAs — tRNAs, 5S rRNA,
  riboswitches (SAM-I, lysine, M-box, fluoride, adenine, TPP, preQ1,
  cyclic-di-GMP), group I and group II introns, 16S/23S rRNA domains and the
  HCV IRES — each with a matched reference structure. SPEC §7.1 asks for 3–5
  structurally diverse, well-validated entries; this exceeds that, and gives a
  grouped-CV benchmark with enough RNAs for the group split to be meaningful.

Other repositories checked and not used: `Weeks-UNC/shapemapper2` ships only
raw FASTQ example data (no profiles), and `Weeks-UNC/ringmapper` ships only a
12 MB tarball of reference files.

**Data facts verified directly against the files** (these are the ground truth
the parsers were written against):

- `example1_rnasep_profile.txt` — 325 data rows, tab-separated, 29 columns.
  Column 24 `Reactivity_profile`, 25 `Std_err`, 26 `HQ_profile`,
  28 `Norm_profile`. The `Sequence` column is **lower-case at primer-masked
  positions**, and those positions carry `nan` reactivity, clustered at both
  ends of the molecule.
- `RNaseP.ct` — header `325 RNaseP-Cat ...`, then 325 data rows of
  `index base prev next pair natural_index`. Column 5 is the pairing partner,
  `0` meaning unpaired.
- **325 profile rows ↔ 325 `.ct` rows**: a clean 1:1 correspondence, so labels
  align to the profile without interpolation.
- `example1-rnasep.corrs` — one preamble line (`325  Window=1  Metric=APC`),
  then a header `i j Statistic +/- Zij Zi Zj Mod_Depth Mod_Comuts Unt_Depth
  Unt_Comuts`, then 39 correlation rows. Positions are 1-based and match the
  profile.
- `weeks_set.shape` / `weeks_set.dot` — **22 records each, all names matched
  and all lengths agreed**. Reactivities are one whitespace-separated line per
  RNA with `nan` for missing. Structures use `(`, `)`, `.` plus pseudoknot
  characters `<`, `>`, `{`, `}`. Missing-data load varies widely by RNA
  (e.g. `p546_bl3` 0 of 155 positions, `ecoli_23S` 132 of 2,904).

**Status: `done`.**

### Source files written

All under `src/probemap/`. 1,718 lines across 11 files. **None of this code had
been executed at the time of writing** — see *Honest status* below.

| File | Lines | Purpose |
| --- | --- | --- |
| `__init__.py` | 93 | Public API surface; re-exports readers, labels, registry, `featurize` |
| `errors.py` | 28 | `ProbemapError` → `ParseError`, `MissingInputError`, `UnknownModuleError` |
| `io.py` | 413 | All parsers → one standard per-nucleotide table |
| `labels.py` | 130 | Reference structure → Task A paired/unpaired labels |
| `featurize.py` | 325 | Orchestration, missing-value accounting, `FeatureTable` / `MissingValueReport` |
| `cli.py` | 252 | Command-line featurization, three input modes |
| `features/__init__.py` | 80 | Module registry + per-task default module sets |
| `features/base.py` | 75 | `FeatureModule` contract, `FeatureContext` |
| `features/reactivity.py` | 113 | Boxplot / 2–8% normalization (SPEC §4.1) |
| `features/seqcontext.py` | 74 | One-hot sequence window (SPEC §4.2) |
| `features/ringcorr.py` | 135 | RING-MaP per-nucleotide summaries (SPEC §4.3) |

**Parsers implemented in `io.py`** (SPEC §5.1): ShapeMapper2 `_profile.txt`;
RingMapper `.corrs`; multi-record `.shape`; multi-record dot-bracket; a
`.shape` + `.dot` joiner; `.ct` connectivity tables; generic CSV/TSV against
the documented minimal schema.

**Standard table schema**: `rna_id`, `position`, `nucleotide`, `reactivity`,
`std_err`, plus any extra columns a source provides (e.g. `structure`).

**CLI**, the headline deliverable — three input modes:

1. `--profile` (ShapeMapper2), optionally `--rings` and `--ct`
2. `--shape` + `--dot` (multi-RNA benchmark, labels derived automatically)
3. `--table` (generic CSV/TSV)

**Status: `written`.**

### Design decisions

| Decision | Reasoning |
| --- | --- |
| Normalization computed **per RNA**, never pooled | A pooled normalization factor would let one highly reactive RNA rescale a quiet one, corrupting both profiles. |
| Registry is **task-agnostic**; only the default module *sets* are task-specific | SPEC §3 requires both tasks to reach the same API through a `task` argument rather than separate code paths. Modules therefore know nothing about the task they serve. |
| Pseudoknot brackets (`<>`, `{}`, `[]`) count as **paired** | Task A needs only a binary paired/unpaired label, so partners never have to be matched — only "is this character a dot". |
| `.ct` ↔ profile **sequence agreement is validated** | A one-position offset between a profile and its reference structure would silently corrupt every label downstream. Length agreement alone would not catch a wrong-construct pairing, so bases are compared too (case-folded, since ShapeMapper2 lower-cases masked positions). |
| **NaN is preserved through parsing** | Readers do not fill, drop or normalize. Missing values survive intact to `featurize()`, which is the only place allowed to fill them — so the count it reports is honest. |
| `ringcorr` raises `MissingInputError`, never `KeyError` | SPEC §4.3 explicitly requires a clear, specific exception naming the missing input when RING-MaP data is absent. The message names the parameter and the CLI flag. |
| RNP-MaP **reuses** the ShapeMapper2 reader | SPEC §5.1 item 3 says to reuse rather than duplicate if the schema is profile.txt-compatible. The reader takes `reactivity_column`, so a crosslink-rate column is ingested without a second parser. |
| Sequence window **never crosses an `rna_id` boundary** | Offsets are taken within each RNA group, so position 1 of one RNA cannot borrow context from the tail of the previous one. Off-the-end offsets encode as an all-zero block, which is a true "no nucleotide here" and is deliberately *not* counted as a missing value. |
| `diffreact` deliberately absent | SPEC §4.4 assigns it to Task B. Requesting it raises a message saying so, rather than a generic unknown-module error. |

### Missing-value policy

The user's requirement: fill NA as zero for now, and notify once the script
completes. Implemented as follows.

- Missing cells are filled with `0.0` (configurable via `fill_value` /
  `--fill-value`).
- Every fill is accounted for in a `MissingValueReport`: total cells filled,
  per-column counts and percentages, number of nucleotides affected, and any
  RNA whose profile had no usable values and so could not be normalized.
- **Library callers** get the report on the result object
  (`result.report`) *and* a `UserWarning`.
- **CLI callers** get the report printed in full after the output file is
  written — i.e. on completion, as requested.

The report also carries explicit scientific caveats, because filling with zero
is not neutral here:

- **`reactivity_norm`**: zero means *unreactive*, which is evidence a
  nucleotide is **base-paired**. Filling missing reactivity with zero plants a
  fake paired-looking signal at exactly the positions where the experiment was
  uninformative — and in ShapeMapper2 profiles those cluster in the
  primer-binding regions at both ends. This can flatter Task A scores.
- **`ring_mean_partner_distance`**: zero is not a physically possible
  distance. It marks nucleotides with no correlated partners, which
  `ring_degree = 0` already records without the fiction.
- **`ring_max_z`**: zero is a defensible "no correlation" encoding, but is
  indistinguishable from a genuinely measured Z of zero.

The report states plainly that this is a placeholder, not an imputation
strategy, and should be replaced before any result is reported as a finding.

**Status: `written`.**

### Work organisation and agent fan-out

The remaining work was decomposed into twelve objectives with explicit file
ownership, so that parallel agents cannot collide on the same files.

| # | Objective | Owns | Depends on | Status |
| --- | --- | --- | --- | --- |
| 1 | Verify & fix the featurizer end-to-end on both datasets | `src/probemap/*.py` (existing) | — | `in progress` |
| 2 | QC diagnostic — `check_batch_effects()` | `src/probemap/qc.py` | schema only | `in progress` |
| 3 | Docs site — mkdocs, verified install-from-GitHub | `docs/`, `mkdocs.yml`, `README.md` | — | `in progress` |
| 4 | Build log (this file) | `BUILD_LOG.md` | — | `done` |
| 5 | Test suite — unit + parser tests | `tests/` | 1 | `not started` |
| 6 | `train()` + sklearn/autogluon backends | `src/probemap/train.py` | 1 | `not started` |
| 7 | `evaluate()` — grouped-by-RNA CV, AUROC/AUPRC | `src/probemap/evaluate.py` | 6 | `not started` |
| 8 | `ensemble()` — weighted average | `src/probemap/ensemble.py` | 6 | `not started` |
| 9 | Reactivity-threshold baseline | `src/probemap/baseline.py` | 7 | `not started` |
| 10 | `diffreact` feature module | `features/diffreact.py` | 1 | `not started` |
| 11 | CI matrix — 3 OS × 3 Python | `.github/workflows/` | 5 | `not started` |
| 12 | Task B data + labels | `data/`, `labels.py` | 10 | `not started` |

Objectives 1–4 were dispatched as the first wave because their file ownership
is disjoint and they have no unbuilt dependencies. Objectives 5–12 were held
back deliberately: each consumes output from the featurizer or from `train()`,
and dispatching them against unverified code would mean building on sand — and
several of them would need to edit `pyproject.toml` and
`src/probemap/__init__.py` concurrently.

To keep the first wave collision-free, agents were instructed not to edit
`src/probemap/__init__.py`; new exports are reported back and wired in
centrally instead.

### Honest status at time of writing

**No code in `src/` had been executed.** 1,718 lines were written and not once
run. Verification was delegated as objective 1 and was still in progress when
this entry was written, as were objectives 2 and 3. Nothing in this log should
be read as a claim that the package works.

Specifically unverified: every parser, the boxplot normalization (whose output
still needs checking against the `Norm_profile` column ShapeMapper2 ships in
the same file), the sequence-window boundary handling, the RING degree
accounting, label alignment, and the missing-value counts.

Also outstanding from `SPEC.md` but not attempted: the RMDB verification
required by §7.1, and the GEO accession `GSE152483` verification required by
§7.2.

### SPEC coverage

| SPEC section | Subject | Status |
| --- | --- | --- |
| §2 | Package identity, packaging | `done` (scaffold), cross-OS install unverified |
| §4.1 | `reactivity` module | `written` |
| §4.2 | `seqcontext` module | `written` |
| §4.3 | `ringcorr` module | `written` |
| §4.4 | `diffreact` module | `not started` (Task B) |
| §5.1 | Parsers (ShapeMapper2, RingMapper, RNP-MaP, generic) | `written` |
| §5.2 | Reagent metadata + batch-effect QC | `in progress` |
| §6.1 | `train()`, both backends | `not started` |
| §6.2 | `ensemble()` | `not started` |
| §6.3 | `evaluate()`, grouped CV, AUROC/AUPRC | `not started` |
| §6.4 | Threshold baseline | `not started` |
| §7.1 | Task A datasets | `done` (via RNAvigate + patteRNA; RMDB unverified) |
| §7.2 | Task B datasets | `not started` |
| §7.3 | Simulated test fixtures | `not started` |
| §8 | HPC `n_jobs` + SLURM example | `not started` |
| §9 | Correctness checks | `in progress` (objective 1) |
| §10 | CI matrix | `not started` |

Against the MVP deadline in `SPEC.md` (2026-11-23), note that this session ran
on 2026-12-15 — the stated deadline has passed, so the timeline fallback in
the spec's closing section is worth re-reading and the scope renegotiated
explicitly rather than assumed.
