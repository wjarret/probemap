# Agent task log

Record of delegated work: what each agent was assigned, what it did, what it
proved, and what it could not. Session of **2026-12-15**.

Companion documents: `BUILD_LOG.md` (session narrative and design decisions),
`SPEC.md` (the design brief all of this is built against).

Status key: **done** = finished and verified · **partial** = finished with
gaps noted · **queued** = not started.

---

## Summary

| # | Agent | Objective | Files owned | Status |
|---|---|---|---|---|
| 0 | Shell audit | Find shell wrappers shadowing real commands | *(read-only)* | done |
| 1 | Verify featurizer | Run Task A end-to-end on real data; fix bugs | `src/probemap/*.py`, `scripts/` | done |
| 2 | QC module | `check_batch_effects()` per SPEC 5.2 | `src/probemap/qc.py` | done |
| 3 | Docs site | MkDocs, README, verified install | `docs/`, `mkdocs.yml`, `README.md`, `pyproject.toml` | done |
| 4 | Build log | Session record | `BUILD_LOG.md` | done |

File ownership was disjoint by design so concurrent agents could not collide.
`src/probemap/__init__.py` was withheld from every agent and edited only by the
orchestrator, to prevent a write race on the package's export list.

---

## Agent 0 — Shell environment audit

**Why:** the project scaffold had been committed with directory names like
`src/probemap_20261026_211720`. Cause unknown at the time; it needed finding
before more file operations ran.

**Found:** the zsh snapshot defines function wrappers shadowing real commands.

| Command | Behavior | Consequence |
|---|---|---|
| `mkdir` | Appends `_YYYYMMDD_HHMMSS` to every non-flag argument | Caused the mangled scaffold. With `-p a/b` only the **leaf** is mangled. `mkdir -m 755 d` errors outright. |
| `grep` | ugrep shim run with `--ignore-files` | Recursive greps **silently skip gitignored files**; `./` path prefix dropped |
| `find` | `bfs` with GNU findutils regex | BSD-only syntax fails; auto-excludes `~/Library/Containers` |
| `rg` | Embedded ripgrep with injected exclusions | Notice printed to stderr |
| `pkill` | Refuses patterns matching the Claude CLI PID | Guard inert on macOS |

**Clean:** `mv`, `cp`, `rm`, `touch`, `ls`, `cat`, `sed`, `awk`, `git`, `python3`.

**Acted on:** all five scaffold directories renamed to the names
`pyproject.toml` expects. `command mkdir` used throughout thereafter. Saved to
persistent memory so it does not recur.

---

## Agent 1 — Verify and fix the featurizer

**Assigned:** make ~1,700 lines of never-executed code actually run on the two
real datasets, then prove the output is *correct*, not merely non-crashing.
Five specific correctness checks were mandated.

**Both commands ran on the first attempt.** Shapes were exactly as predicted:
325 rows x 33 features (RNase P), 11,070 rows x 30 features (22-RNA set). The
bugs were in **values**, not in whether it ran — which is precisely why
"it runs" was not accepted as the standard.

### Bug 1 — boxplot normalization did not implement the cited scheme

The significant find. The agent fetched ShapeMapper2's reference implementation
(`internals/bin/normalize_profiles.py::find_boxplot_factor`) and found three
deviations:

- cutoff used the Tukey fence `Q3 + 1.5*IQR` instead of `1.5*|Q1-Q3|`
- the "take whichever cutoff discards fewest points" rule (`max(q_limit, rank_limit)`) was **absent entirely**
- the average was over `ceil(0.10 * kept)` rather than `n//10` of the original count
- the `<100` branch was a different algorithm again

| | Before | After |
|---|---|---|
| Norm factor (RNase P) | 0.007956 | 0.01755131 |
| vs ShapeMapper2's implied factor | **0.4533x — reactivities 2.206x too large** | matches |
| max abs diff vs `Norm_profile` | — | **4.99e-07** (their 6-sig-fig rounding floor) |

**The worst part was a hidden confound.** The `<100` and `>=100` branches
disagreed systematically: old/reference ratio spanned **3.6x**, clustering at
1.01–1.25 for the 15 large RNAs but 1.29–3.64 for the 7 small ones. Feature
scale was therefore correlated with RNA size — and SPEC 6.3 splits
cross-validation **by RNA**. That artifact would have sat directly across the
train/test boundary and distorted every Task A number, with nothing in the
output looking wrong.

Independent confirmation the fix is right: the reference algorithm is
idempotent on already-normalized data, and `weeks_set.shape` ships
pre-normalized — fixed code returns factors of 1.000000 on it; the old code
returned 1.01–3.64.

### Bug 2 — `_default_rna_id` did not strip `.corrs` / `.ct` / `.dot`

`read_ringmapper_corrs(path)` without an explicit `rna_id` returned
`'example1-rnasep.corrs'`, matching no profile and raising a spurious
`MissingInputError`. Masked by the CLI, which always passes `rna_id`.

### A flawed instruction, caught by the agent

The orchestrator specified validating normalization via **Pearson r > 0.95**
against `Norm_profile`. That check is **vacuous**: r came back **1.000000 both
before and after the fix**, because both columns are scalar multiples of the
same raw profile and Pearson is scale-invariant. It is structurally incapable
of detecting a normalization-factor error. The agent identified this and found
the bug by comparing the *factors* instead. Recorded because the lesson
generalizes: a validation check must be able to fail.

### Correctness checks

| Check | Result |
|---|---|
| seqcontext `+0` one-hot == nucleotide column | PASS, both datasets |
| seqcontext vs brute-force recomputation | PASS, all 28 columns |
| Cross-RNA window bleed *(predicted bug)* | **Not present.** 132 boundary blocks all-zero; 21 adjacent RNA pairs probed |
| Labels vs `.ct` column 5 | PASS, 0/325 disagreements. **62.15% paired** |
| ringcorr degree sum == 2 x correlations | PASS, 78 == 2 x 39; 0 per-position mismatches |
| Normalization vs ShapeMapper2 | PASS after fix (see above) |
| Report printed **after** output write | PASS, proven at runtime: forcing the write to fail yields **0 bytes** on stdout |

### Smoke script

`scripts/smoke_check.py` — 40 checks, numpy/pandas only, nonzero exit on
failure. It recomputes seqcontext, ringcorr, labels and the norm factor
**independently from the raw files** rather than calling probemap's own
helpers, so a bug cannot hide behind the check meant to catch it. The agent
verified it can go red by injecting 5 bugs one at a time (cross-RNA bleed,
ringcorr counting only `i`, the old normalization, inverted labels,
report-before-write); each exited 1, all files restored byte-identical.

### Flagged, not fixed

| Issue | Disposition |
|---|---|
| `reactivity_std_err` passed through **unscaled** while `reactivity_norm` was divided by the factor | **Fixed by orchestrator.** Now matches `Norm_stderr` to 4.998e-07; was off by 2.592e-02. Ratio 56.9758 == 1/factor exactly |
| seqcontext windows by row adjacency, not by `position` | Open — latent bug for tables with gaps in `position` |
| CLI catches only `ProbemapError`/`FileNotFoundError` | Open — other errors give a traceback and exit 1, not `error:` + exit 2 |
| In the 22-RNA set `reactivity_std_err` is 100% filled, a constant-0 column | Open — drives the "100.0% affected" line in the report |
| `paired_labels_from_ct(..., rna_id=...)` on a multi-RNA table | Open — returns a subset, but `featurize` requires full length, so it raises |

**Unverified:** two datasets on macOS/py3.13 only. Not exercised: RNP-MaP
profiles, Windows/Linux, Task B.

---

## Agent 2 — QC batch-effect diagnostic

**Assigned:** SPEC 5.2 — a standalone, optional diagnostic that detects whether
reactivity distributions differ systematically across reagent/batch groups,
explicitly **not** wired into any pipeline.

**Delivered:** `src/probemap/qc.py`, `check_batch_effects(table, by="reagent", ...)`
returning a `BatchEffectReport` whose `.format()` mirrors `MissingValueReport`.

### Statistical choices

- **scipy is lazy-imported.** scipy 1.14.1 is installed locally but is **not**
  in `pyproject.toml` dependencies — a hard import would have worked here and
  broken for anyone installing from GitHub. Falls back to a numpy ECDF
  implementation; the path taken is recorded in `report.ks_backend`.
- **Holm–Bonferroni** correction by default (BH available). Pair counts are
  small and a QC alarm should not cry wolf.
- **Effect size gated with significance.** Flags only when `p_adj < alpha`
  **and** KS *D* >= 0.10, because per-nucleotide *n* in the tens of thousands
  makes every trivial difference "significant".
- NaN **excluded, never filled**; differential dropout reported separately, as
  it is a batch effect the KS test structurally cannot see.
- Domain-aware caveat: **DMS only modifies A and C**, so a DMS-vs-SHAPE gap is
  partly base composition — suggests re-running per nucleotide.

### Evidence

| Case | Result |
|---|---|
| Planted effect (different distributions + dropout) | D=0.482, p_adj=2.3e-36 → **flagged, `strong`** |
| Null (identical distributions) | D=0.074, p=0.251 → **not flagged** |
| **Null x 200 replicates** | **3.5% flagged at alpha=0.05** — at or below nominal |
| 3 groups, 2 genuinely different | Correctly flags 2 of 3 pairs; near-identical pair not flagged |
| **Large-n trap**: 20,000/group, real 10% shift | D=0.040 but p=1.5e-14 → **correctly not flagged** |
| Backend agreement scipy vs numpy | D identical to <=2.8e-17 |
| Error paths (10 cases) | All raise package exceptions; no bare `KeyError` escapes |

**Standalone confirmed:** no reference to `qc` anywhere else in `src/`.

**Open concern:** **937 lines** for one diagnostic function — larger than
`io.py` (413) and the biggest file in the package, for something SPEC calls
optional and non-blocking. Warrants a review for scope creep.

---

## Agent 3 — Documentation and install

**Assigned:** MkDocs site, rewritten README, and **provably correct**
install-from-GitHub instructions.

**Delivered:** 10 pages + `mkdocs.yml` (Material theme, mkdocstrings pulling
the API reference from live docstrings via `paths: [src]`, so it tracks `src/`
rather than rotting). `mkdocs build --strict` **exits 0 with zero warnings**.
Added the `probemap-featurize` console entry point and a `docs` extra.

### The headline finding: the GitHub install is broken and fails silently

The repo **does** have a reachable remote, so the agent tested the real URL
rather than only the local proxy:

```
pip install git+https://github.com/wjarret/probemap.git   ->  "Successfully installed probemap-0.0.1"
python -c "import probemap"                               ->  ModuleNotFoundError
```

`origin/main` == local `HEAD` == `95393db`, containing only the six scaffold
files. **`src/` and `data/` are untracked and have never been pushed.** pip
clones, builds a **1,932-byte** metadata-only wheel, reports success, and
installs no package and no console script.

| Install path | Result |
|---|---|
| `pip install git+https://github.com/wjarret/probemap.git` | **Empty package.** 1,932-byte wheel, `ModuleNotFoundError` |
| `pip install .` (local) | Works. 40,170-byte wheel, imports, entry point, real run |
| `pip install 'git+file:///<mirror with src committed>'` | Works. **Identical wheel, same SHA-256** |

The third test is the proof the packaging itself is sound: the same tree with
`src/` committed installs correctly over the git transport, which differs from
the GitHub URL only in transport.

**Fix required: `git add src data && git commit && git push`.**

### Executed vs. transcribed

Every command in the docs was **executed**, not transcribed. Beyond the two
canonical runs: `--table` mode, `--fill-value -1`, `include_std_err=False`,
`window` 0/1/3/5, ringcorr options, `qc.check_batch_effects`, and four error
paths. The custom-`FeatureModule` example was written and run. The `--help`
block was diffed against live output — exact match. The agent re-ran its full
sweep after Agent 1 modified `src/` mid-session; output was byte-identical.

### Contradictions found against SPEC.md

1. **Generic schema** — SPEC 5.1 item 4 lists `mutation_rate` and `std_err` as *required*; the code requires only `rna_id, position, nucleotide, reactivity`.
2. **`mutation_rate` is dead** — named in the SPEC schema, preserved on ingest, consumed by nothing.
3. **SPEC 4.3 contradicts itself** — "must not error ... it should raise a clear, specific exception". Code implements the second clause.
4. **`--task binding_site` can never work** — `DEFAULT_MODULES` advertises `diffreact`, which is not registered, so the documented Task B default always fails.
5. **SPEC 2's install URL does not work** — as above.

---

## Agent 4 — Build log

**Delivered:** `BUILD_LOG.md`, 293 lines, 9 sections, 8 tables. Starting state,
the scaffold-name bug and shell audit, data provenance and licenses, all source
files, eight design decisions with reasoning, the missing-value policy, the
objective breakdown, and a SPEC 2–10 coverage table.

Flagged two things beyond its brief:

- SPEC 7.1 (RMDB) and 7.2 (GSE152483) demand **build-time verification** that was never performed.
- The session date (2026-12-15) is **past the SPEC MVP deadline of 2026-11-23**, so the timeline fallback should be renegotiated explicitly rather than assumed.

It stated plainly that no code in `src/` had been executed at time of writing,
and made no prediction about the then-running agents.

---

## Wave 2

Launched once the featurizer was verified. File ownership again disjoint;
`src/probemap/__init__.py` and `features/__init__.py` withheld and wired by the
orchestrator after all three reported.

| # | Agent | Objective | Files owned | Status |
|---|---|---|---|---|
| 5 | Modeling layer | `train()`, `evaluate()`, baseline — SPEC 6 | `train.py`, `evaluate.py`, `baseline.py` | done |
| 6 | Test suite | pytest + fixtures — SPEC 9 | `tests/` | done |
| 7 | diffreact | Differential module — SPEC 4.4 | `features/diffreact.py` | done |

---

### Agent 5 — Modeling layer

`train.py` (913), `evaluate.py` (926), `baseline.py` (328). `backend` is
required via a sentinel, so omitting it raises a `ProbemapError` naming both
options rather than a bare `TypeError`. Estimator default
`HistGradientBoostingClassifier`: accepts NaN natively (so a future
non-filling path needs no change) and ~8x faster than RF here.

**Grouped CV is enforced, not assumed.** `_check_no_leakage()` runs on every
fold of every call, not behind a flag; ungrouped splitters are refused.

**Results — 22 RNAs, 11,070 nt, prevalence 0.5924, 5-fold StratifiedGroupKFold**

| Model | AUROC mean ± sd | AUPRC |
|---|---|---|
| baseline (threshold, no learning) | 0.7809 ± 0.0319 | 0.7904 |
| model: reactivity only | 0.7773 ± 0.0244 | 0.8015 |
| model: reactivity + seqcontext | **0.8482 ± 0.0305** | **0.8786** |

Leave-one-RNA-out (22 folds) shows roughly 2x the spread, and is the honest
headline: baseline 0.7820 ± 0.0647; reactivity 0.7545 ± 0.0970 (range
0.5333–0.8838); mixed 0.8270 ± 0.0544. Reproduced independently through the
public API by the orchestrator: identical to 4 dp.

**Finding 1 — the 0.0-fill does not inflate Task A scores; it mildly deflates
them.** This contradicted the orchestrator's stated hypothesis. Only 3.43% of
reactivities are missing; their paired rate is 0.5895 against a base rate of
0.5925; and because every filled row gets `reactivity_norm == 0.0` exactly,
they form one tied block contributing AUROC of **exactly 0.5000** (measured).
A pocket of noise, not of fake signal. Measured-only scoring is better by
+0.004 to +0.013. Both slices are now reported unconditionally, since this is a
property of this dataset rather than a guarantee.

**Finding 2 — a gradient-boosted model on reactivity alone does not beat the
trivial threshold rule.** 0.7773 vs 0.7809 (5-fold); 0.7545 vs 0.7820 (LORO),
winning 8 of 22 RNAs, worst case −0.25. The entire gain comes from
`seqcontext` (19 of 22). This is exactly what SPEC 9's mandatory baseline
exists to catch: without it, 0.777 would have read as "the model works".

**Honest caveat on the leakage anti-test.** Grouped 0.8408 vs ungrouped 0.8393
— almost no inflation, because these 30 features carry no RNA identity to
memorize. Adding an `rna_index` column made the leak appear at once (0.8246 vs
0.8420). Grouping remains mandatory and the harness detects a leak when the
feature set exposes one; on *this* feature set it is not what limits the score.

**AutoGluon 1.5.0 was present, so the backend was verified for real:** AUROC
0.8187 vs sklearn 0.7982 on the same split, through the identical `evaluate()`
call, 0 fold overlaps. Nothing was pip-installed.

**n_jobs trap, measured:** unbounded HGB OpenMP against 4 fold threads
oversubscribes and *loses* 42% (15.0s → 21.3s). Bounding the inner fit gives
5.9s → 2.5s. Guidance: `train(n_jobs = cores // evaluate_n_jobs)`.

**Known wart:** each fold's AutoGluon clone creates a temp model directory and
`evaluate()` never calls `cleanup()`; a 22-fold run leaves 22 directories.

---

### Agent 6 — Test suite

**356 tests, ~6.3 s.** After wiring: 353 passed, 2 skipped (they self-skip once
`diffreact` is registered), 1 xfail (the known row-adjacency bug). Green in
three environments: with SciPy, without SciPy, and with no `PYTHONPATH` (a
`conftest.py` fallback adds `src/` only when the import fails, so an installed
copy wins in CI).

`helpers.py` imports **no probemap** — it transcribes ShapeMapper2's
`find_boxplot_factor` from source and brute-forces seqcontext and ringcorr, so
no bug can hide behind the check meant to catch it. Fixtures are generated once
by a seeded script, pinned by SHA-256 in a manifest, and never regenerated at
test time; determinism uses `random.Random` rather than `numpy.random.Generator`,
whose stream NumPy may change in a major release.

**22 bug injections**, each applied, tested and reverted with a checksum
verification; `src/` confirmed byte-identical afterwards. All 22 went red.
Largest blast radii: seqcontext offsets shifted by one (13 tests), `read_ct`
reading column 4 instead of 5 (12), the pre-fix normalization (8), `<`/`{`
treated as unpaired (8).

**The agent corrected the brief twice, after measuring.** The instruction that
`weeks_set` norm factors "must come back ~1.000" was overstated: they land in
0.709–1.070 (the file was normalized by a mix of pipeline versions). The test
asserts every factor in (0.60, 1.20) and spread < 2.0, which goes red on the old
code (0.349–1.252, spread 3.58x). It also **wrote and then deleted** a third
normalization test — Spearman rho of factor vs RNA size, 0.38 fixed vs 0.48
buggy — because it could not separate the two, i.e. the same vacuous-test trap
the brief warned about. Both negative results are recorded in a comment so
nobody re-adds them.

**New bugs reported (not fixed — the agent did not own `src/`):**

1. `read_shapemapper_profile` and `read_generic_table` wrap pandas'
   `FileNotFoundError` into `ParseError` via a broad `except Exception`, so the
   CLI's friendly `error: no such file` branch **can never fire** for
   `--profile` or `--table`. Message quality only; exit code is 2 either way.
2. That same broad `except` would relabel a `MemoryError` or an internal pandas
   fault as "this file is not a valid TSV".
3. `read_ringmapper_corrs` parses the declared RNA length but never validates
   `i`/`j` against it; a corrupt `.corrs` yields no features instead of an error.

**Cross-platform (SPEC 10):** no absolute paths or shell use; `pathlib`
throughout; the generator writes `newline="\n"` and `tests/.gitattributes`
marks `data/** -text`, so `core.autocrlf` on Windows cannot rewrite fixture
bytes and break every SHA-256 in the manifest.

---

### Agent 7 — diffreact (SPEC 4.4)

`features/diffreact.py` (499). Columns: `diff_reactivity` (raw difference),
`diff_smoothed` (centred sliding-window mean, default 3 nt), `diff_zscore`.
Reuses `normalize_profile` rather than forking it, so the recently corrected
normalization cannot drift. No p-values, thresholds or hit-calling anywhere —
SPEC 1's scope boundary is quoted in the module docstring.

**It caught a silent-failure bug in its own code.** It had relied on
`merge(suffixes=("","_second"))`, but pandas only suffixes *colliding* columns;
the profile key-frame had no `nucleotide` column, so the merged column came
back un-suffixed and **the sequence-alignment check was skipped entirely** — a
3-nt sequence shift passed clean. Fixed with an explicit rename before the
merge.

Synthetic verification: planted change gives z = −9.67 at centre against max
|z| = 0.161 elsewhere; identical conditions give exactly 0.0 with the sd==0
guard firing; joint vs per-RNA featurization differ by **0.0**; NaN propagates
through the window and is counted by `featurize`; 6 misalignment modes raise
with actionable messages.

**API wart worth fixing:** `window=3` means **full width** here but **half
width** (±3, 7 nt) in `seqcontext`. Same name, same package, different
semantics. Even windows are rejected and the error explains the difference,
which mitigates but does not remove the trap.

**Real-data validation outstanding** — no two-condition dataset is committed,
so the biological calibration (is a 3-nt window right for RNP-MaP footprints?)
is unverified.

---

## Open items

| Item | Severity | Status |
|---|---|---|
| ~~`src/` and `data/` never committed~~ | — | **fixed**: pushed, GitHub install verified working in a clean venv |
| MVP deadline (2026-11-23) passed; scope not renegotiated | **needs decision** | open — user |
| SPEC 7.1 / 7.2 dataset verification never done | high | open — blocks Task B and `diffreact` real-data validation |
| ~~`--task binding_site` advertises an unregistered module~~ | — | **fixed**: `diffreact` registered; Task B featurizes end to end |
| No CI workflow yet (SPEC 10) | high | queued — tests exist and are cross-platform ready |
| No `ensemble()` yet (SPEC 6.2) | medium | queued — `evaluate()` already accepts an ensemble predictor, tested |
| `qc.py` 937 / `evaluate.py` 926 / `train.py` 913 lines; package now 5,372 | medium | open — consolidation pass warranted |
| `window` means full width in `diffreact`, half width in `seqcontext` | medium | open — rename before anyone depends on either |
| CLI has no `--second-condition` flag, so `diffreact` is Python-API-only | medium | open |
| AutoGluon fold clones leave temp dirs; `cleanup()` never called | medium | open |
| seqcontext windows by row adjacency, not `position` | medium (latent) | open — pinned by a strict-xfail test |
| Broad `except Exception` masks the CLI's friendly missing-file message | low | open |
| `read_ringmapper_corrs` does not validate `i`/`j` against declared length | low | open |
| `mutation_rate` ingested but unused | low | open |
| RNP-MaP profiles (SPEC 5.1 item 3) untested — no fixture | medium | open |
