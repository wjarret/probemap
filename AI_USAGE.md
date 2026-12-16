# AI usage

`probemap` was built with **agentic coding tools**, not by pasting code in and
out of a chat window. This file records the real workflow, including the parts
that went wrong.

Companion records, written as the work happened rather than reconstructed
afterwards: [`BUILD_LOG.md`](BUILD_LOG.md) (session narrative and design
decisions) and [`AGENT_LOG.md`](AGENT_LOG.md) (what each delegated agent was
assigned, what it proved, and what it could not).

## Tools

| | |
| --- | --- |
| Agent | **Claude Code** (CLI), Opus-class model, running in the repository with file and shell access |
| Mode | Agentic: the agent reads files, writes files, runs commands, and iterates on the output |
| Chat UI | Used only for scoping discussion, never as the path by which code reached the repo |
| Share of code | Essentially all of `src/`, `tests/`, `scripts/` and `docs/` was written by the agent |
| Share of judgement | Scope, the specification, verification standards, and every "is this actually true?" call were mine |

`SPEC.md` is the design brief the whole project is built against. It was written
first, deliberately detailed enough that an agent could be held to it, and it is
what every later claim gets checked against.

## Workflow

The pattern that worked was **orchestrator plus disjoint subagents**.

1. Decompose the remaining work into objectives, each with **explicit file
   ownership**, so parallel agents cannot collide on the same file.
2. Dispatch a wave of agents whose ownership is disjoint and whose dependencies
   are already built.
3. Require each agent to report what it *executed*, separately from what it
   merely wrote.
4. Fold the results in centrally, then dispatch the next wave.

`src/probemap/__init__.py` was withheld from every agent and edited only by the
orchestrator, because it is the one file every objective wants to touch — a
guaranteed write race otherwise. Four waves ran this way; the objective table and
per-wave results are in `AGENT_LOG.md`.

The single most useful instruction given to agents was that **"it runs" is not
the standard**. Verification had to be independent: recompute the answer from the
raw files, don't call the function you are trying to check.

## Representative episodes

### 1. A correctness bug that "working code" completely hid

The featurizer ran on the first attempt and produced exactly the predicted
shapes: 325 × 33 and 11,070 × 30. The bug was in the **values**.

Told to verify the boxplot normalization against ShapeMapper2's reference
implementation, the agent fetched `find_boxplot_factor` and found the
implementation deviated in three ways — the Tukey fence `Q3 + 1.5·IQR` instead of
`1.5·|Q1−Q3|`, the "take whichever cutoff discards fewest points" rule missing
entirely, and a different averaging denominator. The normalization factor was
`0.4533×` the correct one, making every reactivity **2.206× too large**.

The part that mattered most: the `<100` and `≥100` branches disagreed
*systematically*, with the old/reference ratio spanning 3.6× and clustering by
RNA size. Feature scale was therefore correlated with RNA length — and
cross-validation here is grouped **by RNA**. That artifact would have sat
directly across the train/test boundary, and nothing in the output would have
looked wrong.

After the fix, reactivities match ShapeMapper2's own `Norm_profile` column to
`4.99e-07`, which is its six-significant-figure rounding floor.

### 2. My own instruction was wrong, and the agent said so

For that same check I specified validating normalization by **Pearson r > 0.95**
against `Norm_profile`. The agent reported that this check is **vacuous**: r came
back `1.000000` both before and after the fix, because both columns are scalar
multiples of the same raw profile and Pearson correlation is scale-invariant. It
is structurally incapable of detecting a normalization-*factor* error. The agent
compared the factors instead, which is how the bug surfaced.

This is the episode I would hand a classmate. The agent did not just execute the
instruction; it noticed the instruction could not fail, and that is the property
a validation check has to have.

### 3. A failure of mine that propagated into the test suite

I recorded in `AGENT_LOG.md` that the measured metrics were bit-identical across
scikit-learn 1.0–1.10. **That was wrong**, and the test suite inherited it as
tolerances too tight to survive CI.

`StratifiedGroupKFold(shuffle=True)` lays the 22 RNAs into folds *differently*
under scikit-learn 1.7.2 and 1.10.0. The fitted model is unchanged; only which
RNAs share a fold moves. Measured drift reached 0.0100 AUROC — three tests were
red on the newer dependency set and would have reddened 9 of 12 CI cells.

The fix was to **measure rather than widen until green**: tolerances were raised
to the drift actually observed, the false claim in the test docstring was
corrected, and new tests were added that pin the numbers an order of magnitude
tighter on an unshuffled `GroupKFold`, which agrees to six decimal places across
both versions. The headline results stand as measured values, with the caveat
that fold assignment alone moves AUROC by up to 0.010 — about a third of the
reported standard deviation.

### 4. pip reported success and installed nothing

Asked to verify the install instructions rather than transcribe them, the
documentation agent ran the real GitHub URL:

```
pip install git+https://github.com/wjarret/probemap.git  ->  "Successfully installed probemap-0.0.1"
python -c "import probemap"                              ->  ModuleNotFoundError
```

`src/` and `data/` were untracked and had never been pushed, so pip cloned a
scaffold, built a **1,932-byte metadata-only wheel**, and reported success. The
agent proved the packaging itself was sound by installing the same tree with
`src/` committed over the identical git transport — byte-identical wheel, same
SHA-256. A README that said "install from GitHub" would have been false for every
reader.

### 5. Writing tests found two more bugs in shipped code

The test-suite agent found that `evaluate()` **handed `rna_id` to the model as a
feature**. With a string id a bare estimator crashed; with a *numeric* id it
silently became a feature encoding RNA identity — exactly the leak grouped CV
exists to prevent. Reproduced both ways before fixing: pure-noise features scored
**0.5380 with the column and 0.4871 without**.

## Division of labour

| Agents did | I did |
| --- | --- |
| Wrote essentially all source, tests, docs, scripts | Wrote `SPEC.md`; set scope and the verification standard |
| Ran the pipeline on real data and reported measurements | Decided what counts as proof, and rejected "it runs" |
| Fetched reference implementations and compared against them | Caught and corrected my own false version-stability claim |
| Reported bugs they could not fix, rather than hiding them | Chose what to fix now vs. record as an open item |
| | Owned `__init__.py` to prevent concurrent-write races |

## How correctness was verified

Nothing here rests on the agent's say-so.

- **Independent recomputation.** `scripts/smoke_check.py` runs 40 checks using
  only numpy and pandas, recomputing sequence context, RING degree, labels and
  the normalization factor **from the raw files** rather than by calling
  `probemap`'s own helpers — so a bug cannot hide behind the check meant to catch
  it.
- **Against an external reference.** Normalized reactivities match ShapeMapper2's
  `Norm_profile` to 4.99e-07; labels match column 5 of the `.ct` file with 0/325
  disagreements.
- **Bug injection.** Both the smoke check and the new regression tests were
  verified to be *capable of failing*: five bugs were injected one at a time into
  the smoke check (each exited non-zero, all files restored byte-identical), and
  reverting the `evaluate()` fix turns 3 of its 4 regression tests red, the
  `train()` fix 2 of 3.
- **A leakage control.** Task B includes a positive control that deliberately
  leaks; it scores 0.9856, which is what a leaked result looks like, against
  0.7272 for the real model.
- **Across environments.** All 667 tests are green on dependency sets from
  scikit-learn 1.0.2 through 1.10.0 and on a 3-OS × Python 3.10–3.13 CI matrix.

Full detail: [Results and verification](docs/results.md).

## Reflection

Two things I would tell a classmate.

**The bottleneck is verification, not generation.** The agent produced 1,718
lines of plausible, well-structured code before a single line had ever been
executed — and the first real bug was a 2.2× scale error that left every shape,
type and smoke test looking perfectly healthy. Code volume arrives fast;
confidence does not, and the only thing that produced confidence was recomputing
answers independently and checking against an external reference.

**Design checks that can fail.** My Pearson-correlation check felt rigorous and
was worthless. The agent caught it, which was lucky — a less adversarial prompt
would have returned `r = 1.000000`, a green tick, and a silently broken
normalization. Asking "could this check ever come back red?" caught more real
problems than any other habit in this project, including the one time it caught
me.
