# Results and verification

What `probemap` actually scores on real data, how to reproduce it, and how the
numbers were checked.

Every figure on this page was **measured**, not transcribed. All of them were
re-measured on 2026-12-16 with the commands shown, on numpy 2.1.3 /
pandas 2.2.3 / scikit-learn 1.7.2.

!!! warning "Read this before quoting any number here"
    This is a **demonstration that the pipeline reaches both tasks on real
    data**, not a validated biological result. On Task B a reactivity threshold
    that learns nothing still beats the trained model. The honest summary is in
    [What the numbers say](#what-the-numbers-say).

## Task A — paired vs. unpaired nucleotides

**Data.** The 22-RNA Weeks set shipped in `data/example/weeks_set/`
(pre-normalized SHAPE reactivities plus dot-bracket structures).

| | |
| --- | --- |
| Nucleotides | 11,070 |
| RNAs (CV groups) | 22 |
| Prevalence (paired) | 0.5924 |
| Split | `GroupKFold(n_splits=5)`, grouped by `rna_id` (SPEC §6.3) |
| Model | `HistGradientBoostingClassifier` (sklearn backend default) |
| Baseline | Reactivity threshold, low = paired (SPEC §6.4) |

| Feature modules | AUROC | sd | AUPRC | Columns |
| --- | ---: | ---: | ---: | ---: |
| `reactivity` | 0.7752 | 0.0170 | 0.8001 | 6 |
| `seqcontext` | 0.7669 | 0.0123 | 0.8065 | 32 |
| **`reactivity` + `seqcontext`** | **0.8432** | 0.0110 | **0.8770** | 34 |
| *baseline (threshold)* | 0.7752 | 0.0198 | 0.7865 | — |

**The headline:** combining chemistry with sequence beats the SPEC §6.4 baseline
by **+0.068 AUROC**. Neither module alone does — `reactivity` alone ties the
baseline almost exactly (0.7752 vs 0.7752), which is the expected result, since
the baseline *is* a reactivity threshold and a single feature cannot do much more
with it. The gain is in the combination.

AUPRC chance level here is the prevalence, 0.5924.

### Figures

![ROC, model against the reactivity-threshold baseline](assets/taskA-roc-light.png#only-light)
![ROC, model against the reactivity-threshold baseline](assets/taskA-roc-dark.png#only-dark)

The curves are **pooled out-of-fold**: each nucleotide is scored by the fold in
which its RNA was held out entirely, then all 11,070 are pooled into one curve.
A pooled AUROC is not the mean of the five fold AUROCs, which is why 0.841 here
differs slightly from the 0.8432 in the table above — the table reports the mean
across folds and its standard deviation, which is the number to quote.

![Precision-recall, with prevalence marked as the chance level](assets/taskA-pr-light.png#only-light)
![Precision-recall, with prevalence marked as the chance level](assets/taskA-pr-dark.png#only-dark)

The horizontal rule is the **prevalence**, 0.592 — the AUPRC a coin-flip
classifier gets on this data. AUPRC has no fixed chance level, so quoting it
against 0.5 would overstate both the model and the baseline here.

![AUROC advantage over the baseline, per feature set](assets/taskA-delta-light.png#only-light)
![AUROC advantage over the baseline, per feature set](assets/taskA-delta-dark.png#only-dark)

This one plots **differences**, not absolute AUROC, for two reasons. A
difference has a real zero, so the bars start at the baseline honestly; absolute
AUROC would have meant either a chart truncated at 0.70, which exaggerates every
gap, or a zero-based one on which a 0.068 margin is invisible. And because every
configuration is scored on the *same* `GroupKFold` splits, fold *k*'s difference
is a matched comparison — the spread of five paired differences says far more
about whether a margin is real than two independent standard deviations that
largely measure which RNAs happened to land in which fold.

Read it as: `mixed` clears the baseline with every fold difference on the same
side of zero. `reactivity` alone lands on **+0.0000** — a gradient-boosted model
given only reactivity features recovers the hand-tuned threshold and nothing
more. `seqcontext` alone sits slightly below, but its whiskers cross zero, so at
n=5 that difference is not resolved and the figure says so rather than letting
the red bar claim a loss.

Reproduce:

```bash
python3 examples/getting_started.py            # the numbers
pip install -e ".[plots]"
python3 examples/make_figures.py --out docs/assets   # the figures above
```

`matplotlib` is an optional extra, not a dependency — probemap itself draws
nothing. See [`examples/make_figures.py`](https://github.com/wjarret/probemap/blob/main/examples/make_figures.py).

## Task B — protein binding site vs. non-site

**Data.** GEO [GSE152483](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152483)
(Weidmann et al. 2021). Not redistributed in this repository — the script
downloads it.

Features come from in-cell / cell-free SHAPE-MaP; labels are regenerated from
the RNP-MaP tables. **They share only the nucleotide coordinate system — no
column feeds both**, and sequence agreement was verified base-by-base at every
joined position.

| | |
| --- | --- |
| Nucleotides | 18,965 |
| RNAs (CV groups) | 3 — HsXIST (18,368), MmRNaseP (323), MmRmrp (274) |
| Prevalence (site) | 0.2004 |
| Split | Leave-one-RNA-out, grouped by `rna_id` (SPEC §6.3) |

| Model | AUROC | sd | AUPRC |
| --- | ---: | ---: | ---: |
| `reactivity` + `seqcontext` + `diffreact` | 0.7272 | 0.1060 | 0.3152 |
| `reactivity` + `seqcontext` | 0.7132 | 0.1177 | 0.3183 |
| `diffreact` only | 0.6670 | 0.1332 | 0.2676 |
| `seqcontext` only *(sequence floor)* | 0.6336 | 0.1062 | 0.2104 |
| ***baseline (threshold, high = site)*** | **0.7670** | 0.0808 | 0.3623 |
| *baseline (threshold, low = site)* | 0.2330 | 0.0808 | 0.0888 |

**The baseline wins by 0.040 AUROC.** That is the result, and it is reported as
such. AUPRC chance level is 0.2004, so an AUPRC of 0.32 is a real but modest
gain.

Three things worth reading off that table:

- **The grouping is brutal and that is correct.** The three groups are
  18,368 / 323 / 274 nucleotides, so every fold either trains on almost nothing
  or scores on almost nothing. The spread (sd 0.106) is the result, not the mean.
- **The two baseline directions are exact mirrors** (0.7670 and 0.2330). AUROC is
  rank-based, so scoring below chance is not a bug. Which direction is right is
  an empirical question for Task B, not a chemistry constraint — protein contact
  can protect a nucleotide or expose it.
- **`diffreact` adds least** (+0.0139), despite SPEC §4.4 naming it the Task B
  default module.

Reproduce (downloads ~GEO archive on first run):

```bash
PYTHONPATH=src python3 scripts/taskb_demo.py --data-dir /tmp/gse152483 --download
```

### Figures

![ROC, model against the reactivity-threshold baseline](assets/taskB-roc-light.png#only-light)
![ROC, model against the reactivity-threshold baseline](assets/taskB-roc-dark.png#only-dark)

!!! warning "Why these AUROCs are not the ones in the table"
    The curve pools every out-of-fold prediction into one ROC, and **HsXIST is
    97% of the data** (18,368 of 18,965 nucleotides). So the pooled curve is
    essentially XIST's curve — 0.594 for the model, 0.694 for the baseline —
    while the table reports the mean over the three folds, 0.7272 and 0.7670,
    in which the two tiny RNAs count as much as XIST does.

    Both views agree on the only thing that matters here: **the baseline is
    above the model.** But the mean-over-folds is the number to quote, and
    neither number should be read as a stable estimate from three groups.

![Precision-recall, with prevalence marked as the chance level](assets/taskB-pr-light.png#only-light)
![Precision-recall, with prevalence marked as the chance level](assets/taskB-pr-dark.png#only-dark)

The chance line sits at the prevalence, **0.200**. Against 0.5 the model's 0.259
would look like a catastrophe; against 0.200 it is a small real gain that the
baseline's 0.379 still beats.

![AUROC advantage over the baseline, per feature set](assets/taskB-delta-light.png#only-light)
![AUROC advantage over the baseline, per feature set](assets/taskB-delta-dark.png#only-dark)

Every bar is on the losing side of zero, and the empty right half of the axis is
the finding. Two details repay a second look:

- The **top two configurations' whiskers cross zero** — full is
  −0.0399 ± 0.0537 and no-`diffreact` is −0.0538 ± 0.0564 over three folds,
  and each wins on one fold (+0.0196 and +0.0016 respectively, both on a
  small RNA). At n=3 even the loss is not resolved. Reporting "the baseline
  wins by 0.040" without that caveat overstates the evidence in the other
  direction.
- The ordering is monotone in how much chemistry each configuration has —
  `seqcontext` only (−0.1335), `diffreact` only (−0.1000), no `diffreact`
  (−0.0538), full (−0.0399). Adding features helps, consistently; it just never
  gets back to a threshold on raw reactivity.

Reproduce:

```bash
PYTHONPATH=src python3 scripts/taskb_demo.py --data-dir /tmp/gse152483 --download
pip install -e ".[plots]"
PYTHONPATH=src python3 examples/make_figures.py \
    --task b --data-dir /tmp/gse152483 --out docs/assets
```

### The real caveat is confounding, not leakage

A plain reactivity threshold already scores 0.77. The most likely reason is
**shared accessibility**: a flexible, solvent-exposed nucleotide is both more
1M7-reactive and more SDA-crosslinkable. That is a common cause, not evidence
that anything here detects protein binding as such. `diffreact` is the only
feature specifically about protein-*dependent* change, and it is the one that
adds least.

A proper result would need many more RNAs carrying both an RNP-MaP table and a
SHAPE-MaP pair. This archive has three, and one of them is 97% of the data.

### Leakage positive control

Run with `--leak-control`, the script builds `diffreact` on the label's own
columns — a deliberate tautology:

| | AUROC |
| --- | ---: |
| Deliberately circular control | **0.9856** |
| Highest honestly reported figure | 0.7670 |

That contrast is the point: 0.99 is what leakage looks like in this setup, and
nothing reported above is near it.

## What the numbers say

| Claim | Supported? |
| --- | --- |
| The pipeline runs end to end on real data for both tasks | **Yes** |
| Combining chemistry + sequence beats the Task A baseline | **Yes**, +0.068 AUROC |
| The package detects protein binding sites usefully | **No.** The baseline beats the model by 0.040 |
| `diffreact` earns its place as the Task B default | **No.** It adds +0.014 and is the weakest contributor |
| Results are free of train/test leakage | Grouped CV is enforced and checked; the control scores 0.99 vs 0.77 reported |

## How these numbers were verified

- **Independent recomputation.** `scripts/smoke_check.py` runs 40 checks using
  only numpy and pandas, recomputing sequence context, RING degree, labels and
  the normalization factor from the raw files rather than by calling `probemap`.
- **External reference.** Normalized reactivities match ShapeMapper2's own
  `Norm_profile` column to **4.99e-07** (its six-significant-figure rounding
  floor); Task A labels match column 5 of the `.ct` file with **0/325**
  disagreements.
- **Grouped CV is enforced, not assumed.** `evaluate()` refuses an ungrouped
  splitter and sets `leakage_checked = True` only after verifying no `rna_id`
  appears in both sides of a fold.
- **Bug injection.** Checks were verified capable of failing: five bugs injected
  one at a time into the smoke check each turned it red (all files restored
  byte-identical), and reverting the `evaluate()` leak fix turns 3 of its 4
  regression tests red.
- **Cross-environment.** All 667 tests are green on dependency sets from
  scikit-learn 1.0.2 through 1.10.0 and on a 3-OS × Python 3.10–3.13 CI matrix
  (a few skip without the optional AutoGluon backend; one is a documented
  `xfail`).

### A caveat on reproducibility

The default splitter, `StratifiedGroupKFold(shuffle=True)`, assigns the 22 Task A
RNAs to folds **differently across scikit-learn versions** — measured drift up to
0.0100 AUROC between 1.7.2 and 1.10.0, roughly a third of the reported standard
deviation. The model is unchanged; only fold membership moves.

Every Task A figure on this page therefore uses the unshuffled
`GroupKFold(n_splits=5)`. That fixes the folds, and the baseline becomes exactly
reproducible — but it does not make the *model* bit-identical, because the
estimator has its own version-to-version drift:

| On the same fixed split | scikit-learn 1.7.2 | scikit-learn 1.10.0 |
| --- | ---: | ---: |
| baseline | 0.7752 | 0.7752 |
| `reactivity` + `seqcontext` | 0.8432 | 0.8420 |
| **margin over baseline** | **+0.0680** | **+0.0668** |

The baseline is identical to four decimal places, which is the split doing its
job. The remaining 0.0012 is `HistGradientBoostingClassifier` itself. Figures on
this page were measured on 1.7.2; expect the model column to move in the third
decimal on a fresh install, and the conclusion not to move at all.
