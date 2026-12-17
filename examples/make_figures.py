#!/usr/bin/env python3
"""Draw the figures for a probemap Task A run.

probemap itself produces no graphics on purpose -- a library other code
imports should not drag a plotting stack along, so `matplotlib` is an
optional extra rather than a dependency. What probemap *does* hand you is
tidy frames that are already plot-shaped:

    EvaluationReport.oof           per-nucleotide y_true + score  -> ROC, PR
    EvaluationReport.fold_table()  per-fold metrics               -> error bars
    compare(reports)               model-vs-baseline table        -> bars

This script turns those into three figures:

    <task>-roc-<theme>.png    pooled out-of-fold ROC, model against the
                              fixed-threshold baseline, with chance marked
    <task>-pr-<theme>.png     the same for precision-recall, with prevalence
                              as chance (AUPRC's chance level is NOT 0.5)
    <task>-delta-<theme>.png  AUROC advantage over the baseline per feature
                              set, as paired per-fold differences

<task> is taskA (paired vs. unpaired, ships with the repo) or taskB (protein
binding site vs. non-site, needs the GSE152483 archive; see
scripts/taskb_demo.py --download).

<theme> is light and dark: the documentation site has a dark mode, and a
white figure on a slate page is a defect, so both are drawn by default.

Usage:

    pip install -e ".[plots]"
    python3 examples/make_figures.py
    python3 examples/make_figures.py --data demo --out /tmp/figs

Cross-validation is grouped by RNA (SPEC 6.3), so every score plotted here
comes from a fold in which that RNA was entirely held out.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import GroupKFold

# Only this one needs the path fix-up, so only this one sits below it: the
# script is meant to run straight from a clone, installed or not.
REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import probemap

# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------
# The slot ORDERING is the colour-blind-safety mechanism, not decoration:
# these are the first two of a sequence checked for CVD separation, so
# "take the first n" is the supported way to use it. Text never wears a
# series colour -- labels stay in the ink tokens and the coloured mark
# beside them carries identity.
#
# Both modes are *selected* steps from the same ramps -- the dark column is
# not an inverted light column. Slots 1 and 2 of the categorical order are
# the two series; the diverging red is the negative pole on the delta chart.
PALETTES = {
    "light": {
        "surface": "#ffffff", "ink": "#191919", "ink2": "#666666",
        "grid": "#e7e7e7", "axis": "#c2c2c2",
        "model": "#257de0", "baseline": "#f47230", "worse": "#ec4647",
    },
    "dark": {
        "surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c",
        "grid": "#303030", "axis": "#474747",
        "model": "#338ced", "baseline": "#e76624", "worse": "#eb6263",
    },
}

SURFACE = INK = INK_2 = GRID = AXIS = MODEL = BASELINE = WORSE = ""

LINE_W = 2.0             # thin marks
HAIRLINE = 1.0


def set_theme(name: str) -> None:
    """Point the module-level colour names at one palette."""
    global SURFACE, INK, INK_2, GRID, AXIS, MODEL, BASELINE, WORSE
    pal = PALETTES[name]
    SURFACE, INK, INK_2 = pal["surface"], pal["ink"], pal["ink2"]
    GRID, AXIS = pal["grid"], pal["axis"]
    MODEL, BASELINE, WORSE = pal["model"], pal["baseline"], pal["worse"]


def _require_matplotlib():
    """Import matplotlib, or explain exactly how to get it."""
    try:
        import matplotlib
    except ModuleNotFoundError:
        sys.exit(
            "This script needs matplotlib, which probemap does not depend on.\n"
            "  pip install -e \".[plots]\"\n"
            "  # or, in a conda environment:\n"
            "  micromamba install -y -n probemap -c conda-forge matplotlib"
        )
    matplotlib.use("Agg")  # no display on a cluster node or in CI
    import matplotlib.pyplot as plt

    return plt


def _apply_rcparams(plt) -> None:
    """Re-read the palette into rcParams. Called once per theme."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "grid.color": GRID,
        "grid.linewidth": HAIRLINE,
        "grid.linestyle": "-",   # solid: a dashed grid reads as a threshold
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _style(ax, *, title, subtitle, xlabel, ylabel, wrap=74):
    """Recessive chrome, generous padding, title block above the plot.

    The subtitle is wrapped rather than trusted to fit: a caption that runs
    off the right edge is the most common way a figure ships broken, and it
    only shows up once you look at the rendered file.
    """
    lines = textwrap.wrap(subtitle, width=wrap) or [""]
    ax.set_axisbelow(True)
    ax.grid(True, axis="both")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold",
                 pad=14 + 12 * len(lines))
    ax.text(0.0, 1.015, "\n".join(lines), transform=ax.transAxes,
            fontsize=9, color=INK_2, va="bottom", ha="left", linespacing=1.45)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(HAIRLINE)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load(which: str, n_splits: int):
    """Return (table, labels, description)."""
    if which == "demo":
        path = REPO / "examples" / "data" / "demo_rnas.csv"
        table = probemap.read_generic_table(path)
        name = path.name
    else:
        d = REPO / "data" / "example" / "weeks_set"
        table = probemap.read_shape_dot_pair(d / "weeks_set.shape", d / "weeks_set.dot")
        name = "Weeks benchmark set"
    labels = probemap.paired_labels_from_table(table)
    desc = (f"{name} -- {table['rna_id'].nunique()} RNAs, "
            f"GroupKFold({n_splits}) by RNA")
    return table, labels, desc


def evaluate_set(table, labels, modules, n_splits):
    """Cross-validate one feature-module set. GroupKFold: unshuffled, so the
    numbers do not drift with the scikit-learn version."""
    feats = probemap.featurize(table, task="paired", modules=modules, labels=labels)
    model = probemap.train(feats, backend="sklearn", fit=False)
    return probemap.evaluate(model, feats, cv=GroupKFold(n_splits=n_splits))


def evaluate_baseline(table, labels, n_splits):
    feats = probemap.featurize(
        table, task="paired", modules=["reactivity", "seqcontext"], labels=labels
    )
    return probemap.evaluate(
        probemap.ReactivityThresholdBaseline(), feats,
        cv=GroupKFold(n_splits=n_splits),
    )


def evaluate_taskb(data_dir: Path, n_jobs: int):
    """Task B, by importing scripts/taskb_demo.py rather than re-deriving it.

    That script carries ~600 lines of loading, sequence-agreement checks and
    circularity guards for GSE152483. Reimplementing any of it here would be
    a second place for those guards to drift out of step, so this borrows it
    whole and only asks for the report objects it already builds.
    """
    sys.path.insert(0, str(REPO / "scripts"))
    import taskb_demo as tb
    from sklearn.model_selection import LeaveOneGroupOut

    tb.require_files(data_dir, tb.RNAS)
    full = ["reactivity", "seqcontext", "diffreact"]
    dataset = tb.build_dataset(data_dir, tb.RNAS, full)

    # The low=site baseline is omitted on purpose: AUROC is rank-based, so
    # the two directions are exact mirrors (x and 1-x). Plotting both would
    # put a curve at 0.233 on the figure that carries no information the
    # 0.767 curve does not already carry.
    entries = [
        ("full", tb.model_recipe(dataset, full, n_jobs)),
        ("no diffreact", tb.model_recipe(dataset, ["reactivity", "seqcontext"], n_jobs)),
        ("diffreact only", tb.model_recipe(dataset, ["diffreact"], n_jobs)),
        ("seqcontext only", tb.model_recipe(dataset, ["seqcontext"], n_jobs)),
        ("baseline", probemap.ReactivityThresholdBaseline(
            direction="high_is_positive", task=tb.TASK)),
    ]
    reports = tb.run_design(
        "rna", dataset, dataset.groups, LeaveOneGroupOut(), entries, 1
    )
    desc = (f"GSE152483 -- {len(tb.RNAS)} RNAs, leave-one-RNA-out, "
            f"prevalence {dataset.prevalence:.4f}")
    return reports, desc


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_roc(plt, model_rep, base_rep, desc, out: Path, *, subject: str):
    m, b = model_rep.oof, base_rep.oof
    fig, ax = plt.subplots(figsize=(6.2, 5.4))

    # Chance is chrome, not a series: hairline in the axis ink, labelled in
    # place so it never reads as a third curve.
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=HAIRLINE, zorder=1)
    ax.text(0.57, 0.52, "chance", color=INK_2, fontsize=8,
            rotation=45, rotation_mode="anchor", va="bottom", ha="center")

    for frame, color, name in ((m, MODEL, "Model"), (b, BASELINE, "Baseline")):
        fpr, tpr, _ = roc_curve(frame["y_true"], frame["score"])
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=LINE_W, zorder=3,
                label=f"{name}  AUROC {a:.3f}")

    _style(
        ax,
        title=f"{subject}: ROC",
        subtitle=(f"{desc} | pooled out-of-fold predictions, "
                  f"{len(m):,} nucleotides"),
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.legend(loc="lower right", labelcolor=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_pr(plt, model_rep, base_rep, desc, out: Path, *, subject: str):
    m, b = model_rep.oof, base_rep.oof
    prevalence = float(m["y_true"].mean())
    fig, ax = plt.subplots(figsize=(6.2, 5.4))

    # AUPRC's chance level is the prevalence, not 0.5. Saying so on the
    # figure is the whole reason this panel is worth drawing.
    ax.axhline(prevalence, color=AXIS, linewidth=HAIRLINE, zorder=1)
    # Mid-plot: at the right edge both curves converge on the prevalence
    # line and the label gets run over.
    ax.text(0.5, prevalence + 0.015, f"chance = prevalence {prevalence:.3f}",
            color=INK_2, fontsize=8, va="bottom", ha="center")

    for frame, color, name in ((m, MODEL, "Model"), (b, BASELINE, "Baseline")):
        prec, rec, _ = precision_recall_curve(frame["y_true"], frame["score"])
        ap = average_precision_score(frame["y_true"], frame["score"])
        ax.plot(rec, prec, color=color, linewidth=LINE_W, zorder=3,
                label=f"{name}  AUPRC {ap:.3f}")

    _style(
        ax,
        title=f"{subject}: precision-recall",
        subtitle=(f"{desc} | pooled out-of-fold predictions, "
                  f"{len(m):,} nucleotides"),
        xlabel="Recall",
        ylabel="Precision",
    )
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0.0, 1.01)
    ax.legend(loc="lower left", labelcolor=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_delta(plt, reports: dict, baseline: str, desc: str, out: Path):
    """Per-configuration advantage over the baseline, as a diverging bar.

    Two decisions worth stating.

    The bars are DELTAS, so zero is the baseline and the axis starts there
    honestly. Plotting absolute AUROC would have meant either a bar chart
    truncated at 0.70 -- which exaggerates every difference -- or a
    zero-based one on which a 0.068 margin is invisible. A delta has a real
    zero, so neither trade-off applies.

    The deltas are PAIRED. Every configuration is scored on the same
    GroupKFold splits as the baseline, so fold k's difference is a matched
    comparison, and the spread of those five differences is a far better
    read on "is this real" than two independent standard deviations that
    each mostly measure which RNAs landed in which fold.
    """
    base = np.asarray(reports[baseline].values("auroc"), dtype=float)
    names = [n for n in reports if n != baseline]
    diffs = {n: np.asarray(reports[n].values("auroc"), dtype=float) - base
             for n in names}

    order = sorted(names, key=lambda n: diffs[n].mean())  # ranked, best on top
    means = np.array([diffs[n].mean() for n in order])
    sds = np.array([diffs[n].std(ddof=1) for n in order])
    colors = [MODEL if m > 0 else WORSE for m in means]

    fig, ax = plt.subplots(figsize=(7.6, 0.62 * len(order) + 1.9))
    y = np.arange(len(order))

    ax.barh(y, means, height=0.26, color=colors, zorder=2)
    ax.errorbar(means, y, xerr=sds, fmt="none", ecolor=INK_2,
                elinewidth=HAIRLINE, capsize=5, capthick=HAIRLINE, zorder=4)

    # n=5 is small enough that hiding the folds behind a standard deviation
    # would be concealing the only spread estimate there is.
    for yi, name in enumerate(order):
        vals = diffs[name]
        ax.scatter(vals, [yi] * len(vals), s=24, color=INK_2, alpha=0.75,
                   edgecolors=SURFACE, linewidths=2, zorder=5)

    ax.axvline(0.0, color=AXIS, linewidth=HAIRLINE, zorder=3)

    # Direct label at the end each bar grows towards, so it never sits on
    # the mark or collides with the zero rule.
    pad = 0.14 * max(np.abs(means) + sds)
    for yi, (m, sd) in enumerate(zip(means, sds)):
        side = m + sd + pad if m > 0 else m - sd - pad
        ax.text(side, yi, f"{m:+.4f}", va="center", fontsize=9, color=INK,
                ha="left" if m > 0 else "right")

    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{n}\nAUROC {reports[n].mean('auroc'):.3f}" for n in order],
        fontsize=9
    )

    _style(
        ax,
        title="Does any feature set beat the baseline?",
        subtitle=(f"{desc} | paired on identical folds: bar is the mean of "
                  f"{len(base)} fold differences, whiskers +/- 1 SD, dots the "
                  f"folds. Whiskers crossing zero: not resolved at n={len(base)}."),
        xlabel=f"Delta AUROC vs. baseline  (baseline = {reports[baseline].mean('auroc'):.3f})",
        ylabel="",
        wrap=92,
    )
    ax.grid(False, axis="y")
    span = max(np.abs(means) + sds) + 4 * pad
    ax.set_xlim(-span, span)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(
        description="Draw ROC, PR and module-comparison figures for Task A.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--task", choices=("a", "b"), default="a",
                   help="a: paired vs. unpaired (default). "
                        "b: protein binding site vs. non-site, needs --data-dir.")
    p.add_argument("--data-dir", type=Path,
                   help="Task B only: directory holding the unpacked "
                        "GSE152483 archive. scripts/taskb_demo.py --download "
                        "will fetch it.")
    p.add_argument("--data", choices=("weeks", "demo"), default="weeks",
                   help="weeks: the full benchmark set (default). "
                        "demo: examples/data/demo_rnas.csv, faster.")
    p.add_argument("--splits", type=int, default=5, help="CV folds (default 5)")
    p.add_argument("--out", type=Path, default=REPO / "examples" / "output" / "figures",
                   help="output directory")
    p.add_argument("--theme", choices=("light", "dark", "both"), default="both",
                   help="which surface to draw for (default both). The docs "
                        "site has a dark mode, so it uses the pair.")
    args = p.parse_args(argv)

    plt = _require_matplotlib()

    if args.task == "b":
        if args.data_dir is None:
            p.error("--task b needs --data-dir (see scripts/taskb_demo.py --download)")
        reports, desc = evaluate_taskb(args.data_dir, 1)
        headline, baseline_key = "full", "baseline"
        subject, prefix = "Binding site vs. non-site", "taskB"
        print(f"data: {desc}")
    else:
        table, labels, desc = load(args.data, args.splits)
        print(f"data: {desc}, {len(table):,} nucleotides, "
              f"prevalence {labels.mean():.4f}")
        sweep = {
            "reactivity": ["reactivity"],
            "seqcontext": ["seqcontext"],
            "mixed": ["reactivity", "seqcontext"],
        }
        reports = {}
        for name, modules in sweep.items():
            reports[name] = evaluate_set(table, labels, modules, args.splits)
        reports["baseline"] = evaluate_baseline(table, labels, args.splits)
        headline, baseline_key = "mixed", "baseline"
        subject, prefix = "Paired vs. unpaired", "taskA"

    for name, rep in reports.items():
        print(f"  {name:16s} AUROC {rep.mean('auroc'):.4f}")

    args.out.mkdir(parents=True, exist_ok=True)
    themes = ("light", "dark") if args.theme == "both" else (args.theme,)
    written = []
    for theme in themes:
        # Order matters: set_theme rebinds the colour names that
        # _apply_rcparams and every fig_* function read.
        set_theme(theme)
        _apply_rcparams(plt)
        written += [
            fig_roc(plt, reports[headline], reports[baseline_key], desc,
                    args.out / f"{prefix}-roc-{theme}.png", subject=subject),
            fig_pr(plt, reports[headline], reports[baseline_key], desc,
                   args.out / f"{prefix}-pr-{theme}.png", subject=subject),
            fig_delta(plt, reports, baseline_key, desc,
                      args.out / f"{prefix}-delta-{theme}.png"),
        ]

    print()
    for path in written:
        try:
            shown = path.relative_to(Path.cwd())
        except ValueError:
            shown = path
        print(f"wrote {shown}")

    print()
    delta = reports[headline].mean("auroc") - reports[baseline_key].mean("auroc")
    if delta > 0:
        print(f"{headline} beats the baseline by +{delta:.4f} AUROC.")
    else:
        print(f"{headline} does NOT beat the baseline: {delta:+.4f} AUROC. "
              "That is a real outcome -- see docs/results.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
