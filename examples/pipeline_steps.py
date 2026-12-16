#!/usr/bin/env python3
"""Run the probemap pipeline one step at a time, saving the result of each.

Where ``getting_started.py`` shows the pipeline end to end, this script
stops at every stage and writes what that stage produced to a file, so you
can open each one and see exactly what probemap did to your data:

    01_standard_table.csv      after ingest -- the one shape everything uses
    02_labels.csv              what each nucleotide is being asked to predict
    03_features.csv            the design matrix handed to the model
    03_missing_value_report.txt  what got filled, and what that distorts
    04_fold_assignments.csv    which RNA landed in which CV fold
    05_fold_metrics.csv        per-fold scores, model and baseline
    06_oof_predictions.csv     a predicted score for every nucleotide
    07_comparison.csv          the summary table

Run it
------
Default (18 RNAs, ~3,600 nucleotides, a few seconds)::

    python3 examples/pipeline_steps.py

On the single tiny RNA, small enough to read every row::

    python3 examples/pipeline_steps.py --data examples/data/demo_single_rna.csv

On your own file, in the four-column schema from docs/input-schema.md::

    python3 examples/pipeline_steps.py --data mydata.csv --outdir myrun/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC = REPO_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

try:
    import probemap
except ModuleNotFoundError:  # pragma: no cover - guidance path
    sys.exit(
        "error: probemap is not importable.\n"
        "  Run from the repository root, or install it with: pip install .\n"
    )

RULE = "=" * 78
DEFAULT_DATA = REPO_ROOT / "examples" / "data" / "demo_rnas.csv"


def step(n: str, title: str) -> None:
    print(f"\n{'-' * 78}\n[{n}] {title}\n{'-' * 78}")


def saved(path: Path, note: str = "") -> None:
    try:
        shown = path.relative_to(Path.cwd())
    except ValueError:
        shown = path
    print(f"    -> wrote {shown}{('  (' + note + ')') if note else ''}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run the probemap pipeline step by step, saving each result.",
    )
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA,
                    help=f"input table (default: {DEFAULT_DATA.name})")
    ap.add_argument("--outdir", type=Path,
                    default=REPO_ROOT / "examples" / "output",
                    help="where to write the per-step files")
    ap.add_argument("--modules", nargs="+", default=["reactivity", "seqcontext"],
                    help="feature modules (default: reactivity seqcontext)")
    ap.add_argument("--splits", type=int, default=5, help="CV folds (default: 5)")
    args = ap.parse_args(argv)

    if not args.data.is_file():
        sys.exit(f"error: no such file: {args.data}")
    args.outdir.mkdir(parents=True, exist_ok=True)

    print(RULE)
    print("probemap -- the pipeline, one step at a time")
    print(RULE)
    print(f"  input  : {args.data}")
    print(f"  output : {args.outdir}")

    # -- 1 ---------------------------------------------------------------
    step("1", "Ingest: any supported format -> one standard table")
    table = probemap.read_generic_table(args.data)
    p = args.outdir / "01_standard_table.csv"
    table.to_csv(p, index=False)
    print(f"    {len(table):,} nucleotides, {table['rna_id'].nunique()} RNA(s)")
    print(f"    columns: {', '.join(table.columns)}")
    print("    Every reader -- ShapeMapper2, RingMapper, .shape/.dot, CSV --")
    print("    produces exactly this shape. Nothing downstream knows the format.")
    saved(p)

    # -- 2 ---------------------------------------------------------------
    step("2", "Labels: what the model is being asked to predict")
    labels = probemap.paired_labels_from_table(table)
    lab = table[["rna_id", "position", "nucleotide"]].copy()
    lab["structure"] = table.get("structure", "")
    lab["paired"] = labels.astype(int).to_numpy()
    p = args.outdir / "02_labels.csv"
    lab.to_csv(p, index=False)
    print(f"    {probemap.label_summary(labels)}")
    print("    Labels come from the STRUCTURE column, never from reactivity --")
    print("    if chemistry fed the label, the task would be circular.")
    saved(p)

    # -- 3 ---------------------------------------------------------------
    step("3", "Featurize: build the design matrix")
    features = probemap.featurize(
        table, task="paired", modules=args.modules, labels=labels,
    )
    frame = features.frame()
    p = args.outdir / "03_features.csv"
    frame.to_csv(p, index=False)
    print(f"    {frame.shape[0]:,} rows x {frame.shape[1]} columns "
          f"from module(s): {', '.join(args.modules)}")
    saved(p)

    p = args.outdir / "03_missing_value_report.txt"
    p.write_text(str(features.report))
    rep = features.report
    print(f"    missing values filled: {rep.total_filled:,} cell(s) with "
          f"{rep.fill_value} across {rep.rows_affected:,} row(s)")
    print("    Read this file before trusting any score: filling reactivity")
    print("    with 0 plants a 'paired-looking' signal where data was absent.")
    saved(p, "the caveat, in full")

    # -- stop early if cross-validation is impossible ---------------------
    n_groups = table["rna_id"].nunique()
    if n_groups < 2:
        print(f"\n{RULE}")
        print("Stopping here: cross-validation needs at least 2 RNAs")
        print(RULE)
        print(f"  This file has {n_groups}. Folds are split BY RNA, never by")
        print("  nucleotide -- positions in one RNA are not independent, so a")
        print("  random split would leak and flatter the model.")
        print(f"\n  Steps 1-3 above ran fine; see {args.outdir}")
        print("\n  For the full pipeline, use the multi-RNA file:")
        print("      python3 examples/pipeline_steps.py "
              "--data examples/data/demo_rnas.csv")
        return 0

    splits = min(args.splits, n_groups)
    if splits != args.splits:
        print(f"\n    note: {n_groups} RNAs available, so using {splits} folds")

    # -- 4 ---------------------------------------------------------------
    step("4", "Cross-validate, grouped by RNA")
    cv = GroupKFold(n_splits=splits)
    print(f"    {splits}-fold GroupKFold over {n_groups} RNAs")

    model_report = probemap.evaluate(
        probemap.train(features, backend="sklearn", fit=False), features, cv=cv,
    )
    base_report = probemap.evaluate(
        probemap.ReactivityThresholdBaseline(), features, cv=cv,
    )

    folds = model_report.oof[["rna_id", "fold"]].drop_duplicates()
    folds = folds.sort_values(["fold", "rna_id"])
    p = args.outdir / "04_fold_assignments.csv"
    folds.to_csv(p, index=False)
    print(f"    leakage checked: {model_report.leakage_checked} "
          "(no RNA on both sides of a fold)")
    saved(p, "which RNA was held out when")

    # -- 5 ---------------------------------------------------------------
    step("5", "Per-fold scores")
    mt = model_report.fold_table().assign(model="model")
    bt = base_report.fold_table().assign(model="baseline")
    both = pd.concat([mt, bt], ignore_index=True)
    p = args.outdir / "05_fold_metrics.csv"
    both.to_csv(p, index=False)
    print(mt[["fold", "n_train", "n_test", "test_rnas", "auroc", "auprc"]]
          .to_string(index=False))
    print("    The spread across folds matters as much as the mean: one")
    print("    unusual RNA can move it more than a better model would.")
    saved(p, "model and baseline")

    # -- 6 ---------------------------------------------------------------
    step("6", "Out-of-fold predictions, one score per nucleotide")
    p = args.outdir / "06_oof_predictions.csv"
    model_report.oof.to_csv(p, index=False)
    print(f"    {len(model_report.oof):,} predictions; each made by a model")
    print("    that never saw that nucleotide's RNA during training.")
    saved(p)

    # -- 7 ---------------------------------------------------------------
    step("7", "Compare against the baseline on identical folds")
    reports = {"model": model_report, "baseline": base_report}
    table_out = probemap.compare(reports)
    p = args.outdir / "07_comparison.csv"
    table_out.to_csv(p, index=False)

    m, b = model_report.mean("auroc"), base_report.mean("auroc")
    print(f"    {'':10s}{'AUROC':>8s}{'sd':>8s}{'AUPRC':>9s}")
    for name, r in reports.items():
        print(f"    {name:10s}{r.mean('auroc'):8.4f}{r.std('auroc'):8.4f}"
              f"{r.mean('auprc'):9.4f}")
    print(f"\n    AUPRC chance = prevalence = {float(labels.mean()):.4f}")
    delta = m - b
    if delta > 0:
        print(f"    The model beats the baseline by +{delta:.4f} AUROC.")
    else:
        print(f"    The model does NOT beat the baseline: {delta:+.4f} AUROC.")
        print("    Not an error. See the note on dataset size in examples/README.md.")
    saved(p)

    print(f"\n{RULE}")
    print(f"Done. {len(list(args.outdir.glob('*')))} files in {args.outdir}")
    print(RULE)
    for f in sorted(args.outdir.glob("*")):
        print(f"  {f.stat().st_size:>9,} B  {f.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
