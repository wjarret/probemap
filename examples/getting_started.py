#!/usr/bin/env python3
"""Run probemap's Task A end to end, start to finish, on the shipped data.

This is the script to run first. It takes about 30 seconds, needs no
downloads, and walks the whole pipeline:

    read  ->  label  ->  featurize  ->  train  ->  evaluate  ->  compare

and finishes by scoring a trained model against the specification's
reactivity-threshold baseline on an identical cross-validation split.

Run it
------
From a clone, without installing anything::

    PYTHONPATH=src python3 examples/getting_started.py

Or, once ``pip install .`` has been run::

    python3 examples/getting_started.py

Options::

    --modules reactivity seqcontext   feature modules to combine
    --splits 5                        number of CV folds
    --out features.csv                also write the feature table

What it prints
--------------
Each step announces what it did, so the output doubles as a tour of the
API. The final table is the one that matters: a model built from
chemistry + sequence against the baseline, on the same folds.

Data: the 22-RNA Weeks set in ``data/example/weeks_set/`` (ships with the
repository). Task A asks, for each nucleotide, whether it is base-paired.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent

# Work from a source checkout even if probemap was never installed.
_SRC = REPO_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

try:
    import probemap
except ModuleNotFoundError:  # pragma: no cover - guidance path
    sys.exit(
        "error: probemap is not importable.\n\n"
        "  Run it from the repository root, either as\n"
        "      PYTHONPATH=src python3 examples/getting_started.py\n"
        "  or after installing the package with\n"
        "      pip install .\n"
    )

DATA = REPO_ROOT / "data" / "example" / "weeks_set"
RULE = "=" * 78


def step(n: int, title: str) -> None:
    print(f"\n[{n}] {title}\n" + "-" * 78)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run probemap Task A end to end on the shipped example data.",
    )
    parser.add_argument(
        "--modules", nargs="+", default=["reactivity", "seqcontext"],
        help="feature modules to combine (default: reactivity seqcontext)",
    )
    parser.add_argument(
        "--splits", type=int, default=5, help="cross-validation folds (default: 5)",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="optional path to write the feature table as CSV",
    )
    args = parser.parse_args(argv)

    shape, dot = DATA / "weeks_set.shape", DATA / "weeks_set.dot"
    if not shape.is_file():
        sys.exit(
            f"error: example data not found at {DATA}\n"
            "       Run this from the repository root."
        )

    print(RULE)
    print("probemap -- Task A: is this nucleotide base-paired?")
    print(RULE)

    # ------------------------------------------------------------------
    step(1, "Read the data")
    # Every reader returns the same standard table, whatever went in.
    profiles = probemap.read_shape_dot_pair(shape, dot)
    print(f"    {len(profiles):,} nucleotides across "
          f"{profiles['rna_id'].nunique()} RNA(s)")
    print(f"    columns: {', '.join(profiles.columns)}")

    # ------------------------------------------------------------------
    step(2, "Derive the labels")
    # Paired/unpaired comes from the dot-bracket structure, not the chemistry.
    labels = probemap.paired_labels_from_table(profiles)
    print(f"    {probemap.label_summary(labels)}")

    # ------------------------------------------------------------------
    step(3, "Build the feature table")
    features = probemap.featurize(
        profiles, task="paired", modules=args.modules, labels=labels,
    )
    frame = features.frame()
    print(f"    {frame.shape[0]:,} rows x {frame.shape[1]} feature column(s) "
          f"from module(s): {', '.join(args.modules)}")
    print()
    # Missing values are filled with 0.0 -- the report says what that cost.
    for line in str(features.report).splitlines():
        print(f"    {line}")

    if args.out:
        frame.to_csv(args.out, index=False)
        print(f"\n    wrote {args.out}")

    # ------------------------------------------------------------------
    step(4, "Cross-validate, grouped by RNA")
    # Grouping by rna_id is the whole point: nucleotides from one RNA are
    # not independent, so a random split would leak and flatter the model.
    cv = GroupKFold(n_splits=args.splits)
    print(f"    {args.splits}-fold GroupKFold, grouped by rna_id "
          f"({profiles['rna_id'].nunique()} groups)")
    print("    (unshuffled, so the figures are stable across scikit-learn versions)")

    reports: dict[str, probemap.EvaluationReport] = {}

    print("\n    model    ... ", end="", flush=True)
    model = probemap.train(features, backend="sklearn", fit=False)
    reports["model"] = probemap.evaluate(model, features, cv=cv)
    print("done")

    print("    baseline ... ", end="", flush=True)
    reports["baseline"] = probemap.evaluate(
        probemap.ReactivityThresholdBaseline(), features, cv=cv,
    )
    print("done")

    # ------------------------------------------------------------------
    step(5, "Compare them on identical folds")
    model_auroc = reports["model"].mean("auroc")
    base_auroc = reports["baseline"].mean("auroc")
    delta = model_auroc - base_auroc

    print(f"    {'':22s}{'AUROC':>8s}{'sd':>8s}{'AUPRC':>9s}")
    for name, report in reports.items():
        print(f"    {name:22s}{report.mean('auroc'):8.4f}"
              f"{report.std('auroc'):8.4f}{report.mean('auprc'):9.4f}")

    prevalence = float(labels.mean())
    print(f"\n    AUROC chance = 0.5000    AUPRC chance = prevalence = "
          f"{prevalence:.4f}")
    print(f"    leakage checked: {reports['model'].leakage_checked} "
          f"(no RNA appears on both sides of a fold)")

    print()
    if delta > 0:
        print(f"    The model beats the baseline by +{delta:.4f} AUROC.")
    else:
        print(f"    The model does NOT beat the baseline: {delta:+.4f} AUROC.")
        print("    That is a real outcome, not an error -- see docs/results.md.")

    print("\n" + RULE)
    print("Next steps")
    print(RULE)
    print("  * Your own data, as a 4-column CSV:   docs/input-schema.md")
    print("  * What every feature column means:    docs/features.md")
    print("  * Why zero-fill is a hazard:          docs/missing-values.md")
    print("  * Measured results for both tasks:    docs/results.md")
    print("  * Task B on real RNP-MaP data:        scripts/taskb_demo.py")
    print()
    # Name the interpreter that is actually running: macOS installs often
    # have python3 but no bare `python`, so a hardcoded name is wrong there.
    exe = Path(sys.executable).name
    print(f"  Try:  {exe} examples/getting_started.py --modules reactivity")
    print("        (one module alone scores about 0.068 AUROC lower)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
