"""Command-line featurization for Task A.

Three input modes, one per raw-data shape:

1. ``--profile`` -- a ShapeMapper2 ``_profile.txt``, optionally with
   ``--rings`` (RingMapper ``.corrs``) and ``--ct`` (reference structure).
2. ``--shape`` + ``--dot`` -- a multi-RNA patteRNA-style reactivity file paired
   with dot-bracket reference structures.
3. ``--table`` -- a generic CSV/TSV already in probemap's minimal schema.

Examples
--------
Single RNA with all three Task A modules and labels::

    python -m probemap.cli \\
        --profile data/example/rnasep/example1_rnasep_profile.txt \\
        --rings   data/example/rnasep/example1-rnasep.corrs \\
        --ct      data/example/rnasep/RNaseP.ct \\
        --rna-id  rnasep \\
        --out     features_rnasep.csv

A 22-RNA labeled benchmark, without RING data::

    python -m probemap.cli \\
        --shape data/example/weeks_set/weeks_set.shape \\
        --dot   data/example/weeks_set/weeks_set.dot \\
        --modules reactivity seqcontext \\
        --out   features_weeks.csv

The missing-value report is printed after the output file is written.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

from . import io, labels as labels_module
from .errors import ProbemapError
from .featurize import featurize
from .features import DEFAULT_MODULES, available_modules


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="probemap-featurize",
        description=(
            "Build a per-nucleotide feature table from raw RNA chemical-probing "
            "data (Task A: paired vs. unpaired)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Missing values are filled with 0.0 by default and reported at the "
            "end of the run. See --fill-value to change it."
        ),
    )

    source = parser.add_argument_group("input (choose one mode)")
    source.add_argument(
        "--profile", type=Path, help="ShapeMapper2 _profile.txt (mode 1)"
    )
    source.add_argument(
        "--shape", type=Path, help="multi-RNA .shape reactivity file (mode 2)"
    )
    source.add_argument(
        "--dot", type=Path, help="dot-bracket structures matching --shape (mode 2)"
    )
    source.add_argument(
        "--table", type=Path, help="generic CSV/TSV in the minimal schema (mode 3)"
    )

    extra = parser.add_argument_group("optional inputs")
    extra.add_argument(
        "--rings", type=Path, help="RingMapper .corrs file, required by 'ringcorr'"
    )
    extra.add_argument(
        "--ct", type=Path, help="reference .ct structure, to produce Task A labels"
    )
    extra.add_argument(
        "--rna-id",
        help="identifier for the RNA in --profile (default: the filename stem)",
    )
    extra.add_argument(
        "--reactivity-column",
        default="Reactivity_profile",
        help="which ShapeMapper2 column to ingest (default: %(default)s)",
    )

    options = parser.add_argument_group("featurization options")
    options.add_argument(
        "--task",
        default="paired",
        choices=sorted(DEFAULT_MODULES),
        help="task whose default module set to use (default: %(default)s)",
    )
    options.add_argument(
        "--modules",
        nargs="+",
        metavar="NAME",
        help=(
            "feature modules to run; overrides the task default. "
            f"Available: {', '.join(available_modules())}"
        ),
    )
    options.add_argument(
        "--window",
        type=int,
        default=3,
        help="seqcontext half-window in nucleotides (default: %(default)s)",
    )
    options.add_argument(
        "--norm-method",
        default="boxplot",
        help="reactivity normalization method (default: %(default)s)",
    )
    options.add_argument(
        "--fill-value",
        type=float,
        default=0.0,
        help="value written into missing cells (default: %(default)s)",
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--out", type=Path, required=True, help="path for the feature CSV"
    )
    output.add_argument(
        "--report",
        type=Path,
        help="also write the missing-value report to this text file",
    )
    output.add_argument(
        "--quiet", action="store_true", help="suppress progress messages"
    )
    return parser


def _load_profiles(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.Series | None]:
    """Resolve the input mode and return ``(profiles, labels)``."""
    modes = [bool(args.profile), bool(args.shape or args.dot), bool(args.table)]
    if sum(modes) != 1:
        raise ProbemapError(
            "Choose exactly one input mode: --profile, --shape with --dot, "
            "or --table."
        )

    if args.profile:
        profiles = io.read_shapemapper_profile(
            args.profile,
            rna_id=args.rna_id,
            reactivity_column=args.reactivity_column,
        )
        labels = None
        if args.ct:
            labels = labels_module.paired_labels_from_ct(profiles, str(args.ct))
        return profiles, labels

    if args.shape or args.dot:
        if not (args.shape and args.dot):
            raise ProbemapError("--shape and --dot must be given together.")
        profiles = io.read_shape_dot_pair(args.shape, args.dot)
        return profiles, labels_module.paired_labels_from_table(profiles)

    profiles = io.read_generic_table(args.table)
    labels = None
    if args.ct:
        labels = labels_module.paired_labels_from_ct(
            profiles, str(args.ct), rna_id=args.rna_id
        )
    elif "structure" in profiles.columns:
        labels = labels_module.paired_labels_from_table(profiles)
    return profiles, labels


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    def say(message: str) -> None:
        if not args.quiet:
            print(message, file=sys.stderr)

    try:
        profiles, labels = _load_profiles(args)
        n_rnas = profiles["rna_id"].nunique()
        say(
            f"Loaded {len(profiles)} nucleotides across {n_rnas} RNA(s): "
            f"{', '.join(sorted(profiles['rna_id'].unique())[:5])}"
            + ("..." if n_rnas > 5 else "")
        )
        if labels is not None:
            say(f"Labels: {labels_module.label_summary(labels)}")

        rings = None
        if args.rings:
            ring_id = args.rna_id
            if ring_id is None and profiles["rna_id"].nunique() == 1:
                ring_id = str(profiles["rna_id"].iloc[0])
            rings = io.read_ringmapper_corrs(args.rings, rna_id=ring_id)
            say(f"Loaded {len(rings)} RING-MaP correlation(s) for {ring_id!r}")

        modules = args.modules or None
        with warnings.catch_warnings():
            # The report is printed in full below; the warning would duplicate it.
            warnings.simplefilter("ignore", UserWarning)
            result = featurize(
                profiles,
                modules=modules,
                task=args.task if modules is None else None,
                rings=rings,
                labels=labels,
                options={
                    "seqcontext": {"window": args.window},
                    "reactivity": {"method": args.norm_method},
                },
                fill_value=args.fill_value,
                warn=False,
            )

        say(
            f"Built {result.features.shape[1]} feature column(s) from module(s): "
            f"{', '.join(result.modules)}"
        )

        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.frame().to_csv(args.out, index=False)
        say(f"Wrote {args.out} ({len(result)} rows)")

    except ProbemapError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"error: no such file: {exc.filename}", file=sys.stderr)
        return 2

    # The user asked to be told about missing values once the run is complete.
    report_text = result.report.format()
    print(report_text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report_text + "\n", encoding="utf-8")
        say(f"Wrote {args.report}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
