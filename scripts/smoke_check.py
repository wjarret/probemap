#!/usr/bin/env python3
"""End-to-end smoke check for probemap's Task A featurization.

Runs the two CLI invocations from ``probemap.cli``'s module docstring against
the shipped example data, then re-derives every feature column from the raw
files independently and compares. Exits non-zero if anything disagrees.

This is a *verification* script, not a unit test: it deliberately recomputes
seqcontext, the ringcorr summaries and the normalization factor from scratch
rather than calling the package's own helpers, so a bug in the package cannot
hide behind the check that is supposed to catch it.

Dependencies: numpy and pandas only.

Usage::

    python scripts/smoke_check.py            # uses sys.executable, src/ layout
    python scripts/smoke_check.py --keep     # leave the generated CSVs in place
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
DATA = REPO / "data" / "example"

PROFILE = DATA / "rnasep" / "example1_rnasep_profile.txt"
CORRS = DATA / "rnasep" / "example1-rnasep.corrs"
CT = DATA / "rnasep" / "RNaseP.ct"
SHAPE = DATA / "weeks_set" / "weeks_set.shape"
DOT = DATA / "weeks_set" / "weeks_set.dot"

BASES = ("A", "C", "G", "U")
INDEX_COLUMNS = ("rna_id", "position", "nucleotide", "paired")

# Norm_profile is written with 6 significant figures, so agreement can only be
# checked down to that rounding floor.
NORM_PRINT_TOLERANCE = 1e-6


class Checker:
    """Collects pass/fail results so every check runs before we exit."""

    def __init__(self) -> None:
        self.failures: list[str] = []
        self.checks = 0

    def check(self, ok: bool, label: str, detail: str = "") -> bool:
        self.checks += 1
        status = "PASS" if ok else "FAIL"
        line = f"  [{status}] {label}"
        if detail:
            line += f" -- {detail}"
        print(line)
        if not ok:
            self.failures.append(label)
        return ok

    def section(self, title: str) -> None:
        print(f"\n{title}")

    def report(self) -> int:
        print("\n" + "=" * 70)
        if self.failures:
            print(f"FAILED {len(self.failures)} of {self.checks} checks:")
            for name in self.failures:
                print(f"  - {name}")
            return 1
        print(f"All {self.checks} checks passed.")
        return 0


# ---------------------------------------------------------------------------
# Raw-file readers, written independently of probemap.io on purpose.
# ---------------------------------------------------------------------------

def read_raw_profile() -> pd.DataFrame:
    return pd.read_csv(PROFILE, sep="\t")


def read_raw_ct() -> pd.DataFrame:
    rows = []
    with open(CT, "r", encoding="utf-8") as handle:
        header = handle.readline().split()
        declared = int(header[0])
        for line in handle:
            fields = line.split()
            if fields:
                rows.append((int(fields[0]), fields[1], int(fields[4])))
    frame = pd.DataFrame(rows, columns=["position", "base", "pair"])
    frame.attrs["declared_length"] = declared
    return frame


def read_raw_corrs() -> pd.DataFrame:
    return pd.read_csv(CORRS, sep="\t", skiprows=1)


def read_raw_shape() -> dict[str, list[str]]:
    records: dict[str, list[str]] = {}
    name = None
    with open(SHAPE, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                name = line[1:].strip()
                records[name] = []
            elif name is not None:
                records[name].extend(line.split())
    return records


def reference_boxplot_factor(values: np.ndarray) -> float:
    """ShapeMapper2's ``find_boxplot_factor``, transcribed from the reference.

    Source: Weeks-UNC/shapemapper2, ``internals/bin/normalize_profiles.py``.
    Kept verbatim-ish here so this script validates probemap's implementation
    against an outside definition rather than against itself.
    """
    x = np.sort(np.asarray(values, dtype=float)[np.isfinite(values)])
    size = x.shape[0]
    if size == 0:
        return float("nan")
    ten_pct = size // 10
    five_pct = size // 20
    q_limit = 1.5 * abs(np.percentile(x, 25) - np.percentile(x, 75))
    ten_limit = x[size - 1 - ten_pct]
    five_limit = x[size - 1 - five_pct]
    limit = max(q_limit, ten_limit)
    if size < 100:
        limit = max(q_limit, five_limit)
    kept = [v for v in x if v < limit]
    return sum(kept[-ten_pct:]) / ten_pct


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def run_cli(out_path: Path, args: list[str]) -> tuple[int, str, str]:
    env_src = str(SRC)
    command = [sys.executable, "-m", "probemap.cli", *args, "--out", str(out_path)]
    proc = subprocess.run(
        command,
        cwd=str(REPO),
        capture_output=True,
        text=True,
        env={**_environ(), "PYTHONPATH": env_src},
    )
    return proc.returncode, proc.stdout, proc.stderr


def _environ() -> dict[str, str]:
    import os

    return dict(os.environ)


def check_seqcontext(checker: Checker, table: pd.DataFrame, tag: str, window: int = 3) -> None:
    """+0 must equal the nucleotide, and the window must not cross RNAs."""
    offsets = range(-window, window + 1)

    identity_ok = True
    for base in BASES:
        column = f"seq_+0_{base}"
        if column not in table.columns:
            identity_ok = False
            break
        expected = (table["nucleotide"].to_numpy() == base).astype(int)
        if not np.array_equal(table[column].to_numpy(), expected):
            identity_ok = False
    checker.check(
        identity_ok,
        f"{tag}: seqcontext +0 one-hot equals the nucleotide column",
    )

    # Brute-force recomputation, strictly within each rna_id block.
    expected_columns = {
        f"seq_{offset:+d}_{base}": np.zeros(len(table), dtype=int)
        for offset in offsets
        for base in BASES
    }
    for _, group in table.groupby("rna_id", sort=False):
        row_ids = group.index.to_numpy()
        bases = group["nucleotide"].to_numpy()
        size = len(row_ids)
        for target in range(size):
            for offset in offsets:
                source = target + offset
                if 0 <= source < size and bases[source] in BASES:
                    key = f"seq_{offset:+d}_{bases[source]}"
                    expected_columns[key][row_ids[target]] = 1

    mismatched = [
        name
        for name, values in expected_columns.items()
        if not np.array_equal(table[name].to_numpy(), values)
    ]
    checker.check(
        not mismatched,
        f"{tag}: seqcontext matches a brute-force per-RNA recomputation",
        f"{len(expected_columns)} columns" if not mismatched
        else f"mismatched: {mismatched[:5]}",
    )

    # Explicit boundary probe: the off-the-end block must be all zeros, which
    # is what proves no bleed from the neighbouring RNA in the table.
    bleeds = []
    for rna_id, group in table.groupby("rna_id", sort=False):
        first, last = group.index[0], group.index[-1]
        for offset in range(1, window + 1):
            if sum(table.loc[last, f"seq_+{offset}_{b}"] for b in BASES) != 0:
                bleeds.append((rna_id, "last", +offset))
            if sum(table.loc[first, f"seq_-{offset}_{b}"] for b in BASES) != 0:
                bleeds.append((rna_id, "first", -offset))
    n_rnas = table["rna_id"].nunique()
    checker.check(
        not bleeds,
        f"{tag}: window does not cross rna_id boundaries",
        f"{n_rnas} RNA(s), {2 * window * n_rnas} boundary blocks all-zero"
        if not bleeds else f"bled at {bleeds[:5]}",
    )


def check_rnasep(checker: Checker, out_path: Path, stdout: str, returncode: int) -> None:
    checker.section("(A) rnasep: reactivity + seqcontext + ringcorr + .ct labels")
    checker.check(returncode == 0, "(A) CLI exited 0", f"returncode={returncode}")
    if not out_path.exists():
        checker.check(False, "(A) output CSV written")
        return
    table = pd.read_csv(out_path)

    checker.check(len(table) == 325, "(A) 325 rows", f"got {len(table)}")
    feature_columns = [c for c in table.columns if c not in INDEX_COLUMNS]
    checker.check(
        len(feature_columns) == 33,
        "(A) 33 feature columns (2 reactivity + 28 seqcontext + 3 ringcorr)",
        f"got {len(feature_columns)}",
    )
    checker.check(
        int(table.isna().sum().sum()) == 0,
        "(A) no NaN survives into the written CSV",
    )

    # --- seqcontext ---
    check_seqcontext(checker, table, "(A)")

    # --- labels vs .ct column 5 ---
    ct = read_raw_ct()
    checker.check(
        len(ct) == ct.attrs["declared_length"] == 325,
        "(A) .ct has 325 data rows matching its declared length",
        f"{len(ct)} rows, declares {ct.attrs['declared_length']}",
    )
    aligned = np.array_equal(table["position"].to_numpy(), ct["position"].to_numpy())
    checker.check(aligned, "(A) profile positions align 1:1 with .ct positions")
    if aligned:
        expected = (ct["pair"].to_numpy() != 0).astype(int)
        got = table["paired"].to_numpy()
        checker.check(
            np.array_equal(got, expected),
            "(A) every label equals (.ct column 5 != 0)",
            f"{int((got != expected).sum())} disagreements",
        )
        ct_bases = ct["base"].str.upper().str.replace("T", "U", regex=False).to_numpy()
        checker.check(
            np.array_equal(ct_bases, table["nucleotide"].to_numpy()),
            "(A) .ct sequence matches the profile sequence at every position",
        )
        paired_fraction = 100.0 * got.mean()
        checker.check(
            50.0 <= paired_fraction <= 70.0,
            "(A) paired fraction is biologically plausible for RNase P (50-70%)",
            f"{paired_fraction:.2f}% paired ({int(got.sum())}/{len(got)})",
        )

    # --- ringcorr ---
    corrs = read_raw_corrs()
    degree_sum = float(table["ring_degree"].sum())
    checker.check(
        degree_sum == 2 * len(corrs),
        "(A) sum(ring_degree) == 2 * number of correlation rows",
        f"{degree_sum:g} vs {2 * len(corrs)} ({len(corrs)} correlations)",
    )

    partners: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for _, row in corrs.iterrows():
        i, j, z = int(row["i"]), int(row["j"]), float(row["Zij"])
        partners[i].append((z, abs(j - i)))
        partners[j].append((z, abs(j - i)))

    bad_degree = bad_max_z = bad_distance = 0
    for _, row in table.iterrows():
        entries = partners.get(int(row["position"]), [])
        if row["ring_degree"] != len(entries):
            bad_degree += 1
        if entries:
            if abs(row["ring_max_z"] - max(z for z, _ in entries)) > 1e-9:
                bad_max_z += 1
            mean_distance = sum(d for _, d in entries) / len(entries)
            if abs(row["ring_mean_partner_distance"] - mean_distance) > 1e-9:
                bad_distance += 1
    checker.check(bad_degree == 0, "(A) ring_degree correct at every position",
                  f"{bad_degree} wrong")
    checker.check(bad_max_z == 0, "(A) ring_max_z equals max partner Zij everywhere",
                  f"{bad_max_z} wrong")
    checker.check(bad_distance == 0,
                  "(A) ring_mean_partner_distance equals mean |i-j| everywhere",
                  f"{bad_distance} wrong")
    checker.check(
        abs(float(table["ring_max_z"].max()) - float(corrs["Zij"].max())) < 1e-9,
        "(A) global max ring_max_z equals the largest Zij in the .corrs file",
        f"{table['ring_max_z'].max()} vs {corrs['Zij'].max()}",
    )

    # --- normalization vs ShapeMapper2's own Norm_profile ---
    raw = read_raw_profile()
    theirs = raw["Norm_profile"].to_numpy(float)
    ours = table["reactivity_norm"].to_numpy(float)
    both = np.isfinite(theirs)
    r = float(np.corrcoef(ours[both], theirs[both])[0, 1])
    checker.check(r > 0.95, "(A) Pearson r vs ShapeMapper2 Norm_profile > 0.95",
                  f"r = {r:.6f} over {int(both.sum())} positions")
    max_difference = float(np.max(np.abs(ours[both] - theirs[both])))
    checker.check(
        max_difference < NORM_PRINT_TOLERANCE,
        "(A) reactivity_norm equals Norm_profile to its printed precision",
        f"max |diff| = {max_difference:.3e}",
    )

    sys.path.insert(0, str(SRC))
    from probemap.features.reactivity import boxplot_norm_factor

    raw_reactivity = raw["Reactivity_profile"].to_numpy(float)
    ours_factor = boxplot_norm_factor(raw_reactivity)
    reference_factor = reference_boxplot_factor(raw_reactivity)
    checker.check(
        abs(ours_factor - reference_factor) < 1e-9,
        "(A) boxplot_norm_factor reproduces ShapeMapper2's reference factor",
        f"ours {ours_factor:.8f} vs reference {reference_factor:.8f}",
    )

    # --- missing-value accounting ---
    raw_reactivity_nan = int(raw["Reactivity_profile"].isna().sum())
    raw_std_err_nan = int(raw["Std_err"].isna().sum())
    reported = parse_report_counts(stdout)
    checker.check(
        reported.get("reactivity_norm") == raw_reactivity_nan,
        "(A) reported reactivity_norm fill count matches raw nan count",
        f"reported {reported.get('reactivity_norm')}, raw file has {raw_reactivity_nan}",
    )
    checker.check(
        reported.get("reactivity_std_err") == raw_std_err_nan,
        "(A) reported reactivity_std_err fill count matches raw nan count",
        f"reported {reported.get('reactivity_std_err')}, raw file has {raw_std_err_nan}",
    )
    no_partner = 325 - len([p for p, v in partners.items() if v])
    checker.check(
        reported.get("ring_max_z") == no_partner,
        "(A) reported ring_max_z fill count matches positions with no partner",
        f"reported {reported.get('ring_max_z')}, independently {no_partner}",
    )


def check_weeks(checker: Checker, out_path: Path, stdout: str, returncode: int) -> None:
    checker.section("(B) weeks_set: 22 RNAs, reactivity + seqcontext")
    checker.check(returncode == 0, "(B) CLI exited 0", f"returncode={returncode}")
    if not out_path.exists():
        checker.check(False, "(B) output CSV written")
        return
    table = pd.read_csv(out_path)

    shape_records = read_raw_shape()
    expected_rows = sum(len(v) for v in shape_records.values())
    checker.check(
        len(table) == expected_rows,
        "(B) rows == sum of the 22 RNA lengths",
        f"{len(table)} rows, {expected_rows} reactivity values across "
        f"{len(shape_records)} records",
    )
    checker.check(
        table["rna_id"].nunique() == 22,
        "(B) 22 distinct rna_id values",
        f"got {table['rna_id'].nunique()}",
    )
    feature_columns = [c for c in table.columns if c not in INDEX_COLUMNS]
    checker.check(
        len(feature_columns) == 30,
        "(B) 30 feature columns (2 reactivity + 28 seqcontext)",
        f"got {len(feature_columns)}",
    )

    # Per-RNA lengths must match the .shape record lengths exactly.
    counts = table.groupby("rna_id").size().to_dict()
    length_mismatches = {
        name: (counts.get(name), len(values))
        for name, values in shape_records.items()
        if counts.get(name) != len(values)
    }
    checker.check(
        not length_mismatches,
        "(B) every RNA's row count matches its .shape record length",
        "" if not length_mismatches else str(length_mismatches),
    )

    check_seqcontext(checker, table, "(B)")

    # The strongest cross-boundary probe: the last `window` nucleotides of one
    # RNA must not encode the first nucleotides of the next RNA in the table.
    window = 3
    order = list(dict.fromkeys(table["rna_id"].tolist()))
    bleed = []
    for current, following in zip(order, order[1:]):
        last_row = table.index[table["rna_id"] == current][-1]
        next_bases = table.loc[table["rna_id"] == following, "nucleotide"].to_numpy()[:window]
        for offset, base in enumerate(next_bases, start=1):
            if base in BASES and table.loc[last_row, f"seq_+{offset}_{base}"] != 0:
                bleed.append((current, following, offset, base))
    checker.check(
        not bleed,
        "(B) last positions of each RNA do not pick up the next RNA's bases",
        f"{len(order) - 1} adjacent RNA pairs probed" if not bleed else str(bleed[:5]),
    )

    # Labels come from the dot-bracket file; pseudoknot chars count as paired.
    structures = read_raw_dot()
    expected_labels = []
    for name in order:
        expected_labels.extend(
            0 if character in ".-:_," else 1 for character in structures[name][1]
        )
    checker.check(
        np.array_equal(np.asarray(expected_labels), table["paired"].to_numpy()),
        "(B) labels match the dot-bracket strings (brackets incl. <>{} = paired)",
        f"{100.0 * table['paired'].mean():.2f}% paired",
    )

    # Missing-value accounting against an independent count of 'nan' tokens.
    shape_nan = sum(
        1 for values in shape_records.values() for token in values
        if token.lower() == "nan"
    )
    reported = parse_report_counts(stdout)
    checker.check(
        reported.get("reactivity_norm") == shape_nan,
        "(B) reported reactivity_norm fill count matches 'nan' tokens in .shape",
        f"reported {reported.get('reactivity_norm')}, raw file has {shape_nan}",
    )
    checker.check(
        reported.get("reactivity_std_err") == len(table),
        "(B) reported reactivity_std_err fill count is every row "
        "(.shape carries no errors)",
        f"reported {reported.get('reactivity_std_err')} of {len(table)}",
    )

    # Normalization must be consistent across RNAs regardless of which branch
    # of the boxplot rule each one lands in.
    sys.path.insert(0, str(SRC))
    from probemap.features.reactivity import boxplot_norm_factor

    raw_reactivity = {
        name: np.array([float(v) if v.lower() != "nan" else np.nan for v in values])
        for name, values in shape_records.items()
    }
    deviations = {}
    for name, values in raw_reactivity.items():
        ours = boxplot_norm_factor(values)
        reference = reference_boxplot_factor(values)
        if not math.isclose(ours, reference, rel_tol=1e-9, abs_tol=1e-12):
            deviations[name] = (ours, reference)
    checker.check(
        not deviations,
        "(B) per-RNA norm factors match the reference on all 22 RNAs "
        "(both <100 and >=100 branches)",
        f"{len(raw_reactivity)} RNAs" if not deviations
        else f"{len(deviations)} deviate, e.g. {list(deviations.items())[:2]}",
    )


def read_raw_dot() -> dict[str, tuple[str, str]]:
    records: dict[str, list[str]] = {}
    name = None
    with open(DOT, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                name = line[1:].strip()
                records[name] = []
            elif name is not None:
                records[name].append(line)
    return {name: (lines[0], lines[1]) for name, lines in records.items()}


def parse_report_counts(stdout: str) -> dict[str, int]:
    """Pull ``{column: filled count}`` out of the printed missing-value report."""
    counts: dict[str, int] = {}
    inside = False
    for line in stdout.splitlines():
        if line.strip() == "Per feature column:":
            inside = True
            continue
        if inside:
            fields = line.split()
            if len(fields) >= 2 and fields[1].isdigit():
                counts[fields[0]] = int(fields[1])
            elif line.strip() == "" or line.startswith("="):
                if counts:
                    inside = False
    return counts


def check_report_ordering(checker: Checker, stdout_a: str, directory: Path) -> None:
    checker.section("Report ordering and CLI contract")
    checker.check(
        "MISSING-VALUE REPORT" in stdout_a,
        "missing-value report is printed to stdout",
    )
    checker.check(
        "WHAT THIS MAY DISTORT" in stdout_a,
        "report names what the 0-filling may distort",
    )

    # Runtime proof that the report comes *after* the write, not merely that
    # the source reads that way: point --out at a path whose parent is a
    # regular file, so writing cannot succeed. If the report were printed
    # first it would still reach stdout. It must not.
    blocker = directory / "blocker"
    blocker.write_text("not a directory\n", encoding="utf-8")
    code, stdout, _ = run_cli(
        blocker / "out.csv",
        [
            "--profile", str(PROFILE.relative_to(REPO)),
            "--rna-id", "rnasep",
            "--modules", "reactivity",
            "--quiet",
        ],
    )
    checker.check(
        code != 0,
        "CLI fails when the output path cannot be written",
        f"returncode={code}",
    )
    checker.check(
        "MISSING-VALUE REPORT" not in stdout,
        "no report is printed when the output write fails "
        "(so the report genuinely follows the write)",
        f"{len(stdout)} bytes on stdout",
    )
    blocker.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keep", action="store_true", help="keep the generated CSVs for inspection"
    )
    args = parser.parse_args()

    for path in (PROFILE, CORRS, CT, SHAPE, DOT):
        if not path.exists():
            print(f"missing example data: {path}", file=sys.stderr)
            return 2

    checker = Checker()
    directory = Path(tempfile.mkdtemp(prefix="probemap_smoke_"))
    out_a = directory / "feat_rnasep.csv"
    out_b = directory / "feat_weeks.csv"

    print(f"probemap smoke check  (repo: {REPO})")
    print(f"writing to {directory}")

    code_a, stdout_a, stderr_a = run_cli(
        out_a,
        [
            "--profile", str(PROFILE.relative_to(REPO)),
            "--rings", str(CORRS.relative_to(REPO)),
            "--ct", str(CT.relative_to(REPO)),
            "--rna-id", "rnasep",
        ],
    )
    code_b, stdout_b, stderr_b = run_cli(
        out_b,
        [
            "--shape", str(SHAPE.relative_to(REPO)),
            "--dot", str(DOT.relative_to(REPO)),
            "--modules", "reactivity", "seqcontext",
        ],
    )

    if code_a != 0:
        print(stderr_a, file=sys.stderr)
    if code_b != 0:
        print(stderr_b, file=sys.stderr)

    check_rnasep(checker, out_a, stdout_a, code_a)
    check_weeks(checker, out_b, stdout_b, code_b)
    check_report_ordering(checker, stdout_a, directory)

    status = checker.report()
    if args.keep:
        print(f"\nCSVs left in {directory}")
    else:
        for path in (out_a, out_b):
            if path.exists():
                path.unlink()
        try:
            directory.rmdir()
        except OSError:
            pass
    return status


if __name__ == "__main__":
    raise SystemExit(main())
