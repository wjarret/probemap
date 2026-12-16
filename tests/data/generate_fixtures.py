#!/usr/bin/env python3
"""Generate the static simulated-data fixtures used by probemap's test suite.

SPEC 7.3 requires "a small synthetic dataset for unit tests: generate
reactivity profiles with known ground-truth pairing/binding states ... so
featurize/train/evaluate can be tested without network access or real data
dependencies. Ship this under ``tests/data/`` as static fixtures, generated
once by a documented script, **not regenerated at test time** (keeps tests
deterministic)."

This is that script. **The tests never call it.** They read the committed
files next to it. Run this by hand only when the fixtures must genuinely
change, and commit the result::

    python tests/data/generate_fixtures.py

``--check`` regenerates into a temporary directory and diffs against the
committed files without touching them; that is what
``tests/test_fixtures.py::test_generator_is_deterministic`` uses.

Determinism
-----------
Everything is driven by :class:`random.Random` seeded with :data:`SEED`.
``random.Random`` is used in preference to ``numpy.random.Generator`` because
CPython documents the Mersenne Twister stream as reproducible across releases,
whereas NumPy reserves the right to change a ``Generator`` stream in a major
version. Only ``rng.random()`` and ``rng.randrange()`` are called; the normal
and log-normal draws are built from ``rng.random()`` by hand (Box-Muller) so
that no library-provided distribution routine can drift underneath the
fixtures. All floats are rounded before writing, so the files are exact.

The ground truth
----------------
Each simulated RNA has a real, balanced dot-bracket secondary structure, a
sequence whose paired positions are genuine Watson-Crick complements, and a
reactivity profile drawn from two clearly separated log-normal distributions:

====================  ==========================  =====================
state                 reactivity median           SPEC 7.3 wording
====================  ==========================  =====================
paired ("structured") ``exp(log 0.09)`` = 0.09    "low-mean for paired"
unpaired              ``exp(log 0.85)`` = 0.85    "high-mean for unpaired"
====================  ==========================  =====================

plus additive Gaussian noise, which pushes a minority of values slightly
negative exactly as real SHAPE data does. Missing values are planted two ways:
the first and last three nucleotides of every RNA are NaN (standing in for
ShapeMapper2's primer-binding mask, where real profiles are blank), plus a
sprinkle of interior dropout.

Lengths straddle the 100-usable-nucleotide boundary in
``boxplot_norm_factor`` on purpose, so both branches of that function are
exercised by the simulated data as well as by the real data.

What gets written
-----------------
================================  =====================================
``sim_profiles.csv``              generic schema (SPEC 5.1 item 4), all
                                  six RNAs, plus ``structure`` and the
                                  ground-truth ``paired`` column
``sim_profile.txt``               ShapeMapper2 ``_profile.txt`` schema,
                                  ``sim_D`` only
``sim.corrs``                     RingMapper correlation output, ``sim_D``
``sim.ct``                        connectivity table, ``sim_D``
``sim.shape`` / ``sim.dot``       multi-record reactivity + structures
``sim_batch.csv``                 QC fixture with a planted batch effect
``sim_batch_null.csv``            QC fixture with no batch effect
``malformed/*``                   deliberately broken inputs for the
                                  parser error paths
``manifest.json``                 SHA-256 of every file above, plus the
                                  per-RNA ground truth the tests assert
================================  =====================================
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
from pathlib import Path

#: The one seed everything derives from. Changing it changes every fixture.
SEED = 20261215

#: ``(name, length, bracket pair used for its stems)``. The bracket variants
#: exist so the label code's "any bracket counts as paired" rule (pseudoknot
#: notation) is covered by the simulated data too, not only by the real
#: ``weeks_set.dot``.
RNAS: list[tuple[str, int, str]] = [
    ("sim_A", 40, "()"),
    ("sim_B", 72, "()"),
    ("sim_C", 96, "()"),
    ("sim_D", 130, "()"),
    ("sim_E", 180, "<>"),
    ("sim_F", 260, "{}"),
]

#: The RNA that gets its own single-RNA fixtures (.ct, .corrs, _profile.txt).
FOCUS = "sim_D"

BASES = "ACGU"
COMPLEMENT = {"A": "U", "U": "A", "C": "G", "G": "C"}

#: Log-normal medians for the two ground-truth states (SPEC 7.3).
PAIRED_MEDIAN = 0.09
UNPAIRED_MEDIAN = 0.85
PAIRED_SIGMA = 0.75
UNPAIRED_SIGMA = 0.60
NOISE_SD = 0.04

#: Nucleotides masked at each end, standing in for the primer-binding region.
PRIMER_MASK = 3
#: Probability that an interior nucleotide is dropped out.
DROPOUT = 0.035

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Deterministic primitives, built only on rng.random() / rng.randrange()
# ---------------------------------------------------------------------------

def gauss(rng: random.Random) -> float:
    """One standard normal deviate via Box-Muller, from two ``random()`` calls.

    Hand-rolled rather than ``rng.gauss()``: ``gauss`` keeps a spare deviate
    between calls and its algorithm is an implementation detail, while
    ``random()`` is a documented, stable stream.
    """
    u1 = rng.random()
    while u1 <= 0.0:
        u1 = rng.random()
    u2 = rng.random()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def lognormal(rng: random.Random, median: float, sigma: float) -> float:
    return median * math.exp(sigma * gauss(rng))


# ---------------------------------------------------------------------------
# Structure, sequence, reactivity
# ---------------------------------------------------------------------------

def make_structure(rng: random.Random, length: int, brackets: str) -> str:
    """A balanced dot-bracket string of sequential hairpins.

    Sequential (not nested) stems keep the matching trivial to verify by hand
    while still giving a realistic ~55-60% paired fraction.
    """
    open_char, close_char = brackets[0], brackets[1]
    chars = ["."] * length
    cursor = 0
    while cursor < length:
        spacer = rng.randrange(2, 6)
        stem = rng.randrange(4, 9)
        loop = rng.randrange(3, 8)
        start = cursor + spacer
        if start + 2 * stem + loop > length:
            break
        for k in range(stem):
            chars[start + k] = open_char
            chars[start + stem + loop + k] = close_char
        cursor = start + 2 * stem + loop
    return "".join(chars)


def pair_table(structure: str) -> list[int]:
    """1-based pairing partner per position, ``0`` where unpaired.

    Each bracket flavour gets its own stack, which is what makes a pseudoknot
    notation such as ``((( <<< ))) >>>`` resolvable.
    """
    pairs = [0] * len(structure)
    stacks: dict[str, list[int]] = {}
    closing = {")": "(", ">": "<", "}": "{", "]": "["}
    for index, char in enumerate(structure):
        if char in "(<{[":
            stacks.setdefault(char, []).append(index)
        elif char in closing:
            opener = closing[char]
            if not stacks.get(opener):
                raise ValueError(f"unbalanced {char!r} at {index}")
            partner = stacks[opener].pop()
            pairs[index] = partner + 1
            pairs[partner] = index + 1
    for opener, stack in stacks.items():
        if stack:
            raise ValueError(f"unclosed {opener!r}")
    return pairs


def make_sequence(rng: random.Random, pairs: list[int]) -> str:
    """Random bases, with every paired position made a true complement."""
    seq = [BASES[rng.randrange(4)] for _ in pairs]
    for index, partner in enumerate(pairs):
        if partner and partner - 1 > index:
            seq[partner - 1] = COMPLEMENT[seq[index]]
    return "".join(seq)


def make_reactivity(
    rng: random.Random, pairs: list[int]
) -> tuple[list[float | None], list[float | None]]:
    """Reactivity and its standard error, with ground truth baked in."""
    length = len(pairs)
    reactivity: list[float | None] = []
    std_err: list[float | None] = []
    for index, partner in enumerate(pairs):
        masked = index < PRIMER_MASK or index >= length - PRIMER_MASK
        dropped = (not masked) and rng.random() < DROPOUT
        if partner:
            value = lognormal(rng, PAIRED_MEDIAN, PAIRED_SIGMA)
        else:
            value = lognormal(rng, UNPAIRED_MEDIAN, UNPAIRED_SIGMA)
        value += NOISE_SD * gauss(rng)
        error = 0.05 + 0.12 * abs(value) * (0.6 + 0.8 * rng.random())
        if masked or dropped:
            reactivity.append(None)
            std_err.append(None)
        else:
            reactivity.append(round(value, 6))
            std_err.append(round(error, 6))
    return reactivity, std_err


# ---------------------------------------------------------------------------
# ShapeMapper2's find_boxplot_factor, transcribed for the Norm_* columns
# ---------------------------------------------------------------------------

def boxplot_factor(values: list[float | None]) -> float:
    """ShapeMapper2 ``internals/bin/normalize_profiles.py::find_boxplot_factor``.

    Transcribed here so ``sim_profile.txt`` can carry plausible ``Norm_profile``
    and ``Norm_stderr`` columns. Pure Python, no NumPy, so the fixture bytes do
    not depend on a NumPy version.
    """
    finite = sorted(v for v in values if v is not None)
    size = len(finite)
    ten_pct = size // 10
    five_pct = size // 20
    q1 = _percentile(finite, 25.0)
    q3 = _percentile(finite, 75.0)
    quartile_limit = 1.5 * abs(q1 - q3)
    rank_limit = finite[size - 1 - (five_pct if size < 100 else ten_pct)]
    limit = max(quartile_limit, rank_limit)
    kept = [v for v in finite if v < limit]
    return sum(kept[-ten_pct:]) / ten_pct


def _percentile(sorted_values: list[float], percent: float) -> float:
    """NumPy's default ("linear") percentile, on an already-sorted list."""
    if not sorted_values:
        return float("nan")
    position = (len(sorted_values) - 1) * percent / 100.0
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return sorted_values[int(position)]
    return sorted_values[low] * (high - position) + sorted_values[high] * (position - low)


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def _f(value: float | None) -> str:
    return "nan" if value is None else f"{value:.6f}"


def write_generic_csv(path: Path, rnas: dict) -> None:
    lines = [
        "rna_id,position,nucleotide,reactivity,std_err,mutation_rate,structure,paired"
    ]
    for name, rna in rnas.items():
        for index in range(rna["length"]):
            reactivity = rna["reactivity"][index]
            mutation_rate = (
                "nan" if reactivity is None else f"{max(reactivity, 0.0) * 0.0021:.8f}"
            )
            lines.append(
                ",".join(
                    [
                        name,
                        str(index + 1),
                        rna["sequence"][index],
                        _f(reactivity),
                        _f(rna["std_err"][index]),
                        mutation_rate,
                        rna["structure"][index],
                        "1" if rna["pairs"][index] else "0",
                    ]
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_shapemapper_profile(path: Path, rna: dict) -> None:
    """A minimal but schema-faithful ShapeMapper2 ``_profile.txt``.

    Only the columns probemap reads plus the ones a reader of the file would
    expect to find. Masked (primer) nucleotides are written in **lower case**,
    which is what ShapeMapper2 does and what ``io.normalize_base`` folds away.
    """
    factor = boxplot_factor(rna["reactivity"])
    header = [
        "Nucleotide",
        "Sequence",
        "Modified_mutations",
        "Modified_read_depth",
        "Modified_rate",
        "Untreated_mutations",
        "Untreated_read_depth",
        "Untreated_rate",
        "Reactivity_profile",
        "Std_err",
        "HQ_profile",
        "HQ_stderr",
        "Norm_profile",
        "Norm_stderr",
    ]
    lines = ["\t".join(header)]
    length = rna["length"]
    for index in range(length):
        base = rna["sequence"][index]
        masked = index < PRIMER_MASK or index >= length - PRIMER_MASK
        reactivity = rna["reactivity"][index]
        std_err = rna["std_err"][index]
        norm = None if reactivity is None else round(reactivity / factor, 6)
        norm_err = None if std_err is None else round(std_err / factor, 6)
        depth = 100000 + 137 * index
        rate = "nan" if reactivity is None else f"{max(reactivity, 0.0) * 0.002:.8f}"
        lines.append(
            "\t".join(
                [
                    str(index + 1),
                    base.lower() if masked else base,
                    str(0 if reactivity is None else 200 + index),
                    str(depth),
                    rate,
                    str(0 if reactivity is None else 20 + index),
                    str(depth - 900),
                    rate,
                    _f(reactivity),
                    _f(std_err),
                    _f(reactivity),
                    _f(std_err),
                    _f(norm),
                    _f(norm_err),
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_ct(path: Path, rna: dict, title: str) -> None:
    length = rna["length"]
    lines = [f"  {length}  {title}"]
    for index in range(length):
        lines.append(
            "{:>5} {:<8}{:>4}{:>5}{:>5}{:>6}".format(
                index + 1,
                rna["sequence"][index],
                index,
                index + 2 if index + 2 <= length else 0,
                rna["pairs"][index],
                index + 1,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_corrs(path: Path, rna: dict, rng: random.Random) -> None:
    """RingMapper correlation output for one RNA.

    Correlations are planted on real base pairs of the simulated structure
    (plus a few long-range decoys), so ``ringcorr``'s summary statistics have a
    meaning a test can reason about.
    """
    length = rna["length"]
    pairs = rna["pairs"]
    chosen: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for index, partner in enumerate(pairs):
        left = index + 1
        if partner > left and rng.random() < 0.30:
            key = (left, partner)
            if key not in seen:
                seen.add(key)
                chosen.append(key)
    for _ in range(6):
        i = rng.randrange(1, length - 20)
        j = rng.randrange(i + 15, length + 1)
        if (i, j) not in seen:
            seen.add((i, j))
            chosen.append((i, j))
    chosen.sort()

    lines = [f"{length}\tWindow=1\tMetric=APC"]
    lines.append("\t".join(["i", "j", "Statistic", "+/-", "Zij", "Zi", "Zj",
                            "Mod_Depth", "Mod_Comuts", "Unt_Depth", "Unt_Comuts"]))
    for i, j in chosen:
        statistic = round(8.0 + 60.0 * rng.random(), 2)
        sign = 1 if rng.random() < 0.8 else -1
        zij = round(2.5 + 5.0 * rng.random(), 2)
        lines.append(
            "\t".join(
                [
                    str(i), str(j), f"{statistic:.2f}", str(sign), f"{zij:.2f}",
                    f"{zij * 1.1:.2f}", f"{zij * 0.9:.2f}",
                    "300000", str(100 + i), "310000", str(10 + j),
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_shape(path: Path, rnas: dict) -> None:
    lines = []
    for name, rna in rnas.items():
        lines.append(f"> {name}")
        lines.append(" ".join(_f(v) for v in rna["reactivity"]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_dot(path: Path, rnas: dict) -> None:
    lines = []
    for name, rna in rnas.items():
        lines.append(f"> {name}")
        lines.append(rna["sequence"])
        lines.append(rna["structure"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_batch_fixtures(path_effect: Path, path_null: Path, rng: random.Random) -> dict:
    """Two QC tables: one with a planted batch effect, one without.

    Each reagent gets its own RNAs, as in a real study where a sample is probed
    with one reagent -- which also means ``shared_rnas`` is empty and
    ``check_batch_effects`` should say so.

    In ``sim_batch.csv`` the ``DMS`` group is drawn from a visibly different
    distribution **and** has far more dropout, since differential dropout is a
    batch effect the KS test structurally cannot see. In ``sim_batch_null.csv``
    all three groups come from one distribution.
    """
    header = "rna_id,position,nucleotide,reactivity,std_err,reagent"
    per_group_rnas = 2
    per_rna = 220

    def rows(reagent: str, median: float, sigma: float, dropout: float, tag: str):
        out = []
        for replicate in range(per_group_rnas):
            name = f"{tag}_{reagent}_{replicate + 1}"
            for position in range(1, per_rna + 1):
                base = BASES[rng.randrange(4)]
                if rng.random() < dropout:
                    value = None
                else:
                    value = round(lognormal(rng, median, sigma), 6)
                error = None if value is None else round(0.05 + 0.1 * abs(value), 6)
                out.append(
                    f"{name},{position},{base},{_f(value)},{_f(error)},{reagent}"
                )
        return out

    effect = [header]
    effect += rows("1M7", 0.45, 0.80, 0.02, "eff")
    effect += rows("NAI", 0.45, 0.80, 0.02, "eff")
    effect += rows("DMS", 0.95, 1.05, 0.22, "eff")
    path_effect.write_text("\n".join(effect) + "\n", encoding="utf-8", newline="\n")

    null = [header]
    null += rows("1M7", 0.45, 0.80, 0.02, "nul")
    null += rows("NAI", 0.45, 0.80, 0.02, "nul")
    null += rows("DMS", 0.45, 0.80, 0.02, "nul")
    path_null.write_text("\n".join(null) + "\n", encoding="utf-8", newline="\n")

    return {
        "reagents": ["1M7", "DMS", "NAI"],
        "rnas_per_reagent": per_group_rnas,
        "rows_per_rna": per_rna,
        "shifted_reagent": "DMS",
        "n_rows": per_group_rnas * per_rna * 3,
    }


def write_malformed(directory: Path) -> None:
    """Deliberately broken inputs, one per parser error path."""
    directory.mkdir(parents=True, exist_ok=True)

    (directory / "no_sequence_column.txt").write_text(
        "Nucleotide\tReactivity_profile\tStd_err\n1\t0.5\t0.1\n2\t0.2\t0.05\n",
        encoding="utf-8",
        newline="\n",
    )
    (directory / "no_reactivity_column.txt").write_text(
        "Nucleotide\tSequence\tModified_rate\n1\tA\t0.01\n2\tC\t0.02\n",
        encoding="utf-8",
        newline="\n",
    )
    (directory / "no_preamble.corrs").write_text(
        "i\tj\tStatistic\t+/-\tZij\n4\t20\t12.0\t1\t3.0\n",
        encoding="utf-8",
        newline="\n",
    )
    (directory / "missing_zij.corrs").write_text(
        "40\tWindow=1\tMetric=APC\ni\tj\tStatistic\n4\t20\t12.0\n",
        encoding="utf-8",
        newline="\n",
    )
    (directory / "length_mismatch.ct").write_text(
        "  10  declares ten but lists three\n"
        "    1 A       0    2    0    1\n"
        "    2 C       1    3    0    2\n"
        "    3 G       2    4    0    3\n",
        encoding="utf-8",
        newline="\n",
    )
    (directory / "short_row.ct").write_text(
        "  2  a row with only four columns\n"
        "    1 A       0    2    0    1\n"
        "    2 C       1    3\n",
        encoding="utf-8",
        newline="\n",
    )
    (directory / "no_header.ct").write_text(
        "not-a-number  oops\n    1 A       0    2    0    1\n",
        encoding="utf-8",
        newline="\n",
    )
    (directory / "length_mismatch.dot").write_text(
        "> short_structure\nACGUACGUAC\n((((.))))\n",
        encoding="utf-8",
        newline="\n",
    )
    (directory / "single_line.dot").write_text(
        "> sequence_only\nACGUACGUAC\n",
        encoding="utf-8",
        newline="\n",
    )
    (directory / "no_records.dot").write_text(
        "ACGUACGUAC\n((((..))))\n",
        encoding="utf-8",
        newline="\n",
    )
    (directory / "missing_columns.csv").write_text(
        "rna_id,position,reactivity\nsim_X,1,0.4\nsim_X,2,0.9\n",
        encoding="utf-8",
        newline="\n",
    )
    (directory / "duplicate_positions.csv").write_text(
        "rna_id,position,nucleotide,reactivity\n"
        "sim_X,1,A,0.4\nsim_X,2,C,0.9\nsim_X,2,C,0.7\n",
        encoding="utf-8",
        newline="\n",
    )
    (directory / "length_mismatch.shape").write_text(
        "> sim_A\n0.1 0.2 0.3\n",
        encoding="utf-8",
        newline="\n",
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def build() -> dict:
    """Build every RNA's ground truth from the seed. No file I/O."""
    rng = random.Random(SEED)
    rnas: dict[str, dict] = {}
    for name, length, brackets in RNAS:
        structure = make_structure(rng, length, brackets)
        pairs = pair_table(structure)
        sequence = make_sequence(rng, pairs)
        reactivity, std_err = make_reactivity(rng, pairs)
        rnas[name] = {
            "name": name,
            "length": length,
            "brackets": brackets,
            "structure": structure,
            "pairs": pairs,
            "sequence": sequence,
            "reactivity": reactivity,
            "std_err": std_err,
        }
    return rnas


def emit(directory: Path) -> dict:
    """Write every fixture into ``directory`` and return the manifest."""
    directory.mkdir(parents=True, exist_ok=True)
    rnas = build()
    rng = random.Random(SEED + 1)

    write_generic_csv(directory / "sim_profiles.csv", rnas)
    write_shapemapper_profile(directory / "sim_profile.txt", rnas[FOCUS])
    write_ct(directory / "sim.ct", rnas[FOCUS], f"{FOCUS} simulated reference")
    write_corrs(directory / "sim.corrs", rnas[FOCUS], rng)
    write_shape(directory / "sim.shape", rnas)
    write_dot(directory / "sim.dot", rnas)
    batch = write_batch_fixtures(
        directory / "sim_batch.csv", directory / "sim_batch_null.csv", rng
    )
    write_malformed(directory / "malformed")

    truth = {}
    for name, rna in rnas.items():
        usable = sum(1 for v in rna["reactivity"] if v is not None)
        paired = sum(1 for p in rna["pairs"] if p)
        truth[name] = {
            "length": rna["length"],
            "usable": usable,
            "missing": rna["length"] - usable,
            "paired": paired,
            "unpaired": rna["length"] - paired,
            "brackets": rna["brackets"],
            "boxplot_branch": "lt100" if usable < 100 else "ge100",
            "sequence_head": rna["sequence"][:12],
            "structure_head": rna["structure"][:12],
        }

    manifest = {
        "seed": SEED,
        "generator": "tests/data/generate_fixtures.py",
        "focus_rna": FOCUS,
        "rnas": truth,
        "n_rnas": len(rnas),
        "total_nucleotides": sum(r["length"] for r in rnas.values()),
        "total_usable": sum(t["usable"] for t in truth.values()),
        "total_paired": sum(t["paired"] for t in truth.values()),
        "batch": batch,
        "sha256": {},
    }

    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.name not in ("manifest.json", "generate_fixtures.py"):
            manifest["sha256"][path.relative_to(directory).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def check() -> int:
    """Regenerate into a temp directory and diff against the committed files."""
    with tempfile.TemporaryDirectory() as temporary:
        fresh = Path(temporary)
        emit(fresh)
        committed = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
        regenerated = json.loads((fresh / "manifest.json").read_text(encoding="utf-8"))
        if committed == regenerated:
            print(f"OK: {len(committed['sha256'])} fixture file(s) reproduce exactly.")
            return 0
        print("MISMATCH between committed fixtures and a fresh generation:")
        for key in sorted(set(committed["sha256"]) | set(regenerated["sha256"])):
            old = committed["sha256"].get(key)
            new = regenerated["sha256"].get(key)
            if old != new:
                print(f"  {key}: committed={old} regenerated={new}")
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temp dir and compare, without writing fixtures",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE,
        help="where to write (default: the directory holding this script)",
    )
    args = parser.parse_args(argv)
    if args.check:
        return check()
    manifest = emit(args.out)
    print(f"Wrote {len(manifest['sha256'])} fixture file(s) to {args.out}")
    print(
        f"  {manifest['n_rnas']} RNAs, {manifest['total_nucleotides']} nt, "
        f"{manifest['total_paired']} paired, "
        f"{manifest['total_nucleotides'] - manifest['total_usable']} missing"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
