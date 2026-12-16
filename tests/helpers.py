"""Reference implementations the test suite checks ``probemap`` against.

Nothing in this module imports ``probemap``. That is the whole point: these
are independent re-derivations of the raw-file formats and of ShapeMapper2's
normalization, written from the file specifications and from ShapeMapper2's
own source, so a bug in the package cannot hide behind the check meant to
catch it. ``scripts/smoke_check.py`` takes the same approach at the CLI level;
this module brings it to the unit-test level.

Deliberately NumPy-free where it is cheap to be, so a test failure points at
``probemap`` rather than at an argument about array semantics.
"""

from __future__ import annotations

import math
from pathlib import Path

# ---------------------------------------------------------------------------
# Raw readers, written against the file formats, not against probemap.io
# ---------------------------------------------------------------------------


def read_tsv(path: Path) -> tuple[list[str], list[list[str]]]:
    """A tab-separated file as ``(header, rows_of_strings)``. No type guessing."""
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    header = lines[0].split("\t")
    rows = [line.split("\t") for line in lines[1:]]
    return header, rows


def column(header: list[str], rows: list[list[str]], name: str) -> list[str]:
    index = header.index(name)
    return [row[index] for row in rows]


def as_float(tokens: list[str]) -> list[float]:
    """``nan`` / empty -> ``float('nan')``; everything else parsed strictly."""
    out = []
    for token in tokens:
        stripped = token.strip()
        if stripped == "" or stripped.lower() in ("nan", "na"):
            out.append(float("nan"))
        else:
            out.append(float(stripped))
    return out


def read_ct_raw(path: Path) -> tuple[int, list[tuple[int, str, int]]]:
    """``.ct`` as ``(declared_length, [(index, base, pairing_partner), ...])``.

    Column 5 (1-based) is the pairing partner; ``0`` means unpaired.
    """
    rows: list[tuple[int, str, int]] = []
    with open(path, "r", encoding="utf-8") as handle:
        declared = int(handle.readline().split()[0])
        for line in handle:
            fields = line.split()
            if fields:
                rows.append((int(fields[0]), fields[1], int(fields[4])))
    return declared, rows


def read_corrs_raw(path: Path) -> tuple[dict[str, str], list[str], list[list[str]]]:
    """``.corrs`` as ``(preamble_fields, header, rows)``."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    preamble_fields = lines[0].split("\t")
    preamble = {"length": preamble_fields[0].split()[0]}
    for field in preamble_fields[1:]:
        if "=" in field:
            key, value = field.split("=", 1)
            preamble[key] = value
    header = lines[1].split("\t")
    rows = [line.split("\t") for line in lines[2:]]
    return preamble, header, rows


def read_fasta_like(path: Path) -> dict[str, list[str]]:
    """``>name`` records as ``{name: [payload lines]}``, preserving file order."""
    records: dict[str, list[str]] = {}
    name: str | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            name = line[1:].strip()
            records[name] = []
        elif name is not None:
            records[name].append(line)
    return records


def read_shape_raw(path: Path) -> dict[str, list[str]]:
    """``.shape`` as ``{name: [whitespace-separated tokens]}``."""
    return {
        name: " ".join(lines).split()
        for name, lines in read_fasta_like(path).items()
    }


def read_dot_raw(path: Path) -> dict[str, tuple[str, str]]:
    """Dot-bracket file as ``{name: (sequence, structure)}``."""
    return {
        name: (lines[0], lines[1]) for name, lines in read_fasta_like(path).items()
    }


# ---------------------------------------------------------------------------
# ShapeMapper2's normalization, transcribed from the reference
# ---------------------------------------------------------------------------

#: Characters that mean "unpaired" in dot-bracket notation. Anything else --
#: ``(`` ``)`` ``<`` ``>`` ``{`` ``}`` ``[`` ``]`` -- is a pairing partner.
UNPAIRED = set(".-:_,")

BASES = ("A", "C", "G", "U")


def percentile(values: list[float], percent: float) -> float:
    """NumPy's default linear-interpolation percentile, on sorted input."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100.0
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[int(position)]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def reference_boxplot_factor(values) -> float:
    """ShapeMapper2's ``find_boxplot_factor``, transcribed from its source.

    Source: ``Weeks-UNC/shapemapper2``,
    ``internals/bin/normalize_profiles.py::find_boxplot_factor``.

    Reproduced here, rather than imported from ``probemap``, so that the
    agreement test has two independent sides. The three details the package
    got wrong once and must keep getting right (see ``AGENT_LOG.md``, Agent 1
    bug 1) are all visible below:

    * the quartile cutoff is ``1.5 * |Q1 - Q3|`` -- **not** the familiar Tukey
      fence ``Q3 + 1.5 * IQR``;
    * the cutoff actually used is ``max(quartile_limit, rank_limit)``, i.e.
      whichever discards the fewest points;
    * the final average is over ``n // 10`` values where ``n`` is the count
      *before* trimming.

    Raises ``ZeroDivisionError`` for fewer than 10 usable values, exactly as
    the reference does; only call it on real-sized profiles.
    """
    finite = sorted(v for v in values if v == v and abs(v) != float("inf"))
    size = len(finite)
    ten_pct = size // 10
    five_pct = size // 20
    quartile_limit = 1.5 * abs(percentile(finite, 25.0) - percentile(finite, 75.0))
    rank_limit = finite[size - 1 - (five_pct if size < 100 else ten_pct)]
    limit = max(quartile_limit, rank_limit)
    kept = [v for v in finite if v < limit]
    return sum(kept[-ten_pct:]) / ten_pct


# ---------------------------------------------------------------------------
# Brute-force feature recomputation
# ---------------------------------------------------------------------------


def brute_force_seqcontext(
    rna_ids: list[str], nucleotides: list[str], window: int = 3
) -> dict[str, list[int]]:
    """Recompute the ``seqcontext`` one-hot block the slow, obvious way.

    Walks each ``rna_id`` block independently and looks ``offset`` rows away
    **within that block only**, so a window that reaches past either end of an
    RNA yields an all-zero block rather than the neighbouring RNA's bases.
    """
    offsets = range(-window, window + 1)
    size = len(rna_ids)
    columns = {
        f"seq_{offset:+d}_{base}": [0] * size for offset in offsets for base in BASES
    }

    start = 0
    while start < size:
        end = start
        while end < size and rna_ids[end] == rna_ids[start]:
            end += 1
        for target in range(start, end):
            for offset in offsets:
                source = target + offset
                if start <= source < end and nucleotides[source] in BASES:
                    columns[f"seq_{offset:+d}_{nucleotides[source]}"][target] = 1
        start = end
    return columns


def brute_force_ringcorr(
    pairs: list[tuple[int, int, float]]
) -> dict[int, tuple[int, float, float]]:
    """``{position: (degree, max_z, mean_partner_distance)}`` from raw pairs.

    Every correlation ``(i, j, z)`` contributes to **both** ``i`` and ``j``.
    """
    collected: dict[int, list[tuple[float, int]]] = {}
    for i, j, z in pairs:
        distance = abs(j - i)
        collected.setdefault(i, []).append((z, distance))
        collected.setdefault(j, []).append((z, distance))
    return {
        position: (
            len(entries),
            max(z for z, _ in entries),
            sum(d for _, d in entries) / len(entries),
        )
        for position, entries in collected.items()
    }


def paired_flags(structure: str) -> list[int]:
    """``1`` where the dot-bracket character denotes a pairing partner."""
    return [0 if character in UNPAIRED else 1 for character in structure]


def rank_auc(scores: list[float], labels: list[int]) -> float:
    """Mann-Whitney AUC of ``scores`` against binary ``labels``, ties averaged.

    Used only to assert that the simulated fixtures really do carry the
    ground-truth signal SPEC 7.3 asks for; it is not a model metric.
    """
    ordered = sorted(range(len(scores)), key=lambda k: scores[k])
    ranks = [0.0] * len(scores)
    index = 0
    while index < len(ordered):
        stop = index
        while stop + 1 < len(ordered) and scores[ordered[stop + 1]] == scores[ordered[index]]:
            stop += 1
        average = (index + stop) / 2.0 + 1.0
        for position in range(index, stop + 1):
            ranks[ordered[position]] = average
        index = stop + 1
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    rank_sum = sum(rank for rank, label in zip(ranks, labels) if label)
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
