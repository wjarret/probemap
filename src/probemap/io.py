"""Readers that turn raw chemical-probing files into probemap's standard table.

Every profile reader returns the same per-nucleotide ``pandas.DataFrame``
(SPEC 5):

====================  ========================================================
``rna_id``            str, identifies the RNA the row belongs to
``position``          int, 1-based nucleotide position
``nucleotide``        str, one of ``A C G U N``
``reactivity``        float, raw (un-normalized) reactivity; may be NaN
``std_err``           float, standard error of ``reactivity``; may be NaN
====================  ========================================================

Readers do not fill, drop or normalize anything. Missing values stay NaN all
the way through parsing so that :func:`probemap.featurize.featurize` can count
them honestly and report them to the user.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .errors import ParseError

STANDARD_COLUMNS = ["rna_id", "position", "nucleotide", "reactivity", "std_err"]

#: Columns a generic CSV/TSV must provide (SPEC 5.1 item 4).
GENERIC_REQUIRED_COLUMNS = ["rna_id", "position", "nucleotide", "reactivity"]

_BASE_MAP = {"A": "A", "C": "C", "G": "G", "U": "U", "T": "U"}


def normalize_base(base: str) -> str:
    """Upper-case a base and fold DNA ``T`` onto RNA ``U``.

    ShapeMapper2 writes primer-binding and otherwise masked nucleotides in
    lower case, so case carries meaning in the raw file but not in the base
    identity itself. Anything unrecognized becomes ``N``.
    """
    return _BASE_MAP.get(str(base).strip().upper(), "N")


def _default_rna_id(path: str | os.PathLike[str]) -> str:
    """Derive a readable ``rna_id`` from a filename when none is supplied."""
    stem = Path(path).name
    for suffix in (
        "_profile.txt",
        ".profile.txt",
        ".shape",
        ".corrs",
        ".ct",
        ".dot",
        ".txt",
        ".csv",
        ".tsv",
    ):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem or "rna"


# --------------------------------------------------------------------------
# ShapeMapper2 _profile.txt  (SPEC 5.1 item 1; also covers RNP-MaP, item 3)
# --------------------------------------------------------------------------

def read_shapemapper_profile(
    path: str | os.PathLike[str],
    rna_id: str | None = None,
    reactivity_column: str = "Reactivity_profile",
    std_err_column: str = "Std_err",
) -> pd.DataFrame:
    """Read a ShapeMapper2 ``_profile.txt`` into the standard table.

    Parameters
    ----------
    path:
        Path to the tab-separated ShapeMapper2 profile.
    rna_id:
        Identifier to stamp on every row. Defaults to the filename stem.
    reactivity_column:
        Which reactivity column to ingest. ``Reactivity_profile`` is the raw
        per-nucleotide reactivity and is the right input for probemap, which
        does its own normalization (SPEC 4.1). ShapeMapper2 also ships
        ``Norm_profile``, its own normalized column -- useful for checking our
        normalization against theirs, but not the default input.
    std_err_column:
        Which standard-error column to ingest.

    Notes
    -----
    RNP-MaP profiles come out of a ShapeMapper2-derived pipeline and use this
    same schema, so SPEC 5.1 item 3 is satisfied by reusing this reader rather
    than writing a near-duplicate one. Pass the crosslink-rate column via
    ``reactivity_column`` when ingesting RNP-MaP data.
    """
    path = Path(path)
    try:
        frame = pd.read_csv(path, sep="\t", na_values=["nan", "NaN", "NA", ""])
    except Exception as exc:  # pragma: no cover - pandas raises many types
        raise ParseError(f"Could not read {path} as a tab-separated file: {exc}") from exc

    for required in ("Nucleotide", "Sequence"):
        if required not in frame.columns:
            raise ParseError(
                f"{path} does not look like a ShapeMapper2 profile: "
                f"missing the {required!r} column. Found columns: "
                f"{list(frame.columns)[:8]}..."
            )
    if reactivity_column not in frame.columns:
        raise ParseError(
            f"{path} has no {reactivity_column!r} column. Available reactivity-like "
            f"columns: {[c for c in frame.columns if 'rofile' in c or 'ate' in c]}"
        )

    std_err = (
        frame[std_err_column]
        if std_err_column in frame.columns
        else pd.Series(np.nan, index=frame.index)
    )

    out = pd.DataFrame(
        {
            "rna_id": rna_id or _default_rna_id(path),
            "position": frame["Nucleotide"].astype(int),
            "nucleotide": frame["Sequence"].map(normalize_base),
            "reactivity": pd.to_numeric(frame[reactivity_column], errors="coerce"),
            "std_err": pd.to_numeric(std_err, errors="coerce"),
        }
    )
    return _finalize(out, source=path)


# --------------------------------------------------------------------------
# RingMapper correlation output  (SPEC 5.1 item 2)
# --------------------------------------------------------------------------

def read_ringmapper_corrs(
    path: str | os.PathLike[str],
    rna_id: str | None = None,
) -> pd.DataFrame:
    """Read a RingMapper ``.corrs`` correlation file.

    The file has a one-line preamble (``<length>  Window=N  Metric=APC``)
    followed by a tab-separated table whose first columns are
    ``i, j, Statistic, +/-, Zij, Zi, Zj``.

    Returns
    -------
    pandas.DataFrame
        One row per correlated nucleotide pair, with at least ``rna_id``,
        ``i``, ``j``, ``statistic``, ``sign`` and ``zij``. Positions are
        1-based, matching the profile table.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as handle:
        preamble = handle.readline().strip()

    length = np.nan
    first_field = preamble.split("\t")[0].split()[0] if preamble else ""
    try:
        length = int(first_field)
    except (TypeError, ValueError):
        raise ParseError(
            f"{path} does not start with a RingMapper preamble line "
            f"(expected '<length>\tWindow=..\tMetric=..', got {preamble[:60]!r})"
        ) from None

    try:
        frame = pd.read_csv(path, sep="\t", skiprows=1)
    except Exception as exc:  # pragma: no cover
        raise ParseError(f"Could not read the correlation table in {path}: {exc}") from exc

    missing = [c for c in ("i", "j", "Zij") if c not in frame.columns]
    if missing:
        raise ParseError(
            f"{path} is missing expected RingMapper column(s) {missing}. "
            f"Found: {list(frame.columns)}"
        )

    out = pd.DataFrame(
        {
            "rna_id": rna_id or _default_rna_id(path),
            "i": frame["i"].astype(int),
            "j": frame["j"].astype(int),
            "statistic": pd.to_numeric(frame.get("Statistic"), errors="coerce"),
            "sign": pd.to_numeric(frame.get("+/-"), errors="coerce"),
            "zij": pd.to_numeric(frame["Zij"], errors="coerce"),
        }
    )
    out.attrs["rna_length"] = length
    out.attrs["source"] = str(path)
    return out


# --------------------------------------------------------------------------
# patteRNA .shape / .dot  (multi-RNA reactivity + reference structures)
# --------------------------------------------------------------------------

def _read_fasta_like(path: str | os.PathLike[str]) -> dict[str, list[str]]:
    """Read a ``>name`` / payload-lines file into ``{name: [lines]}``."""
    records: dict[str, list[str]] = {}
    name: str | None = None
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                name = line[1:].strip()
                records[name] = []
            elif name is not None:
                records[name].append(line)
    if not records:
        raise ParseError(f"{path} contains no '>name' records.")
    return records


def read_shape_file(path: str | os.PathLike[str]) -> dict[str, np.ndarray]:
    """Read a multi-record ``.shape`` file of whitespace-separated reactivities.

    This is the layout used by patteRNA's ``sample_data/weeks_set.shape``:
    a ``>name`` header followed by the RNA's reactivity values. ``nan`` entries
    are preserved as ``numpy.nan``.
    """
    out: dict[str, np.ndarray] = {}
    for name, lines in _read_fasta_like(path).items():
        tokens = " ".join(lines).split()
        out[name] = pd.to_numeric(pd.Series(tokens), errors="coerce").to_numpy(dtype=float)
    return out


def read_dot_bracket(path: str | os.PathLike[str]) -> dict[str, tuple[str, str]]:
    """Read a multi-record dot-bracket file into ``{name: (sequence, structure)}``."""
    out: dict[str, tuple[str, str]] = {}
    for name, lines in _read_fasta_like(path).items():
        if len(lines) < 2:
            raise ParseError(
                f"Record {name!r} in {path} has {len(lines)} payload line(s); "
                "a dot-bracket record needs a sequence line and a structure line."
            )
        sequence, structure = lines[0], lines[1]
        if len(sequence) != len(structure):
            raise ParseError(
                f"Record {name!r} in {path}: sequence is {len(sequence)} nt but "
                f"structure is {len(structure)} characters."
            )
        out[name] = (sequence, structure)
    return out


def read_shape_dot_pair(
    shape_path: str | os.PathLike[str],
    dot_path: str | os.PathLike[str],
    names: list[str] | None = None,
) -> pd.DataFrame:
    """Join a ``.shape`` file and a dot-bracket file into the standard table.

    The ``.shape`` file supplies reactivity; the dot-bracket file supplies the
    sequence (which ``.shape`` lacks) and the reference structure. Records are
    matched by name, and a length disagreement is an error rather than a
    silent truncation.

    The returned table carries the standard columns plus ``structure``, the
    raw dot-bracket character for each position. Use
    :func:`probemap.labels.paired_labels_from_table` to turn that into
    Task A labels.
    """
    shapes = read_shape_file(shape_path)
    structures = read_dot_bracket(dot_path)

    wanted = names if names is not None else sorted(shapes)
    unknown = [n for n in wanted if n not in shapes]
    if unknown:
        raise ParseError(
            f"{shape_path} has no record(s) named {unknown}. "
            f"Available: {sorted(shapes)[:6]}..."
        )

    frames = []
    for name in wanted:
        reactivity = shapes[name]
        if name not in structures:
            raise ParseError(
                f"Record {name!r} is in {shape_path} but not in {dot_path}, so it has "
                "reactivity but no reference structure."
            )
        sequence, structure = structures[name]
        if len(sequence) != len(reactivity):
            raise ParseError(
                f"Record {name!r}: {len(reactivity)} reactivity values but "
                f"{len(sequence)} nucleotides of sequence."
            )
        frames.append(
            pd.DataFrame(
                {
                    "rna_id": name,
                    "position": np.arange(1, len(reactivity) + 1, dtype=int),
                    "nucleotide": [normalize_base(b) for b in sequence],
                    "reactivity": reactivity,
                    "std_err": np.nan,
                    "structure": list(structure),
                }
            )
        )
    return _finalize(pd.concat(frames, ignore_index=True), source=shape_path)


# --------------------------------------------------------------------------
# Connectivity table (.ct) -- reference secondary structure
# --------------------------------------------------------------------------

def read_ct(path: str | os.PathLike[str], rna_id: str | None = None) -> pd.DataFrame:
    """Read a ``.ct`` connectivity table.

    A ``.ct`` file opens with ``<length>  <title>`` and then one row per
    nucleotide: ``index base prev next pair natural_index``. Column 5
    (``pair``) is the 1-based index of the pairing partner, or ``0`` when the
    nucleotide is unpaired.

    Returns
    -------
    pandas.DataFrame
        Columns ``rna_id``, ``position``, ``nucleotide``, ``pair`` and the
        boolean ``is_paired``.
    """
    path = Path(path)
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        header = handle.readline().split()
        if not header:
            raise ParseError(f"{path} is empty.")
        try:
            declared_length = int(header[0])
        except ValueError:
            raise ParseError(
                f"{path} does not open with a nucleotide count "
                f"(got {' '.join(header[:4])!r})."
            ) from None
        for line_no, raw in enumerate(handle, start=2):
            fields = raw.split()
            if not fields:
                continue
            if len(fields) < 5:
                raise ParseError(
                    f"{path} line {line_no}: expected at least 5 columns "
                    f"(index base prev next pair), got {len(fields)}."
                )
            rows.append((int(fields[0]), fields[1], int(fields[4])))

    if declared_length != len(rows):
        raise ParseError(
            f"{path} declares {declared_length} nucleotides but contains "
            f"{len(rows)} rows."
        )

    frame = pd.DataFrame(rows, columns=["position", "nucleotide", "pair"])
    frame.insert(0, "rna_id", rna_id or _default_rna_id(path))
    frame["nucleotide"] = frame["nucleotide"].map(normalize_base)
    frame["is_paired"] = frame["pair"] != 0
    return frame


# --------------------------------------------------------------------------
# Generic CSV/TSV  (SPEC 5.1 item 4)
# --------------------------------------------------------------------------

def read_generic_table(
    path: str | os.PathLike[str],
    sep: str | None = None,
) -> pd.DataFrame:
    """Read a generic CSV/TSV that already uses probemap's minimal schema.

    Required columns: ``rna_id``, ``position``, ``nucleotide``, ``reactivity``.
    Optional and preserved when present: ``std_err``, ``mutation_rate``,
    ``structure``, ``reagent``, and any other extra column.

    ``sep=None`` lets pandas sniff the delimiter.
    """
    path = Path(path)
    try:
        frame = pd.read_csv(path, sep=sep, engine="python" if sep is None else "c")
    except Exception as exc:  # pragma: no cover
        raise ParseError(f"Could not read {path} as a delimited table: {exc}") from exc

    missing = [c for c in GENERIC_REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ParseError(
            f"{path} is missing required column(s) {missing}. The generic schema "
            f"needs {GENERIC_REQUIRED_COLUMNS}. Found: {list(frame.columns)}"
        )

    frame = frame.copy()
    frame["position"] = frame["position"].astype(int)
    frame["nucleotide"] = frame["nucleotide"].map(normalize_base)
    frame["reactivity"] = pd.to_numeric(frame["reactivity"], errors="coerce")
    if "std_err" not in frame.columns:
        frame["std_err"] = np.nan
    else:
        frame["std_err"] = pd.to_numeric(frame["std_err"], errors="coerce")
    return _finalize(frame, source=path)


# --------------------------------------------------------------------------

def _finalize(frame: pd.DataFrame, source: str | os.PathLike[str]) -> pd.DataFrame:
    """Order the standard columns first, sort, and validate basic invariants."""
    extras = [c for c in frame.columns if c not in STANDARD_COLUMNS]
    frame = frame[STANDARD_COLUMNS + extras]
    frame = frame.sort_values(["rna_id", "position"], kind="stable").reset_index(drop=True)

    duplicated = frame.duplicated(subset=["rna_id", "position"])
    if duplicated.any():
        example = frame.loc[duplicated, ["rna_id", "position"]].iloc[0].to_dict()
        raise ParseError(
            f"{source} contains duplicate (rna_id, position) rows, first at {example}."
        )
    frame.attrs["source"] = str(source)
    return frame
