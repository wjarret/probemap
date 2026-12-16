"""CLI tests, including the report-ordering regression.

``probemap.cli`` is run as a subprocess rather than by calling ``main()``, for
one reason: the regression this module exists for is about *what reaches
stdout and when*, and only a real process boundary makes "nothing was printed"
a trustworthy observation.

Everything here is written to pass on Windows as well as POSIX: no shell, no
hard-coded separators, ``sys.executable`` for the interpreter, and the
write-failure probe uses a condition (``mkdir`` over an existing regular file)
that raises ``FileExistsError`` on every platform.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from conftest import (
    RNASEP_CORRS,
    RNASEP_CT,
    RNASEP_PROFILE,
    SIM_PROFILES_CSV,
    SRC_DIR,
    WEEKS_DOT,
    WEEKS_SHAPE,
)

RNASEP_ARGS = [
    "--profile", str(RNASEP_PROFILE),
    "--rings", str(RNASEP_CORRS),
    "--ct", str(RNASEP_CT),
    "--rna-id", "rnasep",
]


def run_cli(args: list[str]) -> subprocess.CompletedProcess:
    """Run ``python -m probemap.cli`` with ``src`` on ``PYTHONPATH``."""
    environment = dict(os.environ)
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(SRC_DIR) if not existing else str(SRC_DIR) + os.pathsep + existing
    )
    return subprocess.run(
        [sys.executable, "-m", "probemap.cli", *args],
        capture_output=True,
        text=True,
        env=environment,
    )


# ===========================================================================
# REGRESSION: the missing-value report must be printed AFTER the write
# ===========================================================================


@pytest.fixture(scope="module")
def successful_run(tmp_path_factory) -> tuple[subprocess.CompletedProcess, Path]:
    directory = tmp_path_factory.mktemp("cli_ok")
    out = directory / "features.csv"
    return run_cli([*RNASEP_ARGS, "--out", str(out)]), out


def test_report_is_printed_on_a_successful_run(successful_run):
    """Positive control for the test below.

    Without this, "no report when the write fails" could pass simply because
    the report is never printed at all. The two tests use the same arguments
    and differ only in whether ``--out`` is writable.
    """
    completed, out = successful_run
    assert completed.returncode == 0, completed.stderr
    assert out.is_file()
    assert "MISSING-VALUE REPORT" in completed.stdout
    assert "WHAT THIS MAY DISTORT" in completed.stdout


def test_report_is_not_printed_when_the_write_fails(tmp_path):
    """The report follows the write, proven at runtime rather than by reading.

    ``--out`` is pointed at a path whose parent is an ordinary file, so
    ``out.parent.mkdir()`` cannot succeed. If the report were produced before
    the write it would still reach stdout; it must not. This is the same
    probe ``scripts/smoke_check.py`` uses, kept here so the guarantee is
    covered by ``pytest`` too.
    """
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory\n", encoding="utf-8")

    completed = run_cli([*RNASEP_ARGS, "--out", str(blocker / "features.csv"), "--quiet"])

    assert completed.returncode != 0, "the CLI must fail when it cannot write"
    assert not (blocker / "features.csv").exists()
    assert "MISSING-VALUE REPORT" not in completed.stdout
    assert completed.stdout.strip() == "", (
        f"{len(completed.stdout)} byte(s) reached stdout before the write "
        f"completed: {completed.stdout[:200]!r}"
    )


def test_report_file_is_only_written_after_the_csv(tmp_path):
    """``--report`` writes the same text the run prints, and only on success."""
    out = tmp_path / "nested" / "features.csv"
    report = tmp_path / "nested" / "report.txt"
    completed = run_cli([*RNASEP_ARGS, "--out", str(out), "--report", str(report)])
    assert completed.returncode == 0, completed.stderr
    assert out.is_file() and report.is_file()
    assert report.read_text(encoding="utf-8").strip() == completed.stdout.strip()


# ===========================================================================
# Output contents
# ===========================================================================


def test_rnasep_run_writes_the_expected_table(successful_run):
    completed, out = successful_run
    table = pd.read_csv(out)
    assert len(table) == 325
    index_columns = ["rna_id", "position", "nucleotide", "paired"]
    assert list(table.columns)[:4] == index_columns
    assert len([c for c in table.columns if c not in index_columns]) == 33
    assert int(table.isna().sum().sum()) == 0
    assert int(table["paired"].sum()) == 202


def test_progress_goes_to_stderr_not_stdout(successful_run):
    completed, _ = successful_run
    assert "Loaded 325 nucleotides" in completed.stderr
    assert "Loaded" not in completed.stdout


def test_quiet_suppresses_progress_but_not_the_report(tmp_path):
    completed = run_cli(
        [*RNASEP_ARGS, "--out", str(tmp_path / "f.csv"), "--quiet"]
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr.strip() == ""
    assert "MISSING-VALUE REPORT" in completed.stdout


def test_shape_dot_mode(tmp_path):
    out = tmp_path / "weeks.csv"
    completed = run_cli(
        [
            "--shape", str(WEEKS_SHAPE),
            "--dot", str(WEEKS_DOT),
            "--modules", "reactivity", "seqcontext",
            "--out", str(out),
        ]
    )
    assert completed.returncode == 0, completed.stderr
    table = pd.read_csv(out)
    assert len(table) == 11070
    assert table["rna_id"].nunique() == 22
    assert int(table["paired"].sum()) == 6558


def test_table_mode_with_a_structure_column(tmp_path):
    out = tmp_path / "sim.csv"
    completed = run_cli(
        ["--table", str(SIM_PROFILES_CSV), "--modules", "reactivity", "--out", str(out)]
    )
    assert completed.returncode == 0, completed.stderr
    table = pd.read_csv(out)
    assert len(table) == 778
    assert "paired" in table.columns


def test_window_option_changes_the_column_count(tmp_path):
    out = tmp_path / "w1.csv"
    completed = run_cli(
        [
            "--profile", str(RNASEP_PROFILE),
            "--rna-id", "rnasep",
            "--modules", "seqcontext",
            "--window", "1",
            "--out", str(out),
            "--quiet",
        ]
    )
    assert completed.returncode == 0, completed.stderr
    table = pd.read_csv(out)
    assert len([c for c in table.columns if c.startswith("seq_")]) == 12


def test_fill_value_option(tmp_path):
    out = tmp_path / "fv.csv"
    completed = run_cli(
        [
            "--profile", str(RNASEP_PROFILE),
            "--rna-id", "rnasep",
            "--modules", "reactivity",
            "--fill-value", "-1",
            "--out", str(out),
            "--quiet",
        ]
    )
    assert completed.returncode == 0, completed.stderr
    table = pd.read_csv(out)
    assert (table["reactivity_norm"] == -1.0).sum() == 30
    assert "-1.0" in completed.stdout


# ===========================================================================
# Error handling
# ===========================================================================


def test_no_input_mode_exits_two(tmp_path):
    completed = run_cli(["--out", str(tmp_path / "x.csv")])
    assert completed.returncode == 2
    assert "exactly one input mode" in completed.stderr
    assert completed.stdout.strip() == ""


def test_two_input_modes_exit_two(tmp_path):
    completed = run_cli(
        [
            "--profile", str(RNASEP_PROFILE),
            "--table", str(SIM_PROFILES_CSV),
            "--out", str(tmp_path / "x.csv"),
        ]
    )
    assert completed.returncode == 2
    assert "exactly one input mode" in completed.stderr


def test_shape_without_dot_exits_two(tmp_path):
    completed = run_cli(["--shape", str(WEEKS_SHAPE), "--out", str(tmp_path / "x.csv")])
    assert completed.returncode == 2
    assert "must be given together" in completed.stderr


def test_ringcorr_without_rings_exits_two_with_a_clear_message(tmp_path):
    completed = run_cli(
        [
            "--profile", str(RNASEP_PROFILE),
            "--rna-id", "rnasep",
            "--modules", "ringcorr",
            "--out", str(tmp_path / "x.csv"),
        ]
    )
    assert completed.returncode == 2
    assert "error:" in completed.stderr
    assert "--rings" in completed.stderr
    assert completed.stdout.strip() == ""


def test_missing_input_file_exits_two(tmp_path):
    completed = run_cli(
        ["--profile", str(tmp_path / "absent.txt"), "--out", str(tmp_path / "x.csv")]
    )
    assert completed.returncode == 2
    assert "error:" in completed.stderr


def test_unknown_module_exits_two(tmp_path):
    completed = run_cli(
        [
            "--profile", str(RNASEP_PROFILE),
            "--rna-id", "rnasep",
            "--modules", "not_a_module",
            "--out", str(tmp_path / "x.csv"),
        ]
    )
    assert completed.returncode == 2
    assert "Unknown feature module" in completed.stderr


def test_binding_site_task_fails_cleanly_while_diffreact_is_missing(tmp_path):
    """Known gap, pinned: SPEC's Task B default names a module that does not
    exist yet (``AGENT_LOG.md`` open items). Steps aside once it lands."""
    from probemap.features import available_modules

    if "diffreact" in available_modules():
        pytest.skip("diffreact is now registered; Wave 2 owns its tests")

    completed = run_cli(
        [
            "--profile", str(RNASEP_PROFILE),
            "--rna-id", "rnasep",
            "--task", "binding_site",
            "--out", str(tmp_path / "x.csv"),
        ]
    )
    assert completed.returncode == 2
    assert "diffreact" in completed.stderr


def test_help_lists_the_registered_modules():
    completed = run_cli(["--help"])
    assert completed.returncode == 0
    for name in ("reactivity", "seqcontext", "ringcorr"):
        assert name in completed.stdout
    assert "Missing values are filled with 0.0" in completed.stdout
