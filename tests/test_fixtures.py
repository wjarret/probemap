"""The simulated fixtures themselves (SPEC 7.3).

SPEC 7.3 asks for static, committed, deterministic simulated data with known
ground-truth pairing. These tests check the three things that can go wrong
with such a fixture set:

* the committed bytes have drifted from what the generator produces;
* the generator is not actually deterministic, so a regeneration would churn;
* the "ground truth" does not in fact carry the signal it claims to, which
  would make every test built on it quietly meaningless.
"""

from __future__ import annotations

import hashlib
import json
import runpy
import subprocess
import sys

import helpers
import pytest

from conftest import FIXTURE_DIR, MANIFEST

EXPECTED_FILES = [
    "generate_fixtures.py",
    "manifest.json",
    "sim.corrs",
    "sim.ct",
    "sim.dot",
    "sim.shape",
    "sim_batch.csv",
    "sim_batch_null.csv",
    "sim_profile.txt",
    "sim_profiles.csv",
]


def test_every_expected_fixture_is_committed():
    missing = [name for name in EXPECTED_FILES if not (FIXTURE_DIR / name).is_file()]
    assert missing == [], f"fixtures missing from tests/data: {missing}"


def test_manifest_hashes_match_the_committed_bytes(manifest):
    """Every file's SHA-256 still matches what the generator recorded.

    This is what makes the fixtures *static*: if someone edits one by hand, or
    regenerates with a changed seed, this goes red instead of silently moving
    every expected value in the suite.
    """
    assert manifest["sha256"], "manifest records no files"
    drifted = {}
    for relative, expected in manifest["sha256"].items():
        path = FIXTURE_DIR / relative
        assert path.is_file(), f"manifest lists {relative}, which is not committed"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            drifted[relative] = (expected, actual)
    assert drifted == {}, f"fixture bytes changed since generation: {drifted}"


def test_generator_is_deterministic(tmp_path, manifest):
    """Regenerating into a scratch directory reproduces the committed bytes.

    The generator is run as a subprocess into ``tmp_path`` -- the committed
    fixtures are never touched, satisfying SPEC 7.3's "not regenerated at test
    time", while still proving a regeneration would be a no-op.
    """
    script = FIXTURE_DIR / "generate_fixtures.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--out", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

    fresh = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert fresh["seed"] == manifest["seed"]
    assert fresh["sha256"] == manifest["sha256"], (
        "regenerating the fixtures produced different bytes; the generator is "
        "not deterministic on this platform/interpreter"
    )


def test_generator_check_mode_agrees():
    """``generate_fixtures.py --check`` exits 0 against the committed files."""
    completed = subprocess.run(
        [sys.executable, str(FIXTURE_DIR / "generate_fixtures.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_manifest_totals_match_the_data(manifest, sim_table):
    assert len(sim_table) == manifest["total_nucleotides"]
    assert sim_table["rna_id"].nunique() == manifest["n_rnas"]
    assert int(sim_table["paired"].sum()) == manifest["total_paired"]
    assert int(sim_table["reactivity"].notna().sum()) == manifest["total_usable"]


def test_per_rna_truth_matches_the_data(manifest, sim_table):
    for name, truth in manifest["rnas"].items():
        rows = sim_table[sim_table["rna_id"] == name]
        assert len(rows) == truth["length"], name
        assert int(rows["paired"].sum()) == truth["paired"], name
        assert int(rows["reactivity"].notna().sum()) == truth["usable"], name


def test_ground_truth_separates_paired_from_unpaired(sim_table):
    """SPEC 7.3: paired positions must be low-reactivity, unpaired high.

    Asserted as a rank AUC rather than a mean difference, so the fixture is
    checked to be *usable as a label* and not merely shifted.
    """
    usable = sim_table[sim_table["reactivity"].notna()]
    paired = usable.loc[usable["paired"] == 1, "reactivity"]
    unpaired = usable.loc[usable["paired"] == 0, "reactivity"]

    assert paired.mean() < 0.25, "paired reactivity should be low-mean"
    assert unpaired.mean() > 0.70, "unpaired reactivity should be high-mean"
    assert unpaired.mean() > 4 * paired.mean()

    auc = helpers.rank_auc(
        [-value for value in usable["reactivity"]],
        list(usable["paired"].astype(int)),
    )
    assert auc > 0.95, f"ground truth is barely learnable from reactivity (AUC={auc:.3f})"


def test_noise_is_present(sim_table):
    """The profiles are noisy, not two constants wearing a label."""
    usable = sim_table[sim_table["reactivity"].notna()]
    for state in (0, 1):
        values = usable.loc[usable["paired"] == state, "reactivity"]
        assert values.std() > 0.02, f"state {state} has no spread"
        # Written to six decimals, so a handful of collisions is expected;
        # near-total distinctness is what rules out a constant-plus-label fake.
        assert values.nunique() > 0.98 * len(values), "reactivity is too repetitive"
    assert (usable["reactivity"] < 0).any(), (
        "no negative reactivities: real SHAPE profiles have them and the "
        "normalization must tolerate them"
    )


def test_fixtures_straddle_the_boxplot_branch(manifest):
    """Both branches of ``boxplot_norm_factor`` are reachable from the fixtures."""
    branches = {truth["boxplot_branch"] for truth in manifest["rnas"].values()}
    assert branches == {"lt100", "ge100"}


def test_fixtures_cover_every_bracket_flavour(manifest):
    """Round, angle and curly brackets all appear, for the label code."""
    assert {truth["brackets"] for truth in manifest["rnas"].values()} == {
        "()",
        "<>",
        "{}",
    }


def test_missing_values_are_planted(sim_table, manifest):
    """Dropout exists, is a minority, and includes both ends of every RNA."""
    missing = int(sim_table["reactivity"].isna().sum())
    assert missing == manifest["total_nucleotides"] - manifest["total_usable"]
    assert 0 < missing < 0.2 * len(sim_table)
    for name in manifest["rnas"]:
        rows = sim_table[sim_table["rna_id"] == name]
        assert rows["reactivity"].head(3).isna().all(), f"{name} head not masked"
        assert rows["reactivity"].tail(3).isna().all(), f"{name} tail not masked"


def test_structures_are_balanced(sim_table):
    """Every simulated structure is a well-formed, closable bracket string."""
    closing = {")": "(", ">": "<", "}": "{", "]": "["}
    for name, rows in sim_table.groupby("rna_id"):
        stacks: dict[str, list[int]] = {}
        for position, character in enumerate(rows["structure"]):
            if character in "(<{[":
                stacks.setdefault(character, []).append(position)
            elif character in closing:
                stack = stacks.get(closing[character])
                assert stack, f"{name}: unmatched {character!r} at {position}"
                stack.pop()
        assert all(not stack for stack in stacks.values()), f"{name}: unclosed bracket"


def test_paired_column_agrees_with_the_structure_column(sim_table):
    """The shipped ground truth is exactly what the dot-bracket string says."""
    expected = [
        0 if character in helpers.UNPAIRED else 1 for character in sim_table["structure"]
    ]
    assert list(sim_table["paired"].astype(int)) == expected


def test_generator_module_imports_cleanly():
    """The generator is importable, so its helpers can be reviewed and reused."""
    namespace = runpy.run_path(str(FIXTURE_DIR / "generate_fixtures.py"))
    assert namespace["SEED"] == json.loads(
        MANIFEST.read_text(encoding="utf-8")
    )["seed"]
    with pytest.raises(ValueError):
        namespace["pair_table"]("((.")
