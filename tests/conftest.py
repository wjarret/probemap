"""Shared pytest configuration and fixtures for the probemap test suite.

``pyproject.toml`` already supplies ``[tool.pytest.ini_options] testpaths``;
everything else the suite needs lives here so that file does not have to
change.

Two things this file is responsible for:

1. **Import resolution.** The package is not necessarily pip-installed. If
   ``import probemap`` fails, ``<repo>/src`` is prepended to ``sys.path``. An
   installed copy therefore wins when one exists (which is what CI tests after
   ``pip install .``), and the working tree is used otherwise, so
   ``python -m pytest`` works straight from a clone.
2. **Path resolution.** Every data path is derived from ``__file__``, never
   from the current working directory, and is built with ``pathlib`` so the
   suite runs unchanged on Windows, macOS and Linux (SPEC 10).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"

#: Real upstream example output, committed under ``data/example/``.
EXAMPLE_DIR = REPO_ROOT / "data" / "example"
RNASEP_DIR = EXAMPLE_DIR / "rnasep"
WEEKS_DIR = EXAMPLE_DIR / "weeks_set"

RNASEP_PROFILE = RNASEP_DIR / "example1_rnasep_profile.txt"
RNASEP_CORRS = RNASEP_DIR / "example1-rnasep.corrs"
RNASEP_CT = RNASEP_DIR / "RNaseP.ct"
WEEKS_SHAPE = WEEKS_DIR / "weeks_set.shape"
WEEKS_DOT = WEEKS_DIR / "weeks_set.dot"

#: Static simulated fixtures (SPEC 7.3), written once by
#: ``tests/data/generate_fixtures.py`` and committed. Never regenerated here.
FIXTURE_DIR = TESTS_DIR / "data"
MALFORMED_DIR = FIXTURE_DIR / "malformed"

SIM_PROFILES_CSV = FIXTURE_DIR / "sim_profiles.csv"
SIM_PROFILE_TXT = FIXTURE_DIR / "sim_profile.txt"
SIM_CT = FIXTURE_DIR / "sim.ct"
SIM_CORRS = FIXTURE_DIR / "sim.corrs"
SIM_SHAPE = FIXTURE_DIR / "sim.shape"
SIM_DOT = FIXTURE_DIR / "sim.dot"
SIM_BATCH = FIXTURE_DIR / "sim_batch.csv"
SIM_BATCH_NULL = FIXTURE_DIR / "sim_batch_null.csv"
MANIFEST = FIXTURE_DIR / "manifest.json"

# Make `import helpers` work no matter which import mode pytest chooses.
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

try:  # pragma: no cover - exercised implicitly by every test
    import probemap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(SRC_DIR))


# ---------------------------------------------------------------------------
# Path fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def src_dir() -> Path:
    return SRC_DIR


@pytest.fixture(scope="session")
def fixture_dir() -> Path:
    return FIXTURE_DIR


@pytest.fixture(scope="session")
def malformed_dir() -> Path:
    return MALFORMED_DIR


@pytest.fixture(scope="session")
def manifest() -> dict:
    import json

    return json.loads(MANIFEST.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Parsed real data, loaded once per session
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def rnasep_profile() -> pd.DataFrame:
    """RNase P ShapeMapper2 profile through ``probemap.io``."""
    from probemap import io

    return io.read_shapemapper_profile(RNASEP_PROFILE, rna_id="rnasep")


@pytest.fixture(scope="session")
def rnasep_raw() -> pd.DataFrame:
    """The same file read straight with pandas, for value comparisons."""
    return pd.read_csv(RNASEP_PROFILE, sep="\t")


@pytest.fixture(scope="session")
def rnasep_rings() -> pd.DataFrame:
    from probemap import io

    return io.read_ringmapper_corrs(RNASEP_CORRS, rna_id="rnasep")


@pytest.fixture(scope="session")
def rnasep_ct() -> pd.DataFrame:
    from probemap import io

    return io.read_ct(RNASEP_CT)


@pytest.fixture(scope="session")
def weeks_table() -> pd.DataFrame:
    """The 22-RNA patteRNA set as a standard table with a ``structure`` column."""
    from probemap import io

    return io.read_shape_dot_pair(WEEKS_SHAPE, WEEKS_DOT)


# ---------------------------------------------------------------------------
# Parsed simulated fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def sim_table() -> pd.DataFrame:
    """All six simulated RNAs in the generic schema, with ground truth."""
    from probemap import io

    return io.read_generic_table(SIM_PROFILES_CSV)


@pytest.fixture(scope="session")
def sim_profile() -> pd.DataFrame:
    """``sim_D`` through the ShapeMapper2 reader."""
    from probemap import io

    return io.read_shapemapper_profile(SIM_PROFILE_TXT, rna_id="sim_D")


@pytest.fixture(scope="session")
def sim_rings() -> pd.DataFrame:
    from probemap import io

    return io.read_ringmapper_corrs(SIM_CORRS, rna_id="sim_D")


@pytest.fixture
def sim_batch() -> pd.DataFrame:
    """QC table with a planted batch effect. Function-scoped: tests mutate it."""
    return pd.read_csv(SIM_BATCH)


@pytest.fixture
def sim_batch_null() -> pd.DataFrame:
    """QC table drawn from one distribution for every reagent."""
    return pd.read_csv(SIM_BATCH_NULL)
