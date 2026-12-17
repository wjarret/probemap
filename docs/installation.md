# Installation

`probemap` requires **Python 3.10 or newer** and depends on `numpy`, `pandas`
and `scikit-learn`. It is pure Python, so it installs the same way on Windows,
macOS and Linux.

!!! note "`python3` vs `python`"
    Commands on this page use `python3`, which macOS and most Linux
    distributions provide while a bare `python` frequently does not exist.
    On **Windows**, and inside an **activated virtualenv** on any platform,
    use `python` instead.

## Install from a local clone

```bash
git clone https://github.com/wjarret/probemap.git
cd probemap
pip install .
```

Or, if you already have the repository:

```bash
pip install /path/to/probemap
```

For development, an editable install picks up your edits without reinstalling:

```bash
pip install -e ".[dev]"
```

## Install from GitHub

The project's intended one-line install is:

```bash
pip install git+https://github.com/wjarret/probemap.git
```

!!! success "Verified working"
    This was checked against the live URL in a clean virtualenv, from a
    directory containing no `probemap` source:

    ```console
    $ pip install git+https://github.com/wjarret/probemap.git
    Created wheel for probemap: probemap-0.0.1-py3-none-any.whl size=96591
    Successfully installed probemap-0.0.1 ...

    $ python3 -c "import probemap; print(probemap.__version__)"
    0.0.1
    ```

    The exact wheel size tracks the source tree and grows with it; what
    matters is that it is tens of kilobytes rather than the ~2 KB of a
    metadata-only wheel, which is the signature of the empty-package
    failure described below.

    `import probemap`, all 47 public names, the four feature modules and the
    `probemap-featurize` console script all work from that install, and the
    full `featurize()` → `train()` → `evaluate()` path runs on the example
    data.

    This has not always been true. Until the `src/` directory was committed,
    pip cloned a repository with no Python package in it, built a 1,932-byte
    metadata-only wheel and **reported success**, after which `import probemap`
    raised `ModuleNotFoundError`. If you are reading an older copy of this page
    that says the GitHub install is broken, it describes that state; the fix
    was to commit and push `src/`, and it landed in `7617e15`.

To install a specific branch, tag or commit, append `@<ref>`:

```bash
pip install git+https://github.com/wjarret/probemap.git@main
```

## Install with conda, mamba or micromamba

`environment.yml` at the repository root builds the *environment*; `pip` then
puts `probemap` into it. Two steps, because `probemap` is published on neither
conda-forge nor PyPI:

```bash
git clone https://github.com/wjarret/probemap.git
cd probemap
micromamba create -y -f environment.yml
micromamba run -n probemap pip install -e .
```

Swap `micromamba` for `mamba` or `conda` throughout; the file is the same.

Prefer `pip install -e .` from a clone over `pip install git+...` here. The
wheel ships only `src/probemap`, so installing straight from git gives you the
library without `data/example/` or `examples/` -- which is what you need if you
intend to run the examples or `examples/probemap_slurm.sbatch`.

!!! warning "`exec: pip: not found`"
    A conda environment does not get `pip` unless something asks for it.
    `environment.yml` does; an environment you built by hand with, say,
    `micromamba create -n probemap python=3.12` does not, and the install step
    above then fails with `exec: pip: not found`. Fix it in place:

    ```bash
    micromamba install -y -n probemap -c conda-forge pip
    ```

    `micromamba list -n probemap` shows what an environment actually contains.

## Verify your install

```bash
python3 -c "import probemap; print(probemap.__version__)"
probemap-featurize --help
```

Expected output:

```console
$ python3 -c "import probemap; print(probemap.__version__)"
0.0.1

$ probemap-featurize --help
usage: probemap-featurize [-h] [--profile PROFILE] [--shape SHAPE] [--dot DOT]
                          ...
```

If `import probemap` fails but pip said it succeeded, check that the wheel pip
built was not metadata-only — a healthy wheel for this package is around 90 kB,
not around 2 kB.

## The console script

Installing the package creates a `probemap-featurize` command on your `PATH`.
It is exactly equivalent to `python3 -m probemap.cli`:

```bash
probemap-featurize --out features.csv --table mydata.csv
python3 -m probemap.cli --out features.csv --table mydata.csv   # identical
```

The `python3 -m` form works from a source checkout too (with `src/` on
`PYTHONPATH`), which is handy before you have installed anything.

## Optional dependency groups

| Extra | Install | Contents |
| --- | --- | --- |
| `dev` | `pip install -e ".[dev]"` | `pytest`, `ruff` |
| `docs` | `pip install -e ".[docs]"` | `mkdocs`, `mkdocs-material`, `mkdocstrings[python]` |
| `autogluon` | `pip install ".[autogluon]"` | `autogluon.tabular` |
| `plots` | `pip install -e ".[plots]"` | `matplotlib`, for `examples/make_figures.py` |

!!! note "`autogluon` extra"
    SPEC 6.1's optional AutoGluon training backend. It is a large install
    (it pulls in torch), so it stays an extra; `backend="sklearn"` needs
    nothing beyond the base dependencies.

## Building the documentation

```bash
pip install -e ".[docs]"
mkdocs serve          # live preview at http://127.0.0.1:8000
mkdocs build --strict # one-shot build into site/
```

The API reference reads the package source directly from `src/` (configured via
mkdocstrings' `paths` option), so you do not need `probemap` installed to build
the docs.
