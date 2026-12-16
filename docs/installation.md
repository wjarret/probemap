# Installation

`probemap` requires **Python 3.10 or newer** and depends on `numpy`, `pandas`
and `scikit-learn`. It is pure Python, so it installs the same way on Windows,
macOS and Linux.

## Install from a local clone (recommended today)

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

!!! danger "This does not work yet — and it fails silently"
    As of this writing, `https://github.com/wjarret/probemap.git` is reachable,
    but the only commit pushed to `main` contains just the project scaffold
    (`README.md`, `SPEC.md`, `LICENSE`, `pyproject.toml`, `.gitignore`). The
    `src/` directory holding the actual `probemap` package has **never been
    committed or pushed** — it is still untracked in the working tree.

    pip therefore clones a repository with no Python package in it, builds an
    essentially empty wheel, and reports success:

    ```console
    $ pip install git+https://github.com/wjarret/probemap.git
    Successfully built probemap
    Successfully installed probemap-0.0.1

    $ python -c "import probemap"
    ModuleNotFoundError: No module named 'probemap'
    ```

    This was verified by running that exact command against the live URL in a
    clean virtualenv: pip built a **1,932-byte** wheel containing only metadata.
    `site-packages/` received `probemap-0.0.1.dist-info` and nothing else — no
    `probemap/` package, and no `probemap-featurize` script.

    **Until `src/` is committed and pushed, use the local-clone install above.**

### What will fix it

```bash
git add src pyproject.toml
git commit -m "Add probemap package source"
git push
```

Once `src/` is tracked, the git-based install works. This was verified too: a
clone of the current working tree with `src/` committed, installed with
`pip install 'git+file:///path/to/probemap'`, produced a **40,170-byte** wheel
with the **same SHA-256** as `pip install .` from the same tree — and in that
environment `import probemap`, `from probemap import qc` and the
`probemap-featurize` console script all work. The GitHub URL differs from that
test only in transport.

## Verify your install

```bash
python -c "import probemap; print(probemap.__version__)"
probemap-featurize --help
```

Expected output:

```console
$ python -c "import probemap; print(probemap.__version__)"
0.0.1

$ probemap-featurize --help
usage: probemap-featurize [-h] [--profile PROFILE] [--shape SHAPE] [--dot DOT]
                          ...
```

If `import probemap` fails but pip said it succeeded, you almost certainly hit
the empty-wheel problem described above.

## The console script

Installing the package creates a `probemap-featurize` command on your `PATH`.
It is exactly equivalent to `python -m probemap.cli`:

```bash
probemap-featurize --out features.csv --table mydata.csv
python -m probemap.cli --out features.csv --table mydata.csv   # identical
```

The `python -m` form works from a source checkout too (with `src/` on
`PYTHONPATH`), which is handy before you have installed anything.

## Optional dependency groups

| Extra | Install | Contents |
| --- | --- | --- |
| `dev` | `pip install -e ".[dev]"` | `pytest`, `ruff` |
| `docs` | `pip install -e ".[docs]"` | `mkdocs`, `mkdocs-material`, `mkdocstrings[python]` |

!!! note "`autogluon` extra"
    SPEC 6.1 describes an optional `autogluon` extra for the heavier HPC
    training backend. No training backends exist yet, so that extra is **not**
    declared in `pyproject.toml`.

## Building the documentation

```bash
pip install -e ".[docs]"
mkdocs serve          # live preview at http://127.0.0.1:8000
mkdocs build --strict # one-shot build into site/
```

The API reference reads the package source directly from `src/` (configured via
mkdocstrings' `paths` option), so you do not need `probemap` installed to build
the docs.
