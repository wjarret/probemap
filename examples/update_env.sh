#!/bin/bash
# =====================================================================
# Bring the probemap environment up to date. Idempotent: run it after
# every `git pull` and it will do only what is actually needed.
#
#   ./examples/update_env.sh                  update in place
#   ./examples/update_env.sh --recreate       delete the environment, rebuild
#   ./examples/update_env.sh --no-pull        skip `git pull`
#   ./examples/update_env.sh --extras plots   also install an optional extra
#                                             (plots, dev, docs; repeatable)
#
# Run this on a LOGIN node, never inside a job: it downloads packages,
# and a compute node should not be spending its allocation on that.
# =====================================================================
set -euo pipefail

ENV_NAME="${PROBEMAP_ENV:-probemap}"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/.micromamba}"

RECREATE=0
PULL=1
EXTRAS=()
while (( $# )); do
    case "$1" in
        --recreate) RECREATE=1 ;;
        --no-pull)  PULL=0 ;;
        --extras)
            shift
            [[ $# -gt 0 ]] || { echo "--extras needs a name (plots, dev, docs)" >&2; exit 2; }
            EXTRAS+=("$1") ;;
        # Print the header block however long it is. A hardcoded line
        # range goes stale the moment the header grows.
        -h|--help)
            awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"
            exit 0 ;;
        *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
    shift
done

# pyproject.toml's optional-dependency groups. Nothing here is needed to run
# the batch job; `plots` is what examples/make_figures.py wants.
if (( ${#EXTRAS[@]} )); then
    SPEC=".[$(IFS=,; echo "${EXTRAS[*]}")]"
else
    SPEC="."
fi

# Resolve the repo root from this script's own location, so it behaves the
# same whether you run it from the repo root, from examples/, or by an
# absolute path. `pip install -e .` below depends on being in the right tree.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

echo "repo        : $REPO"
echo "environment : $ENV_NAME"
echo "mamba root  : $MAMBA_ROOT_PREFIX"
echo "installing  : $SPEC"
echo

[[ -f environment.yml ]] || {
    echo "ERROR: no environment.yml in $REPO -- is this the probemap repo?" >&2
    exit 1
}

if ! command -v micromamba >/dev/null 2>&1; then
    echo "ERROR: micromamba is not on PATH." >&2
    echo "  Your site may provide it:  module avail mamba" >&2
    echo "  Or install the static binary, no root needed:" >&2
    echo '    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba' >&2
    echo '    export PATH="$PWD/bin:$PATH"' >&2
    exit 1
fi

# ---------------------------------------------------------------------
# 1. Latest code
# ---------------------------------------------------------------------
if (( PULL )); then
    tracked_changes="$(git status --porcelain --untracked-files=no)"
    if [[ -n "$tracked_changes" ]]; then
        echo "NOTE: tracked files are modified, so the pull may refuse:"
        echo "$tracked_changes" | sed 's/^/      /'
        echo "      Keep per-machine settings OUT of the files: pass them to"
        echo "      sbatch instead (--account=..., --mail-user=...), which"
        echo "      overrides the #SBATCH lines and leaves the tree clean."
        echo
    fi
    echo "--> git pull --ff-only"
    git pull --ff-only
    echo
fi
echo "at commit   : $(git log --oneline -1)"
echo

# ---------------------------------------------------------------------
# 2. The environment
# ---------------------------------------------------------------------
# Resolving the name beats looking for a directory: it works whether the
# environment lives under MAMBA_ROOT_PREFIX or was made with -p elsewhere.
env_exists() { micromamba run -n "$ENV_NAME" true >/dev/null 2>&1; }

if (( RECREATE )); then
    if [[ "${CONDA_DEFAULT_ENV:-}" == "$ENV_NAME" ]]; then
        echo "ERROR: '$ENV_NAME' is active in this shell; it cannot delete itself." >&2
        echo "       Run 'micromamba deactivate', then try again." >&2
        exit 1
    fi
    if env_exists; then
        echo "--> removing environment '$ENV_NAME'"
        micromamba env remove -y -n "$ENV_NAME"
    fi
fi

if env_exists; then
    echo "--> updating '$ENV_NAME' from environment.yml"
    micromamba install -y -n "$ENV_NAME" -f environment.yml
else
    echo "--> creating '$ENV_NAME' from environment.yml"
    micromamba create -y -f environment.yml
fi
echo

# ---------------------------------------------------------------------
# 3. probemap itself
# ---------------------------------------------------------------------
# `python -m pip`, never bare `pip`. A conda environment has no pip unless
# something asks for it, and even when the module is present the console
# script may not be -- which is what `exec: pip: not found` actually means.
if ! micromamba run -n "$ENV_NAME" python -m pip --version >/dev/null 2>&1; then
    echo "--> pip is missing from '$ENV_NAME'; adding it"
    micromamba install -y -n "$ENV_NAME" -c conda-forge pip
fi

echo "--> reinstalling probemap (editable): $SPEC"
micromamba run -n "$ENV_NAME" python -m pip uninstall -y probemap >/dev/null 2>&1 || true
micromamba run -n "$ENV_NAME" python -m pip install -e "$SPEC" --quiet
echo

# ---------------------------------------------------------------------
# 4. Prove it works before claiming success
# ---------------------------------------------------------------------
# Same trick the batch script uses: resolve the interpreter once, then call
# it by absolute path, so the heredoc below goes to a real python on real
# stdin rather than through micromamba's generated wrapper script.
PYBIN="$(micromamba run -n "$ENV_NAME" python -c 'import sys; print(sys.executable)')"
[[ -x "$PYBIN" ]] || { echo "ERROR: could not resolve interpreter: '$PYBIN'" >&2; exit 1; }

echo "--> verifying"
"$PYBIN" - <<'PY'
import importlib, sys
import probemap

print(f"    python        {sys.version.split()[0]}")
print(f"    probemap      {probemap.__version__}")
for mod in ("numpy", "pandas", "sklearn"):
    print(f"    {mod:13s} {importlib.import_module(mod).__version__}")

missing = [f for f in ("featurize", "train", "evaluate", "compare",
                       "read_shape_dot_pair", "paired_labels_from_table")
           if not hasattr(probemap, f)]
if missing:
    raise SystemExit(f"    MISSING from the public API: {missing}")
print("    public API    OK")
PY

# The batch script writes stdout/stderr here, relative to wherever you run
# sbatch. Slurm will not create it, and a missing logs/ kills the job before
# it can report why.
mkdir -p logs

echo
echo "=============================================================="
echo "Ready. Submit from this directory ($REPO):"
echo
echo "  sbatch --account=<your account> --mail-user=<uniqname>@umich.edu \\"
echo "         examples/probemap_slurm.sbatch"
echo
echo "Then:  squeue --me        tail -f logs/probemap-<jobid>.out"
echo "=============================================================="
