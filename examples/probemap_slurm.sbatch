#!/bin/bash
# =====================================================================
# probemap on SLURM — SPEC §8 example batch script
#
# Runs a Task A feature-module sweep as a cluster job: featurize, train,
# evaluate under cross-validation grouped by RNA, and write a comparison
# table. These are the same train()/evaluate() calls as
# examples/getting_started.py, with the parallelism knobs wired to the
# cores SLURM actually gave the job.
#
# Written for U-M Great Lakes (Slurm). The environment comes from
# micromamba, built once on a login node out of environment.yml at the
# repo root. A few things MUST be changed before this will run; each is
# marked CHANGE ME below.
#
# Submit:      sbatch examples/probemap_slurm.sbatch
# Watch:       squeue -u $USER          (or: squeue --me)
# Cancel:      scancel <jobid>
# Efficiency:  seff <jobid>             (run this after it finishes)
# =====================================================================
#SBATCH --job-name=probemap-taskA
#SBATCH --mail-user=CHANGE_ME@umich.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --account=CHANGE_ME
#SBATCH --partition=standard

# One node, one process, many threads. probemap parallelizes with THREADS,
# not MPI, so ask for cpus-per-task — not ntasks. Asking for 10 tasks here
# would get you 10 copies of the same job fighting over the same output.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Pick a MULTIPLE OF --n-splits (5 below), i.e. 5, 10, 15, 20. The budget
# arithmetic rounds down, so asking for 8 uses only 5 and `seff` will
# report ~60% CPU efficiency through no fault of the job.
#SBATCH --cpus-per-task=10
#SBATCH --mem=16g
#SBATCH --time=00:30:00

# %j is the job id. NOTE: Slurm does NOT create this directory. If logs/
# does not exist the job fails immediately with no output to tell you why,
# which is the single most common way this script "silently does nothing".
# The mkdir below cannot help -- Slurm opens these files before the script
# runs. Create it once, before your first submit:  mkdir -p logs
#SBATCH --output=logs/probemap-%j.out
#SBATCH --error=logs/probemap-%j.err

set -euo pipefail

# ---------------------------------------------------------------------
# 1. Environment
# ---------------------------------------------------------------------
# Built ONCE on a login node, NOT in this job: building it here would
# re-solve and re-download the whole stack on every submission and hammer
# the shared filesystem. From the repo root, one time only:
#
#     micromamba create -y -f environment.yml
#     micromamba run -n probemap pip install -e .
#
# CHANGE ME if your environments live somewhere else. Set here rather than
# inherited from ~/.bashrc, which sbatch does not source dependably.
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/.micromamba}"

# CHANGE ME if micromamba is not on PATH in a NON-interactive shell -- for
# a static binary unpacked into ~/bin, uncomment this. Try `module avail
# mamba` first, in case your site ships one.
# export PATH="$HOME/bin:$PATH"

ENV_NAME=probemap

# Note what is deliberately absent: `micromamba activate`. Activation needs
# the shell hook (`eval "$(micromamba shell hook --shell bash)"`), which a
# batch job often does not have, and under the `set -e` above that failure
# kills the job with one cryptic line. Nothing below needs activation.
if ! command -v micromamba >/dev/null 2>&1; then
    echo "ERROR: micromamba is not on PATH inside this job." >&2
    echo "       It is probably set up in ~/.bashrc for interactive" >&2
    echo "       shells only. Uncomment the PATH line above." >&2
    exit 1
fi

# One check, both failure modes: environment missing, or environment there
# but probemap never installed into it (the `pip: not found` trap -- a
# conda env has no pip unless the environment.yml asks for it).
if ! micromamba run -n "$ENV_NAME" python -c "import probemap" 2>/dev/null; then
    echo "ERROR: env '$ENV_NAME' is missing, or probemap is not installed" >&2
    echo "       into it. On a LOGIN node, from the repo root:" >&2
    echo "         micromamba create -y -f environment.yml" >&2
    echo "         micromamba run -n $ENV_NAME pip install -e ." >&2
    exit 1
fi

# Resolve the interpreter once and call it by absolute path below, rather
# than running `micromamba run ... python` for the real work. `micromamba
# run` wraps its command in a generated shell script, and betting that a
# heredoc survives that wrapper is a bet with no upside: a prefix python
# finds its own site-packages without activation. (Packages that need
# activation-time variables -- GDAL, PROJ -- would object; numpy, pandas
# and scikit-learn do not.)
PY="$(micromamba run -n "$ENV_NAME" python -c 'import sys; print(sys.executable)')"
if [[ ! -x "$PY" ]]; then
    echo "ERROR: could not resolve the env interpreter. Got: '${PY}'" >&2
    echo "       (micromamba may have printed something onto stdout.)" >&2
    exit 1
fi

# ---------------------------------------------------------------------
# 2. Resource budget
# ---------------------------------------------------------------------
# probemap has two parallelism knobs and THEY MULTIPLY:
#
#   evaluate(n_jobs=E)  runs E cross-validation folds at once (thread pool)
#   train(n_jobs=F)     bounds threads INSIDE one model fit (OpenMP/joblib)
#
# so the job can ask for E x F cores. Left unbounded, every fold's fit
# tries to use the whole node at once; on a shared cluster that is both
# slower than the serial version and antisocial. Budget E x F <= cores.
CORES="${SLURM_CPUS_PER_TASK:-1}"

# Fallback: OMP_NUM_THREADS is what bounds native thread pools when
# threadpoolctl is not importable (see probemap.train). Setting it to the
# per-fit budget keeps the arithmetic honest either way.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# ---------------------------------------------------------------------
# 3. Where results go
# ---------------------------------------------------------------------
# Scratch, not home: home is small, backed up, and not built for job I/O.
# CHANGE ME to your scratch path if it differs.
OUTDIR="${SLURM_SUBMIT_DIR}/results/job-${SLURM_JOB_ID:-local}"
mkdir -p "$OUTDIR"

echo "=============================================================="
echo "job id      : ${SLURM_JOB_ID:-<none>}"
echo "node        : $(hostname)"
echo "cores       : ${CORES}"
echo "started     : $(date)"
echo "env         : ${ENV_NAME}"
echo "python      : ${PY}"
echo "outdir      : ${OUTDIR}"
echo "=============================================================="

cd "${SLURM_SUBMIT_DIR}"

# ---------------------------------------------------------------------
# 4. The actual work
# ---------------------------------------------------------------------
"$PY" - "$CORES" "$OUTDIR" <<'PYCODE'
import os
import sys
from pathlib import Path

import probemap
from sklearn.model_selection import GroupKFold

cores = int(sys.argv[1])
outdir = Path(sys.argv[2])

N_SPLITS = 5

# Split the core budget so that folds x threads-per-fit <= cores.
eval_jobs = min(N_SPLITS, cores)
fit_jobs = max(1, cores // eval_jobs)
used = eval_jobs * fit_jobs
print(f"[budget] {cores} core(s) -> evaluate(n_jobs={eval_jobs}) "
      f"x train(n_jobs={fit_jobs}) = {used}", flush=True)
if used < cores:
    print(f"[budget] NOTE: {cores - used} core(s) idle. The split rounds "
          f"down; request a multiple of {N_SPLITS} to use them.", flush=True)

data = Path("data/example/weeks_set")
profiles = probemap.read_shape_dot_pair(
    data / "weeks_set.shape", data / "weeks_set.dot",
)
labels = probemap.paired_labels_from_table(profiles)
print(f"[data] {len(profiles):,} nucleotides, "
      f"{profiles['rna_id'].nunique()} RNAs, "
      f"prevalence {labels.mean():.4f}", flush=True)

# Unshuffled, so the numbers do not move with the scikit-learn version.
cv = GroupKFold(n_splits=N_SPLITS)

SWEEP = {
    "reactivity": ["reactivity"],
    "seqcontext": ["seqcontext"],
    "mixed": ["reactivity", "seqcontext"],
}

reports = {}
for name, modules in SWEEP.items():
    features = probemap.featurize(
        profiles, task="paired", modules=modules, labels=labels,
    )
    model = probemap.train(
        features, backend="sklearn", fit=False, n_jobs=fit_jobs,
    )
    reports[name] = probemap.evaluate(
        model, features, cv=cv, n_jobs=eval_jobs,
    )
    print(f"[done] {name:12s} AUROC {reports[name].mean('auroc'):.4f}"
          f"  {reports[name].model_description}", flush=True)

# Same split, so the baseline is comparable row-for-row (SPEC §9.3).
features = probemap.featurize(
    profiles, task="paired", modules=["reactivity", "seqcontext"], labels=labels,
)
reports["baseline"] = probemap.evaluate(
    probemap.ReactivityThresholdBaseline(), features, cv=cv, n_jobs=eval_jobs,
)
print(f"[done] {'baseline':12s} AUROC {reports['baseline'].mean('auroc'):.4f}"
      f"  {reports['baseline'].model_description}", flush=True)

table = probemap.compare(reports)
csv_path = outdir / "comparison.csv"
table.to_csv(csv_path, index=False)

print()
print(table.to_string(index=False))
print()
print(f"[written] {csv_path}")

# Provenance. The AUROCs above are close to worthless six months from now
# without the model that produced them, the split they were scored on, and
# whether the leakage guard actually fired -- and a job log is exactly where
# you will be looking. format() carries all three, plus the per-fold table.
reports_path = outdir / "evaluation_reports.txt"
with open(reports_path, "w") as fh:
    for name, rep in reports.items():
        block = rep.format()
        print()
        print(f"----- {name} " + "-" * max(0, 60 - len(name)))
        print(block, flush=True)
        fh.write(f"----- {name} -----\n{block}\n\n")
print(f"[written] {reports_path}")

margin = reports["mixed"].mean("auroc") - reports["baseline"].mean("auroc")
print()
print(f"[result] mixed - baseline = {margin:+.4f} AUROC")
PYCODE

echo "=============================================================="
echo "finished    : $(date)"
echo "=============================================================="

# =====================================================================
# Running the same calls interactively (SPEC §8)
# =====================================================================
# For exploration, take an interactive allocation instead of batching:
#
#     salloc --account=CHANGE_ME --partition=standard \
#            --nodes=1 --ntasks-per-node=1 --cpus-per-task=10 \
#            --mem=16g --time=01:00:00
#
# then, on the allocated node:
#
#     eval "$(micromamba shell hook --shell bash)"
#     micromamba activate probemap
#     python3 examples/getting_started.py
#
# Activation is the right call HERE: the hook works fine in a shell you are
# sitting in. It is only the batch job above that cannot rely on it.
#
# For Jupyter, start it on the compute node bound to localhost:
#
#     jupyter lab --no-browser --ip=127.0.0.1 --port=8888
#
# and from YOUR laptop, tunnel to it (gl-login is the login host):
#
#     ssh -N -L 8888:<compute-node>:8888 <uniqname>@greatlakes.arc-ts.umich.edu
#
# then open the token URL Jupyter printed. The evaluate() thread pool is
# the reason this works in a notebook at all: a process pool would need a
# __main__ guard and tends to be fragile under Jupyter.
#
# U-M also runs Open OnDemand (greatlakes.arc-ts.umich.edu) which gives
# you a Jupyter session without the tunnel.
# =====================================================================
