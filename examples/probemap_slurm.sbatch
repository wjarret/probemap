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
# Written for U-M Great Lakes (Slurm + Lmod). Three things MUST be
# changed before this will run; each is marked CHANGE ME below.
#
# Submit:      sbatch examples/probemap_slurm.sbatch
# Watch:       squeue -u $USER          (or: squeue --me)
# Cancel:      scancel <jobid>
# Efficiency:  seff <jobid>             (run this after it finishes)
# =====================================================================
#SBATCH --job-name=probemap-taskA
#SBATCH --mail-user=CHANGE_ME@umich.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --output=Autogluon_%u_%A_%a.out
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
# CHANGE ME if your site differs. `module avail python` lists what exists;
# on Great Lakes `module load python3.10-anaconda` is a common choice.
module purge
module load python3.10-anaconda/2023.03

# A virtualenv built once on a login node, NOT in this job. Creating it
# here would reinstall the world on every submission and hammer the shared
# filesystem. Build it once with:
#
#     module load python3.10-anaconda/2023.03
#     python -m venv ~/envs/probemap
#     source ~/envs/probemap/bin/activate
#     pip install git+https://github.com/wjarret/probemap.git
#
source ~/envs/probemap/bin/activate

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
echo "python      : $(which python)"
echo "outdir      : ${OUTDIR}"
echo "=============================================================="

cd "${SLURM_SUBMIT_DIR}"

# ---------------------------------------------------------------------
# 4. The actual work
# ---------------------------------------------------------------------
python - "$CORES" "$OUTDIR" <<'PYCODE'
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
    print(f"[done] {name:12s} AUROC {reports[name].mean('auroc'):.4f}", flush=True)

# Same split, so the baseline is comparable row-for-row (SPEC §9.3).
features = probemap.featurize(
    profiles, task="paired", modules=["reactivity", "seqcontext"], labels=labels,
)
reports["baseline"] = probemap.evaluate(
    probemap.ReactivityThresholdBaseline(), features, cv=cv, n_jobs=eval_jobs,
)
print(f"[done] {'baseline':12s} AUROC {reports['baseline'].mean('auroc'):.4f}",
      flush=True)

table = probemap.compare(reports)
csv_path = outdir / "comparison.csv"
table.to_csv(csv_path, index=False)

print()
print(table.to_string(index=False))
print()
print(f"[written] {csv_path}")

margin = reports["mixed"].mean("auroc") - reports["baseline"].mean("auroc")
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
#     module load python3.10-anaconda/2023.03
#     source ~/envs/probemap/bin/activate
#     python examples/getting_started.py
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
