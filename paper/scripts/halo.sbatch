#!/usr/bin/env bash
#SBATCH --job-name=ssp21-halo
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=00:50:00
#SBATCH --gres=gpu:1
#SBATCH --output=halo-%A-%a.log
set -euo pipefail
base=/opt/nvidia/hpc_sdk/Linux_x86_64/25.1
export LD_LIBRARY_PATH="$base/math_libs/12.6/targets/x86_64-linux/lib:$base/cuda/12.6/lib64:$HOME/gpu_migration_20261119/native/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec "${HALO_PYTHON:-$HOME/ps_v432_perturb/venv/bin/python}" -u paper/scripts/halo_worker.py \
    "$(( ${HALO_OFFSET:-0} + ${SLURM_ARRAY_TASK_ID:-0} ))" "${1:-halo}" --icu "$PWD/icu_build/icu" \
    --gravity "${GRAVITYCU:-$HOME/code_bench_20261126/grav-gpu/build/multi_gpu_slab}" "${@:2}"
