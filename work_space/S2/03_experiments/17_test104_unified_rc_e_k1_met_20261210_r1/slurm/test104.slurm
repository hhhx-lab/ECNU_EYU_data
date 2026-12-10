#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue

set -eo pipefail
umask 077
module purge
module load apps/envs/miniconda3/25.5.1
module load compiler/cuda/12.1
set -u

ROOT=/public/home/zqchen/projects/ECNU_EYU_data/work_space/S2/results/experimental_unvalidated/s2_test104_unified_rc_e_k1_met_20261210_r1
INFER_PYTHON=/public/home/zqchen/.conda/envs/segmamba/bin/python
STAGE="${1:?job stage required}"

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nnUNet_compile=0
export PYTHONPATH="$ROOT/runtime"
export nnUNet_raw="$ROOT/cohort"
export nnUNet_preprocessed="$ROOT/cohort"
export nnUNet_results="$ROOT"
export nnUNet_extTrainer="$ROOT/runtime/custom_nnunet"
cd "$ROOT"
exec "$INFER_PYTHON" -B "$ROOT/runtime/workflow.py" "$STAGE"
