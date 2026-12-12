#!/bin/bash
#SBATCH --account=cruzalmeida
#SBATCH --qos=cruzalmeida-b
#SBATCH --partition=hpg-default
#SBATCH --time=02:00:00
#SBATCH --mem=4gb
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#
# SLURM array job launcher for outlier diagnostics.
#
# Usage:
#   cd sleep-pain-gait-mediation/
#   sbatch --array=0-7  --job-name=twopart  submit_diagnostics.sh twopart
#   sbatch --array=0-3  --job-name=standard submit_diagnostics.sh standard
#   sbatch --array=0-31 --job-name=serial   submit_diagnostics.sh serial

ANALYSIS=$1
DATA=${2:-../data/dataset.csv}

if [ -z "$ANALYSIS" ]; then
    echo "Usage: sbatch --array=0-N --job-name=NAME submit_diagnostics.sh <twopart|standard|serial> [data_path]"
    exit 1
fi

SCRIPT_DIR="${SLURM_SUBMIT_DIR}"

mkdir -p "${SCRIPT_DIR}/logs"
exec > "${SCRIPT_DIR}/logs/diag_${SLURM_JOB_NAME}_${SLURM_ARRAY_TASK_ID}.out" 2>&1

PYTHON=${PYTHON:-/apps/nilearn/0.9.0/bin/python3}   # numpy, scipy, pandas, matplotlib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "${SCRIPT_DIR}"

"$PYTHON" -u outlier_diagnostics.py \
    --analysis "$ANALYSIS" \
    --model $SLURM_ARRAY_TASK_ID \
    --data "$DATA"
