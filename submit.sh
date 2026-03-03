#!/bin/bash
#SBATCH --account=cruzalmeida
#SBATCH --qos=cruzalmeida-b
#SBATCH --partition=hpg-default
#SBATCH --time=01:00:00
#SBATCH --mem=4gb
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#
# SLURM array job launcher for mediation analyses.
#
# Usage:
#   cd sleep-pain-gait-mediation/
#   sbatch --array=0-23  --job-name=twopart  submit.sh twopart  ../data/dataset.csv
#   sbatch --array=0-14  --job-name=standard submit.sh standard ../data/dataset.csv
#   sbatch --array=0-119 --job-name=serial   submit.sh serial   ../data/dataset.csv
#
#   # After all jobs finish:
#   python summarize.py

ANALYSIS=$1
DATA=${2:-../data/dataset.csv}

if [ -z "$ANALYSIS" ]; then
    echo "Usage: sbatch --array=0-N --job-name=NAME submit.sh <twopart|standard|serial> [data_path]"
    exit 1
fi

# Resolve absolute path to the directory containing this script.
# SLURM sets SLURM_SUBMIT_DIR to the directory where sbatch was called.
SCRIPT_DIR="${SLURM_SUBMIT_DIR}"

# Logs directory (absolute path)
mkdir -p "${SCRIPT_DIR}/logs"
exec > "${SCRIPT_DIR}/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_TASK_ID}.out" 2>&1

module load conda
conda activate spg

cd "${SCRIPT_DIR}"

python -u run_analyses.py \
    --data "$DATA" \
    --analysis "$ANALYSIS" \
    --model $SLURM_ARRAY_TASK_ID
