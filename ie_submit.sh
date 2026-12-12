#!/bin/bash
#SBATCH --account=cruzalmeida
#SBATCH --qos=cruzalmeida-b
#SBATCH --partition=hpg-default
#SBATCH --time=02:00:00
#SBATCH --mem=4gb
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/slurm-%x_%a.out
#
# SLURM array launcher for the indirect-effect models (ie_run.py), one model per task.
# CPU only: numpy/scipy bootstrap of small regressions, no GPU benefit.
#
# Usage (from sleep-pain-gait-mediation/):
#   sbatch --array=0-7  --job-name=ie_twopart  ie_submit.sh twopart  [data] [n_boot]
#   sbatch --array=0-31 --job-name=ie_serial   ie_submit.sh serial   [data] [n_boot]
#   sbatch --array=0-3  --job-name=ie_standard ie_submit.sh standard [data] [n_boot]
# Sensitivity run: add  <extra covariates> <outdir> [<pain LABEL=column>]  after n_boot, e.g.
#   sbatch --array=0-7 --job-name=ie_gcps_int ie_submit.sh twopart ../data/dataset.csv 10000 "" \
#       results/revision_gcps_intensity "GCPS Intensity=gcps_intensity"
# Then: python ie_summarize.py   (FDR and tables)   and   python ie_plot.py   (figures)

ANALYSIS=$1
DATA=${2:-../data/dataset.csv}
NBOOT=${3:-10000}
EXTRA=${4:-}                       # extra covariates for a sensitivity run, e.g. bdi_nosleep,stai_t
OUTDIR=${5:-results/revision}      # sensitivity runs go to their own folder
PAINVAR=${6:-}                     # another pain measure for a sensitivity run, as LABEL=column
PYTHON=${PYTHON:-/apps/nilearn/0.9.0/bin/python3}   # numpy, scipy, pandas, tqdm

if [ -z "$ANALYSIS" ]; then
    echo "Usage: sbatch --array=0-N --job-name=NAME ie_submit.sh <twopart|serial|standard> [data] [n_boot]"
    exit 1
fi

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

"$PYTHON" -u ie_run.py --data "$DATA" --analysis "$ANALYSIS" --model "$SLURM_ARRAY_TASK_ID" --n-boot "$NBOOT" \
    --extra-covs "$EXTRA" --outdir "$OUTDIR" --pain-var "$PAINVAR"
