#!/bin/bash
#SBATCH --job-name=borzoi_check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/borzoi_check_%j.log
#SBATCH --error=results/logs/borzoi_check_%j.log
#
# Go/no-go test: does a single-base change actually move a Borzoi embedding?
# Run from the handout root:
#     sbatch code/run_borzoi_check.sbatch
# Thresholds are pre-registered inside code/borzoi_delta_check.py.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p results/logs results/external

PY=.venv/bin/python
N=${N:-300}
MODE=${MODE:-oligo}
CKPT=${CKPT:-johahi/borzoi-replicate-0}

# keep the ~1 GB of Borzoi weights on fast shared storage, not in $HOME's default cache
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}

echo "host      $(hostname)"
echo "job       ${SLURM_JOB_ID:-none}"
echo "started   $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo

$PY code/borzoi_delta_check.py \
    --n "$N" --mode "$MODE" --checkpoint "$CKPT" \
    --out "results/external/borzoi_delta_check_${MODE}"

echo
echo "finished  $(date -Is)"
