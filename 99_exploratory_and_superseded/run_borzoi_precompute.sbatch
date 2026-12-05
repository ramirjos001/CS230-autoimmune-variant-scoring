#!/bin/bash
#SBATCH --job-name=borzoi_emb
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=results/logs/borzoi_emb_%A_%a.log
#SBATCH --error=results/logs/borzoi_emb_%A_%a.log
#
# Precompute frozen Borzoi embeddings for all 45,263 variants x 2 alleles, oligo mode.
# 4-way shard; ~15 min per shard at ~25 seq/s. Resumable: a shard whose .npz exists is
# skipped, so a re-submit after a failure costs nothing.
#
#     sbatch code/run_borzoi_precompute.sbatch
#     # then, once all four are done:
#     .venv/bin/python code/borzoi_precompute.py --merge --n_shards 4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p results/logs results/external
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}

N_SHARDS=${N_SHARDS:-4}
SEED=${SEED:-0}

echo "host   $(hostname)   shard ${SLURM_ARRAY_TASK_ID:-0}/${N_SHARDS}   $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

.venv/bin/python code/borzoi_precompute.py \
    --shard "${SLURM_ARRAY_TASK_ID:-0}" --n_shards "$N_SHARDS" --seed "$SEED"

echo "done   $(date -Is)"
