#!/bin/bash
# Outer 5-fold CV, from scratch, 3 seeds, T then B, for one encoder architecture.
#   OMP_NUM_THREADS=2 nohup caffeinate -i bash code/run_cv_arch.sh lstm > results/logs/cv_scratch_lstm.log 2>&1 &   # from the project root
# Results: results/cnn_cv_results.tsv (exp = single_{T,B}_scratch_<arch>, one row per fold/seed/test study)
set -e
arch=$1
for exp in single_T single_B; do
  .venv/bin/python -W ignore code/cnn.py --exp $exp --cv 0 1 2 3 4 --seeds 0 1 2 \
      --arch $arch --tag _scratch_$arch
done
