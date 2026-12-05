#!/bin/bash
# Plan v2 items 3 and 5: cross-library transfer, fold- and seed-matched (final_report_plan_v2.md §3.2).
#   bash code/run_v2_transfer.sh cnn     # -> results/logs/cv_{X,LX}_{T,B}_cnn.log
# X  : T model starts from the encoder of single_B_scratch_<arch>_cv<k>_seed<s>.pt (and B from T)
# LX : T model starts from the encoder of single_B_lenti_<arch>_cv<k>_seed<s>.pt (lentiMPRA + B, then T)
# The source fold-k model never saw fold-k loci of either library (folds are shared by T and B).
set -e
arch=${1:-cnn}
for kind in X LX; do
  src=$([ "$kind" = X ] && echo scratch || echo lenti)
  .venv/bin/python -W ignore code/cnn.py --exp single_T --cv 0 1 2 3 4 --seeds 0 1 2 --arch "$arch" \
      --init_cv "results/models/single_B_${src}_${arch}_cv{fold}_seed{seed}.pt" --tag "_${kind}_${arch}" \
      > "results/logs/cv_${kind}_T_${arch}.log" 2>&1 &
  .venv/bin/python -W ignore code/cnn.py --exp single_B --cv 0 1 2 3 4 --seeds 0 1 2 --arch "$arch" \
      --init_cv "results/models/single_T_${src}_${arch}_cv{fold}_seed{seed}.pt" --tag "_${kind}_${arch}" \
      > "results/logs/cv_${kind}_B_${arch}.log" 2>&1 &
done
wait
