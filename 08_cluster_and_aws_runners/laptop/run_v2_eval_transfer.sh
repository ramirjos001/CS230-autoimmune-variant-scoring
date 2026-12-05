#!/bin/bash
# Plan v2 items 3/5: evaluate cross-library transfer for one library (T or B) once its X and LX
# runs are complete. Primary metric skew rho (plan v2 §8a), Holm over skew rho only.
#   bash code/run_v2_eval_transfer.sh T
set -e
L=$1; PY=".venv/bin/python -W ignore"
$PY code/eval_cv.py --out results/cv_transfer_$L single_${L}_scratch_cnn single_${L}_X_cnn \
    single_${L}_lenti_cnn single_${L}_LX_cnn
for est in ensemble seedmean; do
  suf=""; [ $est = seedmean ] && suf="_seedmean"
  # pairs: X vs scratch, LX vs lenti, LX vs X, X vs lenti
  $PY code/eval_cv_paired.py --pairs --study $L --estimand $est --holm skew_rho \
      --ref single_${L}_scratch_cnn single_${L}_lenti_cnn single_${L}_X_cnn single_${L}_lenti_cnn \
      --alt single_${L}_X_cnn single_${L}_LX_cnn single_${L}_LX_cnn single_${L}_X_cnn \
      --out results/cv_paired_${L}_transfer${suf}.tsv
done
