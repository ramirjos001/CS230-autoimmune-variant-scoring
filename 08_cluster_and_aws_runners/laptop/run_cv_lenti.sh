#!/bin/bash
# lentiMPRA-pretrained rows on the CV protocol (R1 for cnn; lenti versions of R2a/R2l/R2t).
#   bash code/run_cv_lenti.sh      # -> results/logs/pretrain_cvsafe_<arch>.log, cv_lenti_<arch>.log
# 1) pretrain each encoder on data/processed/lentimpra_cvsafe.tsv (no element within 50 kb of
#    any T/B variant), one after another; 2) 5-fold CV fine-tuning from it, all four in parallel.
# Needs, from the project root: mkdir -p results/logs; data/processed/lentimpra_cvsafe.tsv
# (code/build_lentimpra.py --exclude all); data/processed/cv_folds.tsv (code/make_cv_folds.py).
set -e
ARCHS="cnn lstm transformer attnpool"
for a in $ARCHS; do
  .venv/bin/python code/pretrain_lentimpra.py --arch $a --data data/processed/lentimpra_cvsafe.tsv \
      --out results/pretrain/encoder_lentimpra_cvsafe_$a.pt > results/logs/pretrain_cvsafe_$a.log 2>&1
done
for a in $ARCHS; do
  ( for exp in single_T single_B; do
      .venv/bin/python -W ignore code/cnn.py --exp $exp --cv 0 1 2 3 4 --seeds 0 1 2 --arch $a \
          --init results/pretrain/encoder_lentimpra_cvsafe_$a.pt --tag _lenti_$a
    done ) > results/logs/cv_lenti_$a.log 2>&1 &
done
wait
