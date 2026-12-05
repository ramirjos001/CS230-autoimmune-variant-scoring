#!/bin/bash
# Plan v2 item 7, stage 1: for each config id, (1) pretrain a CV-safe lentiMPRA encoder if the
# config needs one, (2) 5-fold CV on T then B with seed 0, starting from that encoder.
#   bash code/run_v2_search.sh wide256 deep8        # runs the ids in sequence
# Configs: results/search/configs.json (fixed in advance). Exps: single_{T,B}_srch_<id>.
set -e
for id in "$@"; do
  read -r arch pre extra < <(.venv/bin/python -c "import json; c=json.load(open('results/search/configs.json'))['$id']; print(c['arch'], int(c['pretrain']), c.get('extra',''))")
  cfg=results/search/cfg_$id.json
  enc=results/pretrain/encoder_lentimpra_cvsafe_srch_$id.pt
  if [ "$pre" = 1 ]; then
    [ -f "$enc" ] || .venv/bin/python -W ignore code/pretrain_lentimpra.py --arch "$arch" --arch_cfg "$cfg" \
        --data data/processed/lentimpra_cvsafe.tsv --out "$enc" > "results/logs/pretrain_cvsafe_srch_$id.log" 2>&1
  else
    enc=results/pretrain/encoder_lentimpra_cvsafe_cnn.pt      # same layers as the milestone CNN
  fi
  for exp in single_T single_B; do
    .venv/bin/python -W ignore code/cnn.py --exp $exp --cv 0 1 2 3 4 --seeds ${SEEDS:-0} --arch "$arch" \
        --arch_cfg "$cfg" --init "$enc" $extra --tag "_srch_$id" >> "results/logs/cv_srch_$id.log" 2>&1
  done
done
