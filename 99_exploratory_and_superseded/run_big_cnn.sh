#!/bin/bash
# Plan v2 item 7b (cluster GPU): larger CNNs, 1-2M encoder parameters, same protocol as the laptop
# search (item 7). For each config id: (1) pretrain a CV-safe lentiMPRA encoder if missing,
# (2) 5-fold CV on T, then on B, with the seeds in $SEEDS (default 0), starting from that encoder.
#   bash code/run_big_cnn.sh big_k7d6_c256 big_legnet_l ...          # stage 1, seed 0
#   SEEDS="1 2" bash code/run_big_cnn.sh <top-2 ids>                   # stage 2
# Ids come from configs/configs_big.json (tag _big_<id>) or configs/configs.json (tag _srch_<id>,
# e.g. legnet_m, the laptop config that was stopped for memory). Run from the bundle root.
# Optional env (for smoke tests): CV_FOLDS (default "0 1 2 3 4"), PRE_ARGS (extra pretraining args,
# e.g. "--epochs 1"), CNN_ARGS (extra cnn.py args, e.g. "--pre_epochs 1 --epochs 1"), LENTI.
# Outputs: results/pretrain/encoder_lentimpra_cvsafe_<id>.pt (+ _history.tsv),
#   results/cnn/single_{T,B}<tag>_cv<k>_seed<s>_{T,B}[_val].tsv, results/models/*.pt,
#   results/cnn_cv_results.tsv, logs in results/logs/.
set -e
mkdir -p results/cnn results/models results/pretrain results/logs
LENTI=${LENTI:-data/lentimpra_cvsafe.tsv}
for id in "$@"; do
  read -r src arch extra < <(python -c "
import json
for f, s in (('configs/configs_big.json', 'big'), ('configs/configs.json', 'srch')):
    c = json.load(open(f))
    if '$id' in c:
        print(s, c['$id']['arch'], c['$id'].get('extra', '')); break
else:
    raise SystemExit('unknown config id $id')")
  [ -n "$arch" ] || { echo "unknown config id $id" >&2; exit 1; }
  cfg=configs/cfg_$id.json
  tag=$([ "$src" = big ] && echo "_$id" || echo "_srch_$id")
  enc=results/pretrain/encoder_lentimpra_cvsafe_$id.pt
  if [ ! -f "$enc" ]; then
    # a failed pretraining (e.g. exit 3 = collapse detected) skips this config instead of
    # stopping the whole queue (set -e); any partial encoder is set aside so it is never used
    if ! python -W ignore code/pretrain_lentimpra.py --arch "$arch" --arch_cfg "$cfg" \
        --data "$LENTI" --out "$enc" $PRE_ARGS > "results/logs/pretrain_cvsafe_$id.log" 2>&1; then
      echo "$(date +%F_%T) $id: pretraining FAILED (see results/logs/pretrain_cvsafe_$id.log); skipped" \
          | tee -a results/logs/run_big_cnn_failures.log >&2
      [ -f "$enc" ] && mv "$enc" "${enc%.pt}_FAILED_partial.pt"
      continue
    fi
  fi
  for exp in single_T single_B; do
    python -W ignore code/cnn.py --exp $exp --cv ${CV_FOLDS:-0 1 2 3 4} --seeds ${SEEDS:-0} --arch "$arch" \
        --arch_cfg "$cfg" --init "$enc" $extra $CNN_ARGS --tag "$tag" >> "results/logs/cv$tag.log" 2>&1
  done
done
