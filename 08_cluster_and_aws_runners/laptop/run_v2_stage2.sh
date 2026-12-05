#!/bin/bash
# Plan v2 item 7, stage 2: more seeds for the leading search configs, one background job per
# (config, seed), each started only when fewer than N (default 3) training/pretraining processes
# are running (so it fills slots the main queue frees, without a 4th job swapping the laptop).
#   bash code/run_v2_stage2.sh k7_deep6:1 k7_deep6:2 [esrho:1 ...]     (N via SLOTS=3)
# Same exps/tags as stage 1 (single_{T,B}_srch_<id>); new seeds give new per-variant files.
# Logs: results/logs/cv_srch_<id>_s<seed>.log.
n=${SLOTS:-3}
busy() { pgrep -f "Python.*code/(cnn|pretrain_lentimpra|pretrain_multitask)\.py" | wc -l | tr -d ' '; }
pids=()
for job in "$@"; do
  id=${job%%:*}; seed=${job##*:}
  # a slot must stay free over two checks 60 s apart (the main queue refills its slots at once)
  until [ "$(busy)" -lt "$n" ] && sleep 60 && [ "$(busy)" -lt "$n" ]; do sleep 60; done
  read -r arch pre extra < <(.venv/bin/python -c "import json; c=json.load(open('results/search/configs.json'))['$id']; print(c['arch'], int(c['pretrain']), c.get('extra',''))")
  cfg=results/search/cfg_$id.json
  enc=results/pretrain/encoder_lentimpra_cvsafe_srch_$id.pt
  [ "$pre" = 1 ] || enc=results/pretrain/encoder_lentimpra_cvsafe_cnn.pt
  [ -f "$enc" ] || { echo "missing encoder $enc for $id"; exit 1; }
  log=results/logs/cv_srch_${id}_s$seed.log
  echo "$(date '+%H:%M') start $id seed $seed -> $log"
  ( for exp in single_T single_B; do
      .venv/bin/python -W ignore code/cnn.py --exp $exp --cv 0 1 2 3 4 --seeds "$seed" --arch "$arch" \
          --arch_cfg "$cfg" --init "$enc" $extra --tag "_srch_$id" >> "$log" 2>&1
    done; echo "$(date '+%H:%M') done $id seed $seed" ) &
  pids+=($!)
  sleep 120
done
wait "${pids[@]}"
echo "stage 2 finished $(date)"
