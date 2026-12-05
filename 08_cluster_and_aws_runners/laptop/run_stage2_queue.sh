#!/bin/bash
# Finish item 7 stage 2. Exactly the runs missing from this bundle, nothing else.
# Two concurrent jobs; each writes its own log. Resumable: cnn.py upserts on (exp,fold,seed).
cd "$(dirname "$0")"
mkdir -p results/logs
PY=(.venv/bin/python -W ignore)
echo "=== stage 2 queue started $(date -Iseconds) ==="

# --- group 1: esrho seed 2 (B only; T is already complete) + wide192 seed 1 ---
(
  "${PY[@]}" code/cnn.py --exp single_B --cv 0 1 2 3 4 --seeds 2 --arch cnn \
      --arch_cfg results/search/cfg_esrho.json \
      --init results/pretrain/encoder_lentimpra_cvsafe_cnn.pt --es rho \
      --tag _srch_esrho > results/logs/cv_srch_esrho_s2B.log 2>&1
  echo "$(date '+%H:%M') done esrho seed 2 (B)"
) &
P1=$!
(
  for exp in single_T single_B; do
    "${PY[@]}" code/cnn.py --exp $exp --cv 0 1 2 3 4 --seeds 1 --arch cnnx \
        --arch_cfg results/search/cfg_wide192_deep6.json \
        --init results/pretrain/encoder_lentimpra_cvsafe_srch_wide192_deep6.pt \
        --tag _srch_wide192_deep6 >> results/logs/cv_srch_wide192_deep6_s1.log 2>&1
  done
  echo "$(date '+%H:%M') done wide192_deep6 seed 1"
) &
P2=$!
wait $P1 $P2
echo "=== group 1 finished $(date -Iseconds) ==="

# --- group 2: wide192 seed 2 ---
for exp in single_T single_B; do
  "${PY[@]}" code/cnn.py --exp $exp --cv 0 1 2 3 4 --seeds 2 --arch cnnx \
      --arch_cfg results/search/cfg_wide192_deep6.json \
      --init results/pretrain/encoder_lentimpra_cvsafe_srch_wide192_deep6.pt \
      --tag _srch_wide192_deep6 >> results/logs/cv_srch_wide192_deep6_s2.log 2>&1
done
echo "$(date '+%H:%M') done wide192_deep6 seed 2"
echo "=== stage 2 queue finished $(date -Iseconds) ==="
