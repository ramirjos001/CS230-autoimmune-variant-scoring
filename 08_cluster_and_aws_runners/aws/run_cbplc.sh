#!/bin/bash
# ChromBPNet low-capacity row (2026-12-02), after _k7_cbp (1,024-d embeddings) overfit:
# k7_deep6 recipe + ChromBPNet predicted log-counts per allele (GM12878, CD4 T; 2 numbers), linear 2 -> 32.
#   _k7_cbplc      real features
#   _k7_cbplcperm  control: features shuffled across variants within study
cd /home/ubuntu/cs230_bz
P=/opt/pytorch/bin/python3
BASE="--cv 0 1 2 3 4 --arch cnnx --arch_cfg results/search/cfg_k7_deep6.json --init results/pretrain/encoder_lentimpra_cvsafe_srch_k7_deep6.pt"
CB="--borzoi results/zs_chrombpnet/zs_chrombpnet_logcounts.npz --bz_key L --bz_proj 32"
echo "START $(date)" > results/logs/run_cbplc.status
pids=()
for seed in 0 1 2; do
  for v in cbplc cbplcperm; do
    case $v in cbplc) X="$CB";; cbplcperm) X="$CB --bz_permute 0";; esac
    ( for exp in single_T single_B; do
        $P -W ignore code/cnn.py --exp $exp --seeds $seed $BASE $X --tag _k7_$v >> results/logs/cv_k7_${v}_s$seed.log 2>&1 || echo "FAIL $v $exp s$seed" >> results/logs/run_cbplc.status
      done ) &
    pids+=($!)
  done
done
wait "${pids[@]}"
echo "DONE $(date)" >> results/logs/run_cbplc.status
